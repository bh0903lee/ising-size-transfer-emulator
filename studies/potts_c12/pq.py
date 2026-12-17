"""potts_c12 backbone job driver (scheduling only; the numbers come from the FROZEN G1 pbb.py, imported/run unchanged).

  python -B pq.py plan   --task q1|q2 [--write]    job list; --write fixes OUT_p<k>_bb/cfg_effective.json and queue/plan.json
                                                   (pc12.py finalize does this once the protocol config of data set k exists)
  python -B pq.py worker --task T --smi I --uuid U [--one-job] [--kinds select build roll] [--no-wait]
                                                   GPU worker on ONE card pinned by UUID
  python -B pq.py worker --task T --gpu cpu --kinds lock score [--idle-exit]   CPU worker (lock, score; NAS)
  python -B pq.py status [--task T]
  python -B pq.py gpu-state --task T [--record F]  classification of T's GPU work (gpu_state): exit 0 complete, 5 pending,
                                                   11 budget (max_gpu_h reached), 12 failed (jobs failed / blocked: a person
                                                   decides), 13 stop; --record F writes F (budget / failed / stop) with the
                                                   jobs left, for the card loops of run_pc12.sh
  python -B pq.py gpu-done --task T                same exit codes; 0 iff every select / build / roll job of T has a done record
                                                   (the relay of pc12_copy.py then returns OUT_p2_bb from nodeD)
  python -B pq.py release-card --card KEY --reason TEXT
  --cfg / --out override the task table (tests).

Job graph = G1's plan for the Potts task (backbone_j2_potts/bq.py plan_potts -> pbb.plan_jobs, unchanged):
  select (12 per unit: lr {1,2,5}e-3 x iters {2000,4000} x noise {0, 0.02}) -> build (per unit) -> roll (per unit; hyst,
  L = 128) -> lock -> score. Units: pc<k>dilres_s1..3, pc<k>mpnn_s1..3 (6 per data set).
Differences from G1's bq.py worker (same as backbone_nn_c12/nq.py, whose PinnedWorker is mirrored here):
  1. GPU workers are pinned by card UUID and must be a row of cards.json with role bb for the task's data set, on this
     copy's site (pc12.site(): nas / g9) and host ((site, host, nvidia-smi index, UUID));
     every job runs with CUDA_VISIBLE_DEVICES=<UUID>; quarantine records go to this folder's cards/; and the shared
     assignment file studies/CARD_ASSIGNMENT_20261213.json must give the card to potts_c12_ds<k> (pc12.assignment_problem).
  2. every worker verifies the freeze first (freeze_pc12.check(); PC12_TEST_UNFROZEN=1 skips it for tests only).
  3. --one-job: the worker returns after at most ONE job (exit 10 if it ran one; otherwise jq's own code: 0 done, 2 blocked / only
     filtered-out kinds left, 5 nothing claimable now), so the card
     loop of run_pc12.sh can give the equilibrium/protocol runner priority between jobs (PLAN.md section 9.2).
Stop rule: no new GPU job once the task's summed GPU wall time reaches cfg max_gpu_h (copied from G1, PLAN.md 9).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / 'backbone_j2_potts'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(G1))
import bjplib  # noqa: E402
from bjplib import jq  # noqa: E402

TASKS = {'q1': ('cfg_p1_bb.json', 'OUT_p1_bb'), 'q2': ('cfg_p2_bb.json', 'OUT_p2_bb')}
CARDS = HERE / 'cards'
EXIT_RAN_ONE = 10


def resolve(a):
    cfg, out = TASKS.get(a.task, (None, None))
    cfg = Path(a.cfg).resolve() if a.cfg else (HERE / cfg if cfg else None); out = Path(a.out).resolve() if a.out else (HERE / out if out else None)
    if cfg is None or out is None:
        raise SystemExit('unknown task (use --task q1|q2 or --cfg/--out)')
    return cfg, out


def plan(cfg_path, out):
    import bq   # G1 driver (unchanged): plan_potts = pbb.check_cfg + pbb.plan_jobs
    return bq.plan_potts(cfg_path, out)


def task_ds(task):
    return {'q1': 1, 'q2': 2}.get(task)


def allowed_cards(ds, site=None, path=HERE / 'cards.json'):
    """(host, smi, UUID) of the cards that may run backbone GPU jobs of data set ds on this site."""
    import pc12
    site = site or pc12.site()
    return {(c['host'], int(c['smi']), c['uuid']) for c in json.loads(Path(path).read_text())['cards']
            if c['site'] == site and 'bb' in c['roles'] and int(c['ds']) == int(ds)}


GPU_KINDS = ('select', 'build', 'roll')
STATE_RC = dict(complete=0, pending=5, budget=11, failed=12, stop=13)   # gpu-state / gpu-done exit codes


def gpu_state(out, limit=None, stop_files=()):
    """Classification of the backbone GPU work of one queue (P7, Audit r2), from the queue records only:
    complete  every select / build / roll job has a done record (TRAINING_FAILED units are done: pbb's declared record)
    failed    no GPU job can still run: every GPU job is done, failed (jq attempts used up) or behind a failed dependency,
              and at least one failed -> a person decides (PLAN 7.7); the lock / score jobs are blocked
    budget    GPU jobs are left and the summed GPU wall time reached the cfg limit max_gpu_h (PLAN 7.8 stop rule)
    stop      queue/STOP (jq) or a given stop file exists while GPU jobs are left
    pending   otherwise (jobs running or waiting for dependencies / cards)."""
    out = Path(out); q = out / 'queue'
    plan = json.loads((q / 'plan.json').read_text()); jobs = plan['jobs'] if isinstance(plan, dict) else plan
    gpu = [j for j in jobs if j.get('kind') in GPU_KINDS]          # by kind, not the gpu flag (CPU smoke plans)
    if not gpu:
        raise SystemExit('plan has no select / build / roll job')
    done = {j['id'] for j in jobs if (q / 'done' / f"{j['id']}.json").exists()}
    failed = {j['id'] for j in jobs if j['id'] not in done and (q / 'failed' / f"{j['id']}.json").exists()}
    blocked = set(failed)
    for j in jobs:                                                  # plan order is topological
        if j['id'] not in done and any(d in blocked for d in j['deps']):
            blocked.add(j['id'])
    left = sorted(j['id'] for j in gpu if j['id'] not in done)
    claims = sorted(c.name for c in (q / 'claims').glob('*')) if (q / 'claims').exists() else []
    gh = jq.gpu_hours(out)
    if not left:
        st = 'complete'
    elif all(i in blocked for i in left) and not claims:
        st = 'failed'
    elif limit is not None and gh >= float(limit):
        st = 'budget'
    elif (q / 'STOP').exists() or any(Path(f).exists() for f in stop_files):
        st = 'stop'
    else:
        st = 'pending'
    return dict(state=st, n_gpu_jobs=len(gpu), left=left, failed=sorted(failed), blocked=sorted(blocked - failed), claims=claims,
                gpu_h=round(gh, 3), limit=limit)


def gpu_done(out):
    """(complete, n GPU jobs, n claims): True only when every GPU job has a done record (a failed job is NOT done)."""
    st = gpu_state(out); return st['state'] == 'complete', st['n_gpu_jobs'], len(st['claims'])


def smi_uuid(smi):
    r = subprocess.run(['nvidia-smi', '-i', str(smi), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else None


class OneJobMixin:
    """--one-job: after the first job this worker ran, every further claim is refused, so jq's loop ends with 5 (no_wait)."""
    one_job = False; ran = 0

    def claim(s, jid):
        if s.one_job and s.ran:
            return None
        return super().claim(jid)

    def run_job(s, job, token):
        try:
            return super().run_job(job, token)
        finally:
            s.ran += 1


class PinnedWorker(OneJobMixin, jq.Worker):
    """jq.Worker on one card: s.gpu = nvidia-smi index (busy check, card key, excluded cards), jobs see only the UUID."""

    def __init__(s, out, smi, uuid, uuid_of=smi_uuid, allow=None, host=None, ds=None, assign=None, **kw):
        row = (host or jq.HOST, int(smi), uuid); allow = allowed_cards(ds) if allow is None else allow
        if row not in allow:
            raise RuntimeError(f'card {row} is not a backbone card of data set {ds} on this site in cards.json: refusing')
        import pc12
        why = pc12.assignment_problem(ds, row[0], row[1], uuid, assign)
        if why:
            raise RuntimeError(f'card {row}: {why}: refusing')
        seen = uuid_of(smi)
        if not uuid or seen != uuid:
            raise RuntimeError(f'nvidia-smi index {smi} reports {seen!r}, not the pinned UUID {uuid!r}: refusing')
        kw.setdefault('cards_dir', CARDS)
        super().__init__(out, gpu=str(smi), card_override=dict(uuid=uuid), **kw)
        s.uuid = uuid

    def _env(s, job, state, token):
        e = super()._env(job, state, token)
        e['PYTHONDONTWRITEBYTECODE'] = '1'
        if job['gpu'] and s.gpu != 'cpu':
            e['CUDA_VISIBLE_DEVICES'] = s.uuid; e['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; e['H2H_DEVICE'] = 'cuda'; e['PC12_CARD_UUID'] = s.uuid
        return e


class CpuWorker(OneJobMixin, jq.Worker):
    def _env(s, job, state, token):
        e = super()._env(job, state, token); e['PYTHONDONTWRITEBYTECODE'] = '1'; return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'worker', 'status', 'release-card', 'gpu-done', 'gpu-state'])
    ap.add_argument('--card'); ap.add_argument('--reason'); ap.add_argument('--record'); ap.add_argument('--limit', type=float)
    ap.add_argument('--task'); ap.add_argument('--cfg'); ap.add_argument('--out'); ap.add_argument('--write', action='store_true')
    ap.add_argument('--gpu', help='cpu (CPU worker); GPU workers use --smi and --uuid'); ap.add_argument('--smi'); ap.add_argument('--uuid')
    ap.add_argument('--poll', type=float, default=30.); ap.add_argument('--idle-exit', action='store_true')
    ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--kinds', nargs='*'); ap.add_argument('--no-busy-check', action='store_true')
    ap.add_argument('--no-wait', action='store_true'); ap.add_argument('--one-job', action='store_true'); ap.add_argument('--card-gib', type=float, default=47.5)
    ap.add_argument('--hb-s', type=float, default=60.); ap.add_argument('--stale-s', type=float, default=1800.)
    ap.add_argument('--stall-roll-s', type=float, default=7200.); ap.add_argument('--stall-train-s', type=float, default=172800.)
    a = ap.parse_args(argv)
    if a.cmd == 'release-card':
        if not a.card or not a.reason:
            raise SystemExit('release-card needs --card KEY and --reason TEXT')
        jq.release_card(CARDS, a.card, a.reason); print('released', a.card); return 0
    if a.cmd == 'status' and not a.task and not a.out:
        for t, (_, o) in TASKS.items():
            o = HERE / o
            print(t, json.dumps({k: v for k, v in jq.status(o).items() if k != 'states'}) if (o / 'queue' / 'plan.json').exists() else 'no plan yet')
        return 0
    cfg_path, out = resolve(a)
    if a.cmd == 'plan':
        J, lim = plan(cfg_path, out)
        for j in J:
            print(f"{j['id']:52s} {j['kind']:6s} {'gpu' if j['gpu'] else 'cpu'}  deps {len(j['deps'])}")
        print(f'{len(J)} jobs; GPU-hour stop limit {lim}', file=sys.stderr)
        if a.write:
            out.mkdir(parents=True, exist_ok=True)
            bjplib.use_mlb()
            import h2h
            h2h.effective_cfg(cfg_path, out)                     # one writer, before any worker (refuses a different cfg later)
            import torch
            print('wrote', jq.write_plan(out, J, env=dict(torch=torch.__version__)), file=sys.stderr)
        return 0
    if a.cmd in ('gpu-done', 'gpu-state'):
        if not (out / 'queue' / 'plan.json').exists():
            print('no plan yet'); return 5
        lim = a.limit if a.limit is not None else json.loads(cfg_path.read_text()).get('max_gpu_h')
        st = gpu_state(out, lim, stop_files=[HERE / 'STOP_pc12'])
        print(f"{a.cmd} {st['state']}: {st['n_gpu_jobs']} GPU jobs, {len(st['left'])} left, failed {st['failed'][:5]}, "
              f"{len(st['claims'])} claims, {st['gpu_h']} of {lim} GPU-h")
        if a.record and st['state'] in ('budget', 'failed', 'stop'):
            import pc12, socket
            rec = dict(st, utc=pc12.utc(), host=socket.gethostname(), task=a.task, out=str(out),
                       action={'budget': 'GPU-hour limit reached: no new GPU job; the author decides (PLAN 7.8)',
                               'failed': 'GPU jobs failed after jq attempts: the lock / score are blocked; a person decides (PLAN 7.7)',
                               'stop': 'stopped by a STOP file; restart the card loop after removing it'}[st['state']])
            pc12.atomic_write(a.record, json.dumps(rec, indent=1)); print('recorded', a.record)
        return STATE_RC[st['state']]
    if a.cmd == 'status':
        if not (out / 'queue' / 'plan.json').exists():
            print('no plan yet'); return 0
        st = jq.status(out); print(json.dumps({k: v for k, v in st.items() if k != 'states'}, indent=1)); return 0 if not st['failed'] else 2
    if not (out / 'queue' / 'plan.json').exists():
        print('no plan yet (pc12.py finalize writes it once the protocol config exists)', flush=True); return 5
    if os.environ.get('PC12_TEST_UNFROZEN') == '1':
        print('PC12_TEST_UNFROZEN=1: freeze check SKIPPED (tests only)', flush=True)
    else:
        import freeze_pc12
        bad = freeze_pc12.check()
        if bad:
            print('refusing: freeze_pc12.check() fails: ' + '; '.join(bad[:5]), file=sys.stderr, flush=True); return 8
    _, lim = plan(cfg_path, out)
    kw = dict(max_attempts=a.max_attempts, max_gpu_h=lim, poll_s=a.poll, idle_exit=a.idle_exit, kinds=a.kinds, env=dict(os.environ),
              busy_check=not a.no_busy_check, no_wait=a.no_wait or a.one_job, card_gib=a.card_gib, hb_s=a.hb_s, stale_s=a.stale_s,
              stall_roll_s=a.stall_roll_s, stall_train_s=a.stall_train_s, log=lambda *x: print(*x, flush=True))
    if a.smi is not None:
        if task_ds(a.task) is None:
            raise SystemExit('a GPU worker needs --task q1|q2 (the card table is per data set)')
        w = PinnedWorker(out, a.smi, a.uuid, ds=task_ds(a.task), **kw)
    elif a.gpu == 'cpu':
        w = CpuWorker(out, gpu='cpu', cards_dir=CARDS, **kw)
    else:
        raise SystemExit('a worker needs --smi I --uuid U (GPU) or --gpu cpu')
    w.one_job = a.one_job
    rc = w.loop()
    if a.one_job and w.ran and rc in (0, 2, 5):   # a job ran: report it (the next call sees done / blocked / waiting)
        return EXIT_RAN_ONE
    return rc


if __name__ == '__main__':
    sys.exit(main())
