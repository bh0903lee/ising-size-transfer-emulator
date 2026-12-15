"""rf_match_j2 job driver (scheduling only; numbers come from rf_mlb.py -> j2_mlb.py -> frozen mlb.py).

  python rq.py plan   --task T [--write]      job list; --write also fixes OUT/cfg_effective.json and OUT/queue/plan.json
  python rq.py seed   --task T                (stage p400 tasks only) copy the selected nets of the P = 200 output (see below).
                                              FENCED in this GO: production p400 configs are refused (rc 9, PLAN.md 10.1)
  python rq.py worker --task T --smi I --uuid U   GPU worker on ONE card, pinned by UUID
  python rq.py worker --task T --gpu cpu      CPU worker (lock, score; tests)
  python rq.py status [--task T]              counts, failed jobs, GPU-hours used (all tasks without --task)
  python rq.py release-card --card KEY --reason TEXT
  tasks: <arm><k> (stage p200) and <arm><k>_p400, arm a | ap | b, k = 0, 1, 2 (make_cfgs.py); --cfg / --out override.

Job graph and queue are those of G1 (backbone_j2_potts/bq.py plan_j2 and bjplib/jq.py, imported unchanged):
  p200: select (per unit x candidate [x noise]) -> build (per unit) -> roll hyst (per unit) -> lock -> score
  p400: roll hystslow (per unit) -> lock -> score. There is NO training job: `seed` first copies <stage1 OUT>/s<k>/pred
        (candidates, selection records, nets, manifests) after checking that the stage-1 lock verifies and that every net
        and selection record has the hash recorded in that lock, then runs `rf_mlb.py build --check` for every unit with
        the p400 config (identity of the copied nets under the p400 config; refusal if any differs). rf_mlb.py refuses
        select / build for p400 configs, so a p400 net can only be the locked P = 200 net.
Differences from G1's bq.py: commands call rf_mlb.py; GPU workers are pinned by card UUID (as backbone_nn_c12/nq.py:
`nvidia-smi -i I` must report U, jobs see CUDA_VISIBLE_DEVICES=U); quarantine records go to this folder's cards/.
Card sharing: jq's busy check (any compute process of ANY user on the card -> no claim, the card is looked at again
later) is what lets this study share the 14 NAS cards with backbone_nn_c12 (and skip cards other people are using). Two
loops can pass the check of an idle card at the same moment; the planned peaks (<= 18 + 14 GiB) fit one 48 GB card, so
the cost is speed only (PLAN.md section 9.2).
Worker start (lessons of backbone_nn_c12's audits): (1) rf_freeze.check() is run (public release: a mismatch is a warning,
not a refusal; RF_TEST_UNFROZEN=1 skips it for tests only and says so); (2) a GPU worker's (host, nvidia-smi index, UUID) must be exactly one row of
cards_nas.json; (3) jq's retry caps apply unchanged (a GPU job fails for good after failing on GIVE_UP_CARDS distinct cards,
a CPU job after --max-attempts attempts; a card with QUARANTINE_STRIKES strikes is quarantined).
Stop rule: no new GPU job once the task's summed GPU wall time reaches cfg g1.max_gpu_h (PLAN.md section 9).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rflib  # noqa: E402
import bjplib  # noqa: E402
from bjplib import jq  # noqa: E402

ARMS = ('a', 'ap', 'b')
TASKS = {f'{a}{k}{s}': (f'cfg_{a}{k}{s}.json', f'OUT_{a}{k}{s}') for a in ARMS for k in (0, 1, 2) for s in ('', '_p400')}
CARDS = HERE / 'cards'
G1_ENTRY = bjplib.rel(rflib.G1 / 'j2_mlb.py')
OUR_ENTRY = bjplib.rel(HERE / 'rf_mlb.py')
PY = sys.executable


def resolve(a):
    cfg, out = TASKS.get(a.task, (None, None))
    cfg = Path(a.cfg).resolve() if a.cfg else (HERE / cfg if cfg else None); out = Path(a.out).resolve() if a.out else (HERE / out if out else None)
    if cfg is None or out is None:
        raise SystemExit(f'unknown task (use --task {"|".join(TASKS)} or --cfg/--out)')
    return cfg, out


def stage_of(cfg):
    return (cfg.get('rf') or {}).get('stage') or ('p400' if (cfg.get('rf') or {}).get('stage1_out') else 'p200')


def plan(cfg_path, out):
    """G1's plan_j2 job list with the entry script replaced by rf_mlb.py; p400: roll -> lock -> score only."""
    import rf_mlb
    import bq   # G1 driver (unchanged); plan_j2 runs j2_mlb.check_cfg (reads our cfg, the contract json, the protocol cfg)
    cfg = json.loads(Path(cfg_path).read_text()); rf_mlb.check_rf(cfg)
    J, lim = bq.plan_j2(cfg_path, out)
    for j in J:
        for key in ('argv', 'check'):
            assert j[key][2] == G1_ENTRY, j[key][:3]
            j[key] = j[key][:2] + [OUR_ENTRY] + j[key][3:]
    if stage_of(cfg) == 'p400':
        J = [dict(j, deps=[d for d in j['deps'] if not d.startswith(('select_', 'build_'))]) for j in J if j['kind'] not in ('select', 'build')]
    return J, lim


def stage1_dir(cfg_path, cfg):
    s1 = (cfg.get('rf') or {}).get('stage1_out')
    if not s1:
        raise SystemExit('seed: not a p400 config (rf.stage1_out missing)')
    p = Path(s1)
    return p if p.is_absolute() else (Path(cfg_path).resolve().parent / p)


P400_FENCE = 'refused: P = 400 not frozen in this GO (PLAN.md 10.1; re-audit first)'


def seed(cfg_path, out, run=subprocess.run):
    """Copy the stage-1 nets into a p400 output (module docstring). Refuses on any mismatch; never overwrites."""
    cfg = json.loads(Path(cfg_path).read_text()); k = cfg['i9_contract_seed']
    import rf_mlb
    rf_mlb.check_rf(cfg)
    if (cfg.get('rf') or {}).get('stage') == 'p400' and not (cfg.get('rf') or {}).get('smoke'):
        # Audit C1 / scope (PLAN 10.1): the P = 400 path is not frozen in this GO. Before it is opened, seed() needs the
        # per-unit lock search, verified failure markers and a check of an existing target (review/AUDIT_JUDGEMENT.md C1).
        print(P400_FENCE, file=sys.stderr); return 9
    s1 = stage1_dir(cfg_path, cfg)
    out.mkdir(parents=True, exist_ok=True)
    rf_mlb.install_guards(cfg, out, 'seed')   # audit m3 / Audit C4c: truthguard (J2 runs) + guard_extra in the seed process
    rflib.register()
    from h2hlib import lock
    L = s1 / 'i9' / 'LOCK.json'
    if not L.exists():
        raise SystemExit(f'seed: {L} missing (the P = 200 stage must be locked first)')
    v = lock.verify(L, s1 / 'i9'); bad = {kk: v[kk] for kk in lock.PREFLIGHT_KEYS if v[kk]}
    if bad:
        raise SystemExit(f'seed: stage-1 lock does not verify: {bad}')
    code = json.loads(L.read_text())['code']; src = s1 / f's{k}' / 'pred'; dst = out / f's{k}' / 'pred'
    units = [f'{f}_s{j}' for f in sorted(cfg['families']) for j in cfg['model_seeds']]
    for u in units:
        for n in (f'net_{u}.pt', f'net_{u}.manifest.json', f'{u}_selection.json'):
            f = src / n
            if not f.exists() and (src / f'{u}_TRAINING_FAILED.json').exists():
                continue
            if (code.get(str(f.resolve())) or code.get(str(f))) != lock.sha256(f):
                raise SystemExit(f'seed: {f} is not the file recorded in the stage-1 lock')
    if dst.exists():
        print('seed: target already populated (verified below):', dst)
    else:   # atomic: copy into a private folder, then one rename (an interrupted copy never looks like a seeded output)
        dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.parent / f'.pred.seed_tmp.{os.getpid()}'
        shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(src, tmp, copy_function=shutil.copy2); os.rename(tmp, dst)
        print('seed: copied', src, '->', dst, flush=True)
    for u in units:
        if (dst / f'{u}_TRAINING_FAILED.json').exists():
            continue
        r = run([PY, '-B', str(HERE / 'rf_mlb.py'), 'build', '--cfg', str(cfg_path), '--out', str(out), '--k', str(k), '--method', u, '--check'],
                capture_output=True, text=True, cwd=str(bjplib.REPO))
        if r.returncode != 0:
            raise SystemExit(f'seed: copied net of {u} does not verify under the p400 config (rc {r.returncode}): {(r.stdout + r.stderr)[-800:]}')
    print('seed: all', len(units), 'units verify under', Path(cfg_path).name, flush=True)
    return 0


def smi_uuid(smi):
    r = subprocess.run(['nvidia-smi', '-i', str(smi), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else None


def allowed_cards(path=None):
    return {(c['host'], int(c['smi']), c['uuid']) for c in json.loads(Path(path or HERE / 'cards_nas.json').read_text())['cards']}


OOM_MAX = 3   # out-of-memory attempts of one job (any cards) before it is recorded as failed (audit m5)


class PinnedWorker(jq.Worker):
    """jq.Worker on one card: s.gpu = nvidia-smi index (busy check, card key, excluded cards), jobs see only the UUID.

    Out of memory (audit m5): jq never counts an OOM as a card strike, but it re-routes the job to a LARGER card via
    queue/mem_override. All 14 cards of this study are the same 48 GB A6000, so that would leave the job waiting for ever.
    Here an OOM is treated as transient (most likely a job of another study on the same card): the memory override is
    ignored and the job is claimed again by any idle card (the busy check runs before every claim); after OOM_MAX OOM
    attempts it is recorded in queue/failed (rule stated), so the task shows BLOCKED instead of waiting silently."""

    def __init__(s, out, smi, uuid, uuid_of=smi_uuid, allow=None, host=None, **kw):
        row = (host or jq.HOST, int(smi), uuid); allow = allowed_cards() if allow is None else allow
        if row not in allow:
            raise RuntimeError(f'card {row} is not a row of cards_nas.json: refusing (allow-list of host, nvidia-smi index, UUID)')
        seen = uuid_of(smi)
        if not uuid or seen != uuid:
            raise RuntimeError(f'nvidia-smi index {smi} reports {seen!r}, not the pinned UUID {uuid!r}: refusing (card plan out of date?)')
        kw.setdefault('cards_dir', CARDS)
        super().__init__(out, gpu=str(smi), card_override=dict(uuid=uuid, **(kw.pop('card_override', None) or {})), **kw)
        s.uuid = uuid

    def fits(s, job):
        n = sum(a.get('cause') == 'oom' for a in s.attempts(job['id']))
        if job['gpu'] and n >= OOM_MAX:
            f = s.q / 'failed' / f"{job['id']}.json"
            if not f.exists():
                jq._wjson(f, dict(utc_host=jq.utc(), attempts=s.attempts(job['id']), rule=f'{n} out-of-memory attempts (rq.OOM_MAX = {OOM_MAX}; 48 GB cards only)'))
            return False
        m = float(job.get('mem_GiB') or 0)   # the planned memory; jq's 'larger card' override does not apply (one card type)
        return not (job['gpu'] and s.gpu != 'cpu' and s.card_gib and m and m + jq.MEM_MARGIN_GIB > float(s.card_gib))

    def _env(s, job, state, token):
        e = super()._env(job, state, token)
        if job['gpu'] and s.gpu != 'cpu':
            e['CUDA_VISIBLE_DEVICES'] = s.uuid; e['RF_CARD_UUID'] = s.uuid
        return e


def frozen_ok():
    """Freeze gate of every command that writes job outputs (worker, seed)."""
    if os.environ.get('RF_TEST_UNFROZEN') == '1':
        print('RF_TEST_UNFROZEN=1: freeze check SKIPPED (tests only)', flush=True); return True
    import rf_freeze
    bad = rf_freeze.check()
    if bad:   # public release: code / config hashes are reported, not enforced
        print('warning: rf_freeze.check() fails (not enforced): ' + '; '.join(bad[:5]), file=sys.stderr, flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'seed', 'worker', 'status', 'release-card'])
    ap.add_argument('--card'); ap.add_argument('--reason')
    ap.add_argument('--task'); ap.add_argument('--cfg'); ap.add_argument('--out'); ap.add_argument('--write', action='store_true')
    ap.add_argument('--gpu', help='cpu (CPU worker); GPU workers use --smi and --uuid'); ap.add_argument('--smi'); ap.add_argument('--uuid')
    ap.add_argument('--poll', type=float, default=30.); ap.add_argument('--idle-exit', action='store_true')
    ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--kinds', nargs='*'); ap.add_argument('--no-busy-check', action='store_true')
    ap.add_argument('--no-wait', action='store_true'); ap.add_argument('--card-gib', type=float, default=47.5)
    ap.add_argument('--hb-s', type=float, default=60.); ap.add_argument('--stale-s', type=float, default=1800.)
    ap.add_argument('--stall-roll-s', type=float, default=7200.); ap.add_argument('--stall-train-s', type=float, default=172800.)
    ap.add_argument('--cards-dir', help='tests only: card logs / quarantine files elsewhere than cards/')
    a = ap.parse_args(argv)
    if a.cmd == 'release-card':
        if not a.card or not a.reason:
            raise SystemExit('release-card needs --card KEY and --reason TEXT')
        jq.release_card(CARDS, a.card, a.reason); print('released', a.card); return 0
    if a.cmd == 'status' and not a.task and not a.out:
        for t, (_, o) in TASKS.items():
            o = HERE / o
            print(f'{t:8s}', json.dumps({k: v for k, v in jq.status(o).items() if k != 'states'}) if (o / 'queue' / 'plan.json').exists() else 'no plan yet')
        return 0
    cfg_path, out = resolve(a)
    if a.cmd == 'seed':
        c = json.loads(Path(cfg_path).read_text()).get('rf') or {}
        if c.get('stage') == 'p400' and not c.get('smoke'):   # the fence comes before the freeze gate (same message, rc 9)
            print(P400_FENCE, file=sys.stderr); return 9
        return seed(cfg_path, out) if frozen_ok() else 8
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
    if a.cmd == 'status':
        st = jq.status(out); print(json.dumps({k: v for k, v in st.items() if k != 'states'}, indent=1)); return 0 if not st['failed'] else 2
    if not frozen_ok():
        return 8
    _, lim = plan(cfg_path, out)
    kw = dict(max_attempts=a.max_attempts, max_gpu_h=lim, poll_s=a.poll, idle_exit=a.idle_exit, kinds=a.kinds, env=dict(os.environ),
              busy_check=not a.no_busy_check, no_wait=a.no_wait, card_gib=a.card_gib, hb_s=a.hb_s, stale_s=a.stale_s,
              stall_roll_s=a.stall_roll_s, stall_train_s=a.stall_train_s, log=lambda *x: print(*x, flush=True))
    cd = Path(a.cards_dir) if a.cards_dir else CARDS
    if a.smi is not None:
        w = PinnedWorker(out, a.smi, a.uuid, cards_dir=cd, **kw)
    elif a.gpu == 'cpu':
        w = jq.Worker(out, gpu='cpu', cards_dir=cd, **kw)
    else:
        raise SystemExit('a worker needs --smi I --uuid U (GPU) or --gpu cpu')
    return w.loop()


if __name__ == '__main__':
    sys.exit(main())
