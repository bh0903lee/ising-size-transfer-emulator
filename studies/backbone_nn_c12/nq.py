"""backbone_nn_c12 job driver (scheduling only; numbers come from nn_mlb.py -> j2_mlb.py -> frozen mlb.py).

  python nq.py plan   --task nc1|nc2 [--write]   job list; --write also fixes OUT/cfg_effective.json and OUT/queue/plan.json
  python nq.py worker --task T --smi I --uuid U   GPU worker on ONE card, pinned by UUID (see below)
  python nq.py worker --task T --gpu cpu          CPU worker (lock, score; tests)
  python nq.py status [--task T]                  counts, failed jobs, GPU-hours used
  python nq.py release-card --card KEY --reason TEXT
  --cfg / --out override the task table (tests).

Job graph and queue are those of G1 (backbone_j2_potts/bq.py plan_j2 and bjplib/jq.py, imported unchanged):
  select (12 per unit: lr x iters x noise) -> build (per unit) -> roll (per unit x protocol; all ten protocols) -> lock -> score
Only two things differ from G1's bq.py:
  1. job commands call nn_mlb.py (our config checks, then the G1 wrapper j2_mlb.py) instead of j2_mlb.py directly;
  2. GPU workers are pinned by card UUID (NAS nodeA has a dead GPU, so CUDA ordinals and nvidia-smi indices differ above
     it, and `nvidia-smi -i <UUID>` fails there): the worker gets the nvidia-smi index I (busy check, card record,
     excluded-card rule: nodeB GPU 5) AND the UUID U; it refuses to start unless `nvidia-smi -i I` reports U, and
     every job runs with CUDA_VISIBLE_DEVICES=U. Quarantine records go to this folder's cards/ (never G1's).
  3. (Audit M2) every worker checks the freeze first (nc_freeze.check(): NEED files, every file of the frozen folders'
     manifests, reused G1 files; public release: a mismatch is a warning, not a refusal); NC12_TEST_UNFROZEN=1 skips
     this for tests only and the worker logs that it did;
  4. (Audit m1) a GPU worker's (host, nvidia-smi index, UUID) must be exactly one row of cards_nas.json.
  5. (r4, pool) in a production copy (bjplib.site() != 'nas', i.e. $REPO/G1_SITE.json exists) the allow-list is
     cards_pool.json instead: rows (node IP as jq.node_ip() reports it, nvidia-smi index, UUID) - never the hostname
     (nodeF1..6 are called nodeA..6 like our NAS servers) - and the table's site must equal bjplib.site(). The card's
     usable memory (card_gib, A5000 23.6 / A6000 47.4 GiB) and the largest card of the table (max_card_gib) come from
     that row, so jq's memory admission (mem_GiB + 1.5 GiB <= card_gib) and out-of-memory re-routing use the real card.
Stop rule: no new GPU job once the task's summed GPU wall time reaches cfg g1.max_gpu_h (PLAN.md section 9).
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

TASKS = {'nc1': ('cfg_nc1.json', 'OUT_nc1'), 'nc2': ('cfg_nc2.json', 'OUT_nc2')}
CARDS = HERE / 'cards'
G1_ENTRY = bjplib.rel(G1 / 'j2_mlb.py')
OUR_ENTRY = bjplib.rel(HERE / 'nn_mlb.py')


def resolve(a):
    cfg, out = TASKS.get(a.task, (None, None))
    cfg = Path(a.cfg).resolve() if a.cfg else (HERE / cfg if cfg else None); out = Path(a.out).resolve() if a.out else (HERE / out if out else None)
    if cfg is None or out is None:
        raise SystemExit('unknown task (use --task nc1|nc2 or --cfg/--out)')
    return cfg, out


def plan(cfg_path, out):
    """G1's plan_j2 job list with the entry script replaced by nn_mlb.py (in argv and check)."""
    import nn_mlb
    import bq   # G1 driver (unchanged); plan_j2 runs j2_mlb.check_cfg (reads our cfg, the contract json, the protocol cfg)
    nn_mlb.check_nc(json.loads(Path(cfg_path).read_text()))
    J, lim = bq.plan_j2(cfg_path, out)
    for j in J:
        for key in ('argv', 'check'):
            assert j[key][2] == G1_ENTRY, j[key][:3]
            j[key] = j[key][:2] + [OUR_ENTRY] + j[key][3:]
    return J, lim


def pool_table(path=None, site=None):
    """cards_pool.json; its site must be the site of this repository copy (G1_SITE.json)."""
    t = json.loads(Path(path or HERE / 'cards_pool.json').read_text()); site = site or bjplib.site()
    if t['site'] != site:
        raise RuntimeError(f"cards_pool.json is for site {t['site']!r}, this repository copy is site {site!r}")
    return t


def card_list_name(site=None):
    return 'cards_nas.json' if (site or bjplib.site()) == 'nas' else 'cards_pool.json'


def allowed_cards(path=None, site=None):
    """NAS: {(host, smi, uuid)} of cards_nas.json. Production copy (pool): {(node ip, smi, uuid)} of cards_pool.json."""
    site = site or bjplib.site()
    if site == 'nas':
        return {(c['host'], int(c['smi']), c['uuid']) for c in json.loads(Path(path or HERE / 'cards_nas.json').read_text())['cards']}
    return {(c['ip'], int(c['smi']), c['uuid']) for c in pool_table(path, site)['cards']}


def pool_card(node, smi, uuid, path=None, site=None):
    """(card_gib of the pool row, largest card_gib of the table) for a pool card."""
    t = pool_table(path, site); row = [c for c in t['cards'] if (c['ip'], int(c['smi']), c['uuid']) == (node, int(smi), uuid)]
    if len(row) != 1:
        raise RuntimeError(f'card {(node, smi, uuid)} is not exactly one row of cards_pool.json')
    return float(row[0]['card_gib']), max(float(c['card_gib']) for c in t['cards'])


def smi_uuid(smi):
    r = subprocess.run(['nvidia-smi', '-i', str(smi), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else None


class PinnedWorker(jq.Worker):
    """jq.Worker on one card: s.gpu = nvidia-smi index (busy check, card key, excluded cards), jobs see only the UUID."""

    def __init__(s, out, smi, uuid, uuid_of=smi_uuid, allow=None, host=None, site=None, pool_path=None, **kw):
        site = site or bjplib.site(); pool = site != 'nas'
        node = host or (jq.node_ip() if pool else jq.HOST)   # pool: node IP (hostnames repeat across sites), NAS: hostname
        row = (node, int(smi), uuid); allow = allowed_cards(pool_path, site) if allow is None else allow
        if row not in allow:
            raise RuntimeError(f'card {row} is not a row of {card_list_name(site)}: refusing (allow-list of '
                               f'{"node IP" if pool else "host"}, nvidia-smi index, UUID)')
        if pool:   # r4: memory admission and oom re-routing from the pool table (the CLI --card-gib is ignored there)
            kw['card_gib'], kw['max_card_gib'] = pool_card(node, smi, uuid, pool_path, site)
            kw['card_override'] = dict(kw.get('card_override') or {}, ip=node)   # card key = (site, node IP, smi, UUID)
        seen = uuid_of(smi)
        if not uuid or seen != uuid:
            raise RuntimeError(f'nvidia-smi index {smi} reports {seen!r}, not the pinned UUID {uuid!r}: refusing (card plan out of date?)')
        kw.setdefault('cards_dir', CARDS)
        super().__init__(out, gpu=str(smi), card_override=dict(uuid=uuid, **(kw.pop('card_override', None) or {})), **kw)
        s.uuid = uuid

    def _env(s, job, state, token):
        e = super()._env(job, state, token)
        if job['gpu'] and s.gpu != 'cpu':
            e['CUDA_VISIBLE_DEVICES'] = s.uuid; e['NC_CARD_UUID'] = s.uuid
        return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'worker', 'status', 'release-card'])
    ap.add_argument('--card'); ap.add_argument('--reason')
    ap.add_argument('--task'); ap.add_argument('--cfg'); ap.add_argument('--out'); ap.add_argument('--write', action='store_true')
    ap.add_argument('--gpu', help='cpu (CPU worker); GPU workers use --smi and --uuid'); ap.add_argument('--smi'); ap.add_argument('--uuid')
    ap.add_argument('--poll', type=float, default=30.); ap.add_argument('--idle-exit', action='store_true')
    ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--kinds', nargs='*'); ap.add_argument('--no-busy-check', action='store_true')
    ap.add_argument('--no-wait', action='store_true'); ap.add_argument('--card-gib', type=float, default=47.5)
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
    if a.cmd == 'status':
        st = jq.status(out); print(json.dumps({k: v for k, v in st.items() if k != 'states'}, indent=1)); return 0 if not st['failed'] else 2
    if os.environ.get('NC12_TEST_UNFROZEN') == '1':
        print('NC12_TEST_UNFROZEN=1: freeze check SKIPPED (tests only)', flush=True)
    else:
        import nc_freeze
        bad = nc_freeze.check()
        if bad:   # public release: code / config hashes are reported, not enforced
            print('warning: nc_freeze.check() fails (not enforced): ' + '; '.join(bad[:5]), file=sys.stderr, flush=True)
    _, lim = plan(cfg_path, out)
    kw = dict(max_attempts=a.max_attempts, max_gpu_h=lim, poll_s=a.poll, idle_exit=a.idle_exit, kinds=a.kinds, env=dict(os.environ),
              busy_check=not a.no_busy_check, no_wait=a.no_wait, card_gib=a.card_gib, hb_s=a.hb_s, stale_s=a.stale_s,
              stall_roll_s=a.stall_roll_s, stall_train_s=a.stall_train_s, log=lambda *x: print(*x, flush=True))
    if a.smi is not None:
        w = PinnedWorker(out, a.smi, a.uuid, **kw)
    elif a.gpu == 'cpu':
        w = jq.Worker(out, gpu='cpu', cards_dir=CARDS, **kw)
    else:
        raise SystemExit('a worker needs --smi I --uuid U (GPU) or --gpu cpu')
    return w.loop()


if __name__ == '__main__':
    sys.exit(main())
