"""N18 selection worker for ONE card (PLAN.md s7; started by pw_sel_worker.sh inside tmux).

  python -B pw_worker.py --gpu G [--cfg cfg_pw.json] [--out OUT]

The loop is the FROZEN N16 worker lk_worker.run (import only; claims with owner token and NAS-clock heartbeat age,
complete job list or retry, atomic records, no rerun of a job on a card where it failed, quarantine after failures of 2
distinct jobs on a card, references first; see lk_worker.py). Two things are supplied from here:
  * the job list: lk_worker.run does `import lk` and calls lk.job_list / lk.FINAL; for the duration of the call
    sys.modules['lk'] is a shim whose job_list is pw.job_list(..., visible=True) (only jobs whose prerequisites are final:
    dpart after the check seed's dtrain, dcheck after every dpart, dgate after dcheck) and FINAL = ('done',). The real lk module is restored after.
    lk_worker re-lists the jobs on every round, so the visible list grows as prerequisites finish; while a prerequisite
    runs elsewhere it is a visible, claimed, unfinished job and the worker waits (exit 0 only when every visible job is
    final, which leaves no hidden job). A prerequisite given up on 3 distinct cards ends the worker with exit 2 and its
    dependants never run. pw_sel_worker.sh still re-reads the full list (pw.py jobs) after an exit 0 as a safeguard;
  * the launcher (child process `pw.py <cmd> ... --claim D --token T`) and the freeze check (pw_freeze_check.py sel).
Exit codes: those of lk_worker.run, and 3 = card unusable before any claim (below).
CARD PINNING AND DEVICE (Audit code re-audit 12-05, R01 / R02). --gpu G is the NVIDIA-SMI INDEX: lk_worker uses it for the
busy check (nvidia-smi -i G; a failed query counts as busy) and lklib.cards.card_info(G) reads the card UUID by that index
(failure bookkeeping and quarantine are keyed by host + UUID). The child process that runs a job gets
CUDA_VISIBLE_DEVICES=<UUID> (never the index: on nodeA the dead GPU 3 shifts the CUDA enumeration, CUDA i >= 3 = nvidia-smi
i + 1) and H2H_DEVICE=cuda (an inherited H2H_DEVICE=cpu cannot turn a GPU job into a CPU run). Before the frozen loop
starts (i.e. before any claim of this worker process) the card must have a UUID (GPU-...) and pass a CUDA preflight in a
child with exactly that environment (initialise, 512x512 matmul, synchronize); otherwise exit 3 and nothing is claimed
(pw_sel_worker.sh waits and restarts). gpu None (CPU tests) keeps the caller's H2H_DEVICE and no CUDA_VISIBLE_DEVICES.
"""
import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PY = sys.executable
ORIG_DEVICE = os.environ.get('H2H_DEVICE')

CMD = dict(ref=lambda j: ['ref_gate', '--name', j['a']], cand=lambda j: ['cand', '--family', j['a'], '--seed', j['b']],
           dtrain=lambda j: ['train', '--family', j['a'], '--seed', j['b']], dpart=lambda j: ['dpart', '--family', j['a'], '--part', j['b']], dcheck=lambda j: ['dcheck', '--family', j['a']],
           dgate=lambda j: ['gate', '--family', j['a'], '--seed', j['b']])


def gpu_env(card):
    """Child environment of a GPU job on this card (R01 / R02): pinned by UUID, CUDA forced. Raises without a UUID."""
    u = (card or {}).get('uuid') or ''
    if not u.startswith('GPU-'):
        raise RuntimeError(f'no card UUID ({u!r}): no job is started on this card')
    return {'CUDA_VISIBLE_DEVICES': u, 'H2H_DEVICE': 'cuda'}


PREFLIGHT = 'import torch; assert torch.cuda.is_available(), "CUDA not available"; a = torch.randn(512, 512, device="cuda"); float((a @ a).sum()); torch.cuda.synchronize()'


def cuda_preflight(card):
    """None if a child with the job environment initialises CUDA and computes on the card; else the reason."""
    try:
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', **gpu_env(card))
        r = subprocess.run([PY, '-B', '-c', PREFLIGHT], env=env, capture_output=True, text=True, timeout=300)
    except Exception as e:
        return repr(e)
    return None if r.returncode == 0 else f'rc {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}'


def launch_job(job, claim, cfg_path, out, gpu, card=None):
    cmd = [PY, '-B', str(HERE / 'pw.py')] + CMD[job['kind']](job) + ['--cfg', str(cfg_path), '--out', str(out), '--claim', str(claim.dir), '--token', claim.token]
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    env.pop('H2H_DEVICE', None); env.update({} if ORIG_DEVICE is None else {'H2H_DEVICE': ORIG_DEVICE})
    if gpu is not None:   # R01 / R02 (Audit re-audit 12-05): UUID, not the nvidia-smi index; CUDA forced; set last
        env.update(gpu_env(card))
    if card is not None:
        env['LK_CARD_UUID'] = card['uuid']
    log = open(Path(out) / 'logs' / f"{job['id']}.log", 'ab')
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))


def shim():
    import pw
    return types.SimpleNamespace(job_list=lambda cfg, out: pw.job_list(cfg, out, visible=True), FINAL=pw.FINAL, __name__='lk(pw shim)')


def run(cfg_path, out, gpu=None, test=False, opts=None, freeze=None, sleep=None, card=None, launch=None, preflight=None):
    import pw  # noqa: F401  (imports the real lk first)
    import lk_worker
    from lklib import cards
    card = card or cards.card_info(gpu)
    if gpu is not None:   # R01 / R02: no UUID or no working CUDA -> card unusable, exit 3 before any claim
        u = card.get('uuid') or ''
        why = f'no card UUID for nvidia-smi index {gpu} ({u!r})' if not u.startswith('GPU-') else (preflight or cuda_preflight)(card)
        if why:
            print(f'card unusable, no job claimed (exit 3): {why}', flush=True)
            return 3
    launch = launch or (lambda job, claim: launch_job(job, claim, cfg_path, out, gpu, card))
    real = sys.modules.get('lk'); sys.modules['lk'] = shim()
    try:
        kw = dict(gpu=gpu, test=test, launch=launch, opts=opts, freeze=freeze or default_freeze, card=card)
        if sleep is not None:
            kw['sleep'] = sleep
        return lk_worker.run(cfg_path, out, **kw)
    finally:
        if real is not None:
            sys.modules['lk'] = real
        else:
            sys.modules.pop('lk', None)


def default_freeze():
    import pw_freeze_check
    return pw_freeze_check.main('sel', quiet=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu', required=True); ap.add_argument('--cfg', default=str(HERE / 'cfg_pw.json')); ap.add_argument('--out')
    ap.add_argument('--test', action='store_true', help='no freeze / GPU check; refused for the production OUT')
    a = ap.parse_args(argv); cfg = json.loads(Path(a.cfg).read_text())
    out = Path(a.out) if a.out else (HERE / cfg.get('out', 'OUT')); out = out if out.is_absolute() else HERE / out
    if a.test and out.resolve() == (HERE / 'OUT').resolve():
        raise SystemExit('--test is not allowed with the production OUT')
    return run(a.cfg, out, None if a.test and a.gpu == 'cpu' else a.gpu, test=a.test)


if __name__ == '__main__':
    sys.exit(main())
