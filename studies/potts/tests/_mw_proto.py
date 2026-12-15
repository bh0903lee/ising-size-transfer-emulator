"""Worker process for the R4-01 multi-worker test (tests/test_reaudit.py). Runs the REAL potts_run job graph (EQ + protocol)
with pottslib.runner, selecting only proto:roll:* jobs. Instrumentation only: every protocol rollout computation and every
final-output write is logged (worker, pid, the runner job that is executing, what is computed / written) to
<root>/calls.jsonl. The numbers are computed by the real potts_proto.stage_kernels -> pottslib.rollout.run_protocol.

  python tests/_mw_proto.py ROOT WORKER        (env POTTS_FAULT may kill the process inside a rollout)
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent)]
import potts_proto as PP  # noqa: E402
import potts_run as RUN  # noqa: E402
from pottslib import guard as G_  # noqa: E402
from pottslib.runner import Runner  # noqa: E402

root = Path(sys.argv[1]); worker = sys.argv[2]; CUR = [None]


def log(**kw):
    with open(root / 'calls.jsonl', 'a') as f:
        f.write(json.dumps(dict(worker=worker, pid=os.getpid(), job=CUR[0], t=time.time(), **kw)) + '\n')


_rp = PP.run_protocol


def rp(kind, model, L, p, chains, burn, tag, ckpt=None, job=''):
    resumed = bool(ckpt is not None and ckpt.path.exists())
    log(ev='compute_start', what=f"proto:roll:{tag}:{p['name']}:L{L}", resumed_from_ckpt=resumed)
    time.sleep(float(os.environ.get('MW_SLEEP', '0.8')))
    r = _rp(kind, model, L, p, chains, burn, tag, ckpt=ckpt, job=job)
    log(ev='compute_end', what=f"proto:roll:{tag}:{p['name']}:L{L}"); return r


_wo = G_.write_output


def wo(path, arrays, identity, extra=None, job=''):
    log(ev='write', file=Path(path).name); return _wo(path, arrays, identity, extra, job)


PP.run_protocol = rp; G_.write_output = wo
ck = dict(ckpt_every_s=900., ckpt_every_steps=2)
eqo = root / 'eq'; po = root / 'po'
ecfg = json.loads((eqo / 'cfg_effective.json').read_text()); pcfg = json.loads((po / 'cfg_effective.json').read_text())
jobs = RUN.eq_jobs(ecfg, eqo, eqo / 'cfg_effective.json', ck) + RUN.proto_jobs(pcfg, po, po / 'cfg_effective.json', ck)


def wrap(j):
    f = j.run

    def run():
        CUR[0] = j.id; log(ev='job_start')
        try:
            return f()
        finally:
            log(ev='job_end'); CUR[0] = None
    j.run = run


for j in jobs:
    wrap(j)
R = Runner(eqo / 'work' / 'runner', jobs, worker, max_retries=1, stale_s=3600., heartbeat_s=.2, poll_s=.1, max_wait_s=30.)
res = R.run(lambda j: j.startswith('proto:roll:'))
print('RUNNER', json.dumps(res), flush=True)
sys.exit(0 if res['status'] == 'complete' else 3)
