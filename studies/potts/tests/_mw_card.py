"""Worker process for the per-card flock test (tests/test_reaudit.py, R-OPS-01): N 'gpu' jobs that each hold the card for
HOLD seconds and log their [start, end] interval; two such workers on the same lock file must never overlap.

  python tests/_mw_card.py STATE_DIR LOCKFILE LOG WORKER N HOLD
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pottslib.runner import Job, Runner  # noqa: E402

state, lockf, logf, worker, n, hold = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
done_dir = Path(state) / 'done'; done_dir.mkdir(parents=True, exist_ok=True)


def mk(i):
    jid = f'g{i}'

    def run():
        t0 = time.time(); time.sleep(hold); t1 = time.time()
        with open(logf, 'a') as f:
            f.write(json.dumps(dict(job=jid, worker=worker, pid=os.getpid(), start=t0, end=t1)) + '\n')
        (done_dir / jid).write_text('1')
    return Job(jid, run, lambda: (done_dir / jid).exists(), kind='gpu', mem_gib=1.)


R = Runner(state, [mk(i) for i in range(n)], worker, max_retries=0, poll_s=.05, max_wait_s=30., card_lock=lockf)
print(json.dumps(R.run()))
