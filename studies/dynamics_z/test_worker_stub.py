"""Stub runner for test_worker.py (never used by the main run). Usage: test_worker_stub.py <job words...>
Behaviour from $STUB_PLAN (json {job key: [rc of call 1, rc of call 2, ...]}; default rc 0); counts calls in $STUB_DIR/<key>.calls;
sleeps $STUB_SLEEP seconds."""
import json, os, sys, time
if 'STUB_DIR' not in os.environ:  # run on its own (e.g. by a test sweep): it is a helper of test_worker.py, not a test
    print('SKIP test_worker_stub: helper runner of test_worker.py (needs STUB_DIR), not a test by itself'); sys.exit(0)
key = '_'.join(sys.argv[1:]); d = os.environ['STUB_DIR']; f = os.path.join(d, key + '.calls')
n = (int(open(f).read()) if os.path.exists(f) else 0) + 1; open(f, 'w').write(str(n))
plan = json.load(open(os.environ['STUB_PLAN'])) if os.environ.get('STUB_PLAN') else {}
time.sleep(float(os.environ.get('STUB_SLEEP', 0)))
rcs = plan.get(key, [0]); sys.exit(rcs[min(n, len(rcs)) - 1])
