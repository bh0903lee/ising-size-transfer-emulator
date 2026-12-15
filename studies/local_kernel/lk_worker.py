"""N16 selection worker for ONE card (PLAN.md section 7; started by lk_sel_worker.sh inside tmux).

  python -B lk_worker.py --gpu G [--cfg cfg_lk.json] [--out OUT]

Loop
  1 stop if OUT/STOP exists; re-verify the freeze (freeze_check, every round: start, restart and before every job);
  2 wait while the card has another compute process;
  3 build the job list IN FULL (lk.job_list: reference gates first, then candidates; it must equal the expected list
    derived from the cfg). Any error here (damaged EXPANSION.json, unreadable directory, ...) is a listing failure:
    logged, retried, and after `max_list_fail` consecutive failures the worker exits 3 - it never concludes "nothing
    left" from a partial list (Audit r1 F03);
  4 take the first job that is not done, not given up and not claimed (lklib/claims.py: owner token, heartbeat, stale
    take-over on the NAS clock; Audit r1 F04). Candidates start only after every reference gate is done;
  5 run it as a child process `lk.py ref_gate|cand ... --claim <dir> --token <token>` (lk.py checks the claim before
    every publish), heartbeat every hb_s; if the claim is lost the child is terminated and nothing is released;
  6 success = exit 0 AND the job's status is 'done' afterwards; otherwise a failure is recorded (OUT/fail/<id>.fail.*,
    at most `maxtry` per job over all workers; exit 5 = fit still unconverged, the next attempt continues it) and the
    claim is released (only if still owned).
  7 an unconverged fit (child exit 5) that advanced its iteration count is PROGRESS, not a failure: the job stays open
    and is continued until it converges or reaches optimizer.max_total_iter, after which it is 'excluded' (final,
    reported by select). An unconverged attempt that did not advance counts as a failure (internal audit r3 M1);
  8 heartbeats (lklib/claims.beat, os.utime on the NAS): lost claim -> child terminated, nothing released; an
    unreadable claim (I/O) is tolerated for max_hb_unknown consecutive heartbeats, then treated as lost (m3).
  9 GPU fault policy (docs/GPU_FAULT_POLICY.md): a job is never rerun on a card (host + UUID) where it failed; it
    is given up after failing on `maxtry` (3) DISTINCT cards. Fail records (OUT/fail) and done records (OUT/done) carry
    host, GPU index and card UUID; the child gets the UUID (env LK_CARD_UUID) and lk.py writes it into every fit / gate
    record. After failures of 2 DISTINCT jobs on this card the worker writes OUT/QUARANTINE_<host>_<uuid> and stops; a
    worker started on a quarantined card stops at once (a person checks the card and removes the file). Non-finite
    values (lk.py refuses to publish NaN / inf) and CUDA errors make the child fail, so they count like any failure.
Exit: 0 every job done or excluded; 1 refused by the freeze check; 2 jobs given up; 3 job list unavailable;
4 STOP file while work is left (internal audit r3 m4; STOP with nothing left gives 0); 5 every unfinished job already
failed on this card (other cards must run them); 6 card quarantined.
Record states that mean "retry": todo, fitted, unconverged, corrupt (see lk.cand_status / lk.ref_status); final: done,
excluded.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
ORIG_DEVICE = os.environ.get('H2H_DEVICE')     # the worker itself never touches a GPU; its children get the original setting
DEFAULT = dict(wait_s=300, poll_s=60, maxtry=3, stale_s=900, hb_s=60, max_list_fail=10, max_hb_unknown=15)
EXIT = dict(done=0, refused=1, gave_up=2, no_list=3, stopped=4, card_blocked=5, quarantined=6)


def n_fail(out, jid):
    return len(list((out / 'fail').glob(f'{jid}.fail.*')))


def fail_recs(out, jid=None):
    """Readable fail records (with job and card fields) of one job, or of all jobs."""
    from lklib.aio import read_json
    r = []
    for f in sorted((out / 'fail').glob(f'{jid}.fail.*' if jid else '*.fail.*')):
        x, _ = read_json(f)
        if x is not None and x.get('job') and x.get('uuid'):
            r.append(x)
    return r


def fail_cards(out, jid):
    return {(x['host'], x['uuid']) for x in fail_recs(out, jid)}


def gpu_busy(gpu):
    r = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    return r.returncode != 0 or bool(r.stdout.strip())       # an unreadable card counts as busy


def launch_job(job, claim, cfg_path, out, gpu, card=None):
    """Start the job as a child process of this worker (default launcher)."""
    cmd = [PY, '-B', str(HERE / 'lk.py'), 'ref_gate' if job['kind'] == 'ref' else 'cand', '--cfg', str(cfg_path), '--out', str(out), '--claim', str(claim.dir), '--token', claim.token]
    cmd += ['--name', job['a']] if job['kind'] == 'ref' else ['--family', job['a'], '--lam', repr(float(job['lam']))]
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID'); env.update({} if gpu is None else {'CUDA_VISIBLE_DEVICES': str(gpu)})
    env.pop('H2H_DEVICE', None); env.update({} if ORIG_DEVICE is None else {'H2H_DEVICE': ORIG_DEVICE})
    if card is not None:
        env['LK_CARD_UUID'] = card['uuid']
    log = open(out / 'logs' / f"{job['id']}.log", 'ab')
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))


def run(cfg_path, out, gpu=None, test=False, launch=None, opts=None, freeze=None, sleep=time.sleep, card=None):
    """The worker loop. test=True: no freeze check, no GPU check (unit tests / smoke; never with the production OUT).
    launch(job, claim) -> object with poll() / terminate() / wait() (default: launch_job). Returns the exit code."""
    os.environ['H2H_DEVICE'] = 'cpu'                           # for this process only (job listing needs no device)
    import lk
    from lklib import aio, cards, claims
    o = dict(DEFAULT, **(opts or {})); out = Path(out); cfg = json.loads(Path(cfg_path).read_text())
    card = card or cards.card_info(gpu)
    for d in ('claims', 'logs', 'fail', 'done'):
        (out / d).mkdir(parents=True, exist_ok=True)
    me = f'{socket.gethostname()}:g{gpu}:{os.getpid()}'; logf = out / 'logs' / f'worker_{socket.gethostname()}_g{gpu}_{os.getpid()}.log'

    def say(*a):
        with open(logf, 'a') as f:
            f.write(time.strftime('%F %T') + f' {me} ' + ' '.join(str(x) for x in a) + '\n')
    launch = launch or (lambda job, claim: launch_job(job, claim, cfg_path, out, gpu, card)); list_fail = 0
    say('start cfg', cfg_path, 'out', out, 'card', json.dumps(card), 'options', json.dumps(o))
    while True:
        if cards.quarantined(out, card):
            say(f'card quarantined ({cards.quarantine_path(out, card).name}): exit 6'); return EXIT['quarantined']
        if (out / 'STOP').exists():
            try:
                left = [j['id'] for j in lk.job_list(cfg, out) if j['status'] not in lk.FINAL]
            except Exception as e:
                left = [f'unknown ({type(e).__name__})']
            say(f'STOP file: exit ({len(left)} jobs not finished)'); return EXIT['stopped'] if left else EXIT['done']
        if not test and (freeze or default_freeze)() != 0:
            say('freeze check failed: exit'); return 1
        if not test and gpu_busy(gpu):
            say(f'GPU {gpu} busy: waiting {o["wait_s"]} s'); sleep(o['wait_s']); continue
        try:
            jobs = lk.job_list(cfg, out); list_fail = 0
        except Exception as e:                                 # never decide anything from a partial / failed listing
            list_fail += 1; say(f'job listing failed ({list_fail}/{o["max_list_fail"]}): {type(e).__name__}: {e}')
            if list_fail >= o['max_list_fail']:
                say('job list unavailable: exit 3 (work may remain)'); return 3
            sleep(o['poll_s']); continue
        refs_left = any(j['kind'] == 'ref' and j['status'] != 'done' for j in jobs)
        gave = [j['id'] for j in jobs if j['status'] not in lk.FINAL and len(fail_cards(out, j['id'])) >= o['maxtry']]   # failed on maxtry DISTINCT cards
        here = {j['id'] for j in jobs if (card['host'], card['uuid']) in fail_cards(out, j['id'])}                       # never rerun on a card where it failed
        if any(j.startswith('ref_') for j in gave):
            say(f'a reference gate was given up after {o["maxtry"]} attempts: candidates cannot start: exit 2'); return 2
        todo = [j for j in jobs if j['status'] not in lk.FINAL and j['id'] not in gave and j['id'] not in here and (j['kind'] == 'ref' or not refs_left)]
        waiting = [j for j in jobs if j['status'] not in lk.FINAL and j['id'] not in gave]
        if not waiting:
            say(f'every job is done or given up (given up: {gave}): exit {2 if gave else 0}'); return 2 if gave else 0
        if all(j['id'] in here for j in waiting):
            say(f'every unfinished job already failed on this card {card["uuid"]}: other cards must run them: exit 5'); return EXIT['card_blocked']
        job = claim = None
        for j in todo:
            claim = claims.acquire(out / 'claims', j['id'], o['stale_s'], log=say)
            if claim is not None:
                job = j; break
        if job is None:
            sleep(o['poll_s']); continue                       # held by other workers, or candidates waiting for the references
        say(f"run {job['id']} (status {job['status']}, attempt {n_fail(out, job['id']) + 1}/{o['maxtry']}, token {claim.token})")
        child = launch(job, claim); lost = False; last = time.monotonic(); unknown = 0
        while child.poll() is None:
            sleep(min(1., o['hb_s']))
            if time.monotonic() - last >= o['hb_s']:
                last = time.monotonic(); b = claims.beat(claim)
                if b is False:
                    lost = True; break
                if b is None:
                    unknown += 1; say(f"heartbeat of {job['id']}: claim unreadable / not touchable ({unknown}/{o['max_hb_unknown']})")
                    if unknown >= o['max_hb_unknown']:
                        lost = True; break
                else:
                    unknown = 0
        if lost:                                               # displaced: stop OUR child, publish nothing, release nothing
            child.terminate(); child.wait(); say(f"claim on {job['id']} lost (taken over): child terminated, nothing released"); continue
        rc = child.wait()
        try:
            after = next(j for j in lk.job_list(cfg, out) if j['id'] == job['id']); st = after['status']
        except Exception as e:
            after = {}; st = f'unknown ({type(e).__name__})'
        rec = dict(job=job['id'], rc=rc, status=st, worker=me, token=claim.token, host=card['host'], gpu=card['gpu'], uuid=card['uuid'], t=time.strftime('%F %T'))
        if rc == 0 and st in lk.FINAL:
            aio.put_json(out / 'done' / f"{job['id']}.json", rec, indent=1); say(f"{st} {job['id']}")
        elif rc == 5 and st == 'unconverged' and (after.get('nit') or 0) > (job.get('nit') or 0):
            say(f"{job['id']}: unconverged after {after['nit']} iterations (was {job.get('nit')}): progress, continued later (not a failure)")
        else:
            aio.put_json(out / 'fail' / f"{job['id']}.fail.{time.time_ns()}.{uuid.uuid4().hex[:8]}", rec, indent=1)
            say(f"FAILED {job['id']} rc {rc} status {st} on card {card['uuid']} (failed on {len(fail_cards(out, job['id']))}/{o['maxtry']} distinct cards)")
            if cards.should_quarantine(fail_recs(out), card):
                q = cards.quarantine(out, card, fail_recs(out), note=f'lk_worker {me}'); claims.release(claim)
                say(f'card quarantined: {q.name} (failures of 2 distinct jobs on this card): exit 6'); return EXIT['quarantined']
            sleep(o['poll_s'])
        if not claims.release(claim):
            say(f"claim on {job['id']} was not ours any more at release: left untouched")


def default_freeze():
    import freeze_check
    return freeze_check.main('sel', quiet=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu', required=True); ap.add_argument('--cfg', default=str(HERE / 'cfg_lk.json')); ap.add_argument('--out')
    ap.add_argument('--test', action='store_true', help='no freeze / GPU check; refused for the production OUT')
    a = ap.parse_args(argv); cfg = json.loads(Path(a.cfg).read_text()); sys.path.insert(0, str(HERE))
    out = Path(a.out) if a.out else (HERE / cfg.get('out', 'OUT')); out = out if out.is_absolute() else HERE / out
    if a.test and out.resolve() == (HERE / 'OUT').resolve():
        raise SystemExit('--test is not allowed with the production OUT')
    return run(a.cfg, out, None if a.test and a.gpu == 'cpu' else a.gpu, test=a.test)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    sys.exit(main())
