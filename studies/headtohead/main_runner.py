"""File-queue runner for the I5 main run (frozen plan; see PREREGISTRATION_FROZEN.md).

  python main_runner.py plan   --cfg cfg_main.json --out MAIN_OUT      # write the job DAG once (refuses if it exists)
  python main_runner.py worker --out MAIN_OUT --gpu 4                  # one worker per GPU; start more at any time
  python main_runner.py status --out MAIN_OUT                          # one-line progress + ETA
  python main_runner.py requeue --out MAIN_OUT --id JOB                # move a failed job back to pending (bug-fix path, logged)

DAG per contract seed k (OUT/s<k>):  contract -> classical -> select(one job per candidate, per method) -> expand(per
method: edge expansion + final choice) -> kernels(per method, parts eq64 / eq128 / quench) -> lock -> truth -> score;
then aggregate over all seeds. Truth cannot start before the lock (the lock needs the complete prediction set and the
truth RNG label carries the lock digest), so truth does NOT overlap selection - by design of the information lock.
Queue mechanics: jobs are JSON files in OUT/queue/{pending,running,done,failed,blocked}; a worker claims a ready job by
os.rename(pending -> running) which is atomic on one file system, so any number of workers can run concurrently and
workers may be added later. Each job runs h2h.py as a subprocess: CUDA_VISIBLE_DEVICES=<gpu>, OMP/MKL threads 1,
`taskset -c 30-35 nice -n 10`; stdout/stderr -> OUT/logs/<job>.log. A job whose dependency failed is moved to blocked/.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
CORES = '30-35'


def jobs_for(cfg, out):
    seeds = cfg['contract_seeds']; tg = cfg['targets']; J = []
    add = lambda jid, args, deps, gpu_h=0.: J.append(dict(id=jid, args=args, deps=deps, est_gpu_h=gpu_h))
    for k in seeds:
        o = str(Path(out) / f's{k}'); base = ['--cfg', str(Path(out) / 'cfg_main.json'), '--out', o, '--contract-seed', str(k)]
        add(f's{k}_contract', ['contract'] + base, [])
        add(f's{k}_classical', ['classical'] + base, [f's{k}_contract'])
        kern_ids = []
        for m, mc in cfg['methods'].items():
            sel = mc['selection']; cids = []
            for lr in sel['lr']:
                for it in sel['iters']:
                    cid = f's{k}_select_{m}_lr{lr:g}_it{it}'; cids.append(cid)
                    add(cid, ['select'] + base + ['--only', m, '--candidate', f'{lr},{it}'], [f's{k}_classical'])
            add(f's{k}_expand_{m}', ['select'] + base + ['--only', m, '--candidate', 'expand'], cids)
            parts = [f'eq{L}' for L in tg['sizes']] + (['quench'] if 'quench' in tg else [])
            for part in parts:
                jid = f's{k}_kernels_{m}_{part}'; kern_ids.append(jid)
                add(jid, ['kernels'] + base + ['--only', m, '--part', part], [f's{k}_expand_{m}'])
        add(f's{k}_lock', ['lock'] + base, kern_ids)
        add(f's{k}_truth', ['truth'] + base, [f's{k}_lock'])
        add(f's{k}_score', ['score'] + base, [f's{k}_truth'])
    J.append(dict(id='aggregate', args=['aggregate', '--outs'] + [str(Path(out) / f's{k}') for k in seeds] + ['--out', str(Path(out) / 'aggregate')],
                  deps=[f's{k}_score' for k in seeds], est_gpu_h=0.))
    return J


def plan(cfg_path, out):
    out = Path(out); q = out / 'queue'
    if q.exists():
        raise RuntimeError(f'{q} exists; refusing to re-plan')
    cfg = json.loads(Path(cfg_path).read_text())
    for d in ('pending', 'running', 'done', 'failed', 'blocked'):
        (q / d).mkdir(parents=True)
    (out / 'logs').mkdir(exist_ok=True)
    if not (out / 'cfg_main.json').exists():
        (out / 'cfg_main.json').write_text(Path(cfg_path).read_text())
    J = jobs_for(cfg, out); order = {j['id']: i for i, j in enumerate(J)}
    for j in J:
        j['order'] = order[j['id']]; (q / 'pending' / f"{j['id']}.json").write_text(json.dumps(j, indent=1))
    (out / 'PLAN.json').write_text(json.dumps(dict(n_jobs=len(J), created_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), jobs=J), indent=1))
    print(f'planned {len(J)} jobs in {q}')


def _ids(d):
    return {p.stem for p in d.glob('*.json')}


def worker(out, gpu, poll=30):
    out = Path(out); q = out / 'queue'; done, failed = q / 'done', q / 'failed'
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    print(f'worker gpu={gpu} pid={os.getpid()} started', flush=True)
    while True:
        dn, fl = _ids(done), _ids(failed) | _ids(q / 'blocked')
        ready = []
        for p in sorted(q.glob('pending/*.json')):
            j = json.loads(p.read_text())
            if any(d in fl for d in j['deps']):
                os.rename(p, q / 'blocked' / p.name); continue
            if all(d in dn for d in j['deps']):
                ready.append((j['order'], p, j))
        if not ready:
            if not list(q.glob('pending/*.json')) and not list(q.glob('running/*.json')):
                print('queue drained; worker exits', flush=True); return
            time.sleep(poll); continue
        _, p, j = min(ready, key=lambda x: x[0]); rp = q / 'running' / p.name
        try:
            os.rename(p, rp)                       # atomic claim
        except FileNotFoundError:
            continue
        j.update(gpu=gpu, pid=os.getpid(), start_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), start=time.time()); rp.write_text(json.dumps(j, indent=1))
        cmd = ['taskset', '-c', CORES, 'nice', '-n', '10', PY, str(HERE / 'h2h.py')] + j['args']
        print(time.strftime('%H:%M:%S'), 'RUN', j['id'], flush=True)
        with open(out / 'logs' / f"{j['id']}.log", 'a') as lg:
            lg.write(f"# {j['start_utc']} gpu {gpu}\n# {' '.join(cmd)}\n"); lg.flush()
            rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
        j.update(rc=rc, end_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), wall_s=time.time() - j['start'])
        dest = done if rc == 0 else failed
        (dest / p.name).write_text(json.dumps(j, indent=1)); os.remove(rp)
        print(time.strftime('%H:%M:%S'), 'DONE' if rc == 0 else f'FAILED rc={rc}', j['id'], f"{j['wall_s'] / 3600:.2f} h", flush=True)


def status(out):
    out = Path(out); q = out / 'queue'; n = {d: len(list((q / d).glob('*.json'))) for d in ('pending', 'running', 'done', 'failed', 'blocked')}
    plan_ = json.loads((out / 'PLAN.json').read_text()); est = {j['id']: j['est_gpu_h'] for j in plan_['jobs']}
    done_h = sum(json.loads(p.read_text())['wall_s'] for p in (q / 'done').glob('*.json')) / 3600
    run = [(json.loads(p.read_text())) for p in (q / 'running').glob('*.json')]
    runs = ', '.join(f"{r['id']}@gpu{r['gpu']} {(time.time() - r['start']) / 3600:.1f}h" for r in run)
    print(f"jobs: {n['done']} done / {n['running']} running / {n['pending']} pending / {n['failed']} failed / {n['blocked']} blocked "
          f"of {plan_['n_jobs']}; GPU-h spent {done_h:.1f}; running: {runs or '-'}")
    for p in sorted((q / 'failed').glob('*.json')):
        print('  FAILED', p.stem, '-> log', out / 'logs' / f'{p.stem}.log')


def requeue(out, jid):
    q = Path(out) / 'queue'; p = q / 'failed' / f'{jid}.json'
    if not p.exists():
        raise FileNotFoundError(p)
    j = json.loads(p.read_text()); j['requeued'] = j.get('requeued', []) + [dict(at=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), rc=j.get('rc'))]
    for k in ('gpu', 'pid', 'start', 'start_utc', 'rc', 'end_utc', 'wall_s'):
        j.pop(k, None)
    (q / 'pending' / p.name).write_text(json.dumps(j, indent=1)); os.remove(p)
    for b in list(q.glob('blocked/*.json')):   # dependants may become runnable again
        os.rename(b, q / 'pending' / b.name)
    print('requeued', jid)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['plan', 'worker', 'status', 'requeue']); ap.add_argument('--cfg'); ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', type=int); ap.add_argument('--id')
    a = ap.parse_args()
    {'plan': lambda: plan(a.cfg, a.out), 'worker': lambda: worker(a.out, a.gpu), 'status': lambda: status(a.out), 'requeue': lambda: requeue(a.out, a.id)}[a.mode]()
