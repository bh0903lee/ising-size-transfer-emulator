"""G2 operations helper (PLAN.md r4 section 16.2; Audit final audit 12-05 G2-01, section 8). Read-only towards the frozen code
and towards GPUs (nvidia-smi queries only); writes only QUARANTINE_* files here, OUT_c<k>/STOP + NONFINITE.json on an alarm,
and its own stdout. Never edits dxi.py or driven_addons/.

  python -B g2_ops.py cards --gpus "0 1 2 3 4 5 6 7"   usable cards as lines '<nvidia-smi index> <UUID>' (one query PER index:
                                                       on nodeA the full query fails, rc 255, because GPU 3 is dead)
  python -B g2_ops.py watch [--once] [--interval 600]  card-fault watcher (GPU_FAULT_POLICY.md), one cycle =
        1. studies/driven_addons/card_watch.py (repository-wide, read-only; output logged, as for N12/N15);
        2. G2 quarantine: a card (fail-record 'card' = host:<CUDA_VISIBLE_DEVICES> = host:<UUID> with UUID pinning) with
           failures of >= 2 DISTINCT jobs in OUT_c1/OUT_c2 -> QUARANTINE_<host>_<card> here; run_g2.sh's worker loop for
           that card stops taking jobs (the running job is not killed);
        3. finite check of raw m and ec of every npz with a done record (pred/ and truth/); any NaN/inf -> ALARM,
           OUT_c<k>/NONFINITE.json and OUT_c<k>/STOP (workers stop; the driver fails with 'STOP file present' at its next
           poll, i.e. before the next stage such as scoring); exit 2 with --once;
        4. GPU-h report: sum of seconds_this_attempt of the done records vs the estimated budget (cfg stop_rule.max_gpu_h,
           operator stop). Report only: crossing it prints BUDGET EXCEEDED; the operator decides and writes STOP.
  python -B g2_ops.py finite --cfg cfg_c<k>.json --out OUT_c<k>   every job file of the design (dxi.jobs) must exist and have
                                                       finite m and ec; exit 1 with the list otherwise (post_g2.sh, before eligibility)
  python -B g2_ops.py gpuh [--root DIR]                GPU-h of finished attempts per contract vs the estimated budget
Options --root DIR (tests): folder holding OUT_c1, OUT_c2, cfg_c1.json, cfg_c2.json and the QUARANTINE files.
Environment G2_NVIDIA_SMI (tests): the nvidia-smi executable.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CARD_WATCH = HERE.parent / 'driven_addons' / 'card_watch.py'
KS = (1, 2)
RAW = ('m', 'ec')


def say(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def smi():
    return os.environ.get('G2_NVIDIA_SMI', 'nvidia-smi')


def cards(indices):
    """[(index, uuid)] of the cards that answer a per-index query; dead / unknown indices are skipped (stderr)."""
    r = []
    for i in indices:
        try:
            p = subprocess.run([smi(), '-i', str(i), '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        except Exception as e:
            print(f'card {i}: query failed: {e!r}', file=sys.stderr); continue
        m = re.fullmatch(r'\s*(\d+),\s*(GPU-[0-9a-f-]+)\s*', p.stdout) if p.returncode == 0 else None
        if not m or int(m.group(1)) != int(i):
            print(f'card {i}: skipped (rc {p.returncode}: {(p.stdout + p.stderr).strip()[:120]})', file=sys.stderr); continue
        r.append((int(i), m.group(2)))
    return r


def qname(card):
    return 'QUARANTINE_' + re.sub(r'[^A-Za-z0-9._-]', '_', card.replace(':', '_', 1))


def fail_counts(root):
    """card -> set of distinct (contract, job) with a failure record (dxi fail/<job>.<hex>.json, key 'card')."""
    c = collections.defaultdict(set)
    for k in KS:
        for f in sorted((root / f'OUT_c{k}' / 'fail').glob('*.json')):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            if d.get('card'):
                c[d['card']].add((k, f.name.split('.')[0]))
    return c


def quarantine(root):
    new = []
    for card, jobs in sorted(fail_counts(root).items()):
        q = root / qname(card)
        if len(jobs) >= 2 and not q.exists():
            q.write_text(json.dumps(dict(card=card, failed_jobs=sorted(jobs), utc=time.strftime('%F %T', time.gmtime()),
                                         policy='docs/GPU_FAULT_POLICY.md 2: no new jobs on this card until a person checks and removes this file'), indent=1))
            new.append(q.name); say(f'QUARANTINE {card}: {len(jobs)} distinct failed jobs {sorted(jobs)[:4]} -> {q.name}')
    return new


def raw_bad(path):
    """Problems of the raw records m and ec of one result npz ([] = finite)."""
    try:
        z = np.load(path, allow_pickle=False)
        bad = [f'{q} missing' for q in RAW if q not in z.files]
        bad += [f'{q} not finite ({int((~np.isfinite(z[q])).sum())} values)' for q in RAW if q in z.files and not np.isfinite(z[q]).all()]
    except Exception as e:
        bad = [f'unreadable: {e!r}']
    return bad


def done_files(out):
    """Result files of finished jobs: done/<id>.json (not .pending / .broken) -> pred/<id>.npz or truth/<id>.npz."""
    r = []
    for f in sorted((out / 'done').glob('*.json')):
        if f.name.count('.') != 1 or f.name.startswith('.'):
            continue
        jid = f.stem; p = out / ('truth' if jid.startswith('truth_') else 'pred') / f'{jid}.npz'
        if p.exists():
            r.append(p)
    return r


def finite_done(root, seen):
    """Check newly finished results; on a problem: NONFINITE.json + STOP in that OUT. Returns {OUT name: problems}."""
    alarms = {}
    for k in KS:
        out = root / f'OUT_c{k}'
        if not out.is_dir():
            continue
        for p in done_files(out):
            key = (str(p), p.stat().st_size, p.stat().st_mtime_ns)
            if key in seen:
                continue
            b = raw_bad(p); seen.add(key)
            if b:
                alarms.setdefault(out.name, []).append(dict(file=str(p.relative_to(out)), problems=b))
        if out.name in alarms:
            (out / 'NONFINITE.json').write_text(json.dumps(dict(utc=time.strftime('%F %T', time.gmtime()), bad=alarms[out.name]), indent=1))
            (out / 'STOP').write_text('g2_ops watch: non-finite raw m/ec, see NONFINITE.json\n')
            say(f'ALARM {out.name}: non-finite raw m/ec in {[a["file"] for a in alarms[out.name]]} -> STOP written')
    return alarms


def gpuh(root):
    r = {}
    for k in KS:
        out = root / f'OUT_c{k}'; cf = root / f'cfg_c{k}.json'
        s = 0.
        for f in sorted((out / 'done').glob('*.json')) if out.is_dir() else []:
            if f.name.count('.') == 1 and not f.name.startswith('.'):
                try:
                    s += float(json.loads(f.read_text()).get('seconds_this_attempt') or 0)
                except Exception:
                    pass
        cap = json.loads(cf.read_text())['stop_rule']['max_gpu_h'] if cf.exists() else None
        r[f'c{k}'] = dict(gpu_h_done=round(s / 3600, 2), estimated_budget_gpu_h=cap, exceeded=bool(cap is not None and s / 3600 > cap))
    return r


def watch(root, once=False, interval=600):
    seen = set()
    while True:
        try:
            p = subprocess.run([sys.executable, '-B', str(CARD_WATCH)], capture_output=True, text=True, timeout=600)
            say(f'card_watch.py rc {p.returncode}' + (' (a card somewhere in studies has >= 2 failed jobs: check it)' if p.returncode else ''))
            for line in p.stdout.splitlines():
                if line.startswith('QUARANTINE') or '/driven_long_c12/' in line or 'driven_long_c12' in line:
                    print('   ', line, flush=True)
        except Exception as e:
            say(f'card_watch.py failed: {e!r}')
        quarantine(root); al = finite_done(root, seen); g = gpuh(root)
        for c, v in g.items():
            say(f"{c}: {v['gpu_h_done']} GPU-h done / estimated budget {v['estimated_budget_gpu_h']}" + ('  BUDGET EXCEEDED (operator: decide, write STOP)' if v['exceeded'] else ''))
        if once:
            return 2 if al else 0
        time.sleep(interval)


def finite_all(cfg_path, out):
    """Every job file of the design (dxi.jobs, after the stop-rule drops) exists and has finite m and ec."""
    sys.path.insert(0, str(HERE.parent / 'driven_xi'))
    import dxi  # noqa: E402  (frozen; only jobs() / dropped() are used)
    cfg = json.loads(Path(cfg_path).read_text()); out = Path(out); bad = {}
    for j in dxi.jobs(cfg, dxi.dropped(cfg, out)):
        p = out / j['file']
        b = raw_bad(p) if p.exists() else ['missing']
        if b:
            bad[j['file']] = b
    n = len(dxi.jobs(cfg, dxi.dropped(cfg, out)))
    print(f'{out}: {n} job files, ' + ('all m/ec finite' if not bad else f'{len(bad)} BAD: {json.dumps(bad)[:2000]}'), flush=True)
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['cards', 'watch', 'finite', 'gpuh']); ap.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    ap.add_argument('--once', action='store_true'); ap.add_argument('--interval', type=float, default=600); ap.add_argument('--root', default=str(HERE))
    ap.add_argument('--cfg'); ap.add_argument('--out')
    a = ap.parse_args(argv); root = Path(a.root).resolve()
    if a.cmd == 'cards':
        c = cards(a.gpus.split())
        for i, u in c:
            print(i, u)
        return 0 if c else 1
    if a.cmd == 'watch':
        return watch(root, a.once, a.interval)
    if a.cmd == 'finite':
        return finite_all(a.cfg, a.out)
    print(json.dumps(gpuh(root), indent=1)); return 0


if __name__ == '__main__':
    sys.exit(main())
