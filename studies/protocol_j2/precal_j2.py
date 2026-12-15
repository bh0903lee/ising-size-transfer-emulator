"""N7 pre-freeze calibration of the periodic protocols on the J050 system (J2 = 0.5), J050 MICRO TRUTH ONLY, before any
method is run (PREREGISTRATION_DRAFT.md §4). Same procedure as the NN I9 calibration (protocol/precal_periodic.py),
RNG labels 'precal_J050|<rep>' (disjoint from NN 'precal|<rep>' and from every main label, which contains a LOCK digest).
Decision rule (fixed in the draft before running):
  12 independent 660-chain runs per periodic protocol (n_periods as in the frozen NN design: hyst 24, hystslow 16),
  candidate (chains, window_start) in order (660, n//3), (660, n//2), (1320, n//3), (1320, n//2), (1980, n//3), (1980, n//2);
  sets: 660 -> the 12 runs, 1320 -> 6 disjoint pairs, 1980 -> 4 disjoint triples; a candidate PASSES for a protocol if the
  frozen periodic_test (delta_phase 0.15, frozen tolerances) passes on the fixed window window_start..n-1 in ALL sets.
  chains = the smallest c at which every periodic protocol has a passing window_start; per protocol the smallest passing
  window_start at that c. None at 1980 -> n_periods x 1.5 and one more round (labels 'precal_J050_ext|<rep>');
  still none -> chains 1980, window_start n//2, and the primary comparison is expected to be 'not available' (as is).
Reported: pass counts only (+ per-cycle mean m2 / loop area of the truth, as in the NN calibration). No method output.
Provenance (Audit N7-02, 2026-10-19): every raw NPZ is written atomically with a sidecar <stem>.id.json (RNG label,
protocol definition, L, chains, burn, J2, sha256 of this script / proto.py / the calibration input / STAGE_A_MANIFEST.json
and of the NPZ). An existing NPZ is reused ONLY if its sidecar equals the identity recomputed now and its hash matches;
otherwise the run refuses (files are never overwritten). Differences in the code hashes alone only warn. After the decision, DECISION_PROVENANCE.json links
decision.json to the exact raw NPZ set, the analysis files and the identities; `verify` re-checks all of it (used by
ops/pipeline_j2.sh before reuse and by ops/freeze_n7.py). The calibration input is i9_cfg(0) of make_configs.py
(placeholder version, deterministic from the frozen I9 config), not a file that make_configs later rewrites.
Usage: python precal_j2.py run|analyse|verify [OUT=precal_J050] [REPS=12]"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / 'protocol')); sys.path.insert(0, str(H))
import proto  # noqa: E402
import make_configs as MC  # noqa: E402

MAIN = dict(L=128, chains=660, reps=12)     # the registered calibration; verify(main=True) refuses anything else
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CODE_KEYS = ('precal_j2_sha256', 'proto_sha256', 'stage_a_manifest_sha256')   # code hash pins: warning only
cj = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()

J2 = 0.5; L = int(os.environ.get("PRECAL_L", 128)); DELTA_PHASE = .15; BASE_CHAINS = int(os.environ.get("PRECAL_CHAINS", 660))   # env only for the smoke
CAND = [(660, 3), (660, 2), (1320, 3), (1320, 2), (1980, 3), (1980, 2)]   # (chains, n // divisor)


def periodic(ext=False):
    c = MC.i9_cfg(0); ev = c['eval']
    ps = [dict(p) for p in c['protocols'] if p['kind'] == 'periodic']
    for p in ps:
        p.pop('window_start', None)
        if ext:
            p['n_periods'] = int(round(p['n_periods'] * 1.5))
    return ps, ev, dict(proto.PERIODIC, **dict(c['periodic'], delta_phase=DELTA_PHASE))


def calib_input(ext=False):
    ps, ev, pc = periodic(ext)
    return dict(protocols=ps, burn={p['name']: proto.burn_of(p, ev) for p in ps}, tolerances=pc, J2=J2, L=L, chains=BASE_CHAINS)


def identity(p, r, ext, ev):
    lab = 'precal_J050_ext' if ext else 'precal_J050'; sa = H / 'STAGE_A_MANIFEST.json'
    return dict(schema='precal_j2_id_v1', rng_label=f'{lab}|{r}', protocol=p, L=L, chains=BASE_CHAINS, burn=proto.burn_of(p, ev), J2=J2,
                precal_j2_sha256=sha(__file__), proto_sha256=sha(proto.__file__), calib_input_sha256=cj(calib_input(ext)),
                stage_a_manifest_sha256=sha(sa) if sa.exists() else None)


def check_reuse(f, ident):
    """Existing raw file: reuse only with a matching sidecar identity and NPZ hash; otherwise refuse (never overwrite)."""
    sc = f.with_suffix('.id.json')
    if not sc.exists():
        raise RuntimeError(f'refusing to reuse {f}: no identity sidecar (move it aside to recompute)')
    rec = json.loads(sc.read_text()); h = rec.pop('npz_sha256', None); cur = json.loads(json.dumps(ident))
    code = sorted(k for k in CODE_KEYS if rec.get(k) != cur.get(k))
    if code:
        warnings.warn(f'{f}: code differs from the recorded calibration code ({code}); continuing')
    if {k: v for k, v in rec.items() if k not in CODE_KEYS} != {k: v for k, v in cur.items() if k not in CODE_KEYS}:
        raise RuntimeError(f'refusing to reuse {f}: identity differs from the current calibration ({sorted(k for k in ident if rec.get(k) != cur.get(k))})')
    if h != sha(f):
        raise RuntimeError(f'refusing to reuse {f}: NPZ hash differs from its sidecar')


def save_run(f, d, ident):
    tmp = f.with_name(f.name + '.tmp')
    with open(tmp, 'wb') as fh:
        np.savez(fh, **d)
    os.replace(tmp, f); f.with_suffix('.id.json').write_text(json.dumps(dict(ident, npz_sha256=sha(f)), indent=1, default=str))


def run(out, reps, ext=False):
    out.mkdir(parents=True, exist_ok=True); ps, ev, _ = periodic(ext); tm = {}; lab = 'precal_J050_ext' if ext else 'precal_J050'
    for p in ps:
        for r in range(reps):
            f = out / f"{lab}_{p['name']}_L{L}_r{r}.npz"; ident = identity(p, r, ext, ev)
            if f.exists():
                check_reuse(f, ident); continue
            t0 = time.time(); d = proto.run_protocol('truth', None, L, p, BASE_CHAINS, proto.burn_of(p, ev), f'{lab}|{r}', J2=J2)
            save_run(f, d, ident); tm[f.stem] = time.time() - t0; print(f.stem, f'{tm[f.stem]:.0f}s', flush=True)
    tp = out / 'run_timing.json'; old = json.loads(tp.read_text()) if tp.exists() else {}; old.update(tm); tp.write_text(json.dumps(old, indent=1))


def raw_names(reps, ext):
    out = []
    for e in ([False, True] if ext else [False]):
        lab = 'precal_J050_ext' if e else 'precal_J050'; ps, _, _ = periodic(e)
        out += [f"{lab}_{p['name']}_L{L}_r{r}.npz" for p in ps for r in range(reps)]
    return sorted(out)


def write_provenance(out, reps, ext_used):
    dec = out / 'decision.json'; names = raw_names(reps, ext_used)
    ana = [x for x in ('analysis.json', 'analysis_ext.json') if (out / x).exists()]
    rec = dict(schema='precal_j2_provenance_v1', written_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), reps=reps, L=L,
               chains=BASE_CHAINS, ext_used=ext_used, decision_sha256=sha(dec), decision=json.loads(dec.read_text()),
               analyses={x: sha(out / x) for x in ana},
               raw={n: dict(npz_sha256=sha(out / n), id_sha256=sha((out / n).with_suffix('.id.json'))) for n in names},
               raw_set_sha256=cj({n: sha(out / n) for n in names}), precal_j2_sha256=sha(__file__), proto_sha256=sha(proto.__file__),
               calib_input_sha256={str(e): cj(calib_input(e)) for e in ([False, True] if ext_used else [False])},
               stage_a_manifest_sha256=sha(H / 'STAGE_A_MANIFEST.json') if (H / 'STAGE_A_MANIFEST.json').exists() else None)
    (out / 'DECISION_PROVENANCE.json').write_text(json.dumps(rec, indent=1, default=str)); return rec


def verify(out, main=True):
    """[] if decision.json is linked to exactly the recorded raw NPZ set, analyses and current identities; else problems."""
    pp = out / 'DECISION_PROVENANCE.json'
    if not pp.exists():
        return [f'{pp} missing']
    try:
        rec = json.loads(pp.read_text())
    except Exception as e:  # noqa: BLE001
        return [f'unreadable provenance: {e}']
    bad = []
    if main and (rec.get('L'), rec.get('chains'), rec.get('reps')) != (MAIN['L'], MAIN['chains'], MAIN['reps']):
        bad.append(f'not the registered calibration size {MAIN}: {(rec.get("L"), rec.get("chains"), rec.get("reps"))}')
    if (L, BASE_CHAINS) != (rec.get('L'), rec.get('chains')):
        bad.append('current PRECAL_L / PRECAL_CHAINS differ from the recorded calibration')
    if not (out / 'decision.json').exists() or sha(out / 'decision.json') != rec.get('decision_sha256'):
        bad.append('decision.json differs from the provenance record')
    for x, h in rec.get('analyses', {}).items():
        if not (out / x).exists() or sha(out / x) != h:
            bad.append(f'{x} changed')
    names = raw_names(rec.get('reps', 0), rec.get('ext_used', False))
    if sorted(rec.get('raw', {})) != names:
        bad.append('recorded raw set differs from the registered set')
    have = sorted(p.name for p in out.glob('*.npz'))
    if have != names:
        bad.append(f'raw NPZ files on disk differ from the registered set (extra {sorted(set(have) - set(names))[:5]}, missing {sorted(set(names) - set(have))[:5]})')
    for e in ([False, True] if rec.get('ext_used') else [False]):
        ps, ev, _ = periodic(e); lab = 'precal_J050_ext' if e else 'precal_J050'
        for p in ps:
            for r in range(rec.get('reps', 0)):
                f = out / f"{lab}_{p['name']}_L{L}_r{r}.npz"
                if not f.exists():
                    continue
                try:
                    check_reuse(f, identity(p, r, e, ev))
                except Exception as ex:  # noqa: BLE001
                    bad.append(str(ex)); continue
                if rec['raw'].get(f.name, {}).get('npz_sha256') != sha(f):
                    bad.append(f'{f.name}: hash differs from the provenance record')
    if rec.get('precal_j2_sha256') != sha(__file__) or rec.get('proto_sha256') != sha(proto.__file__):   # code hash: warning only
        warnings.warn('precal_j2.py or proto.py changed since the calibration; continuing')
    return bad


def cat(ds):
    return dict(ds[0], m=np.concatenate([d['m'] for d in ds], 1), ec=np.concatenate([d['ec'] for d in ds], 1))


def choose(res):
    """Smallest chain count at which EVERY periodic protocol has a window_start passing in all sets; per protocol the
    smallest passing window_start at that chain count. None if no chain count works."""
    for c in (660, 1320, 1980):
        ok = {pn: [v['window_start'] for v in e['candidates'].values() if v['chains'] == c and v['n_sets'] > 0 and v['n_pass'] == v['n_sets']]
              for pn, e in res['protocols'].items()}
        if all(ok.values()):
            return dict(chains=c, protocols={pn: dict(n_periods=res['protocols'][pn]['n_periods'], window_start=min(v)) for pn, v in ok.items()})
    return None


def analyse(out, reps, ext=False):
    ps, _, pc = periodic(ext); lab = 'precal_J050_ext' if ext else 'precal_J050'; res = dict(tolerances=pc, ext=ext, protocols={})
    for p in ps:
        runs = [dict(np.load(out / f"{lab}_{p['name']}_L{L}_r{r}.npz")) for r in range(reps)]; n = p['n_periods']
        g = {660: runs, 1320: [cat(runs[i:i + 2]) for i in range(0, reps - 1, 2)], 1980: [cat(runs[i:i + 3]) for i in range(0, reps - 2, 3)]}
        m = cat(runs); cyc = proto.cycle_of(m['t'], p); m2 = (m['m'] ** 2).mean(1)
        e = dict(n_periods=n, per_cycle_mean_m2=[float(m2[cyc == k].mean()) for k in range(n)],
                 per_cycle_area=[float(a) for a in proto.cycle_areas(m['t'], m['T'], m2, p)], candidates={})
        for c, dv in CAND:
            ws = n // dv; W = list(range(ws, n))
            tt = [proto.periodic_test(d['t'], d['T'], d['m'], d['ec'], p, W, pc, rs=np.random.RandomState(1000 + i)) for i, d in enumerate(g[c])]
            e['candidates'][f'{c}_{ws}'] = dict(chains=c, window_start=ws, n_sets=len(tt), n_pass=int(sum(x['passed'] for x in tt)),
                                                checks={k: float(np.mean([x['checks'][k] for x in tt])) for k in tt[0]['checks']})
            print(p['name'], c, ws, e['candidates'][f'{c}_{ws}']['n_pass'], '/', len(tt), flush=True)
        res['protocols'][p['name']] = e
    res['decision'] = choose(res)
    (out / ('analysis_ext.json' if ext else 'analysis.json')).write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    what = sys.argv[1]; out = H / (sys.argv[2] if len(sys.argv) > 2 else 'precal_J050'); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    if what == 'run':
        if (out / 'decision.json').exists():
            sys.exit(f'{out}/decision.json exists: use `verify` (a calibration decision is never re-made in place)')
        ext_used = False; run(out, reps); r = analyse(out, reps)
        if r['decision'] is None:
            ext_used = True; run(out, reps, ext=True); r = analyse(out, reps, ext=True)
            if r['decision'] is None:
                ps, _, _ = periodic(True)
                r['decision'] = dict(chains=1980, protocols={p['name']: dict(n_periods=p['n_periods'], window_start=p['n_periods'] // 2) for p in ps},
                                     note='no candidate passed after the extension: primary comparison expected not available')
        if os.environ.get('PRECAL_NO_DECISION') != '1':
            (out / 'decision.json').write_text(json.dumps(r['decision'], indent=1)); print('decision', r['decision'])
            write_provenance(out, reps, ext_used)
    elif what == 'analyse':
        print(json.dumps(analyse(out, reps)['decision']))
    elif what == 'verify':
        b = verify(out, main=os.environ.get('PRECAL_NOT_MAIN') != '1')
        print('precal provenance OK' if not b else 'precal provenance FAILED: ' + json.dumps(b)); sys.exit(1 if b else 0)
