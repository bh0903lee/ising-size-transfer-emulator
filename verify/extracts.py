"""Per-chain extracts: indexing, recomputation of the periodic-drive statistics, and --from-arrays authentication.

Extract files (npz, schema periodic_chain_v1 / periodic_rng_v1) carry their own header: source_run, key, method, kind,
source_files, source_sha256, lock_sha, protocol (JSON). They are found under results/extracts (git, contract-0 periodic run) and
<archive>/extracts (record A). The scorer's random draws are replayed from the recorded RandomState states.
"""
import json
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from verify.common import Missing, archive_path, archive_root, close, results_root, sha256_file
from verify.ports import periodic as P

HEADLINE_RUN = 'driven_protocols/contract0'
TOL = 1e-5


def _s(z, k, default=None):
    if k not in z:
        return default
    v = z[k]
    return v.item() if v.shape == () else v


def roots(level):
    r = [results_root() / 'extracts']
    if level >= 2:
        r.append(archive_path('extracts'))
    return [x for x in r if x.exists()]


class Index:
    """Extract folders: every periodic RNG file defines a replay folder (its own directory, or the parent of an rng/
    directory); chain files of that folder are looked up by (key, method). Chain files are also indexed by
    (source_run, key, method)."""

    def __init__(self, level=1):
        self.chain, self.rng, self.folder = {}, {}, {}
        rngs, chains = [], []
        for root in roots(level):
            for f in sorted(root.rglob('*.npz')):
                if f.name.endswith('.tmp.npz'):
                    continue
                try:
                    z = np.load(f, allow_pickle=False)
                except Exception as ex:
                    raise RuntimeError(f'unreadable extract {f}: {ex}')
                with z:
                    sch = str(_s(z, 'schema', ''))
                    if sch.startswith('periodic_chain'):
                        chains.append((f, str(_s(z, 'source_run', '')), str(_s(z, 'key')), str(_s(z, 'method'))))
                    elif sch.startswith('periodic_rng'):
                        rngs.append((f, str(_s(z, 'source_run', ''))))
        for f, run, key, m in chains:
            self.chain.setdefault((run, key, m), f)
        for f, run in rngs:
            if run in self.rng:
                continue
            d = f.parent.parent if f.parent.name == 'rng' else f.parent
            self.rng[run] = f
            self.folder[run] = {(key, m): c for c, _, key, m in chains if d in c.parents}


def load_chain(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['protocol'] = json.loads(str(d['protocol'])) if 'protocol' in d else None
    if 'area_cycles' in d and d['protocol']:
        C = int(d['protocol']['n_periods'])
        for k in [x for x in ('area_m', 'area_e') if x in d]:
            full = np.zeros((d[k].shape[0], C)); full[:, d['area_cycles']] = d[k]; d[k] = full
    return d


def load_rng(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['calls'] = json.loads(str(d['calls']))
    return d


def rng_state(r, i):
    return ('MT19937', r['rng_keys'][i].astype(np.uint32), int(r['rng_pos'][i]), int(r['rng_has_gauss'][i]),
            float(r['rng_cached_gaussian'][i]))


def rs_at(r, i):
    rs = np.random.RandomState(); rs.set_state(rng_state(r, i)); return rs


# ------------------------------------------------------------------------------------------------ from arrays

def build_chain_arrays(t, T, p, window, m=None, ec=None, m2=None, ecd=None):
    """Extract arrays from a prediction/reference npz (rollout m, ec [nrec, B] float32, or deterministic m2, ec)."""
    W = list(window); h = len(W) // 2; out = dict(t=np.asarray(t), T=np.asarray(T, float), window=np.asarray(W, np.int64))
    cyc = P.cycle_of(t, p['period']); sel = np.isin(cyc, W)
    if m is not None:
        y2 = m ** 2
        cm2, cec = y2.mean(1), ec.mean(1)
        out.update(area_m=P.signed_chain_areas(t, T, y2.astype(np.float64), p['period'], p['n_periods'])[:, W],
                   area_e=P.signed_chain_areas(t, T, ec.astype(np.float64), p['period'], p['n_periods'])[:, W],
                   area_cycles=np.asarray(W, np.int64),
                   wm2=y2[sel].astype(np.float64).mean(0), wec=ec[sel].astype(np.float64).mean(0),
                   D_m=P.phase_curve(t, y2, p['period'], W[-h:]) - P.phase_curve(t, y2, p['period'], W[:h]),
                   D_e=P.phase_curve(t, ec, p['period'], W[-h:]) - P.phase_curve(t, ec, p['period'], W[:h]),
                   curve_m2=cm2, curve_ec=cec)
    else:
        cm2, cec = np.asarray(m2), np.asarray(ecd)
        out.update(curve_m2=cm2, curve_ec=cec)
    out.update(phase_a_m=P.phase_curve(t, cm2, p['period'], W[:h]), phase_b_m=P.phase_curve(t, cm2, p['period'], W[-h:]),
               phase_a_e=P.phase_curve(t, cec, p['period'], W[:h]), phase_b_e=P.phase_curve(t, cec, p['period'], W[-h:]))
    return out


def arrays_of_npz(path, p, window):
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    if 'm' in z:
        return build_chain_arrays(z['t'], z['T'], p, window, m=z['m'], ec=z['ec'])
    return build_chain_arrays(z['t'], z['T'], p, window, m2=z['m2'], ecd=z['ec'])


def compare_arrays(a, b):
    """Max relative difference (relative to each array's largest magnitude) over the arrays two extracts share."""
    worst = 0.0
    for k in ('area_m', 'area_e', 'wm2', 'wec', 'D_m', 'D_e', 'curve_m2', 'curve_ec', 'phase_a_m', 'phase_b_m',
              'phase_a_e', 'phase_b_e'):
        if k in a and k in b:
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
            if x.shape != y.shape:
                return float('inf')
            scale = max(float(np.max(np.abs(y))), 1e-300)
            worst = max(worst, float(np.max(np.abs(x - y))) / scale)
    return worst


# ------------------------------------------------------------------------------------------------ replay

def det_areas(ex, p):
    return (P.shoelace_areas(ex['t'], ex['T'], ex['curve_m2'], p['period'], p['n_periods']),
            P.shoelace_areas(ex['t'], ex['T'], ex['curve_ec'], p['period'], p['n_periods']))


def replay_call(get, rng, call, pcfg):
    """Recompute one cycles report (one periodic protocol of one run) from extracts and recorded RNG states.
    get(method) -> extract dict. Returns dict(window, truth_test, truth_wm2, methods{name: {...}}, pt, bs)."""
    ev = [i for i in range(len(rng['event_call'])) if int(rng['event_call'][i]) == call['index']]
    kinds = [str(rng['event_kind'][i]) for i in ev]; targets = [str(rng['event_target'][i]) for i in ev]
    truth = get('truth'); p = truth['protocol']; W = [int(x) for x in truth['window']]
    out = dict(window=W, methods=OrderedDict())
    j = targets.index('truth')
    tt = P.periodic_test(truth, W, pcfg, P_rs(rng, ev[j]))
    out['truth_test'] = tt; out['truth_wm2'] = P.window_mean(truth)
    meths = OrderedDict()
    for n in call['method_order']:
        ex = get(n); roll = bool(call['rollout'][n])
        if roll:
            jj = [e for e, k, tg in zip(ev, kinds, targets) if k == 'periodic_test' and tg == n]
            mt = P.periodic_test(ex, W, pcfg, P_rs(rng, jj[0])) if (tt['passed'] and jj) else None
            wm = P.window_mean(ex)
        else:
            mt = P.periodic_test(ex, W, pcfg, deterministic=True, t=ex['t'], T=ex['T'], period=p['period'],
                                 n_periods=p['n_periods']) if tt['passed'] else None
            ex = dict(ex, areas=det_areas(ex, p))
            cyc = P.cycle_of(ex['t'], p['period']); wm = float(np.mean(np.asarray(ex['curve_m2'], float)[np.isin(cyc, W)]))
        out['methods'][n] = dict(stationary=None if mt is None else bool(mt['passed']), wm2=wm,
                                 test=None if mt is None else mt)
        if mt is not None and mt['passed']:
            meths[n] = (ex, roll)
    if tt['passed'] and meths:
        ia = kinds.index('area_bootstrap')
        res, pt, bs = P.area_comparison(truth, meths, W, P_rs(rng, ev[ia]), int(call['nb']))
        for n, r in res.items():
            out['methods'][n].update(r)
        out['pt'], out['bs'] = pt, bs
    return out


def P_rs(rng, i):
    return rs_at(rng, i)


def replay_run(idx, run, pcfg=None):
    """All periodic cycles reports of one scorer run; returns {key: replay} (first call per protocol key)."""
    rng = load_rng(idx.rng[run]); res = {}
    files = idx.folder[run]
    keys = sorted({k for k, _ in files})
    for c in rng['calls']:
        k = f"{c['protocol']}_L128"
        if k in res or k not in keys:
            continue
        cache = {}

        def get(m, k=k):
            if m not in cache:
                f = files.get((k, m))
                if f is None:
                    raise Missing(f'extract {run} {k} {m}')
                cache[m] = load_chain(f)
            return cache[m]
        res[k] = replay_call(get, rng, c, c.get('pcfg') or pcfg)
    return res


def compare_to_score(rep, sc_cycles):
    """Differences between a replay and the released score cycles section (point values and interval ends).
    Tolerance |got - ref| <= TOL * max(|ref|, scale): scale 1 for normalised statistics (r = A/A_ref - 1), the reference
    window-mean area for area differences dA (near-zero differences of float32-averaged areas)."""
    bad = []
    if bool(rep['truth_test']['passed']) != bool(sc_cycles.get('truth_test', {}).get('passed')):
        bad.append('truth_test.passed')
    W = rep['window']
    scale = {'m': float(np.mean(np.asarray(sc_cycles['truth_A_m'])[W])), 'e': float(np.mean(np.asarray(sc_cycles['truth_A_e'])[W]))}
    for n, r in rep['methods'].items():
        s = sc_cycles['methods'].get(n, {})
        st = (s.get('stationary_test') or {}).get('passed')
        if r['stationary'] is not None and st is not None and r['stationary'] != st:
            bad.append(f'{n}.stationary')
        for k in ('rel_A_m', 'dA_m', 'rel_A_e', 'dA_e'):
            sc = scale[k[-1]] if k.startswith('dA') else 1.0
            ok = lambda a, b: a is not None and b is not None and abs(a - b) <= TOL * max(abs(b), sc)
            if k in r and k in s and not ok(r[k], s[k]):
                bad.append(f'{n}.{k} {r[k]} vs {s[k]}')
            ck = f'{k}_ci95'
            if ck in r and ck in s and s[ck][0] is not None:
                if not all(ok(a, b) for a, b in zip(r[ck], s[ck])):
                    bad.append(f'{n}.{ck} {r[ck]} vs {s[ck]}')
    return bad


def primary_from(rep, primary, replication):
    out = {}
    if not primary or 'pt' not in rep:
        return out
    a, b = primary['pair']
    if a in rep['pt'] and b in rep['pt']:
        out['primary'] = P.paired_abs_contrast(rep['pt'], rep['bs'], a, b)
    if replication:
        out['units'] = {u: (P.paired_abs_contrast(rep['pt'], rep['bs'], u, b) if u in rep['pt'] and b in rep['pt'] else None)
                        for u in replication}
    return out


def score_of_run(run):
    """Released score file and effective configuration of a run."""
    d = results_root() / run
    cfg = json.loads((d / 'cfg_effective.json').read_text()) if (d / 'cfg_effective.json').exists() else None
    if (d / 'score.json').exists():
        return json.loads((d / 'score.json').read_text()), cfg
    c = sorted(d.glob('score*.json'))
    if c:
        return json.loads(c[0].read_text()), cfg
    raise Missing(f'{run}/score.json')


# ------------------------------------------------------------------------------------------------ entry points

_CACHE = {}


def headline_values(level=1):
    """Recomputed main statistics (driven protocols, contract 0, periodic drives) from the extract."""
    if level in _CACHE:
        return _CACHE[level]
    idx = Index(level)
    if HEADLINE_RUN not in idx.rng:
        raise Missing(f'extracts of {HEADLINE_RUN}')
    sc, cfg = score_of_run(HEADLINE_RUN)
    reps = replay_run(idx, HEADLINE_RUN, cfg.get('periodic'))
    prim = {}
    for k, rep in reps.items():
        pr = cfg.get('primary'); pr = pr if pr and f"{pr['protocol']}_L{pr['L']}" == k else None
        prim[k] = primary_from(rep, pr, cfg.get('replication_methods') if pr else None)
    _CACHE[level] = (reps, prim, sc, cfg)
    return _CACHE[level]


def headline(out, level=1):
    """Level 1(b): recompute the contract-0 periodic statistics from the git extract and compare with score.json."""
    try:
        reps, prim, sc, cfg = headline_values(level)
    except Missing as m:
        out(f'contract-0 periodic extract: MISSING {m}')
        return False
    ok = True
    for k, rep in reps.items():
        bad = compare_to_score(rep, sc['protocols'][k]['cycles'])
        sp = sc['protocols'][k]['cycles'].get('primary', {})
        if 'primary' in prim[k] and 'point' in sp:
            g = prim[k]['primary']
            if not (close(g['point'], sp['point'], TOL) and all(close(a, b, TOL) for a, b in zip(g['ci95'], sp['ci95']))):
                bad.append(f"primary {g} vs {sp['point']} {sp['ci95']}")
        out(f'contract-0 periodic extract {HEADLINE_RUN} {k}: {len(rep["methods"])} methods, '
            f'{"agrees with the score file" if not bad else "DISAGREES: " + "; ".join(bad[:5])}')
        ok &= not bad
    return ok


def check_all(out, from_arrays=False):
    """Level 2(b,c): replay every run that has extracts in record A; --from-arrays rebuilds the contract-0 periodic extract."""
    idx = Index(2); ok = True
    out('level 2 recomputation from per-chain extracts:')
    if not idx.rng:
        out('extracts (record A): MISSING (set ISEMU_ARCHIVE to the unpacked record A)')
        return False
    for run in sorted(idx.rng):
        try:
            sc, cfg = score_of_run(run)
        except Missing as m:
            out(f'  {run}: score file missing ({m})'); ok = False; continue
        prot = sc.get('protocols', {})
        pcfg = dict(P.PERIODIC, **((cfg or {}).get('periodic') or {}))
        pcfg.setdefault('delta_phase', 0.15)
        try:
            reps = replay_run(idx, run, pcfg)
        except Missing as m:
            out(f'  {run}: MISSING {m}'); ok = False; continue
        for k, rep in reps.items():
            if k not in prot or 'cycles' not in prot[k]:
                continue
            bad = compare_to_score(rep, prot[k]['cycles'])
            out(f'  {run} {k}: {"agrees with the score file" if not bad else "DISAGREES " + "; ".join(bad[:4])}')
            ok &= not bad
    ok &= check_matched(out)
    ok &= check_potts_backbones(out)
    ok &= check_gradient(out)
    ok &= check_xi(out)
    ok &= check_factorial(out)
    ok &= check_family(out)
    if from_arrays:
        ok &= rebuild_headline(idx, out)
    return ok


def rebuild_headline(idx, out):
    """--from-arrays: rebuild the contract-0 periodic extracts from the archived prediction/reference arrays (hashes checked
    against the lock records) and compare with the extracts."""
    from verify import locks
    arr = archive_path('arrays_contract0_periodic')
    if not arr.exists():
        out(f'--from-arrays: MISSING {arr}')
        return False
    files = {}
    for f in arr.rglob('*.npz'):
        files.setdefault(f.name, []).append(f)
    ok = True; n = 0
    for (run, key, m), f in sorted(idx.chain.items()):
        if run != HEADLINE_RUN and not run.startswith(('baseline_tdgl', 'learned_backbones')):
            continue
        ex = load_chain(f)
        with np.load(f, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        for rel, h in zip(ex['source_files'].tolist(), ex['source_sha256'].tolist()):
            cand = [c for c in files.get(Path(rel).name, []) if sha256_file(c) == h]
            if not cand:
                if run == HEADLINE_RUN and str(ex.get('kind', '')) != 'pilot':
                    out(f'  {run} {key} {m}: array {rel} with the declared hash not found'); ok = False
                continue
            if not locks.declared(run, rel, h):
                out(f'  {run} {key} {m}: {rel} hash not declared in the lock records'); ok = False
            new = arrays_of_npz(cand[0], ex['protocol'], [int(x) for x in ex['window']])
            d = compare_arrays(new, raw); n += 1
            if d > TOL:
                out(f'  {run} {key} {m}: rebuilt extract differs (max rel {d:.2e})'); ok = False
    out(f'--from-arrays: {n} extracts rebuilt from hash-checked arrays: {"PASS" if ok and n else "FAIL"}')
    return ok and n > 0


def window_mean_m2(run, key, method, level=2):
    """Window-mean <m^2> of one method from its extract (rollout: mean of per-chain window means)."""
    if level not in _IDX:
        _IDX[level] = Index(level)
    f = _IDX[level].chain.get((run, key, method))
    if f is None:
        raise Missing(f'extract {run} {key} {method}')
    ex = load_chain(f)
    if 'wm2' in ex:
        return P.window_mean(ex)
    p = ex['protocol']; W = [int(x) for x in ex['window']]
    cyc = P.cycle_of(ex['t'], p['period'])
    return float(np.mean(np.asarray(ex['curve_m2'], float)[np.isin(cyc, W)]))


_IDX = {}


def trainlog(run_name):
    """Per-iteration training-log series (ratio, cos, R_unbiased) of one factorial fine-tuning run, from the
    training-log extract of record A (schema factorial_trainlog*), or from a released trainlog.json."""
    if 'trainlog' not in _IDX:
        tab = {}
        for root in roots(2):
            for f in sorted(root.rglob('*trainlog*.npz')):
                with np.load(f, allow_pickle=False) as z:
                    if not str(_s(z, 'schema', '')).startswith('factorial_trainlog'):
                        continue
                    names = [str(x) for x in z['job']]
                    for i, n in enumerate(names):
                        tab[n] = {k: np.asarray(z[k][i], float) for k in ('ratio', 'cos', 'R_unbiased') if k in z.files}
        _IDX['trainlog'] = tab
    tab = _IDX['trainlog']
    for n in (run_name, run_name.replace('fine_', '', 1)):
        if n in tab:
            return tab[n]
    p = results_root() / 'structure_objective_factorial/main' / run_name / 'trainlog.json'
    if p.exists():
        lg = json.loads(p.read_text())
        return {k: np.array([x[k] for x in lg], float) for k in ('ratio', 'cos', 'R_unbiased')}
    raise Missing(f'training log of {run_name}')


# ------------------------------------------------------------------------------------------------ matched comparison

def _arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def matched_replay(folder, run, external=None):
    """Recompute a matched-comparison score (equilibrium and quench summaries, deltas and pair contrasts) from the
    chain-array extracts with the ported scorer; the scorer seeds its own generators, so no state replay is needed.
    folder: extracts/<study>/<run>; external: folder holding inputs shared with another run (reference, kernels, GP-FSS)."""
    from verify.ports import matched as M
    d = results_root() / run
    cfg = json.loads((d / 'cfg_effective.json').read_text())
    tg = cfg['targets']
    ev = json.loads((d / 'pred/eval_grid.json').read_text()) if (d / 'pred/eval_grid.json').exists() else None
    src = external or folder

    def get(kind, name):
        for base in (folder, src):
            p = base / kind / f'{name}.npz'
            if p.exists():
                return _arrays(p)
        raise Missing(f'{folder.name}/{kind}/{name}.npz')
    if ev is None:
        ev = json.loads((results_root() / 'matched_comparison/contract0/pred/eval_grid.json').read_text())
    G = {L: ev['grid'][str(L)] for L in tg['sizes']}
    truth = {L: get('truth', f'eq_L{L}') for L in tg['sizes']}
    methods = {n: {L: get('prediction', f'{n}_eq_L{L}') for L in tg['sizes']} for n in cfg['methods']}
    g = get('prediction', 'gpfss_points')
    methods['gpfss'] = {L: dict(U4=g[f'U4_L{L}'], m2=g[f'm2_L{L}']) for L in tg['sizes']}
    promised = {'gpfss': {L: g[f'promised_L{L}'] for L in tg['sizes']}}
    ref = cfg.get('score_ref', next(iter(cfg['methods'])))
    cross = {tuple(map(int, k.split('_'))): T for k, T in ev['cross'].items() if T}
    rc = cfg.get('replication_contrast') or {}
    xpairs = [(m, rc['vs']) for m in rc.get('methods', [])] if rc else []
    eq = M.score_eq(G, truth, methods, cross, tg.get('focus_T'), nb=cfg.get('nboot', 1000), ref=ref, promised=promised,
                    broad=tg['Ts'], penalty=cfg.get('penalty'), stationarity=cfg.get('stationarity'), extra_pairs=xpairs)
    res = dict(equilibrium=eq)
    if 'quench' in tg:
        q = tg['quench']; m4 = get('prediction', 'm4')
        qt = {L: get('truth', f'quench_L{L}')['m'] for L in q['sizes']}
        qm = {n: {L: get('prediction', f'{n}_quench_L{L}')['m'] for L in q['sizes']} for n in cfg['methods']}
        qm['m4'] = {L: np.asarray(m4[f'logm2_L{L}']) for L in q['sizes']}
        res['quench'] = M.score_quench(qt, qm, nb=cfg.get('nboot', 1000), ref=ref)
    return json.loads(json.dumps(res, default=M._f))


def json_compare(a, b, path='', tol=TOL, out=None, skip=('scope', 'note')):
    """Paths where two score fragments differ (floats within tol relative, or 1e-12 absolute)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b and k not in skip:
                json_compare(a[k], b[k], f'{path}.{k}', tol, out, skip)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            json_compare(x, y, f'{path}[{i}]', tol, out, skip)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or abs(a - b) <= max(tol * max(abs(a), abs(b)), 1e-12)):
            out.append(f'{path}: {a} vs {b}')
    elif isinstance(a, str) or isinstance(b, str):
        pass
    elif a != b and not (a is None and b is None):
        out.append(f'{path}: {a!r} vs {b!r}')
    return out


def check_matched(out):
    ok = True
    for root in roots(2):
        for c in (0, 1, 2):
            folder = root / 'matched_comparison' / f'contract{c}'
            if not folder.exists():
                continue
            run = f'matched_comparison/contract{c}'
            rep = matched_replay(folder, run)
            sc = json.loads((results_root() / run / 'score.json').read_text())
            bad = []
            for part in ('equilibrium', 'quench'):
                for k in ('summary', 'deltas_vs_ref', 'pair_contrasts'):
                    if k in rep.get(part, {}) and k in sc.get(part, {}):
                        bad += json_compare(rep[part][k], sc[part][k], f'{part}.{k}')
            out(f'  {run}: equilibrium and quench statistics {"agree with the score file" if not bad else "DISAGREE: " + "; ".join(bad[:4])}')
            ok &= not bad
    return ok


def _get_from(*folders):
    def get(kind, name):
        for base in folders:
            p = base / kind / f'{name}.npz'
            if p.exists():
                return _arrays(p)
        raise Missing(f'{folders[0].name}/{kind}/{name}.npz')
    return get


def potts_eq_replay(folder):
    """Potts equilibrium score (score_eq with the Potts grid and GP-FSS support pairs) from its chain-array extracts."""
    from verify.ports import matched as M
    d = results_root() / 'potts/equilibrium'
    cfg = json.loads((d / 'cfg_effective.json').read_text()); tg = cfg['targets']; Ls = tg['sizes']
    ev = json.loads((d / 'pred/eval_grid.json').read_text()); Gd = {int(L): v for L, v in ev['grid'].items()}
    get = _get_from(folder)
    truth = {L: get('truth', f'eq_L{L}') for L in Ls}
    gp = get('prediction', 'gpfss_points')
    methods = {n: {L: get('prediction', f'{n}_L{L}') for L in Ls} for n in cfg['methods']}
    methods['gpfss'] = {L: dict(m2=gp[f'm2_L{L}'], U4=gp[f'U4_L{L}']) for L in Ls}
    promised = {'gpfss': {L: gp[f'promised_L{L}'] for L in Ls}}
    cross = {tuple(map(int, k.split('_'))): v for k, v in ev['cross'].items()}
    ref = cfg['score_ref']; xp = [('gpfss', n) for n in cfg['methods'] if n != ref]
    res = M.score_eq({L: Gd[L] for L in Ls}, truth, methods, cross_T=cross, focus=tg.get('focus_T'), nb=cfg.get('nboot', 1000),
                     ref=ref, promised=promised, broad=ev['broad'], penalty=cfg.get('penalty'),
                     stationarity=cfg.get('stationarity'), extra_pairs=xp)
    return json.loads(json.dumps(res, default=M._f))


def backbones_matched_replay(folder, external):
    """Learned-backbone matched-run score: contract-0 matched inputs plus the backbone units, scored like the original."""
    from verify.ports import matched as M
    cfg = json.loads((results_root() / 'learned_backbones/cfg_effective.json').read_text())
    ed = results_root() / 'matched_comparison/contract0'
    ecfg = json.loads((ed / 'cfg_effective.json').read_text()); tg = ecfg['targets']; Ls = tg['sizes']
    ms = [f'{f}_s{j}' for f, j in sorted((f, int(j)) for f in cfg['families'] for j in cfg['model_seeds'])]
    seed_of_unit = {f'{f}_s{j}': int(j) for f in cfg['families'] for j in cfg['model_seeds']}
    get = _get_from(folder, external)
    ev = json.loads((ed / 'pred/eval_grid.json').read_text()); G = {L: ev['grid'][str(L)] for L in Ls}
    truth = {L: get('truth', f'eq_L{L}') for L in Ls}
    meth = {n: {L: get('prediction', f'{n}_eq_L{L}') for L in Ls} for n in ecfg['methods']}
    meth.update({m: {L: get('prediction', f'{m}_eq_L{L}') for L in Ls} for m in ms})
    g = get('prediction', 'gpfss_points'); meth['gpfss'] = {L: dict(U4=g[f'U4_L{L}'], m2=g[f'm2_L{L}']) for L in Ls}
    promised = {'gpfss': {L: g[f'promised_L{L}'] for L in Ls}}
    ref = ecfg.get('score_ref', next(iter(ecfg['methods'])))
    cross = {tuple(map(int, k.split('_'))): T for k, T in ev['cross'].items() if T}
    emus = {int(mc['seed']): n for n, mc in ecfg['methods'].items() if mc.get('type') == 'p2'}
    xp = [(u, 'gpfss') for u in list(emus.values()) + ms] + [(m, emus[seed_of_unit[m]]) for m in ms if seed_of_unit[m] in emus]
    eq = M.score_eq(G, truth, meth, cross, tg.get('focus_T'), nb=cfg.get('nboot', 1000), ref=ref, promised=promised,
                    broad=tg['Ts'], penalty=ecfg.get('penalty'), stationarity=ecfg.get('stationarity'), extra_pairs=xp)
    res = dict(equilibrium=eq)
    q = tg.get('quench')
    if q:
        m4 = get('prediction', 'm4')
        qt = {L: get('truth', f'quench_L{L}')['m'] for L in q['sizes']}
        qm = {n: {L: get('prediction', f'{n}_quench_L{L}')['m'] for L in q['sizes']} for n in list(ecfg['methods']) + ms}
        qm['m4'] = {L: np.asarray(m4[f'logm2_L{L}']) for L in q['sizes']}
        res['quench'] = M.score_quench(qt, qm, nb=cfg.get('nboot', 1000), ref=ref)
    return json.loads(json.dumps(res, default=M._f))


def _cmp_parts(rep, sc, parts, keys=('summary', 'deltas_vs_ref', 'pair_contrasts', 'noise_floor'), tol=TOL):
    bad = []
    for part in parts:
        a = rep.get(part, rep) if part else rep
        b = sc.get(part, sc) if part else sc
        for k in keys:
            if k in a and k in b:
                bad += json_compare(a[k], b[k], f'{part}.{k}', tol)
    return bad


def archive_extract(sub):
    for root in roots(2):
        if (root / sub).exists():
            return root / sub
    return None


def check_potts_backbones(out):
    ok = True
    f = archive_extract('potts/equilibrium')
    if f is None:
        out('  potts/equilibrium: extract MISSING'); ok = False
    else:
        bad = _cmp_parts(potts_eq_replay(f), json.loads((results_root() / 'potts/equilibrium/score.json').read_text()), [None])
        out(f'  potts/equilibrium: {"agrees with the score file" if not bad else "DISAGREES: " + "; ".join(bad[:4])}')
        ok &= not bad
    f = archive_extract('learned_backbones/matched'); e = archive_extract('matched_comparison/contract0')
    if f is None or e is None:
        out('  learned_backbones/matched: extract MISSING'); ok = False
    else:
        rep = backbones_matched_replay(f, e)
        sc = json.loads((results_root() / 'learned_backbones/matched/score_i5.json').read_text())
        bad = _cmp_parts(rep, sc, ['equilibrium', 'quench'])
        out(f'  learned_backbones/matched: {"agrees with the score file" if not bad else "DISAGREES: " + "; ".join(bad[:4])}')
        ok &= not bad
    return ok


def gradient_replay(folder, run):
    """Temperature-gradient score: score_geometry for every geometry and reference mode in the scorer order, with the scorer's
    single generator (seed 20261016) consumed in the same order."""
    from verify.ports import gradient as Gp
    cfg = json.loads((results_root() / run / 'cfg_effective.json').read_text())
    nb = cfg.get('nboot', 200); ref = cfg.get('score_ref', 'emu'); rs = np.random.RandomState(20261016)
    get = _get_from(folder); out = {}
    for geo in cfg['geometries']:
        g = geo['name']
        kern = {n: get('prediction', f'{n}_{g}') for n in cfg['kernels']}
        pts = {n: get('prediction', f'{n}_{g}')['a'] for n in Gp.CLASSICAL}
        hom = get('truth', f'hom_{g}')
        for mode in cfg['truth_modes']:
            t = get('truth', f'truth_{mode}_{g}')
            summ, floor, deltas, rstab, pvc = Gp.score_geometry(geo, t, kern, pts, hom, nb, rs, ref)
            out[(g, mode)] = json.loads(json.dumps(dict(summary=summ, noise_floor=floor, deltas_vs_ref=deltas,
                                                        rank_stability_E_a=rstab, paired_vs_classical=pvc), default=Gp._f))
    return out


def check_gradient(out):
    ok = True
    for c in (0, 1, 2):
        run = f'temperature_gradient/contract{c}'
        f = archive_extract(run)
        if f is None:
            out(f'  {run}: extract MISSING'); ok = False; continue
        rep = gradient_replay(f, run)
        sc = json.loads((results_root() / run / 'score.json').read_text())['geometries']
        bad = []
        for (g, mode), r in rep.items():
            bad += _cmp_parts(r, sc[g]['by_truth_mode'][mode], [None],
                              keys=('summary', 'noise_floor', 'deltas_vs_ref', 'rank_stability_E_a', 'paired_vs_classical'))
        out(f'  {run}: {len(rep)} geometry x reference-mode scores {"agree with the score file" if not bad else "DISAGREE: " + "; ".join(bad[:4])}')
        ok &= not bad
    return ok


# ------------------------------------------------------------------------------------------------ factorial and family

def check_factorial(out):
    """Factorial confirmatory statistics (C1-C5, H3, Holm, selected-cell slope) recomputed from the evaluation-unit
    extract with the ported analysis (closed-form tests; no random numbers)."""
    from verify.ports import factorial as Fp
    f = archive_extract('structure_objective_factorial/main')
    if f is None:
        out('  structure_objective_factorial/main: extract MISSING'); return False
    z = _arrays(f / 'eval_units.npz')
    tab = {}
    for i in range(len(z['struct'])):
        tab[(str(z['struct'][i]), str(z['arm'][i]), int(z['seed'][i]), int(z['L'][i]))] = dict(
            P1=float(z['P1'][i]), P2=float(z['P2'][i]), floor=float(z['floor'][i]),
            nonstationary=bool(z['nonstationary'][i]), failed=bool(z['failed'][i]))
    seeds = [int(s) for s in z['seeds']]
    series = {s: [tuple(float(x) for x in row) for row in z['selected_series'][k]] for k, s in enumerate(seeds)}
    series = {s: [(int(a), b, c) for a, b, c in v] for s, v in series.items()}
    floors = {int(k): v for k, v in json.loads(str(z['floors'])).items()}
    got = json.loads(json.dumps(Fp.analyze(tab, json.loads(str(z['analysis_cfg'])), json.loads(str(z['selected'])), series, floors),
                                default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    ref = json.loads((results_root() / 'structure_objective_factorial/main/summary.json').read_text())['analysis']
    bad = json_compare(got, ref, 'analysis', 1e-9)
    out(f'  structure_objective_factorial/main: {len(got)} analysis blocks {"agree with the summary file" if not bad else "DISAGREE: " + "; ".join(bad[:4])}')
    return not bad


def check_family(out):
    """Amortized-family unit scores (D, noise, excess error and its interval, debiased D for U4 and log m2) recomputed
    from the jackknife extracts with the ported scoring functions."""
    from verify.ports import family as Fm
    f = archive_extract('amortized_family/main')
    if f is None:
        out('  amortized_family/main: extract MISSING'); return False
    t = _arrays(f / 'truth_jackknife.npz'); p = _arrays(f / 'pred_jackknife.npz')
    tr = {(str(t['target'][i]), int(t['L'][i])): i for i in range(len(t['target']))}
    rec = {}
    for i in range(len(p['key'])):
        j = tr[(str(p['target'][i]), int(p['L'][i]))]; ok = p['ok'][i].astype(bool); nT = int(p['nT'][i]); ok[nT:] = False
        r = {}
        for q in ('U4', 'logm2'):
            d = (p[f'{q}_est'][i] - t[f'{q}_est'][j])[ok]; v = (p[f'{q}_var'][i] + t[f'{q}_var'][j])[ok]
            if not len(d):
                continue
            ex, ci95 = Fm.excess_ci(d, v)
            r.update({f'D_{q}': float(np.sqrt(np.mean(d * d))), f'Dnoise_{q}': float(np.sqrt(np.mean(v))), f'D2ex_{q}': ex,
                      f'D2ex_{q}_ci': ci95, f'D_debiased_{q}': float(np.sqrt(max(ex, 0.)))})
        rec[(str(p['key'][i]), str(p['target'][i]), int(p['L'][i]))] = r
    sm = json.loads((results_root() / 'amortized_family/main/summary.json').read_text())['method_scores']
    bad = []; n = 0
    for u in sm:
        key = u['method'] if u.get('seed') in (None, -1) else f"{u['method']}_s{u['seed']}_r{u['rep']}"
        g = rec.get((key, u['target'], int(u['L'])))
        if g is None or u['score'].get('status') != 'ok':
            continue
        n += 1
        bad += json_compare(g, {k: u['score'][k] for k in g if k in u['score']}, f'{key}.{u["target"]}.L{u["L"]}', 1e-9)
    out(f'  amortized_family/main: {n} scored units {"agree with the summary file" if not bad else "DISAGREE: " + "; ".join(bad[:4])}')
    return not bad and n > 0


# ------------------------------------------------------------------------------------------------ correlation length

class XiRun:
    """Run of the correlation-length scorer rebuilt from its extract: chain phase curves, per-chain window areas,
    half-decay radii and the per-key seeded bootstrap weights (seed_of(boot_label, role, P, L))."""

    def __init__(self, f, sk, cfg):
        from verify.ports import xi_score as X
        z = _arrays(f); p = json.loads(str(z['protocol']))
        self.t, self.T, self.p, self.L, self.B = z['t'], z['T'], p, int(z['L']), int(z['B'])
        self.W = X.window(p); self.u4max = cfg['thresholds']['u4_disordered']
        self.ph = {k[3:]: z[k] for k in z if k.startswith('ph_')}; self.ph['m'] = z['m_bar'][None, :]
        self.sf = 'S10' in self.ph and sk is not None
        if sk is not None:
            s = _arrays(sk); self.Rh, self.RhA, self.RhB = s['R_half'], s['R_half_A'], s['R_half_B']
        self.area = z['area_m2']
        C = int(p['n_periods']); st = {k[5:]: z[k] for k in z if k.startswith('stat_')}
        for k in ('area_m', 'area_e'):
            full = np.zeros((st[k].shape[0], C)); full[:, z['area_cycles']] = st[k]; st[k] = full
        self.stat = st
        role, P, L = json.loads(str(z['key']))
        rs = np.random.RandomState(X.seed_of(cfg['boot_label'], role, P, L) % 2 ** 32)
        self.w0 = np.full((1, self.B), 1 / self.B)
        self.w = np.stack([np.bincount(P_strat(rs, self.B), minlength=self.B) for _ in range(cfg['nboot'])]) / self.B


def P_strat(rs, n):
    return P.strat_resample(rs, n)


def _xi_quant(R, w):
    """The scorer's quant with the window loop areas from per-chain signed areas (linear identity) and without the
    diagnostic R_B1 (its inputs are not extracted)."""
    import math as _m
    from verify.ports import xi_score as X
    g = lambda k: R.ph[k] @ w.T
    m2, m4 = g('m2'), g('m4'); l = R.L // 2
    with np.errstate(all='ignore'):
        q = dict(m2=m2, m2w=m2.mean(0), mw=(R.ph['m'] @ w.T).mean(0), U4=1 - m4 / (3 * m2 ** 2),
                 A=np.abs(w @ R.area).mean(1))
        if 'S10' in R.ph:
            S1, S2 = g('S10'), g('S20'); x2 = l * l * m2 / S1 - 1
            q.update(xi=X.xi12(S1, S2, l), rho=S1 / S2, RB1=np.full(m2.shape[1:], np.nan),
                     xi2=np.where((q['U4'] < R.u4max) & (x2 > 0), np.sqrt(np.abs(x2)) / _m.sin(_m.pi / l), np.nan))
    return q


def _xi_stationarity(R, cfg, key, point=None):
    from verify.ports import xi_score as X
    r = P.periodic_test(R.stat, R.W, cfg['periodic'], X.rng_of(cfg, 'periodic', *key))
    return dict(passed=bool(r['passed']), checks={k: bool(v) for k, v in r.get('checks', {}).items()}, reason=r.get('reason'))


def xi_replay(folder, P_, cfg):
    """One period of the correlation-length score (reference, noise floors, s exponents, models, seed ranges, small-system
    window means); the tier-B baseline block is not recomputed (its inputs are only partly extracted)."""
    from verify.ports import xi_score as X
    X.quant = _xi_quant; X.stationarity = _xi_stationarity
    p = X.proto_of(cfg, P_); Lt, Lb = cfg['target_L'], cfg['big_L']
    run = lambda role, L: XiRun(folder / f'{role}_L{L}.npz', (folder / f'{role}_L{L}_Sk.npz') if (folder / f'{role}_L{L}_Sk.npz').exists() else None, cfg)
    T = {L: run('truth', L) for L in cfg['truth_sizes']}
    QT = {L: (X.quant(R, R.w0), X.quant(R, R.w)) for L, R in T.items()}; aux = {}
    o = dict(truth={}, s={}, models={}, small={})
    for L, R in T.items():
        o['truth'][str(L)], aux[L] = X.truth_block(R, *QT[L], cfg, QT[Lb] if L == Lt and Lb in T and Lb != L else None)
        o['truth'][str(L)].update(stationarity=X.stationarity(R, cfg, ('truth', P_, L)), init=X.init_diag(R, QT[L][1]))
    NF = {L: X.noise_half(R, aux[L], cfg, ('floor', P_, L)) for L, R in T.items()}
    o['noise_half_split'] = {str(L): h['half_split'] for L, h in NF.items()}
    for a, b in cfg['s_pairs']:
        o['s'][f'{a}_{b}'] = X.s_block(a, b, QT[a], QT[b], cfg['thresholds']['s_delta'])
    E = {}
    for f in sorted(folder.glob('*_L*.npz')):
        role, L = f.stem.rsplit('_L', 1)
        if role in ('truth', 'small') or not L.isdigit():
            continue
        L = int(L); R = run(role, L); E[(role, L)] = (R, X.quant(R, R.w0), X.quant(R, R.w))
        o['models'][f'{role}_L{L}'], _ = X.model_block(*E[(role, L)], T[L], *QT[L], aux[L], NF[L], cfg, (role, P_, L))
    for (name, L) in list(E):
        if L == Lt and (name, Lb) in E:
            o['s'][f'{name}_{Lt}_{Lb}'] = X.s_block(Lt, Lb, E[(name, Lt)][1:], E[(name, Lb)][1:], cfg['thresholds']['s_delta'])
    QS = {}
    for L in cfg['small_sizes']:
        R = run('small', L); QS[L] = (X.quant(R, R.w0), X.quant(R, R.w))
        o['small'][str(L)] = dict(m2w=X.ci(QS[L][0]['m2w'][0], QS[L][1]['m2w']), stationarity=X.stationarity(R, cfg, ('small', P_, L)))
    for a, b in cfg.get('s_pairs_small', []):
        o['s'][f'{a}_{b}'] = X.s_block(a, b, QS[a], QS[b], cfg['thresholds']['s_delta'])
    return json.loads(json.dumps(o, default=X._f))


def check_xi(out):
    f = archive_extract('driven_correlation_length')
    if f is None:
        out('  driven_correlation_length: extract MISSING'); return False
    cfg = json.loads((results_root() / 'driven_correlation_length/main/cfg_effective.json').read_text())
    sc = json.loads((results_root() / 'driven_correlation_length/main/score.json').read_text())['P']
    ok = True
    for d in sorted(f.glob('P*'), key=lambda x: int(x.name[1:])):
        P_ = int(d.name[1:]); ref = sc[str(P_)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rep = xi_replay(d, P_, cfg)
        bad = []
        for k in ('truth', 's', 'models', 'small', 'noise_half_split'):
            bad += json_compare(rep[k], ref[k], f'P{P_}.{k}', 1e-9, skip=('scope', 'note', 'R_B1_range'))
        out(f'  driven_correlation_length P={P_}: {"agrees with the score file" if not bad else "DISAGREES: " + "; ".join(bad[:4])}'
            ' (tier-B baselines and the diagnostic R_B1 range not recomputed)')
        ok &= not bad
    return ok
