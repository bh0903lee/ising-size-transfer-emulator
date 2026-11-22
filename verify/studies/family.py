import json
import re
import statistics as st
from pathlib import Path
from verify.common import results_root
ROOT = results_root()
O = 'amortized_family/main'
SUM = f'{O}/summary.json'
CTX = f'{O}/ctxcurve.json'
MODES = {'or': 'family_oracle', 'am': 'family_amortised', 'to': 'family_amortised_tonly', 'fo': 'family_amortised_framesonly', 'gp': 'gp_fss'}
LADDER = (1, 4, 16, 64, 256)

def _parse(n):
    m = re.match('(.*)_s(\\d)_r(\\d)$', n)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (n, None, None)

def values():
    raw = (ROOT / SUM).read_bytes()
    d = json.loads(raw)
    systems = json.loads((ROOT / O / 'systems.json').read_text())['systems']
    I = [s['name'] for s in systems if s['split'] == 'interp']
    X = [s['name'] for s in systems if s['split'] == 'extrap']
    assert len(I) == 7 and len(X) == 4
    A = d['aggregate']
    V = {}

    def put(k, v, fmt):
        assert k not in V
        V[f'family.{k}'] = dict(v=v, fmt=fmt)
    m6 = d['m6_decision']
    assert m6['verdict'] == 'not_supported' and m6['underpowered_failing_sizes'] == [64] and (not m6['missing_sizes'])
    for L in (32, 64):
        p = m6['per_L'][str(L)]
        assert p['n_F'] == p['n_T'] and p['complete']
        n = p['n_F']
        put(f'trajrule.L{L}.n', n, 'd')
        put(f'trajrule.L{L}.F', 100 * p['frac_F'], '.0f')
        put(f'trajrule.L{L}.T', 100 * p['frac_T'], '.0f')
        put(f'trajrule.L{L}.Fn', round(p['frac_F'] * n), 'd')
        put(f'trajrule.L{L}.Tn', round(p['frac_T'] * n), 'd')
        put(f'trajrule.L{L}.under', 100 * p['frac_F_underpowered'], '.0f')
    assert m6['per_L']['32']['frac_T'] == m6['per_L']['64']['frac_T']

    def pairs(a, b, L, targets):
        out = []
        for p in d['pairs']:
            if p['L'] != L or p['target'] not in targets:
                continue
            (pa, pb) = (_parse(p['a']), _parse(p['b']))
            if pa[0] != MODES[a] or pb[0] != MODES[b]:
                continue
            if b == 'or':
                if pa[1] != pb[1]:
                    continue
            elif b != 'gp' and pa[1:] != pb[1:]:
                continue
            out.append(p)
        return out
    for (a, b) in (('to', 'am'), ('fo', 'am'), ('am', 'or'), ('am', 'gp')):
        for (L, n) in ((32, 105), (64, 21)):
            P = pairs(a, b, L, I)
            assert len(P) == n
            ok = [p for p in P if p['status'] == 'ok']
            for p in ok:
                assert abs(p['delta_D2ex_U4'] - (p['D2ex_U4_a'] - p['D2ex_U4_b'])) < 1e-12
                assert p['stationarity_ok'] or (a == 'fo' and p['degenerate'])
            k = f'{a}{b}.L{L}'
            put(f'{k}.nstat', sum((not p['stationarity_ok'] for p in ok)), 'd')
            put(f'{k}.n', len(P), 'd')
            put(f'{k}.nok', len(ok), 'd')
            put(f'{k}.med', st.median((p['delta_D2ex_U4'] for p in ok)), 'x1')
            put(f'{k}.pos', sum((p['delta_D2ex_U4_ci'][0] > 0 for p in ok)), 'd')
            put(f'{k}.neg', sum((p['delta_D2ex_U4_ci'][1] < 0 for p in ok)), 'd')
            if b == 'gp':
                put(f'{k}.nc', len(P) - len(ok), 'd')
                for t in I:
                    Pt = [p for p in P if p['target'] == t]
                    okt = [p for p in Pt if p['status'] == 'ok']
                    put(f'tab.{t.lower()}.L{L}.gpside', sum((p['delta_D2ex_U4_ci'][0] > 0 for p in okt)), 'd')
                    put(f'tab.{t.lower()}.L{L}.amside', sum((p['delta_D2ex_U4_ci'][1] < 0 for p in okt)), 'd')
                    put(f'tab.{t.lower()}.L{L}.paired', len(okt), 'd')
                per = {t: [p for p in ok if p['target'] == t] for t in I}
                full = [t for t in I if per[t] and all((p['delta_D2ex_U4_ci'][0] > 0 for p in per[t])) and (len(per[t]) == len(pairs(a, b, L, [t])))]
                put(f'{k}.sysall', len(full), 'd')
    for arm in ['gp_fss_tcscan'] + [f'gp_fss_x{k}' for k in LADDER]:
        for L in (32, 64):
            P = [p for p in d['pairs'] if p['L'] == L and p['target'] in I and (p['b'] == arm) and (_parse(p['a'])[0] == MODES['am']) and (p['status'] == 'ok')]
            put(f"amarm.{arm[7:] or 'fine'}.L{L}", sum((p['delta_D2ex_U4_ci'][1] < 0 for p in P)), 'd')
    for (arm, key) in (('gp_fss_tcscan', 'tc'), ('gp_fss_x4', 'x4'), ('gp_fss_x16', 'x16')):
        for L in (32, 64):
            P = [p for p in d['pairs'] if p['L'] == L and p['target'] in I and (p['b'] == arm) and (_parse(p['a'])[0] == MODES['am'])]
            ok = [p for p in P if p['status'] == 'ok']
            put(f'am{key}.L{L}.nok', len(ok), 'd')
            put(f'am{key}.L{L}.pos', sum((p['delta_D2ex_U4_ci'][0] > 0 for p in ok)), 'd')
            put(f'am{key}.L{L}.neg', sum((p['delta_D2ex_U4_ci'][1] < 0 for p in ok)), 'd')
    put('tc.L32.covmin', min((A[f'gp_fss_tcscan|{t}|32']['coverage_mean'] for t in I)), '.1f')
    put('tc.L32.D', sum((A[f'gp_fss_tcscan|{t}|32']['headline_D_U4_mean'] for t in I)) / len(I), '.4f')
    B0 = d['planned_budget']
    assert B0['gp_fss_tcscan_total'] <= B0['amortised_total']
    assert V['family.amgp.L32.neg']['v'] == 0 and V['family.amgp.L64.neg']['v'] == 0
    assert not [p for p in d['pairs'] if _parse(p['a'])[0] == MODES['am'] and p['b'] == 'gp_fss' and (p['status'] == 'ok') and (p['delta_D2ex_U4_ci'][1] < 0)]
    lowcov = [t for t in I if A[f'gp_fss|{t}|64']['coverage_mean'] < 0.6]
    put('gp.L64.lowcov.n', len(lowcov), 'd')
    put('gp.L64.lowcov.cov', max((A[f'gp_fss|{t}|64']['coverage_mean'] for t in lowcov)), '.1f')
    assert len({A[f'gp_fss|{t}|64']['coverage_mean'] for t in lowcov}) == 1

    def hmean(m, L, targets, cov=False):
        key = 'coverage_mean' if cov else 'headline_D_U4_mean'
        vals = [A[f'{m}|{t}|{L}'][key] for t in targets if f'{m}|{t}|{L}' in A]
        assert vals and all((v is not None for v in vals))
        return (sum(vals) / len(vals), len(vals))
    for L in (32, 64):
        for (k, m) in MODES.items():
            (v, n) = hmean(m, L, I)
            assert n == 7
            put(f'D.L{L}.{k}', v, '.4f')
        put(f'cov.L{L}.gp', hmean('gp_fss', L, I, True)[0], '.2f')
    T128 = [t for t in I if f'family_amortised|{t}|128' in A]
    put('L128.n', len(T128), 'd')
    for k in ('or', 'am', 'gp'):
        (v, n) = hmean(MODES[k], 128, T128)
        put(f'D.L128.{k}', v, '.4f')
    put('cov.L128.gp', hmean('gp_fss', 128, T128, True)[0], '.1f')
    for t in I + X:
        tk = t.lower()
        for L in (32, 64):
            for (k, m) in MODES.items():
                r = A[f'{m}|{t}|{L}']
                put(f'tab.{tk}.L{L}.{k}', r['headline_D_U4_mean'], '.4f')
            put(f'tab.{tk}.L{L}.gpcov', A[f'gp_fss|{t}|{L}']['coverage_mean'], '.1f')
    for (L, targets) in ((32, I), (64, I), (128, T128)):
        for k in ('or', 'am', 'to', 'fo'):
            rs = [A[f'{MODES[k]}|{t}|{L}'] for t in targets if f'{MODES[k]}|{t}|{L}' in A]
            if not rs:
                continue
            (h, u) = (sum((r['n_headline'] for r in rs)), sum((r['n_units'] for r in rs)))
            if k != 'fo' and k != 'or':
                assert h == u
            if k == 'fo':
                put(f'stat.L{L}.fo.h', h, 'd')
                put(f'stat.L{L}.fo.n', u, 'd')
    for L in (32, 64):
        xs = [A[f'family_amortised|{t}|{L}']['headline_D_U4_mean'] for t in X]
        put(f'ext.L{L}.min', min(xs), '.4f')
        put(f'ext.L{L}.max', max(xs), '.3f')
    for L in (32, 64, 128):
        covs = {k: hmean(f'gp_fss_x{k}', L, I, True)[0] for k in LADDER}
        covs['tcscan'] = hmean('gp_fss_tcscan', L, I, True)[0]
        ok = [k for k in LADDER if covs[k] >= 0.6]
        if L == 32:
            kmin = min(ok)
            assert all((A[f'gp_fss_x{kmin}|{t}|32']['coverage_mean'] >= 0.6 for t in I))
            assert covs[1] == 0
            put('ladder.kmin', kmin, 'd')
            put('ladder.kmin.D', hmean(f'gp_fss_x{kmin}', 32, I)[0], '.4f')
        else:
            assert not ok and covs['tcscan'] < 0.6 and (hmean('gp_fss', L, I, True)[0] < 0.6)
            mx = max(list(covs.values()) + [hmean('gp_fss', L, I, True)[0]])
            put(f'ladder.L{L}.covmax', mx, '.2f')
    B = d['planned_budget']
    put('budget.am', B['amortised_total'], 'x1')
    put('budget.gp', B['gp_fss_total'], 'x1')
    put('budget.ratio', B['ratio_gp_fss_over_amortised'], '.1f')
    put('budget.ctx', B['ctx_one_realisation'], 'x1')
    c = json.loads((ROOT / CTX).read_text())
    assert c['complete'] and len(c['rows']) == c['n_expected'] == 75
    tref = json.loads((ROOT / O / 'tref.json').read_text())
    sizes = sorted({r['n_ctx'] for r in c['rows']})
    put('ctx.nmin', sizes[0], 'd')
    put('ctx.nmax', sizes[-1], 'd')
    put('ctx.thr', 0.0005, 'x1')
    meds = {}
    for t in sorted({r['target'] for r in c['rows']}):
        tr = json.loads((ROOT / O / f'pred/truth_micro_{t}.json').read_text())
        rec = [r for r in tr['records'] if int(r['L']) == 128 and abs(r['T'] - tref[t]['Tref']) < 1e-09]
        assert len(rec) == 1 and rec[0]['status'] == 'ok'
        u_true = rec[0]['U4']
        for n in sizes:
            rows = [r for r in c['rows'] if r['target'] == t and r['n_ctx'] == n]
            assert len(rows) == 5 and all((abs(r['roll_T'][0] - tref[t]['Tref']) < 1e-09 for r in rows))
            meds[t, n] = st.median((abs(r['dJ2']) for r in rows))
            put(f'ctx.{t.lower()}.n{n}.dJ2', meds[t, n], '.3f')
            put(f'ctx.{t.lower()}.n{n}.D', st.median((abs(r['U4_L128'][0] - u_true) for r in rows)), '.3f')
    sds = {(t, n): st.stdev((r['U4_L128'][0] for r in c['rows'] if r['target'] == t and r['n_ctx'] == n)) for (t, n) in meds}
    for n in (sizes[0], sizes[-1]):
        x = [sds[t, n] for t in sorted({t for (t, _) in meds})]
        put(f'ctx.sdU4.n{n}.min', min(x), '.3f')
        put(f'ctx.sdU4.n{n}.max', max(x), '.3f')
    Dm = {(t, n): V[f'family.ctx.{t.lower()}.n{n}.D']['v'] for (t, n) in meds}
    for t in {t for (t, _) in meds}:
        seq = [Dm[t, n] for n in sizes]
        assert any((b > a for (a, b) in zip(seq, seq[1:])))
    xm = [v for ((t, n), v) in meds.items() if t not in I]
    put('ctx.extrap.min', min(xm), '.3f')
    put('ctx.extrap.max', max(xm), '.3f')
    im = [v for ((t, n), v) in meds.items() if t in I]
    put('ctx.interp.min', min(im), '.3f')
    put('ctx.interp.ratio', min(im) / 0.0005, '.0f')
    assert min(meds.values()) > 0.0005
    return V
if __name__ == '__main__':
    for (k, e) in values().items():
        print(k, e['v'])
