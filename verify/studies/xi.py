import json
from pathlib import Path
from verify.common import results_root
ROOT = results_root()
SC = 'driven_correlation_length/main/score.json'
PS = (100, 200, 400, 800, 1600, 3200, 6400)
BIG = (1600, 3200, 6400)
(LOW, HIGH) = ((100, 200, 400), (800, 1600, 3200, 6400))
BASES = ('fss_t', 'sa', 'two', 'cross')
EMU = tuple((f'emu_s{i}_L128' for i in (1, 2, 3)))
MPNN = tuple((f'mpnn_s{i}_L128' for i in (1, 2, 3)))
WORSE = 'baseline worse'
EASY = 'consistent with the easy case on all phases (objection not rejected)'
EXCEED = 'measured correlation length exceeds the training size'
SA_OK = 'compatible with self-averaging within delta = 0.25'

def values():
    raw = (ROOT / SC).read_bytes()
    d = json.loads(raw)
    assert d['lock']['ok'] and d['truth_manifest']['ok'] and d['truth_manifest']['lock_match']
    assert d['dropped']['P'] == [] and d['dropped']['emu_big'] is False and (d['dropped']['mpnn_dropped_by_stop_rule'] == [])
    assert sorted((int(p) for p in d['P'])) == list(PS)
    V = {}

    def put(k, v, fmt):
        assert f'xi.{k}' not in V
        V[f'xi.{k}'] = dict(v=v, fmt=fmt)
    put('nP', len(PS), 'w')
    put('nP.d', len(PS), 'd')
    put('Pmin', PS[0], 'd')
    put('Pmax', PS[-1], 'd')
    put('nboot', d['nboot'], 'd')
    put('npred', d['lock']['n_predictions'], 'd')
    put('ntruth', d['truth_manifest']['n'], 'd')
    put('gpuh', d['dropped']['total_gpu_h'], '.1f')
    assert d['dropped']['total_gpu_h'] < d['dropped']['rule']['max_gpu_h']
    t = d['P']['200']['truth']['128']
    put('p200.l128.ndisagree', t['state_counts']['l128_l256_disagree'], 'd')
    t = d['P']['6400']['truth']['128']
    put('p6400.l128.xi128', t['ratios']['target_L']['point'], '.3f')
    n24 = {}
    for P in PS:
        p = d['P'][str(P)]
        for L in (128, 256):
            t = p['truth'][str(L)]
            x = t['xi_valid_max']
            src = f'P.{P}.truth.{L}'
            put(f'p{P}.l{L}.xi', x['point'], '.1f')
            put(f'p{P}.l{L}.xi.lo', x['ci95'][0], '.1f')
            put(f'p{P}.l{L}.xi.hi', x['ci95'][1], '.1f')
            q = t['ratios']['train_L']
            put(f'p{P}.l{L}.xi24', q['point'], '.2f')
            put(f'p{P}.l{L}.xi24.lo', q['ci95'][0], '.2f')
            put(f'p{P}.l{L}.xi24.hi', q['ci95'][1], '.2f')
            b = t['train_band']
            put(f'p{P}.l{L}.band.lo', b['lo_max'], '.1f')
            put(f'p{P}.l{L}.band.hi', b['hi_max'], '.1f')
            put(f'p{P}.l{L}.nphase', t['n_phase'], 'd')
            put(f'p{P}.l{L}.nvalid', t['n_valid'], 'd')
            n = sum((1 for (s, v) in zip(t['xi_state'], t['xi']) if s == 'valid' and v is not None and (v > 24)))
            n24[P, L] = n
            put(f'p{P}.l{L}.n24', n, 'd')
        for ab in ('64_128', '128_256', '16_24'):
            s = p['s'][ab]['window']
            k = ab.replace('_', '')
            put(f'p{P}.s{k}', s['point'], '.2f')
            put(f'p{P}.s{k}.lo', s['ci95'][0], '.2f')
            put(f'p{P}.s{k}.hi', s['ci95'][1], '.2f')
        assert p['s']['16_24']['label'] == 'deviates from 2' and p['s']['16_24']['window']['ci95'][1] < 2 - 0.25
        assert p['s']['128_256']['label'] == SA_OK
    s1624 = [d['P'][str(P)]['s']['16_24']['window']['point'] for P in PS]
    put('s1624.min', min(s1624), '.2f')
    put('s1624.max', max(s1624), '.2f')
    s128 = [d['P'][str(P)]['s']['128_256']['window']['point'] for P in PS]
    put('s128256.min', min(s128), '.2f')
    put('s128256.max', max(s128), '.2f')
    t200 = d['P']['200']['truth']
    put('p200.l128.xi.rf', t200['128']['ratios']['rf']['point'], '.1f')
    assert t200['128']['xi_valid_max']['ci95'][1] < 24 and t200['128']['train_band']['hi_max'] < 24
    assert t200['256']['train_label'] == EASY and t200['256']['n_valid'] == t200['256']['n_phase']
    assert d['P']['200']['s']['64_128']['label'] == SA_OK
    assert t200['128']['stationarity']['passed'] is False
    for P in (100, 200, 400, 800):
        assert d['P'][str(P)]['truth']['256']['train_label'] == EASY and n24[P, 256] == 0
    for P in BIG:
        t = d['P'][str(P)]['truth']['256']
        assert t['train_label'].startswith(EXCEED) and t['train_band']['lo_max'] > 24 and (n24[P, 256] > 0)
    for P in PS[:-1]:
        assert n24[P, 128] == 0
    assert n24[6400, 128] == 1
    for P in PS:
        for L in (128, 256):
            sc = d['P'][str(P)]['truth'][str(L)]['state_counts']
            lim = sc['over_quarter'] + sc['undefined_nonOZ'] + sc['undefined_low']
            assert (lim > 0) == (P >= (800 if L == 128 else 3200))
        assert d['P'][str(P)]['truth']['128']['stationarity']['passed'] is (P >= 400)
    bl_ = [d['P'][str(P)]['truth']['256']['train_band']['lo_max'] for P in BIG]
    put('big.bandlo.min', min(bl_), '.1f')
    put('big.bandlo.max', max(bl_), '.1f')
    put('big.n24.min', min((n24[P, 256] for P in BIG)), 'd')
    put('big.n24.max', max((n24[P, 256] for P in BIG)), 'd')

    def rng(P, fam, key, f=lambda x: x):
        ms = EMU if fam == 'emu' else MPNN
        return [f(d['P'][str(P)]['models'][m][key]['point']) for m in ms]
    for P in PS:
        p = d['P'][str(P)]
        for fam in ('emu', 'mpnn'):
            for (key, k, fmt) in (('E_m2', 'E', '.3f'), ('r', 'r', '+.3f'), ('m2_ratio', 'm2r', '.2f')):
                x = rng(P, fam, key)
                put(f'p{P}.{fam}.{k}.min', min(x), fmt)
                put(f'p{P}.{fam}.{k}.max', max(x), fmt)
        fl = [p['models'][m]['floor_multiples']['E_m2'] for m in EMU]
        put(f'p{P}.emu.Efl.min', min(fl), '.1f')
        put(f'p{P}.emu.Efl.max', max(fl), '.1f')
        assert all((p['models'][m]['r']['point'] < 0 for m in EMU))
    lowE = [e for P in LOW for e in rng(P, 'emu', 'E_m2')]
    highE = [e for P in HIGH for e in rng(P, 'emu', 'E_m2')]
    put('emu.E.low.min', min(lowE), '.3f')
    put('emu.E.low.max', max(lowE), '.3f')
    put('emu.E.high.min', min(highE), '.3f')
    put('emu.E.high.max', max(highE), '.3f')
    assert max(lowE) < min(highE)
    mean = {P: sum(rng(P, 'emu', 'E_m2')) / 3 for P in HIGH}
    assert max(mean.values()) / min(mean.values()) < 1.25
    hr = [abs(r) for P in HIGH for r in rng(P, 'emu', 'r')]
    put('emu.absr.high.min', 100 * min(hr), '.0f')
    put('emu.absr.high.max', 100 * max(hr), '.0f')
    lr = [abs(r) for P in LOW for r in rng(P, 'emu', 'r')]
    put('emu.absr.low.min', 100 * min(lr), '.0f')
    put('emu.absr.low.max', 100 * max(lr), '.0f')
    br_ = [abs(r) for P in BIG for r in rng(P, 'emu', 'r')]
    put('emu.absr.big.min', 100 * min(br_), '.0f')
    put('emu.absr.big.max', 100 * max(br_), '.0f')
    bu = [1 - x for P in BIG for x in rng(P, 'emu', 'm2_ratio')]
    put('emu.m2under.big.min', 100 * min(bu), '.0f')
    put('emu.m2under.big.max', 100 * max(bu), '.0f')
    hu = [1 - x for P in HIGH for x in rng(P, 'emu', 'm2_ratio')]
    put('emu.m2under.high.min', 100 * min(hu), '.0f')
    put('emu.m2under.high.max', 100 * max(hu), '.0f')
    for P in HIGH:
        assert all((d['P'][str(P)]['models'][m]['m2_ratio']['ci95'][1] < 1 for m in EMU))
    hf = [d['P'][str(P)]['models'][m]['floor_multiples']['E_m2'] for P in HIGH for m in EMU]
    put('emu.Efl.high.min', min(hf), '.0f')
    put('emu.Efl.high.max', max(hf), '.0f')
    assert min(hf) > 2
    a256 = {'r': [], 'u': [], 'xi': [], 'med': []}
    for P in BIG:
        p = d['P'][str(P)]
        m = p['models']['emu_s1_L256']
        src = f'P.{P}.models.emu_s1_L256'
        put(f'p{P}.emu256.E', m['E_m2']['point'], '.3f')
        put(f'p{P}.emu256.r', m['r']['point'], '+.3f')
        put(f'p{P}.emu256.m2r', m['m2_ratio']['point'], '.2f')
        put(f'p{P}.emu256.Exi', m['E_xi']['point'], '.2f')
        put(f'p{P}.emu256.Exi.n', m['E_xi']['n_phase'], 'd')
        put(f'p{P}.emu256.xir', m['xi_ratio']['point'], '.2f')
        assert m['xi_ratio']['pred_state_at_phase'] == 'valid' and m['xi_ratio']['ci95'][1] < 1
        assert m['m2_ratio']['ci95'][1] < 1 and m['r']['ci95'][1] < 0
        assert m['stationarity']['passed'] is False
        t = p['truth']['256']
        rat = sorted((mx / tx for (tx, mx, ts, ms) in zip(t['xi'], m['xi'], t['xi_state'], m['xi_state']) if ts == 'valid' and ms == 'valid' and (tx > 24)))
        assert len(rat) == n24[P, 256]
        n = len(rat)
        med = rat[n // 2] if n % 2 else (rat[n // 2 - 1] + rat[n // 2]) / 2
        put(f'p{P}.emu256.xi24med', med, '.2f')
        a256['r'].append(abs(m['r']['point']))
        a256['u'].append(1 - m['m2_ratio']['point'])
        a256['xi'].append(1 - m['xi_ratio']['point'])
        a256['med'].append(med)
        assert p['s'][f'emu_s1_128_256']['label'] == SA_OK
    put('emu256.absr.min', 100 * min(a256['r']), '.0f')
    put('emu256.absr.max', 100 * max(a256['r']), '.0f')
    put('emu256.m2under.min', 100 * min(a256['u']), '.0f')
    put('emu256.m2under.max', 100 * max(a256['u']), '.0f')
    put('emu256.xiunder.min', 100 * min(a256['xi']), '.0f')
    put('emu256.xiunder.max', 100 * max(a256['xi']), '.0f')
    put('emu256.xi24med.min', min(a256['med']), '.2f')
    put('emu256.xi24med.max', max(a256['med']), '.2f')
    en = [d['P'][str(P)]['models']['emu_s1_L256']['E_xi']['n_phase'] for P in BIG]
    assert all((d['P'][str(P)]['truth']['256']['n_phase'] == 100 for P in BIG))
    put('emu256.Exi.n.min', min(en), 'd')
    put('emu256.Exi.n.max', max(en), 'd')
    exi = [d['P'][str(P)]['models']['emu_s1_L256']['E_xi']['point'] for P in BIG]
    put('emu256.Exi.min', min(exi), '.2f')
    put('emu256.Exi.max', max(exi), '.2f')
    for P in PS:
        p = d['P'][str(P)]
        n = {p['models'][m]['E_xi']['n_phase'] for m in EMU}
        assert len(n) == 1
        put(f'p{P}.emu.Exi.n', n.pop(), 'd')
        x = rng(P, 'emu', 'E_xi')
        put(f'p{P}.emu.Exi.min', min(x), '.3f')
        put(f'p{P}.emu.Exi.max', max(x), '.3f')
    for P in LOW:
        e = max(rng(P, 'emu', 'E_m2'))
        assert all((d['P'][str(P)]['models'][m]['E_m2']['point'] > e for m in MPNN[:2]))
    for P in HIGH:
        (e, m) = (rng(P, 'emu', 'E_m2'), rng(P, 'mpnn', 'E_m2'))
        assert min(m) <= max(e) and min(e) <= max(m)
    mh = [x for P in HIGH for x in rng(P, 'mpnn', 'E_m2')]
    put('mpnn.E.high.min', min(mh), '.3f')
    put('mpnn.E.high.max', max(mh), '.3f')
    ml = [x for P in LOW for x in rng(P, 'mpnn', 'E_m2')]
    put('mpnn.E.low.min', min(ml), '.3f')
    put('mpnn.E.low.max', max(ml), '.3f')
    n_emu = n_emu_worse = n_mp = n_mp_worse = n_mp_better = 0
    best_cross = 0
    eratio = []
    for P in PS:
        p = d['P'][str(P)]
        for L in (64, 128, 256):
            for b in BASES:
                bb = p['baselines'][str(L)][b]
                if L in (128, 256):
                    put(f'p{P}.l{L}.{b}.E', bb['E_m2']['point'], '.2f')
                    put(f'p{P}.l{L}.{b}.r', bb['r']['point'], '+.2f')
                for (m, c) in bb['paired'].items():
                    for met in ('dE_m2', 'd_abs_r'):
                        lab = c[met]['label']
                        assert (lab == WORSE) == (c[met]['ci95'][0] > 0)
                        if m.startswith('emu'):
                            n_emu += 1
                            n_emu_worse += lab == WORSE
                        else:
                            n_mp += 1
                            n_mp_worse += lab == WORSE
                            n_mp_better += lab == 'baseline better'
                            if lab != WORSE:
                                assert b == 'cross'
        bl = {b: p['baselines']['128'][b] for b in BASES}
        bE = {b: bl[b]['E_m2']['point'] for b in BASES}
        best_cross += min(bE, key=bE.get) == 'cross'
        put(f'p{P}.base.E.min', min(bE.values()), '.2f')
        put(f'p{P}.base.E.max', max(bE.values()), '.2f')
        ar = [abs(bl[b]['r']['point']) for b in BASES]
        put(f'p{P}.base.absr.min', min(ar), '.2f')
        put(f'p{P}.base.absr.max', max(ar), '.1f')
        eratio.append(min(bE.values()) / max(rng(P, 'emu', 'E_m2')))
        assert min(bE.values()) > max(rng(P, 'emu', 'E_m2'))
        assert min((abs(bl[b]['r']['point']) for b in BASES)) > max((abs(x) for x in rng(P, 'emu', 'r')))
    assert n_emu == n_emu_worse == len(PS) * 4 * 3 * 2 + len(BIG) * 4 * 2
    put('n.emu', n_emu, 'd')
    put('n.mpnn', n_mp, 'd')
    put('n.mpnn.notworse', n_mp - n_mp_worse, 'd')
    put('n.mpnn.notworse.w', n_mp - n_mp_worse, 'w')
    put('n.mpnn.better', n_mp_better, 'd')
    assert n_mp - n_mp_worse == 4 and n_mp_better == 1
    put('cross.nbest', best_cross, 'w')
    put('cross.nbest.d', best_cross, 'd')
    assert best_cross == 5
    put('base.Eratio.min', min(eratio), '.0f')
    put('base.Eratio.max', max(eratio), '.0f')
    p = d['P']['200']
    bE = {b: p['baselines']['128'][b]['E_m2']['point'] for b in BASES}
    assert min(bE, key=bE.get) == 'cross'
    br = {b: abs(p['baselines']['128'][b]['r']['point']) for b in BASES}
    assert min(br, key=br.get) == 'sa'
    c = p['baselines']['128']['cross']['paired']
    for (met, k) in (('dE_m2', 'dE'), ('d_abs_r', 'dr')):
        x = [c[m][met]['point'] for m in EMU]
        put(f'p200.cross.{k}.min', min(x), '.2f')
        put(f'p200.cross.{k}.max', max(x), '.2f')
        put(f'p200.cross.{k}.lo', min((c[m][met]['ci95'][0] for m in EMU)), '.2f')
    x = [c[m]['dE_m2'] for m in MPNN]
    assert x[1]['label'] != WORSE and x[1]['ci95'][0] < 0 < x[1]['ci95'][1]
    put('p200.cross.mpnn2.dE', x[1]['point'], '.2f')
    put('p200.cross.mpnn2.dE.lo', x[1]['ci95'][0], '+.2f')
    put('p200.cross.mpnn2.dE.hi', x[1]['ci95'][1], '.2f')
    R = d['reproducibility_I9']
    put('repro.n', len(R), 'd')
    put('repro.within', sum((r['within'] for r in R)), 'd')
    assert [(r['P'], r['method'], r['quantity']) for r in R if not r['within']] == [(200, 'fss_t', 'E_m2')]
    return V
