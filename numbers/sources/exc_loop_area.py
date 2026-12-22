"""Comparison methods whose loop area under the periodic drive is closer to the reference than the emulator's
(keys exc.*; exhaustive list behind the main-text sentence of sec:drive-xi and the supplementary statements on the
crossover closure, the non-neural kernels and the likelihood-fitted Ginzburg--Landau model).

Reads only frozen score outputs and locked arrays (nothing is written). scan() collects every scored comparison of a
comparison method with AR4-RF5 emulator units on the same reference, periodic drive, L = 128 or 256:
  four small-system extrapolations (time-resolved FSS, L^-2 rescaling, c2 + c3 L^-2, crossover form)
      dxi-family score.json 'baselines' of: driven_xi/OUT, driven_xi_long/OUT, driven_long_c12/OUT_c{1,2},
      driven_short_long/OUT_c{0,1,2}, drive_sensitivity/OUT_{amp015,amp035,mid225,mid229}, spatial_groups/OUT,
      failed_spatial/OUT, colour_resample/OUT, local_kernel/OUT_dxi, prior_work/OUT_dxi_A, drive_structure/OUT{,_c1,_c2}
      (fits to L <= 24 and to L <= 16); and, period 200 of the temperature-protocol study on the nine datasets,
      recomputed from the locked arrays by small_extrap_systems.Drive (as sxe.*)
  crossover closure                 closure_baseline/OUT_r3/score.json (reported) and OUT/score.json (earlier form)
  relaxation model, TDGL, 18- and 22-parameter kernels, time-resolved FSS of the temperature-protocol study
      protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}, protocol_j2/I9_OUT_s{0,1,2}, potts/MAIN_OUT_proto,
      potts_c12/OUT_p{1,2}_proto, protocol_baseline2/MAIN_OUT (score.json protocols.hyst_L128 / hystslow_L128,
      r from the stored per-cycle areas on the scored window, as small_extrap_systems.py)
  non-neural kernels                local_kernel/OUT_dxi/score_families.json (emulator model seed 1) and
                                    failed_spatial/VIEWS/failed_spatial__OUT/score.json (six emulator model seeds)
  transition models of prior work   prior_work_v3/OUT/dxi/score_families_v3.json (three site-independent networks,
                                    conditional diffusion model; emulator model seeds 1-3)
  likelihood-fitted GL model        sgle_baseline/MAIN_OUT/score.json (primary block and the two re-evaluations)
Not scanned (reported separately): the alternative backbones (MPNN, dilated ResNet) and the structure variants of the
emulator. No L >= 128 periodic-drive prediction exists for the phi^6 extension of the TDGL model (L = 24 only) or for
the refitted 22-parameter kernel B0 of the kernel study (not rolled out at L = 128).

A record is a 'case' when |r_method| < |r_emulator unit| for at least one emulator unit on that reference. Paired
contrasts are the stored ones, d = |r_method| - |r_emulator unit| (negative: method closer), chain-bootstrap 95%
intervals; 'resolved' = interval below zero. Where no paired contrast is stored the record says so.
r = loop area / reference loop area - 1; m2r = window-mean m^2 ratio to the reference; E = phase-curve error.
"""
import json
import zlib
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = ROOT / 'studies'
EXT = {'fss_t': 'time-resolved FSS', 'sa': 'L^-2 rescaling', 'two': 'c2 + c3 L^-2', 'cross': 'crossover form'}
STD = 'T = 2.27 + 0.25 sin'


def rd(p):
    return json.loads((N / p).read_text())


def pt(x):
    return x['point'] if isinstance(x, dict) else x


def rec(study, ds, drive, P, L, method, m, emu, paired=None, pairedE=None, note=''):
    """m = (r, r_lo, r_hi, m2r, E); emu = {unit: (r, m2r, E)}; paired = {unit: (d, lo, hi)} of |r| (method - emulator)."""
    ar = abs(m[0]); er = {k: abs(v[0]) for k, v in emu.items()}
    less = sorted(k for k, v in er.items() if ar < v)
    return dict(study=study, ds=ds, drive=drive, P=int(P), L=int(L), method=method, r=m[0], r_lo=m[1], r_hi=m[2], m2r=m[3], E=m[4],
                emu=emu, n_units=len(emu), less=less, below_mean=bool(ar < np.mean(list(er.values()))),
                below_all=len(less) == len(emu), paired=paired, pairedE=pairedE, note=note,
                n_resolved=None if paired is None else sum(1 for v in paired.values() if v[2] < 0))


def dxi(path, ds, is_emu, drive=STD, label=None):
    """The four small-system extrapolations of a dxi-family score against the emulator units of the same size."""
    s, out = rd(path), []
    for P, d in s['P'].items():
        for L, bs in d['baselines'].items():
            emu = {k: (pt(v['r']), pt(v['m2_ratio']), pt(v['E_m2'])) for k, v in d['models'].items() if k.endswith(f'_L{L}') and is_emu(k)}
            if not emu:
                continue
            for b, name in EXT.items():
                e = bs[b]
                pr = {k: (e['paired'][k]['d_abs_r']['point'], *e['paired'][k]['d_abs_r']['ci95']) for k in emu if k in e.get('paired', {})}
                out.append(rec(label or path.rsplit('/', 1)[0], ds, drive, P, L, name, (pt(e['r']), *e['r']['ci95'], pt(e['m2_ratio']), pt(e['E_m2'])), emu, pr or None))
    return out


def dstruct(path, ds):
    """Structure study: extrapolations fitted to L <= 24 against the AR4-RF5 units (base checkpoints) and, NN dataset 1,
    extrapolations fitted to L = 8, 16 against the AR4-RF5 units trained at L <= 16 (the stored pairing) and against
    the standard units."""
    s, out = rd(path), []
    for P, d in s['P'].items():
        un = lambda keys: {k: (pt(u['r']), pt(u['m2_ratio']), pt(u['E_m2_phase'])) for k, u in d['units'].items() if u['key'] in keys and u['scored']}
        std = un(('AR4-RF5', 'AR4-RF5-retrain')); assert std
        for tag, bs in d['baselines'].items():
            for emu, suf in ((std, ''), (un(('AR4-RF5-Ltr16',)), ', against the emulator trained at L <= 16'))[:2 if tag == 'Lle16' else 1]:
                for b, name in EXT.items():
                    e = bs[b]
                    pr = {k: (e['paired'][k]['d_abs_r']['point'], *e['paired'][k]['d_abs_r']['ci95']) for k in emu if k in e.get('paired', {})}
                    pe = {k: (e['paired'][k]['dE_m2_phase']['point'], *e['paired'][k]['dE_m2_phase']['ci95']) for k in emu if k in e.get('paired', {})}
                    assert not pr or len(pr) == len(emu)
                    out.append(rec(path.rsplit('/', 1)[0], ds, STD, P, 128, name + {'Lle24': '', 'Lle16': ' (fit to L = 8, 16)'}[tag] + suf,
                                   (pt(e['r']), *e['r']['ci95'], pt(e['m2_ratio']), pt(e['E_m2_phase'])), emu, pr or None, pe or None, note='' if pr else 'no stored paired contrast'))
    return out


def families(path, ds, emu_prefix, names):
    """Model families of a score_families file against the emulator units of that file (model_pairs: a - b)."""
    s, out = rd(path), []
    for P, d in s['P'].items():
        M = d['models']
        emu = {k: (pt(v['r']), pt(v['m2_ratio']), pt(v['E_m2'])) for k, v in M.items() if k.startswith(emu_prefix)}
        fw = set(d['finite_window']['models'])
        for k, v in M.items():
            if k in emu:
                continue
            a = k.rsplit('_L', 1)[0]
            pr, pe = {}, {}
            for e in emu:
                q = d['model_pairs'][f"{a}_vs_{e.rsplit('_L', 1)[0]}"]
                assert q['a'] == a
                pr[e] = (q['d_abs_r']['point'], *q['d_abs_r']['ci95']); pe[e] = (q['dE_m2']['point'], *q['dE_m2']['ci95'])
            note = '; '.join(x for x in ('method finite-window' if k in fw else '', 'finite-window emulator unit(s): ' + ', '.join(sorted(fw & set(emu))) if fw & set(emu) else '') if x)
            out.append(rec(path.split('/')[0], ds, STD, P, 128, names[a], (pt(v['r']), *v['r']['ci95'], pt(v['m2_ratio']), pt(v['E_m2'])), emu, pr, pe, note))
    return out


NB = 2000


def paired_abs_r(base, truth, fa, fb, P, tag):
    """Paired contrast |r_a| - |r_b| of two rolled-out models on one reference, as dxi.py paired / lk_pair.py: stratified
    chain bootstrap, one reference replicate shared by both models, the chains of each model resampled independently,
    interval = point +- 1.96 SD. NB replicates, fixed seed. -> (point, lo, hi, sd)."""
    from ref_homogeneity import cycle_area_chains, strat_weights
    per = [x for x in rd(f'{base}/cfg_effective.json')['periods'] if x['P'] == int(P)][0]
    A = {}
    for i, f in enumerate((truth, fa, fb)):
        with np.load(N / base / f) as z:
            S = cycle_area_chains(z['t'], z['T'].astype(np.float64), z['m'].astype(np.float64) ** 2, int(P), range(per['window_start'], per['n']))
        w = strat_weights(np.random.RandomState(zlib.crc32(f'exc {tag} {base} {f}'.encode())), S.shape[1], NB)
        A[i] = (float(np.abs(S.mean(1)).mean()), np.abs(S @ w.T).mean(0))
    r = lambda i, j: np.abs(A[i][j] / A[0][j] - 1)
    d0 = float(r(1, 0) - r(2, 0)); sd = float((r(1, 1) - r(2, 1)).std(ddof=1))
    return d0, d0 - 1.96 * sd, d0 + 1.96 * sd, sd


def fsp_view(path, ds, names):
    """Kernels rolled out with the six AR4-RF5 model seeds of the shared-reference runs. The frozen score stores no
    kernel-emulator contrast; the paired contrasts of the four nested kernels are recomputed here from the locked arrays."""
    s, out = rd(path), []
    role = {v['view'] + f"_s{v['seed']}": k for k, v in rd('failed_spatial/OUT/cfg_effective.json')['role_map'].items()}
    for P, d in s['P'].items():
        M = d['models']
        emu = {k: (pt(v['r']), pt(v['m2_ratio']), pt(v['E_m2'])) for k, v in M.items() if k.startswith('emu_s')}
        assert len(emu) == 6
        for k, v in M.items():
            a = k.rsplit('_s', 1)[0]
            if a in names:
                ns = [x for x in [k] + list(emu) if not M[x]['stationarity']['passed']]
                pr = None
                if a.startswith('lkB'):
                    f = lambda x: f"pred/{role[x.rsplit('_L', 1)[0]]}_P{P}_L128.npz"
                    pr = {e: paired_abs_r('failed_spatial/OUT', f'truth/truth_P{P}_L128.npz', f(k), f(e), P, 'fsp')[:3] for e in emu}
                    for e in emu:   # point value of the recomputed contrast = difference of the stored |r|
                        assert abs(pr[e][0] - (abs(pt(v['r'])) - abs(emu[e][0]))) < 1e-9, (P, k, e)
                out.append(rec('failed_spatial', ds, STD, P, 128, names[a], (pt(v['r']), *v['r']['ci95'], pt(v['m2_ratio']), pt(v['E_m2'])), emu, pr,
                               note=('paired contrasts recomputed here (not in the frozen score)' if pr else 'no stored paired contrast')
                               + ('; periodic stationarity not established: ' + ', '.join(ns) if ns else '')))
    return out


def check_paired():
    """The recomputation reproduces a stored kernel-emulator contrast (kernel study, B2 against the emulator, P = 1600)."""
    q = rd('local_kernel/OUT_dxi/score_families.json')['P']['1600']['model_pairs']['B2_vs_C4r5']
    assert q['roles'] == ['emu_s3', 'emu_s9']
    d, lo, hi, sd = paired_abs_r('local_kernel/OUT_dxi', 'truth/truth_P1600_L128.npz', 'pred/emu_s3_P1600_L128.npz', 'pred/emu_s9_P1600_L128.npz', 1600, 'check')
    assert abs(d - q['d_abs_r']['point']) < 1e-9 and abs(sd / q['d_abs_r']['sd'] - 1) < 0.12, (d, sd, q['d_abs_r'])
    return sd / q['d_abs_r']['sd']


def sgle():
    S, out = rd('sgle_baseline/MAIN_OUT/score.json'), []
    for part in ('primary', 'reevaluation_existing_refs'):
        for blk in S[part]:
            for P, d in blk['P'].items():
                M = d['models']; v = M['sgle_A3_L128']
                emu = {k: (pt(x['r']), pt(x['m2_ratio']), pt(x['E_m2'])) for k, x in M.items() if k.startswith('emu_')}
                pr, pe = {}, {}
                for cls in ('steady_state', 'finite_window'):
                    for q in d['paired'][cls]:
                        k = q['emulator'] + '_L128'
                        pr[k] = (q['d_abs_r']['point'], *q['d_abs_r']['ci95']); pe[k] = (q['dE_m2']['point'], *q['dE_m2']['ci95'])
                fw = [q['emulator'] for q in d['paired']['finite_window']]
                out.append(rec('sgle_baseline (' + ('own reference' if part == 'primary' else 're-evaluation on ' + blk['base'].replace('studies/', '')) + ')',
                               'NN1', STD, P, 128, 'likelihood-fitted GL model', (pt(v['r']), *v['r']['ci95'], pt(v['m2_ratio']), pt(v['E_m2'])), emu, pr, pe,
                               note='finite-window emulator unit(s): ' + ', '.join(fw) if fw else ''))
    return out


def closure():
    D, I, out = rd('driven_xi/OUT/score.json'), rd('protocol/MAIN_OUT/score.json'), []
    for tag, name in (('OUT_r3', 'crossover closure'), ('OUT', 'crossover closure (earlier form)')):
        for r in rd(f'closure_baseline/{tag}/score.json')['rows']:
            if r['L'] < 128:
                continue
            if r['study'] == 'N8':
                P = r['proto'][1:]
                emu = {k: (pt(v['r']), pt(v['m2_ratio']), pt(v['E_m2'])) for k, v in D['P'][P]['models'].items() if k.startswith('emu_') and k.endswith(f"_L{r['L']}")}
                if not emu:
                    continue   # L = 256 below period 1600: no emulator rollout in the period scan
                st = 'driven_xi/OUT'
            else:
                c = I['protocols'][r['proto'] + '_L128']['cycles']; P = c and I['protocols'][r['proto'] + '_L128']['protocol']['period']
                emu = {k: (c['methods'][k]['rel_A_m'], None, None) for k in ('emu', 'emu_s2', 'emu_s3')}; st = 'protocol/MAIN_OUT'
            out.append(rec(f'closure_baseline/{tag} on {st}', 'NN1', STD, P, r['L'], name, (r['r'], *r['r_ci95'], r['m2w_ratio'], r['E_m2']), emu, None,
                           note='no stored paired contrast; interval from bootstrap refits'))
    return out


def i9(path, ds, drive):
    """Temperature-protocol study: r of every stored method on the scored window from the per-cycle areas."""
    s, out = rd(path), []
    names = {'fss_t': EXT['fss_t'], 'relax': 'relaxation model', 'tdgl': 'TDGL model', 'm3': '18-parameter kernel', 'm3c4': '22-parameter kernel'}
    for key in ('hyst_L128', 'hystslow_L128'):
        if key not in s['protocols']:
            continue
        p = s['protocols'][key]; c = p['cycles']; W = c['pilot_window']
        wr = lambda m: sum(c['methods'][m]['A_m'][i] for i in W) / sum(c['truth_A_m'][i] for i in W) - 1
        emu = {k: (wr(k), None, None) for k in ('emu', 'emu_s2', 'emu_s3') if k in c['methods']}
        assert len(emu) == 3
        for m, name in names.items():
            if m in c['methods']:
                ci = c['methods'][m].get('rel_A_m_ci95') or (None, None)
                out.append(rec(path.rsplit('/', 1)[0], ds, drive, p['protocol']['period'], 128, name, (wr(m), ci[0], ci[1], None, None), emu, None,
                               note='' if c['truth_test']['passed'] else 'reference not periodic-stationary on the window (finite-window values)'))
    return out


def sxe_p200():
    """sa, two, cross (and fss) at period 200 on the nine datasets of the temperature-protocol study (locked arrays)."""
    import small_extrap_systems as sx
    out = []
    lab = dict(nn0='NN1', nn1='NN2', nn2='NN3', j0='J2 = 0.5, 1', j1='J2 = 0.5, 2', j2='J2 = 0.5, 3', potts='Potts 1', potts1='Potts 2', potts2='Potts 3')
    for tag, run in sx.RUN.items():
        D = sx.Drive(tag); ref = D.ref.mean(1)
        cur = sx.extrapolate({L: v.mean(1) for L, v in D.small.items()})
        m2r = lambda y: float(y[D.w].mean() / ref[D.w].mean())
        emu = {e: (*D.score(v.mean(1), ref), ) for e, v in D.emu.items()}
        emu = {e: (v[0], m2r(D.emu[e].mean(1)), v[1]) for e, v in emu.items()}
        for b, name in (('sa', EXT['sa']), ('two', EXT['two']), ('cross', EXT['cross'])):
            r, E = D.score(cur[b], ref)
            out.append(rec(str(run).replace('studies/', '') + ' (locked arrays)', lab[tag], 'period 200, own drive of the dataset', 200, 128, name, (r, None, None, m2r(cur[b]), E), emu, None,
                           note='no stored paired contrast'))
    return out


KN = {'B1': 'kernel B1', 'B2': 'kernel B2', 'B3': 'kernel B3', 'B3p': 'kernel B3p', 'B4': 'kernel B4 (no same-step, four stages)', 'B4c': 'kernel B4c (no same-step, one stage)'}
KV = {'lkBone': KN['B1'], 'lkBtwo': KN['B2'], 'lkBthree': KN['B3'], 'lkBthreep': KN['B3p'], 'kern': '18-parameter kernel', 'kernc': '22-parameter kernel'}
PW = {'G-wbce': 'site-independent network (weighted)', 'G-ce': 'site-independent network (unweighted)', 'G-k5': 'site-independent network (5x5)', 'D-v3': 'conditional diffusion model'}


def scan():
    e123 = lambda k: k.split('_')[1] in ('s1', 's2', 's3')
    R = []
    R += dxi('driven_xi/OUT/score.json', 'NN1', e123)
    R += dxi('driven_xi_long/OUT/score.json', 'NN1', e123)
    R += dxi('driven_long_c12/OUT_c1/score.json', 'NN2', e123) + dxi('driven_long_c12/OUT_c2/score.json', 'NN3', e123)
    for c in (0, 1, 2):
        R += dxi(f'driven_short_long/OUT_c{c}/score.json', f'NN{c + 1}', e123)
    for t, dr in (('amp015', 'T = 2.27 + 0.15 sin'), ('amp035', 'T = 2.27 + 0.35 sin'), ('mid225', 'T = 2.25 + 0.25 sin'), ('mid229', 'T = 2.29 + 0.25 sin')):
        R += dxi(f'drive_sensitivity/OUT_{t}/score.json', 'NN1', e123, drive=dr)
    R += dxi('spatial_groups/OUT/score.json', 'NN1', lambda k: True)                       # all nine roles are AR4-RF5 (role map asserted below)
    six = lambda k: k.split('_')[1] in tuple(f's10{i}' for i in range(1, 7))
    R += dxi('failed_spatial/OUT/score.json', 'NN1', six) + dxi('colour_resample/OUT/score.json', 'NN1', six)
    R += dxi('local_kernel/OUT_dxi/score.json', 'NN1', lambda k: k.split('_')[1] == 's9')
    R += dxi('prior_work/OUT_dxi_A/score.json', 'NN1', lambda k: k.split('_')[1] in ('s7', 's8', 's9'))
    for t, ds in (('OUT', 'NN1'), ('OUT_c1', 'NN2'), ('OUT_c2', 'NN3')):
        R += dstruct(f'drive_structure/{t}/score.json', ds)
    R += sxe_p200()
    R += closure()
    for p, ds in (('protocol/MAIN_OUT', 'NN1'), ('protocol/REP_OUT_s1', 'NN2'), ('protocol/REP_OUT_s2', 'NN3'), ('protocol_j2/I9_OUT_s0', 'J2 = 0.5, 1'),
                  ('protocol_j2/I9_OUT_s1', 'J2 = 0.5, 2'), ('protocol_j2/I9_OUT_s2', 'J2 = 0.5, 3'), ('potts/MAIN_OUT_proto', 'Potts 1'),
                  ('potts_c12/OUT_p1_proto', 'Potts 2'), ('potts_c12/OUT_p2_proto', 'Potts 3')):
        R += i9(p + '/score.json', ds, 'own drive of the dataset')
    R += [r for r in i9('protocol_baseline2/MAIN_OUT/score.json', 'NN1', 'own drive of the dataset') if r['method'] == 'TDGL model']
    R += families('local_kernel/OUT_dxi/score_families.json', 'NN1', 'C4r5', KN)
    R += fsp_view('failed_spatial/VIEWS/failed_spatial__OUT/score.json', 'NN1', KV)
    R += families('prior_work_v3/OUT/dxi/score_families_v3.json', 'NN1', 'C4r5', PW)
    R += sgle()
    return R


def role_checks():
    """The emulator roles used by scan() are AR4-RF5 checkpoints (role maps of the studies that rename roles)."""
    c = rd('spatial_groups/OUT/cfg_effective.json')
    assert c['emu']['seeds'] == [101, 102, 103, 104, 105, 106, 201, 202, 203] and 'AR4-RF5' in c['name']
    rm = rd('failed_spatial/OUT/cfg_effective.json')['role_map']
    assert all(rm[f'emu_s10{i}']['family'] == 'AR4-RF5' for i in range(1, 7))
    assert [rm[k]['view'] for k in ('emu_s11', 'emu_s12', 'emu_s31', 'emu_s32')] == ['kern', 'kernc', 'lkBone', 'lkBtwo']
    rm = rd('colour_resample/OUT/cfg_effective.json')['role_map']
    assert all(rm[f'emu_s10{i}'] == dict(arm='intact', seed=i, model='AR4-RF5-retrain') for i in range(1, 7))
    assert rd('local_kernel/cfg_dxi.json')['role_map'] == dict(emu_s1='B3', emu_s2='B4', emu_s3='B2', emu_s4='B1', emu_s5='B3p', emu_s6='B4c', emu_s9='C4r5')


def table(R, only_cases=True):
    L = []
    for r in R:
        if only_cases and not r['less']:
            continue
        f = lambda x, s='.3f': '-' if x is None else format(x, s)
        er = [abs(v[0]) for v in r['emu'].values()]; em = [v[1] for v in r['emu'].values() if v[1] is not None]; ee = [v[2] for v in r['emu'].values() if v[2] is not None]
        pr = 'none stored' if r['paired'] is None else f"{r['n_resolved']}/{len(r['paired'])} below 0 (" + ', '.join(f'{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]' for v in r['paired'].values()) + ')'
        L.append(f"{r['method']} | {r['ds']} | {r['drive']} | P {r['P']} | L {r['L']} | {r['study']} | r {f(r['r'], '+.4f')} [{f(r['r_lo'], '+.3f')},{f(r['r_hi'], '+.3f')}] "
                 f"| emu |r| {min(er):.4f}-{max(er):.4f} (mean {np.mean(er):.4f}, n {len(er)}) | closer than {len(r['less'])}/{r['n_units']}, mean: {r['below_mean']} | paired d|r|: {pr} "
                 f"| m2r {f(r['m2r'])} vs emu {f(min(em) if em else None)}-{f(max(em) if em else None)} | E {f(r['E'])} vs emu {f(min(ee) if ee else None)}-{f(max(ee) if ee else None)} | {r['note']}")
    return L


def cells(R):
    """Records grouped by (method, dataset, drive, period, size); the method name drops the note on the comparator."""
    C = {}
    for r in R:
        C.setdefault((r['method'].split(', against')[0], r['ds'], r['drive'], r['P'], r['L']), []).append(r)
    return C


def values(_keep={}):
    V = {}

    def put(k, v, fmt, src):
        k = f'exc.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    role_checks()
    _keep['sd_ratio'] = check_paired()
    R = scan(); _keep['R'] = R
    C = cells(R)
    full = sorted(k for k, rs in C.items() if all(r['below_all'] for r in rs))           # closer than every emulator unit on every reference
    part = sorted(k for k, rs in C.items() if any(r['less'] for r in rs) and k not in full)
    src = 'exc_loop_area.scan(): frozen scores of every comparison method with an L >= 128 periodic-drive prediction (module docstring)'
    put('nrec', len(R), 'd', f'{src}: scored comparisons of a method with the emulator units of one reference')
    put('ncell', len(C), 'd', f'{src}: distinct (method, dataset, drive, period, size)')
    put('nmethod', len({k[0] for k in C}), 'd', f'{src}: distinct methods (fits to other sizes and the earlier closure form counted separately)')
    put('full.n', len(full), 'w', f'{src}: (method, period) with |r| below that of every emulator unit on every reference on which it is scored')
    put('part.n', len(part), 'w', f'{src}: further (method, period) with |r| below that of some emulator unit on some reference')
    # the complete list (a changed result stops the build)
    GL, CL, B2, F16 = ('likelihood-fitted GL model', 1600), ('crossover closure', 3200), ('kernel B2', 1600), ('time-resolved FSS (fit to L = 8, 16)', 1600)
    assert [(k[0], k[3]) for k in full] == sorted([GL, CL, B2, F16]), full
    assert [(k[0], k[3]) for k in part] == [('kernel B2', 200), ('kernel B2', 400), ('kernel B3', 200), ('kernel B3', 400), ('kernel B3', 1600)], part
    assert all(k[1] == 'NN1' and k[2] == STD and k[4] == 128 for k in full + part)        # all on NN dataset 1, the standard drive, L = 128
    cell = lambda mp: [rs for k, rs in C.items() if (k[0], k[3]) == mp][0]
    # other measures: window-mean m^2 ratio farther from 1 and phase-curve error larger than those of every emulator unit
    far = lambda r: all(abs(r['m2r'] - 1) > abs(v[1] - 1) for v in r['emu'].values()) and all(r['E'] > v[2] for v in r['emu'].values())
    near = lambda r: all(abs(r['m2r'] - 1) < abs(v[1] - 1) for v in r['emu'].values()) and all(r['E'] < v[2] for v in r['emu'].values())
    worse = [mp for mp in (GL, CL, B2, F16) if all(far(r) for r in cell(mp))]
    assert worse == [GL, CL, F16] and all(near(r) for r in cell(B2))
    put('full.n.worse', len(worse), 'w', f'{src}: of these, window-mean m^2 farther from the reference and phase-curve error larger than for every emulator unit (GL model, closure, time-resolved FSS fitted to L = 8, 16)')
    put('full.n.closer', 1, 'w', f'{src}: of these, also closer in window-mean m^2 and phase-curve error than every emulator unit (kernel B2, period 1600, both references)')
    wr = [r for mp in worse for r in cell(mp)]
    put('worse.m2r.min', min(r['m2r'] for r in wr), '.2f', f'{src}: window-mean m^2 ratio of the three, min'); put('worse.m2r.max', max(r['m2r'] for r in wr), '.1f', 'same, max')
    put('worse.E.min', min(r['E'] for r in wr), '.2f', f'{src}: phase-curve error of the three, min'); put('worse.E.max', max(r['E'] for r in wr), '.2f', 'same, max')
    put('worse.emu.E.max', max(v[2] for r in wr for v in r['emu'].values()), '.3f', 'same comparisons: largest phase-curve error of an emulator unit')
    # paired contrasts of |r| (method minus emulator unit): intervals below zero
    res = {mp: (sum(r['n_resolved'] for r in cell(mp) if r['paired']), sum(len(r['paired']) for r in cell(mp) if r['paired'])) for mp in (GL, CL, B2, F16)}
    assert res == {GL: (4, 6), CL: (0, 0), B2: (7, 7), F16: (2, 3)}, res
    assert all(r['n_resolved'] == 0 or (k[0], k[3]) == ('kernel B3', 1600) for k in part for r in C[k] if r['paired'])
    assert [(r['study'], r['n_resolved'], len(r['paired'])) for r in cell(('kernel B3', 1600))] == [('local_kernel', 0, 1), ('failed_spatial', 1, 6)]

    def one(tag, r, what):
        s1 = f"{what} ({r['study']}), P = {r['P']}, L = {r['L']}"
        er = [abs(v[0]) for v in r['emu'].values()]
        put(f'{tag}.r', r['r'], '+.3f', f'{s1}: r'); put(f'{tag}.absr', abs(r['r']), '.3f', f'{s1}: |r|')
        put(f'{tag}.m2r', r['m2r'], '.2f', f'{s1}: window-mean m^2 ratio to the reference'); put(f'{tag}.E', r['E'], '.3f' if r['E'] < 0.2 else '.2f', f'{s1}: phase-curve error')
        put(f'{tag}.nunits', r['n_units'], 'w', f'{s1}: emulator units on this reference'); put(f'{tag}.nless', len(r['less']), 'w', f'{s1}: emulator units with a larger |r|')
        put(f'{tag}.emu.absr.min', min(er), '.3f', f'{s1}: |r| of the emulator units, min'); put(f'{tag}.emu.absr.max', max(er), '.3f', 'same, max')
        put(f'{tag}.emu.m2r.min', min(v[1] for v in r['emu'].values()), '.2f', f'{s1}: window-mean m^2 ratio of the emulator units, min'); put(f'{tag}.emu.m2r.max', max(v[1] for v in r['emu'].values()), '.2f', 'same, max')
        put(f'{tag}.emu.E.min', min(v[2] for v in r['emu'].values()), '.3f', f'{s1}: phase-curve error of the emulator units, min'); put(f'{tag}.emu.E.max', max(v[2] for v in r['emu'].values()), '.3f', 'same, max')
        if r['paired']:
            d = list(r['paired'].values())
            put(f'{tag}.dr.min', min(x[0] for x in d), '+.3f', f'{s1}: paired contrast |r| method minus emulator unit, min'); put(f'{tag}.dr.max', max(x[0] for x in d), '+.3f', 'same, max')
            put(f'{tag}.dr.lo.min', min(x[1] for x in d), '+.3f', 'same: smallest lower interval limit'); put(f'{tag}.dr.hi.max', max(x[2] for x in d), '+.3f', 'same: largest upper interval limit')
            put(f'{tag}.dr.nbelow', r['n_resolved'], 'w', f'{s1}: paired contrasts with the interval below zero'); put(f'{tag}.dr.n', len(d), 'w', 'same: paired contrasts')

    g = cell(GL); assert [r['study'] for r in g] == ['sgle_baseline (own reference)', 'sgle_baseline (re-evaluation on driven_xi/OUT)']
    one('gl.p1600', g[0], 'likelihood-fitted GL model against emulator model seeds 1-3'); one('gl.p1600.scan', g[1], 'same predictions re-evaluated on the period-scan reference')
    c = cell(CL); assert len(c) == 1 and c[0]['paired'] is None
    one('cl.p3200', c[0], 'crossover closure against emulator model seeds 1-3 (no paired contrast stored)')
    put('cl.p3200.r.lo', c[0]['r_lo'], '+.3f', 'closure_baseline/OUT_r3/score.json: r interval of the closure at P = 3200, L = 128 (bootstrap refits), lower limit'); put('cl.p3200.r.hi', c[0]['r_hi'], '+.3f', 'same, upper limit')
    b = cell(B2); assert [r['study'] for r in b] == ['local_kernel', 'failed_spatial']
    one('b2.p1600', b[0], 'kernel B2 (n16.gate.B2.np coefficients) against emulator model seed 1, kernel reference')
    one('b2.p1600.sr', b[1], 'kernel B2 against the six emulator model seeds of the shared-reference runs (paired contrasts recomputed from the locked arrays, 2,000 replicates)')
    f = cell(F16); assert [r['n_units'] for r in f] == [9, 3]
    one('fss16.p1600', f[1], 'time-resolved FSS fitted to L = 8, 16 against the three emulator model seeds trained at L <= 16'); one('fss16.p1600.std', f[0], 'same against the nine standard AR4-RF5 units of the structure study (no paired contrast stored)')
    # the corrected main-text statement, in words: three baselines (GL model at P = 1600, closure at P = 3200, time-resolved FSS
    # fitted to L = 8, 16 at P = 1600) and one kernel (B2 at P = 1600) are closer in loop area than every emulator unit; the
    # three baselines have a window-mean m^2 of 1.65-6.1 times the reference and phase-curve errors of 0.70-1.76 (emulator <= 0.106)
    assert abs(V['exc.worse.m2r.min']['v'] - 1.65) < 0.0051 and abs(V['exc.worse.m2r.max']['v'] - 6.1) < 0.051
    assert abs(V['exc.worse.E.min']['v'] - 0.70) < 0.0051 and abs(V['exc.worse.E.max']['v'] - 1.76) < 0.0051 and V['exc.worse.emu.E.max']['v'] < 0.11
    assert (len(R), len(C), V['exc.nmethod']['v']) == (457, 298, 25), (len(R), len(C), V['exc.nmethod']['v'])
    return V


if __name__ == '__main__':
    K = {}
    V = values(K); R = K['R']
    print('paired check: SD ratio', K['sd_ratio'])
    print(len(R), 'records;', sum(1 for r in R if r['less']), 'records with |r| below some emulator unit')
    from collections import Counter
    print(Counter(r['method'].split(', against')[0] for r in R))
    print('\n'.join(table(R)))
    for k, e in V.items():
        print(f"{k:32s} {format(e['v'], e['fmt']) if e['fmt'] != 'w' else e['v']}")
