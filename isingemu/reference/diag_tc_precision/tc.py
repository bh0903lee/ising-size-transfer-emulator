"""Precision of the critical-point alignment (tc precision diagnostic).

Names: tc = this diagnostic; main = the calibration experiment (config reference/diag_calibration, code lib/legacy_core);
cal_RG = the critical-point-alignment calibration variant of the main experiment. Emulator critical-temperature estimators:
Eold = main-pipeline estimate, E128 / E256 = Binder crossing of the last-but-one / last size pair of the narrow-grid
curves, Eext = extrapolation of the crossings. Target estimators: T816 / T1624 = (8,16) / (16,24) Binder crossing.

Reads, never writes, the calibration-experiment data (data root: diag_calibration/data): the trained emulators (train_s*.pt),
the main-run curves (curves_*.npz/json), the main-run small-size truth (tsmall_*.json, for Tref of the main-run targets) and
the held-out truth of the main-run targets (tlarge_*.npz). Seeds that the main run does not have are trained and given their
main-pipeline curves with the UNCHANGED main code and config.

Jobs:
  mtrain_s<seed> | mcurves_emu<seed>          main pipeline for the new seeds (jobs.job_train / jobs.job_curves)
  tsm_<target>                                 target truth at L = 8, 16, 24 (fine grid) and the FSS wide grids (L = 16, 24)
  ecurve_emu<seed>_L<L>                        emulator Binder curves on a narrow grid, L = 32..256   -> crossings
  ecal_emu<seed>                               emulator critical temperature, four estimators (CPU, locked)
  cal_<sim>_<target>                           input temperature + amplitude per variant (CPU, locked)
  fss_<target>                                 finite-size-scaling baseline, L0 = 16 (v1) and 24 (v2) (CPU, locked)
  epred_emu<seed>_L<L> | cpred_L<L>            prediction curves: U4 and <m^2> on a grid of input temperatures; every variant is
                                               read off these curves by interpolation (no per-target rollouts)
  truth_<target>_L<L>                          held-out truth for the new targets (after every calibration of the target is locked)
  analysis
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch

import isingemu
isingemu.use('diag_tc_precision')
import sim as S      # noqa: E402
import jobs as MJ    # noqa: E402
import calib as C    # noqa: E402

VARIANTS_EMU = [('v1', 'T816', 'Eold'), ('v2', 'T1624', 'E256'), ('aT', 'T1624', 'Eold'), ('aE', 'T816', 'E256'),
                ('aE128', 'T1624', 'E128'), ('aEext', 'T1624', 'Eext')]
VARIANTS_EMU_NN = [('xv2', 'Texact', 'E256'), ('xv1', 'Texact', 'Eold')]
VARIANTS_CL = [('v1', 'T816', 'Eold'), ('v2', 'T1624', 'Eold')]
IDENT = lambda a: a


# ------------------------------------------------------------------------------------------------ helpers

def main_cfg(cfg):
    mc = json.loads(isingemu.path('reference/diag_calibration/configs/main.json').read_text()); mc.update(cfg.get('main_cfg_overrides', {})); return mc


def main_data(cfg):
    """`main_data` is absolute or relative to the data root."""
    return isingemu.data_path(cfg['main_data']).resolve()


def emu_dir(cfg, out, seed):
    return main_data(cfg) if int(seed) in cfg['seeds_old'] else out


def centre(cfg, out, sim_id):
    """Grid centre of a simulator: its main-pipeline (64,128) Binder crossing."""
    d = main_data(cfg) if sim_id == 'classical' else emu_dir(cfg, out, int(sim_id[3:]))
    return float(json.loads((d / f'curves_{sim_id}.json').read_text())['crossings'][-1])


def grid(cfg, key, L, c):
    lo, hi, st = cfg[key][str(L)]
    return np.round(c + np.arange(lo, hi + st / 2, st), 6)


def emu_make(cfg, out, seed, T_list):
    net = MJ.load_net(emu_dir(cfg, out, seed), int(seed)); tab = S.Table(net, T_list)
    return lambda L, tix, gen: S.EmuSim(tab, L // 2, tix, gen)


def cells(cfg, sim, nT, chains, ln, ckpt):
    summ, _ = MJ.run_group(sim, nT, chains, MJ.lens(cfg, ln), cfg, ckpt)
    return MJ.stack(summ)


def mixing_summary(A, prefix, cfg):
    mx = cfg['mixing']; r = np.asarray(A[prefix + 'rhat_m2']); e = np.asarray(A[prefix + 'ess_m2'])
    return dict(cells=int(r.size), failing=int(np.sum((r >= mx['rhat_max']) | (e < mx['ess_min']))), max_rhat=float(r.max()), min_ess=float(e.min()))


def boot_pick(rng):
    """Chain bootstrap: independent stratified resample per temperature row; the same indices for every array of a size."""
    cache = {}

    def pick(a, key):
        a = np.asarray(a); k = (key, a.shape)
        if k not in cache:
            cache[k] = np.stack([C.boot_idx(a.shape[-1], 1, rng)[0] for _ in range(a.shape[0])])
        return np.take_along_axis(a, cache[k], axis=-1)
    return pick


# ------------------------------------------------------------------------------------------------ main pipeline, new seeds

def job_mtrain(cfg, out, seed):
    MJ.job_train(main_cfg(cfg), out, int(seed))


def job_mcurves(cfg, out, seed):
    MJ.job_curves(main_cfg(cfg), out, f'emu{seed}')


# ------------------------------------------------------------------------------------------------ target, small sizes

def job_tsm(cfg, out, t):
    root = cfg['root_seed']; J2 = cfg['targets'][t]; sizes = cfg['small_sizes']; A = {}; meta = dict(target=t, J2=J2)

    def run(tag, L, Ts, chains, ln):
        gen = S.make_gen(root, 'tsm', t, tag, L); sm = S.IsingSim(L, np.repeat(Ts, chains), J2, gen)
        return cells(cfg, sm, len(Ts), chains, ln, str(out / f'tsm_{t}_{tag}_L{L}.ckpt'))
    Tscan = np.round(np.arange(*cfg['scan_range']), 4); Lc = cfg['scan_size']
    sc = run('scan', Lc, Tscan, cfg['ch']['scan'], cfg['len_scan'])
    c0 = float(C.Curve(Tscan, C.cell_U(sc['m2c'], sc['m4c'])).inv(.61)); meta['scan_centre'] = c0
    Tf = np.round(c0 * (1 + np.arange(-.035, .03501, .005)), 6)
    for L in sizes:
        MJ.pack(run('fine', L, Tf, cfg['ch']['fine'], cfg['len_small'][str(L)]), f'fine_L{L}_', A)
    U = lambda L: C.cell_U(A[f'fine_L{L}_m2c'], A[f'fine_L{L}_m4c'])
    pairs = [(sizes[0], sizes[1]), (sizes[1], sizes[2]), (sizes[0], sizes[2])]
    cr = {f'{a}_{b}': float(C.crossing(Tf, U(a), U(b))) for a, b in pairs}
    mp = main_data(cfg) / f'tsmall_{t}.json'
    if mp.exists():   # main-run target: the evaluation temperatures must stay those of the main run
        Tref = float(json.loads(mp.read_text())['Tref']); src = 'main'
    else:
        Tref = cr[f'{sizes[0]}_{sizes[1]}']; src = f'crossing_{sizes[0]}_{sizes[1]}'
    meta.update(crossings=cr, Tref=Tref, Tref_source=src, T_fine=Tf.tolist())
    Tw = np.round(Tref * (1 + np.arange(-.24, .2401, .01)), 6)
    for L in cfg['fss_sizes']:
        MJ.pack(run('wide', L, Tw, cfg['ch']['wide'], cfg['len_small'][str(L)]), f'wide_L{L}_', A)
    meta['T_wide'] = Tw.tolist()
    meta['mixing'] = {k: mixing_summary(A, k, cfg) for k in [f'fine_L{L}_' for L in sizes] + [f'wide_L{L}_' for L in cfg['fss_sizes']]}
    A['T_fine'] = Tf; A['T_wide'] = Tw; A['T_scan'] = Tscan; MJ.pack(sc, f'scan_L{Lc}_', A)
    MJ.save_npz(out / f'tsm_{t}.npz', **A); MJ.save_json(out / f'tsm_{t}.json', meta)
    MJ.save_json(out / f'tsmall_{t}.json', dict(target=t, J2=J2, Tref=Tref, source='tc tsm'))   # read by jobs.job_tlarge


# ------------------------------------------------------------------------------------------------ emulator curves and Tc

def job_ecurve(cfg, out, seed, L):
    root = cfg['root_seed']; c = centre(cfg, out, f'emu{seed}'); T = grid(cfg, 'ecurve_offsets', L, c)
    make = emu_make(cfg, out, seed, T); ch = cfg['ecurve_chains'][str(L)]
    sm = make(L, np.repeat(np.arange(len(T)), ch), S.make_gen(root, 'ecurve', int(seed), L))
    A = cells(cfg, sm, len(T), ch, cfg['len_curve'][str(L)], str(out / f'ecurve_emu{seed}_L{L}.ckpt'))
    A['T'] = T
    MJ.save_npz(out / f'ecurve_emu{seed}_L{L}.npz', **A)
    MJ.save_json(out / f'ecurve_emu{seed}_L{L}.json', dict(seed=int(seed), L=L, centre=c, T=T.tolist(), chains=ch, mixing=mixing_summary(A, '', cfg)))


def job_ecal(cfg, out, seed):
    sizes = cfg['curve_sizes']; D = {L: np.load(out / f'ecurve_emu{seed}_L{L}.npz') for L in sizes}
    rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'ecal_boot', int(seed)))

    def cross_all(pick):
        cr = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            Ta, Tb = D[a]['T'], D[b]['T']; common = np.intersect1d(np.round(Ta, 6), np.round(Tb, 6))
            ia = [int(np.argmin(abs(Ta - t))) for t in common]; ib = [int(np.argmin(abs(Tb - t))) for t in common]
            Ua = C.cell_U(pick(D[a]['m2c'][ia], ('a', a)), pick(D[a]['m4c'][ia], ('a', a)))
            Ub = C.cell_U(pick(D[b]['m2c'][ib], ('b', b)), pick(D[b]['m4c'][ib], ('b', b)))
            cr.append(float(C.crossing(common, Ua, Ub)))
        return cr

    def estimators(cr):
        return dict(E128=cr[1], E256=cr[2], Eext=float(C.extrapolate_crossings(cr)))
    pt = cross_all(lambda a, k: a); boots = []
    for _ in range(cfg['bootstrap']):
        boots.append(cross_all(boot_pick(rng)))
    old = json.loads((emu_dir(cfg, out, seed) / f'curves_emu{seed}.json').read_text())
    Tce = dict(Eold=float(old['Tc_sim']), **estimators(pt))
    sd = {k: float(np.nanstd([estimators(b)[k] for b in boots])) for k in ('E128', 'E256', 'Eext')}
    sd['crossings'] = np.nanstd(np.array(boots), 0).tolist()
    MJ.save_json(out / f'ecal_emu{seed}.json', dict(seed=int(seed), sizes=sizes, crossings_new=pt, crossings_old=old['crossings'],
                                                   Tce=Tce, boot_sd=sd, n_boot=cfg['bootstrap'],
                                                   mixing={str(L): mixing_summary(D[L], '', cfg) for L in sizes}))


# ------------------------------------------------------------------------------------------------ calibration (CPU, locked)

def job_cal(cfg, out, sim_id, t):
    ts = np.load(out / f'tsm_{t}.npz'); tm = json.loads((out / f'tsm_{t}.json').read_text()); Tf = ts['T_fine']
    s8, s16, s24 = cfg['small_sizes']; L0 = cfg['L0']; is_nn = cfg['targets'][t] == 0.
    if sim_id == 'classical':
        cv = np.load(main_data(cfg) / 'curves_classical.npz'); cj = json.loads((main_data(cfg) / 'curves_classical.json').read_text())
        Tce = dict(Eold=float(cj['Tc_sim'])); variants = list(VARIANTS_CL)
    else:
        seed = int(sim_id[3:]); cv = np.load(emu_dir(cfg, out, seed) / f'curves_{sim_id}.npz')
        Tce = json.loads((out / f'ecal_{sim_id}.json').read_text())['Tce']; variants = VARIANTS_EMU + (VARIANTS_EMU_NN if is_nn else [])
    Tw = cv['T_wide']
    wU = C.Curve(Tw, C.cell_U(cv[f'wide_L{L0}_m2c'], cv[f'wide_L{L0}_m4c'])); wM = C.Curve(Tw, np.log(cv[f'wide_L{L0}_m2c'].mean(-1)))
    Tall = sorted(set(sum([MJ.eval_temps(cfg, tm['Tref'], L) for L in cfg['eval_sizes']], [])))

    def target_side(pick):
        tU = {L: C.Curve(Tf, C.cell_U(pick(ts[f'fine_L{L}_m2c'], L), pick(ts[f'fine_L{L}_m4c'], L))) for L in (s8, s16, s24)}
        tM = C.Curve(Tf, np.log(pick(ts[f'fine_L{L0}_m2c'], L0).mean(-1)))
        tc = dict(T816=float(C.crossing(Tf, tU[s8].raw, tU[s16].raw)), T1624=float(C.crossing(Tf, tU[s16].raw, tU[s24].raw)))
        if is_nn:
            tc['Texact'] = S.TC_NN
        return tc, tU[L0], tM
    tc, tU16, tM16 = target_side(lambda a, k: a); T = np.array(Tall); res_v = {}
    for name, tk, ek in variants:
        tcv, tce = tc[tk], Tce[ek]
        tin = wU.inv(wU(tce) + tU16(T) - tU16(tcv))
        amp = float(np.exp(tM16(tcv) - wM(tce)))
        res_v[name] = dict(tc_key=tk, Tce_key=ek, tc=tcv, Tce=tce, T_in=np.asarray(tin).tolist(), amp=amp)
    rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'cal_boot', sim_id, t))
    bt = [target_side(boot_pick(rng))[0] for _ in range(cfg['bootstrap'])]
    tc_sd = {k: float(np.nanstd([b[k] for b in bt])) for k in ('T816', 'T1624')}
    MJ.save_json(out / f'cal_{sim_id}_{t}.json', dict(sim=sim_id, target=t, Tref=tm['Tref'], T=Tall, tc=tc, tc_boot_sd=tc_sd, Tce=Tce, variants=res_v))


def job_fss(cfg, out, t):
    ts = np.load(out / f'tsm_{t}.npz'); tm = json.loads((out / f'tsm_{t}.json').read_text()); Tf, Tw = ts['T_fine'], ts['T_wide']
    s8, s16, s24 = cfg['small_sizes']; pairs = dict(v1=(s8, s16), v2=(s16, s24))
    rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'fss_boot', t))

    def one(pick, La, Lb):
        U = {L: C.Curve(Tf, C.cell_U(pick(ts[f'fine_L{L}_m2c'], L), pick(ts[f'fine_L{L}_m4c'], L))) for L in (La, Lb)}
        M = {L: C.Curve(Tf, np.log(pick(ts[f'fine_L{L}_m2c'], L).mean(-1))) for L in (La, Lb)}
        Tc = float(C.crossing(Tf, U[La].raw, U[Lb].raw)); h = Tf[1] - Tf[0]; lb = math.log(Lb / La)
        inv_nu = math.log(max(U[Lb].slope(Tc, 2 * h) / U[La].slope(Tc, 2 * h), 1e-6)) / lb
        two_beta_nu = -(float(M[Lb](Tc)) - float(M[La](Tc))) / lb
        w2 = pick(ts[f'wide_L{Lb}_m2c'], ('w', Lb)); w4 = pick(ts[f'wide_L{Lb}_m4c'], ('w', Lb))
        Uw = C.Curve(Tw, C.cell_U(w2, w4)); Mw = C.Curve(Tw, np.log(w2.mean(-1))); pred = {}
        for tag, (a, b2) in dict(est=(inv_nu, two_beta_nu), exact=(1., .25)).items():
            pred[tag] = {}
            for L in cfg['eval_sizes']:
                T = np.array(MJ.eval_temps(cfg, tm['Tref'], L)); f = L / Lb; Tp = Tc + (T - Tc) * f ** a
                pred[tag][str(L)] = dict(T=T.tolist(), U4=np.asarray(Uw(Tp)).tolist(), logm2=np.asarray(Mw(Tp) - b2 * math.log(f)).tolist(), T_mapped=Tp.tolist())
        return dict(Tc=Tc, inv_nu=inv_nu, two_beta_nu=two_beta_nu, L0=Lb, pair=[La, Lb], pred=pred)
    res = dict(target=t, Tref=tm['Tref'])
    for v, (La, Lb) in pairs.items():
        pt = one(lambda a, k: a, La, Lb)
        bs = [one(boot_pick(rng), La, Lb) for _ in range(cfg['bootstrap_fss'])]
        pt['boot_sd'] = {k: float(np.nanstd([b[k] for b in bs])) for k in ('Tc', 'inv_nu', 'two_beta_nu')}
        res[v] = pt
    MJ.save_json(out / f'fss_{t}.json', res)


# ------------------------------------------------------------------------------------------------ prediction curves, truth

def job_epred(cfg, out, seed, L):
    root = cfg['root_seed']; c = centre(cfg, out, f'emu{seed}'); T = grid(cfg, 'epred_offsets', L, c)
    make = emu_make(cfg, out, seed, T); ch = cfg['epred_chains'][str(L)]
    sm = make(L, np.repeat(np.arange(len(T)), ch), S.make_gen(root, 'epred', int(seed), L))
    A = cells(cfg, sm, len(T), ch, cfg['len_pred'][str(L)], str(out / f'epred_emu{seed}_L{L}.ckpt')); A['T'] = T
    MJ.save_npz(out / f'epred_emu{seed}_L{L}.npz', **A)
    MJ.save_json(out / f'epred_emu{seed}_L{L}.json', dict(seed=int(seed), L=L, centre=c, T=T.tolist(), chains=ch, mixing=mixing_summary(A, '', cfg)))


def job_cpred(cfg, out, L):
    root = cfg['root_seed']; c = centre(cfg, out, 'classical'); T = grid(cfg, 'cpred_offsets', L, c); ch = cfg['cpred_chains'][str(L)]
    sm = S.IsingSim(L, np.repeat(T, ch), 0., S.make_gen(root, 'cpred', L))
    A = cells(cfg, sm, len(T), ch, cfg['len_pred'][str(L)], str(out / f'cpred_L{L}.ckpt')); A['T'] = T
    MJ.save_npz(out / f'cpred_L{L}.npz', **A)
    MJ.save_json(out / f'cpred_L{L}.json', dict(L=L, centre=c, T=T.tolist(), chains=ch, mixing=mixing_summary(A, '', cfg)))


def job_truth(cfg, out, t, L):
    """Held-out truth of a new target: the main experiment's job (two independent halves, replica = noise floor)."""
    if t not in cfg['new_targets']:
        raise ValueError(f'{t} is an old target; its truth is read from the main run')
    MJ.job_tlarge(cfg, out, t, L)


# ------------------------------------------------------------------------------------------------ analysis

def truth_path(cfg, out, t, L):
    return (out if t in cfg['new_targets'] else main_data(cfg)) / f'tlarge_{t}_L{L}.npz'


def analyse(cfg, out):
    seeds = cfg['seeds_old'] + cfg['seeds_new']; sims = [f'emu{s}' for s in seeds]; targets = list(cfg['targets'])
    Ls = cfg['eval_sizes']; Lmax = cfg['decision_size']; mx = cfg['mixing']; cl_t = cfg['classical_targets']
    expected = [f'cal_{s}_{t}' for s in sims for t in targets] + [f'cal_classical_{t}' for t in cl_t] + [f'fss_{t}' for t in targets] \
        + [f'epred_{s}_L{L}' for s in sims for L in Ls] + [f'cpred_L{L}' for L in Ls] + [f'ecal_{s}' for s in sims] + [f'tsm_{t}' for t in targets]
    missing = [n for n in expected if not (out / f'{n}.json').exists()] + [f'tlarge_{t}_L{L}' for t in targets for L in Ls if not truth_path(cfg, out, t, L).exists()]
    load = lambda n: json.loads((out / f'{n}.json').read_text()) if (out / f'{n}.json').exists() else None
    mixed = lambda r, e: (np.asarray(r) < mx['rhat_max']) & (np.asarray(e) >= mx['ess_min'])
    rows = []

    def truth_of(t, L):
        p = truth_path(cfg, out, t, L)
        if not p.exists():
            return None
        z = np.load(p)
        return dict(T=z['T'], U=C.cell_U(z['truth_m2c'], z['truth_m4c']), M=np.log(z['truth_m2c'].mean(-1)), ok=mixed(z['truth_rhat_m2'], z['truth_ess_m2']),
                    Ur=C.cell_U(z['replica_m2c'], z['replica_m4c']), Mr=np.log(z['replica_m2c'].mean(-1)), okr=mixed(z['replica_rhat_m2'], z['replica_ess_m2']))

    def curve_of(name):
        p = out / f'{name}.npz'
        if not p.exists():
            return None
        z = np.load(p)
        return dict(T=z['T'], U=C.cell_U(z['m2c'], z['m4c']), M=np.log(z['m2c'].mean(-1)), ok=mixed(z['rhat_m2'], z['ess_m2']))

    def add_row(sim, t, L, variant, cells_):
        res = [c for c in cells_ if c['resolved']]
        rows.append(dict(sim=sim, target=t, L=L, variant=variant, n_cells=len(cells_), n_used=len(res), complete=len(res) == len(cells_) and len(res) > 0,
                         E_U=float(np.mean([abs(c['dU']) for c in res])) if res else None, E_m=float(np.mean([abs(c['dm']) for c in res])) if res else None,
                         dU_Tref=next((c['dU'] for c in res if abs(c['x']) < 1e-9), None), dm_Tref=next((c['dm'] for c in res if abs(c['x']) < 1e-9), None), cells=cells_))

    for t in targets:
        for L in Ls:
            tr = truth_of(t, L)
            if tr is None:
                continue
            xs = cfg['x_eval_large'] if L >= cfg['large_from'] else cfg['x_eval']
            # noise floor: independent replica of the truth
            add_row('truth_replica', t, L, 'replica', [dict(x=x, T=float(tr['T'][k]), resolved=bool(tr['ok'][k] and tr['okr'][k]), dU=float(tr['Ur'][k] - tr['U'][k]),
                                                             dm=float(math.exp(tr['Mr'][k] - tr['M'][k]) - 1)) for k, x in enumerate(xs)])
            # emulators and the classical surrogate: interpolate the prediction curve at the locked input temperature
            for sim in sims + ['classical']:
                if sim == 'classical' and t not in cl_t:
                    continue
                cal = load(f'cal_{sim}_{t}'); pc = curve_of(f'epred_{sim}_L{L}' if sim != 'classical' else f'cpred_L{L}')
                if cal is None or pc is None:
                    continue
                T = MJ.eval_temps(cfg, cal['Tref'], L); ix = [int(np.argmin(abs(np.array(cal['T']) - tt))) for tt in T]; Tg = pc['T']
                for v, d in cal['variants'].items():
                    cl = []
                    for k, (x, tt) in enumerate(zip(xs, T)):
                        tin = float(d['T_in'][ix[k]]); c = dict(x=x, T=float(tt), T_in=tin, resolved=False)
                        if not np.isfinite(tin) or tin < Tg[0] or tin > Tg[-1]:
                            c['reason'] = 'outside_grid'
                        else:
                            j = int(np.searchsorted(Tg, tin)); j0, j1 = max(j - 1, 0), min(j, len(Tg) - 1)
                            if not (pc['ok'][j0] and pc['ok'][j1]):
                                c['reason'] = 'prediction_unmixed'
                            elif not tr['ok'][k]:
                                c['reason'] = 'truth_unmixed'
                            else:
                                Up = float(np.interp(tin, Tg, pc['U'])); Mp = float(np.interp(tin, Tg, pc['M'])) + math.log(d['amp'])
                                c.update(resolved=True, dU=Up - float(tr['U'][k]), dm=math.exp(Mp - float(tr['M'][k])) - 1)
                        cl.append(c)
                    add_row(sim, t, L, v, cl)
            # FSS baseline
            f = load(f'fss_{t}')
            if f is not None:
                for v in ('v1', 'v2'):
                    for tag in ('est', 'exact'):
                        p = f[v]['pred'][tag][str(L)]; cl = []
                        for k, x in enumerate(xs):
                            u, m = p['U4'][k], p['logm2'][k]; ok = bool(np.isfinite(u) and np.isfinite(m) and tr['ok'][k])
                            cl.append(dict(x=x, T=float(tr['T'][k]), resolved=ok, dU=float(u - tr['U'][k]) if ok else None, dm=float(math.exp(m - tr['M'][k]) - 1) if ok else None))
                        add_row('fss', t, L, f'fss_{v}_{tag}', cl)
    dec = decide(cfg, rows, sims, targets, Lmax, missing)
    extra = dict(tc_table=tc_table(cfg, out, sims, targets), replication=replication(cfg, rows, sims, targets, Lmax))
    res = dict(config=cfg['name'], verdict=dec['verdict'], missing=missing, decisions=dec, rows=rows, **extra)
    MJ.save_json(out.parent / 'results.json', res)
    return res


def decide(cfg, rows, sims, targets, Lmax, missing):
    """Pre-registered rule. Units = (emulator seed, target); every unit must have complete L = Lmax cells for v1 and v2."""
    units = [(s, t) for s in sims for t in targets]; blind = [u for u in units if u[1] in cfg['new_targets']]; crit = cfg['criteria']
    at = {(r['sim'], r['target'], r['L'], r['variant']): r for r in rows}

    def E(u, v, key):
        r = at.get((u[0], u[1], Lmax, v)); return r[key] if r is not None and r['complete'] else None
    unresolved = [u for u in units if E(u, 'v1', 'E_m') is None or E(u, 'v2', 'E_m') is None]

    def pooled(us, key):
        a = [E(u, 'v2', key) for u in us]; b = [E(u, 'v1', key) for u in us]
        if any(x is None for x in a + b) or not us:
            return None
        return dict(v1=float(np.mean(b)), v2=float(np.mean(a)), ratio=float(np.mean(a) / np.mean(b)) if np.mean(b) > 0 else None, n=len(us))
    out = dict(n_units=len(units), n_blind=len(blind), unresolved=[list(u) for u in unresolved], decision_size=Lmax, halve=crit['halve'])
    for key in ('E_m', 'E_U'):
        out[f'C1_pooled_{key}'] = pooled(units, key); out[f'C1b_blind_{key}'] = pooled(blind, key)
        per_t = {}
        for t in targets:
            p = pooled([u for u in units if u[1] == t], key); per_t[t] = p
        out[f'C2_per_target_{key}'] = per_t
    c1 = out['C1_pooled_E_m']; c1b = out['C1b_blind_E_m']; c2 = out['C2_per_target_E_m']
    out['C1_passed'] = bool(c1 and c1['ratio'] is not None and c1['ratio'] <= crit['halve'])
    out['C1b_passed'] = bool(c1b and c1b['ratio'] is not None and c1b['ratio'] <= crit['halve'])
    out['C2_passed'] = bool(all(p is not None and p['ratio'] is not None and p['ratio'] < 1 for p in c2.values()) and len(c2) == len(targets))
    if missing:
        v = 'INCOMPLETE'
    elif unresolved:
        v = 'UNRESOLVED_UNITS'
    elif out['C1_passed'] and out['C1b_passed'] and out['C2_passed']:
        v = 'PRECISION_CONFIRMED'
    elif out['C1_passed']:
        v = 'PARTIAL'
    else:
        v = 'NOT_CONFIRMED'
    out['verdict'] = v
    # reference: every variant, every size, pooled over the units that resolved it (denominator reported)
    ref = {}
    for v_ in sorted({r['variant'] for r in rows}):
        for L in cfg['eval_sizes']:
            rr = [r for r in rows if r['variant'] == v_ and r['L'] == L and r['complete'] and r['sim'] != 'classical']
            if rr:
                ref[f'{v_}_L{L}'] = dict(n=len(rr), E_U=float(np.mean([r['E_U'] for r in rr])), E_m=float(np.mean([r['E_m'] for r in rr])),
                                         dU_Tref=float(np.mean([r['dU_Tref'] for r in rr if r['dU_Tref'] is not None])) if any(r['dU_Tref'] is not None for r in rr) else None,
                                         dm_Tref=float(np.mean([r['dm_Tref'] for r in rr if r['dm_Tref'] is not None])) if any(r['dm_Tref'] is not None for r in rr) else None)
    out['reference'] = ref
    # error growth of v2 with size (ratio of pooled E_m per doubling); v1 for comparison
    g = {}
    for v_ in ('v1', 'v2'):
        e = [ref.get(f'{v_}_L{L}', {}).get('E_m') for L in cfg['eval_sizes']]
        g[v_] = dict(E_m=e, ratios=[(b / a) if (a and b and a > 0) else None for a, b in zip(e[:-1], e[1:])])
    out['error_growth'] = g
    return out


def tc_table(cfg, out, sims, targets):
    tab = dict(targets={}, emulators={})
    for t in targets:
        f = out / f'cal_{sims[0]}_{t}.json'
        if f.exists():
            c = json.loads(f.read_text()); d = dict(Tref=c['Tref'], tc=c['tc'], tc_boot_sd=c['tc_boot_sd'])
            if cfg['targets'][t] == 0.:
                d['error_pct'] = {k: 100 * (v / S.TC_NN - 1) for k, v in c['tc'].items() if k != 'Texact'}
            tab['targets'][t] = d
    for s in sims:
        f = out / f'ecal_{s}.json'
        if f.exists():
            e = json.loads(f.read_text()); tab['emulators'][s] = dict(Tce=e['Tce'], boot_sd=e['boot_sd'], crossings_new=e['crossings_new'], crossings_old=e['crossings_old'])
    return tab


def replication(cfg, rows, sims, targets, Lmax):
    """v1 here (interpolated prediction curves, re-simulated small-size truth) against the main run's cal_RG (direct rollouts)."""
    p = main_data(cfg).parent / 'results.json'
    if not p.exists():
        return dict(available=False)
    main_rows = json.loads(p.read_text())['rows']; comp = []
    for r in rows:
        if r['variant'] != 'v1' or r['L'] != Lmax or r['sim'] not in sims or not r['complete']:
            continue
        m = [x for x in main_rows if x['method'] == 'cal_RG' and x['sim'] == r['sim'] and x['target'] == r['target'] and x['L'] == Lmax]
        if m and m[0].get('E_m') is not None:
            comp.append(dict(sim=r['sim'], target=r['target'], E_m_here=r['E_m'], E_m_main=m[0]['E_m'], E_U_here=r['E_U'], E_U_main=m[0]['E_U']))
    if not comp:
        return dict(available=False)
    return dict(available=True, n=len(comp), mean_abs_diff_E_m=float(np.mean([abs(c['E_m_here'] - c['E_m_main']) for c in comp])),
                mean_abs_diff_E_U=float(np.mean([abs(c['E_U_here'] - c['E_U_main']) for c in comp])), rows=comp)


# ------------------------------------------------------------------------------------------------ dispatch

def dispatch(cfg, out, name):
    p = name.split('_')
    if p[0] == 'mtrain': return job_mtrain(cfg, out, int(p[1][1:]))
    if p[0] == 'mcurves': return job_mcurves(cfg, out, int(p[1][3:]))
    if p[0] == 'tsm': return job_tsm(cfg, out, p[1])
    if p[0] == 'ecurve': return job_ecurve(cfg, out, int(p[1][3:]), int(p[2][1:]))
    if p[0] == 'ecal': return job_ecal(cfg, out, int(p[1][3:]))
    if p[0] == 'cal': return job_cal(cfg, out, p[1], p[2])
    if p[0] == 'fss': return job_fss(cfg, out, p[1])
    if p[0] == 'epred': return job_epred(cfg, out, int(p[1][3:]), int(p[2][1:]))
    if p[0] == 'cpred': return job_cpred(cfg, out, int(p[1][1:]))
    if p[0] == 'truth': return job_truth(cfg, out, p[1], int(p[2][1:]))
    if p[0] == 'analysis': return analyse(cfg, out)
    raise ValueError(name)


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); name = sys.argv[3]
    t0 = time.time()
    try:
        dispatch(cfg, out, name)
    except Exception:
        import traceback
        traceback.print_exc(); sys.exit(1)
    print(f'JOB_OK {name} {time.time() - t0:.1f}s', flush=True)
