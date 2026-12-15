"""Job implementations for the P3 main experiment. Each job is idempotent: it writes <out>/<job>.npz (+.json)
atomically and can be re-run or resumed. See PREREGISTRATION.md for what each stage is allowed to use."""
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
import sim as S
import calib as C


def lens(cfg, d):
    """Scale run lengths (smoke uses a small factor); lengths are given in sweeps."""
    f = cfg.get('scale', 1.0)
    return {k: (max(int(v * f), 8) if k in ('burn', 'nrec') else v) for k, v in d.items()}


def save_npz(path, **arrays):
    tmp = str(path) + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = str(path) + '.tmp'
    Path(tmp).write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def pack(summ, prefix, out):
    for k, v in summ.items():
        out[prefix + k] = np.asarray(v)


def run_group(sim, groups, chains, L, cfg, ckpt):
    """Run `groups` cells of `chains` chains each; returns summaries per group and the raw series."""
    u = sim.unit_sweeps
    m = S.run_chains(sim, groups * chains, L['burn'] // u, L['nrec'], max(L['stride'] // u, 1), ckpt, group=chains)
    return [S.summarize(m[:, g * chains:(g + 1) * chains]) for g in range(groups)], m


def stack(summs):
    return {k: np.stack([np.asarray(s[k]) for s in summs]) for k in summs[0]}


# ------------------------------------------------------------------------------------------------ training

def job_train(cfg, out, seed):
    root = cfg['root_seed']
    torch.manual_seed(S.stream_seed(root, 'train_init', seed))
    gen = S.make_gen(root, 'train_data', seed)
    net = S.Emu().to(S.DEV)
    iters = max(int(cfg['train_iters'] * cfg.get('scale', 1.0)), 50)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    Tg = np.r_[np.linspace(1.6, 3.6, 21), S.TC_NN]
    T = np.repeat(Tg, cfg['ch'].get('train', 255))
    sm = S.IsingSim(16, T, 0., gen); Tt = torch.as_tensor(T, dtype=torch.float32, device=S.DEV)
    s = sm.init(len(T))
    for _ in range(3000 if cfg.get('scale', 1.0) >= 1 else 200):
        s = sm.step(s)
    curve = []
    for it in range(iters):
        y = S.coarse(s)
        for _ in range(S.TAU):
            s = sm.step(s)
        tgt = (S.coarse(s) * 2 + 2).long()
        loss = torch.nn.functional.cross_entropy(net(y, Tt), tgt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for _ in range(3):
            s = sm.step(s)
        if it % 500 == 0 or it == iters - 1:
            curve.append([it, float(loss.detach())])
    net.eval()
    # held-out one-step NLL at the true NN critical temperature as a function of an input-temperature shift
    deltas = np.linspace(-.1, .5, 31); gen2 = S.make_gen(root, 'train_heldout', seed)
    B = 2046; sm2 = S.IsingSim(16, np.full(B, S.TC_NN), 0., gen2); s2 = sm2.init(B); acc = np.zeros(len(deltas))
    Tc = torch.full((B,), S.TC_NN, device=S.DEV)
    with torch.no_grad():
        for _ in range(1000 if cfg.get('scale', 1.0) >= 1 else 50):
            s2 = sm2.step(s2)
        reps = 40
        for _ in range(reps):
            y = S.coarse(s2)
            for _ in range(S.TAU):
                s2 = sm2.step(s2)
            tgt = (S.coarse(s2) * 2 + 2).long()
            for i, d in enumerate(deltas):
                acc[i] += float(torch.nn.functional.cross_entropy(net(y, Tc + d), tgt))
            for _ in range(10):
                s2 = sm2.step(s2)
    tmp = str(out / f'train_s{seed}.pt.tmp'); torch.save(net.state_dict(), tmp); os.replace(tmp, out / f'train_s{seed}.pt')
    save_json(out / f'train_s{seed}.json', dict(seed=seed, iters=iters, curve=curve, nll_delta=deltas.tolist(), nll=(acc / reps).tolist()))


def load_net(out, seed):
    net = S.Emu().to(S.DEV); net.load_state_dict(torch.load(out / f'train_s{seed}.pt', map_location=S.DEV)); return net.eval()


# ------------------------------------------------------------------------------------------------ target, small sizes

def job_tsmall(cfg, out, target):
    """Everything the calibration and the FSS baseline may know about the target: sizes <= L0 only."""
    root = cfg['root_seed']; J2 = cfg['targets'][target]; name = f'tsmall_{target}'; A = {}; meta = dict(target=target, J2=J2)
    L0 = cfg['L0']; sizes = [L0 // 2, L0]

    def cells(tag, L, Ts, chains, ln):
        gen = S.make_gen(root, 'tsmall', target, tag, L)
        sm = S.IsingSim(L, np.repeat(Ts, chains), J2, gen)
        summ, _ = run_group(sm, len(Ts), chains, lens(cfg, ln), cfg, str(out / f'{name}_{tag}_L{L}.ckpt'))
        return stack(summ)
    # (i) coarse scan for the crossing of the two small sizes
    Tscan = np.round(np.arange(*cfg['scan_range']), 4)
    sc = {L: cells('scan', L, Tscan, cfg['ch']['scan'], cfg['len_scan']) for L in sizes}
    # centre of the fine grid: where the L0 Binder curve passes 0.61 (monotone, hence robust to scan noise).
    # This only places the grid; the critical temperature itself is estimated from the fine-grid crossing below.
    c0 = float(C.Curve(Tscan, C.cell_U(sc[L0]['m2c'], sc[L0]['m4c'])).inv(.61))
    meta['scan_centre'] = c0
    # (ii) fine grid around it, both sizes, many chains -> Tc_est
    Tf = c0 * (1 + np.arange(-.035, .03501, .005))
    for L in sizes:
        pack(cells('fine', L, Tf, cfg['ch']['fine'], cfg['len_small']), f'fine_L{L}_', A)
    Tc_est = C.crossing(Tf, C.cell_U(A[f'fine_L{sizes[0]}_m2c'], A[f'fine_L{sizes[0]}_m4c']), C.cell_U(A[f'fine_L{sizes[1]}_m2c'], A[f'fine_L{sizes[1]}_m4c']))
    meta.update(Tc_est=Tc_est, Tref=Tc_est, T_fine=Tf.tolist())
    # (iii) autocorrelation time at Tref, both sizes (time-scale factor and dynamic exponent of the FSS baseline)
    for L in sizes:
        pack(cells('tau', L, np.array([Tc_est]), cfg['ch']['tau'], cfg['len_tau']), f'tau_L{L}_', A)
    # (iv) wide grid at L0 for the FSS-collapse baseline
    Tw = Tc_est * (1 + np.arange(-.24, .2401, .01))
    pack(cells('wide', L0, Tw, cfg['ch']['wide'], cfg['len_small']), f'wide_L{L0}_', A)
    meta['T_wide'] = Tw.tolist()
    A['T_fine'] = Tf; A['T_wide'] = Tw; A['T_scan'] = Tscan
    for L in sizes:
        A[f'scan_L{L}_m2c'] = sc[L]['m2c']; A[f'scan_L{L}_m4c'] = sc[L]['m4c']
    save_npz(out / f'{name}.npz', **A); save_json(out / f'{name}.json', meta)


# ------------------------------------------------------------------------------------------------ simulator's own curves

def sim_factory(cfg, out, sim_id, T_list, tag):
    """Returns (make(l_or_L, tidx_array, gen) -> sim, side_of(size)) for 'emu<seed>' or 'classical'.
    `size` is always the physical (fine) linear size L; the emulator lives on L/2."""
    if sim_id == 'classical':
        return (lambda L, tix, gen: S.IsingSim(L, np.asarray(T_list)[tix], 0., gen)), None
    net = load_net(out, int(sim_id[3:])); tab = S.Table(net, T_list)
    return (lambda L, tix, gen: S.EmuSim(tab, L // 2, tix, gen)), tab


def job_curves(cfg, out, sim_id):
    root = cfg['root_seed']; name = f'curves_{sim_id}'; A = {}; meta = dict(sim=sim_id); L0 = cfg['L0']
    g = cfg['grids'][('classical' if sim_id == 'classical' else 'emu')]
    Tw = np.round(np.arange(*g['wide']), 5)

    def cells(make, tag, L, nT, chains, ln):
        gen = S.make_gen(root, 'curves', sim_id, tag, L)
        sm = make(L, np.repeat(np.arange(nT), chains), gen)
        summ, _ = run_group(sm, nT, chains, lens(cfg, ln), cfg, str(out / f'{name}_{tag}_L{L}.ckpt'))
        return stack(summ)
    make, _ = sim_factory(cfg, out, sim_id, Tw, 'wide')
    for L in (L0 // 2, L0):
        pack(cells(make, 'wide', L, len(Tw), cfg['ch']['wide'], cfg['len_small']), f'wide_L{L}_', A)
    Uw = C.Curve(Tw, C.cell_U(A[f'wide_L{L0}_m2c'], A[f'wide_L{L0}_m4c']))
    c0 = float(Uw.inv(.60))
    Tn = np.round(c0 + np.arange(*g['narrow_offsets']), 5)
    del make; torch.cuda.empty_cache()
    make, _ = sim_factory(cfg, out, sim_id, Tn, 'narrow')
    for L, chains in zip(cfg['curve_sizes'], cfg['curve_chains']):
        pack(cells(make, 'narrow', L, len(Tn), chains, cfg['len_curves'][str(L)]), f'narrow_L{L}_', A)
    Un = {L: C.cell_U(A[f'narrow_L{L}_m2c'], A[f'narrow_L{L}_m4c']) for L in cfg['curve_sizes']}
    cs = cfg['curve_sizes']; cross = [C.crossing(Tn, Un[a], Un[b]) for a, b in zip(cs[:-1], cs[1:])]
    Tce = float(C.extrapolate_crossings(cross))
    meta.update(c0=c0, crossings=cross, Tc_sim=Tce, T_wide=Tw.tolist(), T_narrow=Tn.tolist())
    del make; torch.cuda.empty_cache()
    make, _ = sim_factory(cfg, out, sim_id, [Tce], 'tau')
    pack(cells(make, 'tau', L0, 1, cfg['ch']['tau'], cfg['len_tau']), f'tau_L{L0}_', A)
    A['T_wide'] = Tw; A['T_narrow'] = Tn
    save_npz(out / f'{name}.npz', **A); save_json(out / f'{name}.json', meta)


# ------------------------------------------------------------------------------------------------ calibration (CPU)

def eval_temps(cfg, Tref, L):
    xs = cfg['x_eval_large'] if L >= cfg['large_from'] else cfg['x_eval']
    return [Tref * (1 + x) for x in xs]


def job_calib(cfg, out, sim_id, target):
    """Maps target temperature -> simulator input temperature for every variant, with chain-bootstrap uncertainty.
    Uses ONLY tsmall_<target> (sizes <= L0) and the simulator's own curves."""
    name = f'calib_{sim_id}_{target}'; L0 = cfg['L0']; Ls = L0 // 2
    ts = np.load(out / f'tsmall_{target}.npz'); tm = json.loads((out / f'tsmall_{target}.json').read_text())
    cv = np.load(out / f'curves_{sim_id}.npz'); cm = json.loads((out / f'curves_{sim_id}.json').read_text())
    Tf, Tw, Tn = ts['T_fine'], cv['T_wide'], cv['T_narrow']; cs = cfg['curve_sizes']
    rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'calib_boot', sim_id, target))
    NB = cfg['bootstrap']; is_nn = (cfg['targets'][target] == 0.)
    Tall = sorted(set(sum([eval_temps(cfg, tm['Tref'], L) for L in cfg['eval_sizes']], [])))
    emu = sim_id != 'classical'

    def compute(pick_t, pick_w, pick_n, Tref):
        """pick_*: functions (array[..., chains]) -> resampled array. Returns dict of calibration quantities."""
        tU = {L: C.Curve(Tf, C.cell_U(pick_t(ts[f'fine_L{L}_m2c'], L), pick_t(ts[f'fine_L{L}_m4c'], L))) for L in (Ls, L0)}
        tM = {L: C.Curve(Tf, np.log(pick_t(ts[f'fine_L{L}_m2c'], L).mean(-1))) for L in (Ls, L0)}
        Tc_est = C.crossing(Tf, tU[Ls].raw, tU[L0].raw)
        wU = {L: C.Curve(Tw, C.cell_U(pick_w(cv[f'wide_L{L}_m2c'], L), pick_w(cv[f'wide_L{L}_m4c'], L))) for L in (Ls, L0)}
        wM = {L: C.Curve(Tw, np.log(pick_w(cv[f'wide_L{L}_m2c'], L).mean(-1))) for L in (Ls, L0)}
        nU = {L: C.cell_U(pick_n(cv[f'narrow_L{L}_m2c'], L), pick_n(cv[f'narrow_L{L}_m4c'], L)) for L in cs}
        cross = [C.crossing(Tn, nU[a], nU[b]) for a, b in zip(cs[:-1], cs[1:])]
        Tce = C.extrapolate_crossings(cross)
        T = np.array(Tall); r = dict(Tc_est=Tc_est, Tc_sim=Tce, crossings=cross)
        Ut = tU[L0](T); Mt = tM[L0](T)
        # single-size invariant matching
        tin = wU[L0].inv(Ut); r['cal_U4'] = dict(T_in=tin, amp=np.exp(Mt - wM[L0](tin)))
        # critical-point alignment (proposed)
        for key, tc in [('cal_RG', Tc_est)] + ([('cal_RG_exactTc', S.TC_NN)] if is_nn else []):
            tin = wU[L0].inv(wU[L0](Tce) + Ut - tU[L0](tc))
            r[key] = dict(T_in=tin, amp=np.full(len(T), np.exp(tM[L0](tc) - wM[L0](Tce))))
        # small-size multi-size affine matching
        r['_affine_inputs'] = (wU, wM, {L: tU[L](T) for L in (Ls, L0)}, {L: tM[L](T) for L in (Ls, L0)}, T - Tref)
        r['_nU'] = nU; r['_nM'] = {L: np.log(pick_n(cv[f'narrow_L{L}_m2c'], L).mean(-1)) for L in cs}
        return r
    ident = lambda a, L: a
    pt = compute(ident, ident, ident, tm['Tref'])
    # bootstrap
    boots = []
    for b in range(NB):
        def mk(arrs_key):
            cache = {}

            def pick(a, L):
                k = (arrs_key, L, a.shape)
                if k not in cache:
                    cache[k] = np.stack([C.boot_idx(a.shape[-1], 1, rng)[0] for _ in range(a.shape[0])])
                return np.take_along_axis(a, cache[k], axis=-1)
            return pick
        boots.append(compute(mk('t'), mk('w'), mk('n'), tm['Tref']))
    T = np.array(Tall); res = dict(sim=sim_id, target=target, Tref=tm['Tref'], T=Tall, variants={}, Tc_est=pt['Tc_est'], Tc_sim=pt['Tc_sim'],
                                   crossings=pt['crossings'], Tc_est_boot_sd=float(np.nanstd([x['Tc_est'] for x in boots])),
                                   Tc_sim_boot_sd=float(np.nanstd([x['Tc_sim'] for x in boots])))
    # affine: standard errors from the bootstrap of the truth small-size values
    wU, wM, tUv, tMv, dT = pt['_affine_inputs']
    seU = {L: np.nanstd([x['_affine_inputs'][2][L] for x in boots], 0) for L in (Ls, L0)}
    seM = {L: np.nanstd([x['_affine_inputs'][3][L] for x in boots], 0) for L in (Ls, L0)}
    bnd = cfg['affine_bounds'][('emu' if emu else 'classical')]
    af = C.fit_affine(wU, wM, tUv, tMv, seU, seM, dT, bnd)
    afb = [C.fit_affine(x['_affine_inputs'][0], x['_affine_inputs'][1], x['_affine_inputs'][2], x['_affine_inputs'][3], seU, seM, dT, bnd) for x in boots[:cfg['bootstrap_affine']]]
    pt['cal_affine'] = dict(T_in=af['a0'] + af['slope'] * dT, amp=np.full(len(T), math.exp(2 * af['loga'])))
    res['affine_fit'] = dict(af, boot_boundary_frac=float(np.mean([x['boundary'] for x in afb])), boot_slope_sd=float(np.std([x['slope'] for x in afb])))
    if is_nn and emu:
        pt['uncal'] = dict(T_in=T.copy(), amp=np.ones(len(T)))
    # time-scale factor (proposed variant only): sweeps of target per sweep-equivalent of the simulator at criticality
    tau_t = float(ts[f'tau_L{L0}_tau_m']) * cfg['len_tau']['stride']; tau_s = float(cv[f'tau_L{L0}_tau_m']) * cfg['len_tau']['stride']
    res['time_factor'] = tau_t / tau_s; res['tau_target_L0_sweeps'] = tau_t; res['tau_sim_L0_sweeps'] = tau_s
    res['tau_closed'] = bool(ts[f'tau_L{L0}_tau_m_closed']) and bool(cv[f'tau_L{L0}_tau_m_closed'])
    for v in ['uncal', 'cal_U4', 'cal_affine', 'cal_RG', 'cal_RG_exactTc']:
        if v not in pt:
            continue
        d = dict(T_in=np.asarray(pt[v]['T_in']).tolist(), amp=np.asarray(pt[v]['amp']).tolist())
        if v in boots[0]:
            tb = np.array([x[v]['T_in'] for x in boots]); ab = np.array([x[v]['amp'] for x in boots])
            d.update(T_in_boot_sd=np.nanstd(tb, 0).tolist(), amp_boot_sd=np.nanstd(ab, 0).tolist())
            # delta-method style predictive band from the simulator's own curves at each evaluation size
            band = {}
            for L in cfg['eval_sizes']:
                if L not in cs:
                    continue
                U = np.array([C.Curve(Tn, x['_nU'][L])(x[v]['T_in']) for x in boots])
                M = np.array([C.Curve(Tn, x['_nM'][L])(x[v]['T_in']) + np.log(x[v]['amp']) for x in boots])
                band[str(L)] = dict(U4_q05=np.nanquantile(U, .05, 0).tolist(), U4_q95=np.nanquantile(U, .95, 0).tolist(),
                                    logm2_q05=np.nanquantile(M, .05, 0).tolist(), logm2_q95=np.nanquantile(M, .95, 0).tolist(),
                                    frac_outside_grid=np.mean(np.isnan(U), 0).tolist())
            d['band'] = band
        res['variants'][v] = d
    save_json(out / f'{name}.json', res)


def job_fss(cfg, out, target):
    """Classical baseline without any simulator of the large system: finite-size-scaling collapse of the L0 data."""
    name = f'fss_{target}'; L0 = cfg['L0']; Ls = L0 // 2
    ts = np.load(out / f'tsmall_{target}.npz'); tm = json.loads((out / f'tsmall_{target}.json').read_text())
    Tf, Tw = ts['T_fine'], ts['T_wide']; rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'fss_boot', target))

    def compute(pick):
        m2 = {L: pick(ts[f'fine_L{L}_m2c'], ('f', L)) for L in (Ls, L0)}; m4 = {L: pick(ts[f'fine_L{L}_m4c'], ('f', L)) for L in (Ls, L0)}
        U = {L: C.Curve(Tf, C.cell_U(m2[L], m4[L])) for L in (Ls, L0)}
        Tc = C.crossing(Tf, U[Ls].raw, U[L0].raw)
        h = Tf[1] - Tf[0]
        inv_nu = math.log2(max(U[L0].slope(Tc, 2 * h) / U[Ls].slope(Tc, 2 * h), 1e-6))
        M = {L: C.Curve(Tf, np.log(m2[L].mean(-1))) for L in (Ls, L0)}
        two_beta_nu = -(float(M[L0](Tc)) - float(M[Ls](Tc))) / math.log(2)
        z = math.log2(float(ts[f'tau_L{L0}_tau_m']) / float(ts[f'tau_L{Ls}_tau_m']))
        w2 = pick(ts[f'wide_L{L0}_m2c'], ('w', L0)); w4 = pick(ts[f'wide_L{L0}_m4c'], ('w', L0))
        Uw = C.Curve(Tw, C.cell_U(w2, w4)); Mw = C.Curve(Tw, np.log(w2.mean(-1)))
        out_ = {}
        for tag, (a, b2, zz) in dict(est=(inv_nu, two_beta_nu, z), exact=(1., .25, 2.1667)).items():
            pr = {}
            for L in cfg['eval_sizes']:
                T = np.array(eval_temps(cfg, tm['Tref'], L)); f = L / L0
                Tp = Tc + (T - Tc) * f ** a
                pr[str(L)] = dict(U4=Uw(Tp), logm2=Mw(Tp) - b2 * math.log(f), T_mapped=Tp, tau_sweeps_at_Tref=float(ts[f'tau_L{L0}_tau_m']) * cfg['len_tau']['stride'] * f ** zz)
            out_[tag] = pr
        return dict(Tc=Tc, inv_nu=inv_nu, two_beta_nu=two_beta_nu, z=z, pred=out_)
    pt = compute(lambda a, k: a)
    boots = []
    for b in range(cfg['bootstrap']):
        cache = {}

        def pick(a, k):
            kk = (k, a.shape)
            if kk not in cache:
                cache[kk] = np.stack([C.boot_idx(a.shape[-1], 1, rng)[0] for _ in range(a.shape[0])])
            return np.take_along_axis(a, cache[kk], axis=-1)
        boots.append(compute(pick))
    res = dict(target=target, Tc=pt['Tc'], inv_nu=pt['inv_nu'], two_beta_nu=pt['two_beta_nu'], z=pt['z'], pred={})
    # |m| quantile prediction: rescale the L0 quantile function at the mapped temperature
    absq = ts[f'wide_L{L0}_absq']
    for tag in ('est', 'exact'):
        res['pred'][tag] = {}
        for L in cfg['eval_sizes']:
            p = pt['pred'][tag][str(L)]; f = L / L0; b2 = pt['two_beta_nu'] if tag == 'est' else .25
            Tp = np.asarray(p['T_mapped']); q = np.stack([np.interp(Tp, Tw, absq[:, j]) for j in range(absq.shape[1])], 1) * f ** (-b2 / 2)
            inside = (Tp >= Tw[0]) & (Tp <= Tw[-1])
            res['pred'][tag][str(L)] = dict(U4=np.asarray(p['U4']).tolist(), logm2=np.asarray(p['logm2']).tolist(), T_mapped=Tp.tolist(),
                                            absq=q.tolist(), inside_grid=inside.tolist(), tau_sweeps_at_Tref=p['tau_sweeps_at_Tref'],
                                            U4_sd=np.nanstd([x['pred'][tag][str(L)]['U4'] for x in boots], 0).tolist(),
                                            logm2_sd=np.nanstd([x['pred'][tag][str(L)]['logm2'] for x in boots], 0).tolist())
    res['boot_sd'] = dict(Tc=float(np.nanstd([x['Tc'] for x in boots])), inv_nu=float(np.nanstd([x['inv_nu'] for x in boots])),
                          two_beta_nu=float(np.nanstd([x['two_beta_nu'] for x in boots])))
    save_json(out / f'{name}.json', res)


# ------------------------------------------------------------------------------------------------ large sizes

def job_tlarge(cfg, out, target, L):
    """Held-out truth. The orchestrator starts this only after every calibration for the target is locked."""
    name = f'tlarge_{target}_L{L}'; tm = json.loads((out / f'tsmall_{target}.json').read_text())
    T = eval_temps(cfg, tm['Tref'], L); ch = cfg['eval_chains'][str(L)]; J2 = cfg['targets'][target]
    gen = S.make_gen(cfg['root_seed'], 'tlarge', target, L)
    sm = S.IsingSim(L, np.repeat(T, 2 * ch), J2, gen)   # two independent halves: truth and its replica (noise floor)
    ln = lens(cfg, cfg['len_eval'][str(L)])
    m = S.run_chains(sm, len(T) * 2 * ch, ln['burn'], ln['nrec'], ln['stride'], str(out / f'{name}.ckpt'), group=ch)
    A = dict(T=np.array(T), stride_sweeps=ln['stride'])
    for half, tag in ((0, 'truth'), (1, 'replica')):
        ss = [S.summarize(m[:, i * 2 * ch + half * ch: i * 2 * ch + (half + 1) * ch]) for i in range(len(T))]
        pack(stack(ss), tag + '_', A)
    save_npz(out / f'raw_{name}.npz', m=m.astype(np.float16))
    save_npz(out / f'{name}.npz', **A)


def job_eval(cfg, out, sim_id, target, L):
    name = f'eval_{sim_id}_{target}_L{L}'; cal = json.loads((out / f'calib_{sim_id}_{target}.json').read_text())
    T = eval_temps(cfg, cal['Tref'], L); ix = [int(np.argmin(abs(np.array(cal['T']) - t))) for t in T]
    variants = [v for v in cfg['variant_order'] if v in cal['variants'] and (L < cfg['large_from'] or v != 'uncal')]
    Tin = np.array([[cal['variants'][v]['T_in'][i] for i in ix] for v in variants]); amp = np.array([[cal['variants'][v]['amp'][i] for i in ix] for v in variants])
    ok = np.isfinite(Tin)
    flat = np.where(ok, Tin, cal['Tc_sim']).ravel()
    make, _ = sim_factory(cfg, out, sim_id, flat, 'eval')
    ch = cfg['eval_chains'][str(L)]; gen = S.make_gen(cfg['root_seed'], 'eval', sim_id, target, L)
    sm = make(L, np.repeat(np.arange(len(flat)), ch), gen)
    summ, m = run_group(sm, len(flat), ch, lens(cfg, cfg['len_eval'][str(L)]), cfg, str(out / f'{name}.ckpt'))
    A = dict(T=np.array(T), T_in=Tin, amp=amp, valid=ok, stride_sweeps=max(cfg['len_eval'][str(L)]['stride'] // sm.unit_sweeps, 1) * sm.unit_sweeps)
    for k, v in stack(summ).items():
        A[k] = v.reshape((len(variants), len(T)) + v.shape[1:])
    save_npz(out / f'raw_{name}.npz', m=m.astype(np.float16))
    save_npz(out / f'{name}.npz', **A)
    save_json(out / f'{name}.json', dict(variants=variants, sim=sim_id, target=target, L=L))
