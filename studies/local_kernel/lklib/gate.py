"""Small-system adequacy gate (PLAN.md section 5). Contract data only: the VALIDATION chains of the frozen chain split
(h2hlib.kernels.chain_split, the emulators' split). Nothing at the target sizes, no truth.

  V_eq   = h2hlib.kernels.rollout_val_score (frozen; the main method's selection criterion): per contract size L = 16, 24,
           E_U4 = RMS_T (U4_roll - U4_val), E_m2 = mean_T |m2_roll / m2_val - 1| over all wide + fine temperatures;
           V_eq = mean_L (E_U4 + E_m2).
  E_q(L) = mean over the quench record times t (cfg) of |log <m^2>_roll(t) - log <m^2>_val(t)|; rollout = frozen
           h2hlib.rollout.quench_curve (start = coarse of random micro spins), validation = quench validation chains.
  E_tau(L) = mean over the fine-grid temperatures (contract T_fine) at which BOTH estimates are closed of
           |log(tau_roll / tau_val)|, tau = h2hlib.stats.tau_int of the m^2 series (record unit = one frame = TAU sweeps),
           same series length for rollout and validation. Wherever the VALIDATION estimate is closed the rollout
           estimate must be closed too: an unclosed rollout tau at such a temperature fails the E_tau component
           (audit r1 S1). Temperatures where the validation estimate is unclosed are not scored (counted).
  Noise floors: half-split of the validation chains (stratified by temperature for eq/tau; n_halfsplit random splits,
  mean), times the chain-count correction sqrt((r / B_roll + 1 / B_val) / (4 / B_val)) of dxi.floor_of, with
  r = n_val_frames / n_roll_records for time averages (1 otherwise).
  Gate (per L in {16, 24}): E_U4 <= max(0.02, 2 floor), E_m2 <= max(0.05, 2 floor), E_q <= max(0.10, 2 floor),
  E_tau <= max(log 1.2, 2 floor) and no unclosed rollout tau at a closed validation tau, every value finite.
  `passed` here uses ALL components; lk.py select applies the reference rule (PLAN section 5: a component that a frozen
  C4r5 reference checkpoint fails is reported but not used as a pass criterion). Report-only extras: block-state histogram (total variation) and
  coarse energy at the fine-grid temperatures.
"""
import math

import numpy as np
import torch

from . import frozen  # noqa: F401
from h2hlib.kernels import rollout_val_score  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run, quench_curve  # noqa: E402
from h2hlib.sim import DEV, TAU, coarse_energy, gen  # noqa: E402
from h2hlib.stats import tau_int  # noqa: E402

DEFAULT = dict(E_U4=.02, E_m2=.05, E_q=.10, E_tau=math.log(1.2), floor_mult=2., n_halfsplit=50, quench_chains=1024,
               tau_chains=96, tau_burn=2000, tau_nrec=2000, split_seed=20261126)


def corr(r, Broll, Bval):
    return math.sqrt((r / Broll + 1 / Bval) / (4 / Bval))


def mags(fr):
    return ((fr.float() - 2) / 2).mean((2, 3)).numpy().astype(np.float64)       # [nf, B]


def _u4m2(m, idx_by_T):
    m2 = np.array([(m[:, i] ** 2).mean() for i in idx_by_T]); m4 = np.array([(m[:, i] ** 4).mean() for i in idx_by_T])
    return 1 - m4 / (3 * m2 ** 2), m2


def eq_floor(fr, T, nsplit, seed, Broll, r):
    Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7)); m = mags(fr); rs = np.random.RandomState(seed); eu, em = [], []
    groups = [np.flatnonzero(np.isclose(Tn, t)) for t in grid]
    for _ in range(nsplit):
        A, B = [], []
        for gi in groups:
            p = rs.permutation(gi); h = len(p) // 2; A.append(p[:h]); B.append(p[h:2 * h])
        ua, ma = _u4m2(m, A); ub, mb = _u4m2(m, B)
        eu.append(np.sqrt(np.mean((ua - ub) ** 2))); em.append(np.mean(np.abs(ma / mb - 1)))
    Bv = np.mean([len(gi) for gi in groups]); c = corr(r, Broll, Bv)
    return dict(E_U4_half=float(np.mean(eu)), E_m2_half=float(np.mean(em)), corr=c, E_U4=float(np.mean(eu)) * c, E_m2=float(np.mean(em)) * c,
                B_val_per_T=float(Bv), B_roll_per_T=Broll, len_ratio=r)


def lm2(m):
    return np.log((m ** 2).mean(1))


def quench_gate(model, fr_val, L, Tq, t_list, chains, nsplit, seed, tag):
    ks = np.asarray(t_list, int) // TAU
    if ks.max() >= fr_val.shape[0]:
        raise ValueError('quench record time beyond the contract quench length')
    mv = mags(fr_val[torch.as_tensor(ks)])                                          # frame index = t / TAU
    roll = quench_curve('emu', model, L, Tq, chains, t_list, tag, label='lkgate_quench')
    e = float(np.mean(np.abs(lm2(roll['m'].astype(np.float64)) - lm2(mv))))
    rs = np.random.RandomState(seed); Bv = mv.shape[1]; h = []
    for _ in range(nsplit):
        p = rs.permutation(Bv); h.append(np.mean(np.abs(lm2(mv[:, p[:Bv // 2]]) - lm2(mv[:, p[Bv // 2:2 * (Bv // 2)]]))))
    c = corr(1., chains, Bv)
    return dict(E_q=e, floor=float(np.mean(h)) * c, E_q_half=float(np.mean(h)), corr=c, B_val=int(Bv), B_roll=int(chains),
                logm2_roll=lm2(roll['m'].astype(np.float64)).tolist(), logm2_val=lm2(mv).tolist(), t=list(map(int, t_list)))


@torch.no_grad()
def rollout_series(model, L, Ts, chains, burn, nrec, label):
    """m [nrec, len(Ts) * chains] (temperature-major), block-state histogram [len(Ts), 5] and coarse energy [len(Ts)]
    after `burn` kernel steps from kernel_init_eq (the frozen eq start)."""
    g = gen(*label); T = np.repeat(np.asarray(Ts, float), chains); B = len(T); l = L // 2
    Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); M = torch.zeros(nrec, B, device=DEV)
    H = torch.zeros(B, 5, device=DEV, dtype=torch.float64); EC = torch.zeros(B, device=DEV, dtype=torch.float64)

    def obs(k, y):
        if k >= burn:
            M[k - burn] = y.mean((1, 2)); idx = (y * 2 + 2).round().long().view(B, -1)
            H.add_(torch.nn.functional.one_hot(idx, 5).sum(1).double()); EC.add_(coarse_energy(y).double())
    kernel_run(model, kernel_init_eq(B, l, g), burn + nrec, lambda k: Tt, g, obs)
    H = H.view(len(Ts), chains, 5).sum(1); H = H / H.sum(1, keepdim=True)
    return M.cpu().numpy().astype(np.float64), H.cpu().numpy(), (EC.view(len(Ts), chains).mean(1) / nrec).cpu().numpy()


def tau_gate(model, fr_val, Tval, T_fine, L, cfg, seed):
    if cfg.get('tau_frames'):          # smoke tests only: truncate the validation series (production: all frames)
        fr_val = fr_val[:int(cfg['tau_frames'])]
    Tn = np.asarray(Tval, float); m = mags(fr_val); nf = m.shape[0]
    Ts = [t for t in T_fine if np.isclose(Tn, t, atol=1e-5).any()]
    mr, Hr, ECr = rollout_series(model, L, Ts, cfg['tau_chains'], cfg['tau_burn'], nf, ('lkgate_tau', seed, L))
    rs = np.random.RandomState(cfg['split_seed'] + L); rows = []; fl = []
    for i, t in enumerate(Ts):
        iv = np.flatnonzero(np.isclose(Tn, t, atol=1e-5)); xr = mr[:, i * cfg['tau_chains']:(i + 1) * cfg['tau_chains']] ** 2
        tv, cv = tau_int(m[:, iv] ** 2); tr, cr = tau_int(xr)
        yv = (fr_val[:, torch.as_tensor(iv)].float() - 2) / 2
        hv = torch.stack([(yv == (k - 2) / 2).double().mean() for k in range(5)]).numpy()
        ecv = float(coarse_energy(yv.reshape(-1, *yv.shape[2:])).double().mean())
        hs = []
        for _ in range(cfg['n_halfsplit'] // 5 or 1):
            p = rs.permutation(iv); h = len(p) // 2; ta, ca = tau_int(m[:, p[:h]] ** 2); tb, cb = tau_int(m[:, p[h:2 * h]] ** 2)
            if ca and cb:
                hs.append(abs(math.log(ta / tb)))
        if hs:
            fl.append(np.mean(hs))
        rows.append(dict(T=float(t), tau_val=tv, closed_val=bool(cv), tau_roll=tr, closed_roll=bool(cr), roll_unclosed_at_closed_val=bool(cv and not cr),
                         log_ratio=float(math.log(tr / tv)) if (cv and cr and tr > 0 and tv > 0) else None,
                         hist_tv=float(.5 * np.abs(Hr[i] - hv).sum()), ec_roll=float(ECr[i]), ec_val=ecv, B_val=int(len(iv))))
    lr = [abs(r['log_ratio']) for r in rows if r['log_ratio'] is not None]
    Bv = np.mean([r['B_val'] for r in rows]); c = corr(1., cfg['tau_chains'], Bv)
    return dict(E_tau=float(np.mean(lr)) if lr else float('nan'), n_closed=len(lr), n_T=len(rows), n_val_closed=int(sum(r['closed_val'] for r in rows)),
                n_roll_unclosed_at_closed_val=int(sum(r['roll_unclosed_at_closed_val'] for r in rows)), floor=float(np.mean(fl)) * c if fl else float('nan'),
                corr=c, rows=rows, hist_tv_max=float(max(r['hist_tv'] for r in rows)),
                ec_abs_err_mean=float(np.mean([abs(r['ec_roll'] - r['ec_val']) for r in rows])))


def run_gate(model, va, T_fine, Tq, t_quench, rcfg, seed, gcfg=None, sizes=None):
    """All gate statistics of one kernel. va: validation entries [(frames, T, kind)] from chain_split."""
    c = dict(DEFAULT, **(gcfg or {})); out = dict(cfg=c, rollout_cfg=rcfg, seed=seed)
    rv = rollout_val_score(model, va, rcfg, seed); out['V_eq'] = rv['score']; out['rollout_val'] = rv
    per = {}
    for e, (fr, T, kind) in enumerate(va):
        L = 2 * fr.shape[-1]
        if sizes and L not in sizes:
            continue
        d = per.setdefault(f'L{L}', {})
        if kind == 'eq':
            d['eq'] = dict(rv['detail'][f'entry{e}_L{L}'], floor=eq_floor(fr, T, c['n_halfsplit'], c['split_seed'] + e, rcfg['chains'], fr.shape[0] / rcfg['nrec']))
            d['tau'] = tau_gate(model, fr, T, T_fine, L, c, seed)
        else:
            d['quench'] = quench_gate(model, fr, L, Tq, t_quench, c['quench_chains'], c['n_halfsplit'], c['split_seed'] + e, f'lkgate|{seed}|{e}')
    ok = True; checks = {}
    for Lk, d in per.items():
        f = c['floor_mult']
        th = dict(E_U4=max(c['E_U4'], f * d['eq']['floor']['E_U4']), E_m2=max(c['E_m2'], f * d['eq']['floor']['E_m2']),
                  E_q=max(c['E_q'], f * d['quench']['floor']) if 'quench' in d else None,
                  E_tau=max(c['E_tau'], f * d['tau']['floor']) if np.isfinite(d['tau']['floor']) else c['E_tau'])
        val = dict(E_U4=d['eq']['E_U4'], E_m2=d['eq']['E_m2'], E_q=d['quench']['E_q'] if 'quench' in d else None, E_tau=d['tau']['E_tau'])
        ch = {k: bool(val[k] is not None and np.isfinite(val[k]) and val[k] <= th[k]) for k in val if th[k] is not None}
        ch['E_tau'] = bool(ch['E_tau'] and d['tau']['n_roll_unclosed_at_closed_val'] == 0)   # audit r1 S1
        checks[Lk] = dict(values=val, thresholds=th, passed=ch, all=all(ch.values()))
        ok = ok and checks[Lk]['all']
    out.update(per_size=per, checks=checks, passed=bool(ok and np.isfinite(out['V_eq'])))
    return out
