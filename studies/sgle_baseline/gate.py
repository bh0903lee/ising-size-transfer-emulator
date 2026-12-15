"""N17 small-system adequacy gate (PLAN.md section 6), VALIDATION chains of the emulator's chain split only.

G1 E_U4, G2 E_m2: the definition and eq_curve call of h2hlib.kernels.rollout_val_score (identical numbers, tested), plus
   per-temperature contributions and per-start-stratum <m2> (r3, M1).
G3 E_q: quench from the validation chains' frame 0, mean over the log-spaced k in [1, 2500] of |log<m2>_model - log<m2>_val|.
G4 E_tau: median |log tau_model / tau_val| over the near-Tc fine cells (|T / Tc_est - 1| <= rel_max) at L = 16, 24 where
   both are closed; fewer than 3 such cells -> 'unresolved' (not passed).
G5 stability: finite, MALA acceptance, h-convergence, top coefficient > 0 (from the fit record).
Noise floor f of G1-G3: mean metric between chain-bootstrap replicates of the validation data and its point estimate.
Thresholds max(base, 2 f). Works for any h2hlib kernel (the emulator is put through G3/G4 for comparison).
"""
import math

import numpy as np
import torch

from h2hlib.rollout import eq_curve, kernel_init_eq, kernel_run
from h2hlib.sim import DEV, gen
from h2hlib.stats import summarize_series

import refine


def _val_moments(fr, T):
    m = refine.mag(fr); Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7))
    return grid, [m[:, np.isclose(Tn, t)] for t in grid]


def floor_eq(va, n_boot, rs):
    """Bootstrap floors of E_U4 and E_m2 per equilibrium validation entry."""
    out = {}
    for e, (fr, T, kind) in enumerate(va):
        if kind != 'eq':
            continue
        grid, ms = _val_moments(fr, T); eu, em = [], []
        m2c = [(m ** 2).mean(0) for m in ms]; m4c = [(m ** 4).mean(0) for m in ms]
        U = np.array([1 - a.mean() / (3 * b.mean() ** 2) for a, b in zip(m4c, m2c)]); M = np.array([b.mean() for b in m2c])
        for _ in range(n_boot):
            ix = [rs.randint(0, len(b), len(b)) for b in m2c]
            Mb = np.array([b[i].mean() for b, i in zip(m2c, ix)]); Ub = np.array([1 - a[i].mean() / (3 * b[i].mean() ** 2) for a, b, i in zip(m4c, m2c, ix)])
            eu.append(np.sqrt(np.mean((Ub - U) ** 2))); em.append(np.mean(np.abs(Mb / M - 1)))
        out[f'entry{e}_L{2 * fr.shape[-1]}'] = dict(E_U4=float(np.mean(eu)), E_m2=float(np.mean(em)))
    return out


@torch.no_grad()
def model_quench(kernel, y0, Tq, ks, label):
    """<m2>(k) of a kernel started from the given coarse frame-0 states (int8) at Tq."""
    g = gen('sgle_gate_quench', label, y0.shape[-1]); B = y0.shape[0]
    y = ((y0.to(DEV).float() - 2) / 2); Tt = torch.full((B,), float(Tq), device=DEV)
    want = {int(k) - 1: i for i, k in enumerate(ks)}; M = torch.zeros(len(ks), B, device=DEV)

    def obs(k, yc):
        if k in want:
            M[want[k]] = yc.mean((1, 2))
    kernel_run(kernel, y, int(max(ks)), lambda k: Tt, g, obs)
    return (M.double() ** 2).mean(1).cpu().numpy()


def rollout_val_detail(model, va, rcfg, seed):
    """h2hlib.kernels.rollout_val_score, same definition and the same eq_curve call (identical numbers; tested), plus
    (r3, M1) per-temperature contributions and per-start-stratum <m2>: eq_curve starts chain k (flat index, temperature
    major) as +1 / -1 / random for k % 3 = 0 / 1 / 2 (kernel_init_eq), so a G1/G2 failure can be attributed to slow
    coarsening of the random starts (a property of the model's dynamics) or to a static misfit."""
    scores, detail = [], {}
    for e, (fr, T, kind) in enumerate(va):
        if kind != 'eq' or fr.shape[1] == 0:
            continue
        l = fr.shape[-1]; Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7))
        y = (fr.float() - 2) / 2; m = y.mean((2, 3)).numpy()
        m2v = np.array([(m[:, np.isclose(Tn, t)] ** 2).mean() for t in grid]); m4v = np.array([(m[:, np.isclose(Tn, t)] ** 4).mean() for t in grid])
        U4v = 1 - m4v / (3 * m2v ** 2)
        c = eq_curve('emu', model, 2 * l, grid, rcfg['chains'], rcfg['burn'], rcfg['nrec'], f'selroll|{seed}|{e}', label='selroll')
        m2r, m4r = c['m2'].mean(1), c['m4'].mean(1); U4r = 1 - m4r / (3 * m2r ** 2)
        eu = float(np.sqrt(np.mean((U4r - U4v) ** 2))); em = float(np.mean(np.abs(m2r / m2v - 1)))
        scores.append(eu + em)
        k = np.arange(len(grid) * rcfg['chains']).reshape(len(grid), rcfg['chains']) % 3
        per_T = [dict(T=float(t), U4_model=float(U4r[i]), U4_val=float(U4v[i]), dU4_sq_share=float((U4r[i] - U4v[i]) ** 2 / max(np.sum((U4r - U4v) ** 2), 1e-300)),
                      m2_model=float(m2r[i]), m2_val=float(m2v[i]), m2_rel_err=float(m2r[i] / m2v[i] - 1),
                      m2_by_start={n: float(c['m2'][i][k[i] == j].mean()) for j, n in enumerate(('plus', 'minus', 'random'))}) for i, t in enumerate(grid)]
        detail[f'entry{e}_L{2 * l}'] = dict(E_U4=eu, E_m2=em, per_T=per_T)
    return dict(score=float(np.mean(scores)), detail=detail)


@torch.no_grad()
def model_tau(kernel, L, Ts, chains, burn, nrec, label):
    """tau_int(m2) (blocks) per temperature from a kernel rollout (kernel_init_eq start, burn, nrec records)."""
    g = gen('sgle_gate_tau', label, L); T = np.repeat(np.asarray(Ts, float), chains); B = len(T)
    Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); y = kernel_init_eq(B, L // 2, g)
    M = torch.zeros(nrec, B, device=DEV)

    def obs(k, yc):
        if k >= burn:
            M[k - burn] = yc.mean((1, 2))
    kernel_run(kernel, y, burn + nrec, lambda k: Tt, g, obs)
    M = M.double().cpu().numpy(); out = []
    for i in range(len(Ts)):
        s = summarize_series(M[:, i * chains:(i + 1) * chains]); out.append((float(s['tau_m2']), bool(s['tau_m2_closed']), M[:, i * chains:(i + 1) * chains]))
    return out


def numerical_failure(label, why):
    """r3 (M4): a deterministic non-finite result of the candidate is a G5 failure recorded in the gate file
    (passed false, V_eq inf), not a card fault."""
    return dict(label=label, numerical_failure=str(why), G5=dict(ok=False, reason='non-finite values (model)'), passed=False, V_eq=float('inf'))


def run_gate(kernel, va, cfg, Tc_est, label, fit_rec=None, skip_g12=False, log=print):
    if fit_rec is not None and fit_rec.get('numerical_failure'):
        return numerical_failure(label, 'fit: ' + fit_rec['numerical_failure'])
    try:
        return _run_gate(kernel, va, cfg, Tc_est, label, fit_rec, skip_g12, log)
    except FloatingPointError as e:
        log(f'  gate[{label}] numerical failure: {e}')
        return numerical_failure(label, e)


def _run_gate(kernel, va, cfg, Tc_est, label, fit_rec=None, skip_g12=False, log=print):
    gc = cfg['gate']; th = gc['thresholds']; rs = np.random.RandomState(20261127); res = dict(label=label)
    # G1, G2
    fl = floor_eq(va, gc['n_boot'], rs); res['floor_eq'] = fl
    if not skip_g12:
        rv = rollout_val_detail(kernel, va, gc['rollout'], label); res['rollout_val'] = rv
        res['G1'] = {k: dict(E_U4=v['E_U4'], thr=max(th['E_U4'], 2 * fl[k]['E_U4']), ok=bool(v['E_U4'] <= max(th['E_U4'], 2 * fl[k]['E_U4']))) for k, v in rv['detail'].items()}
        res['G2'] = {k: dict(E_m2=v['E_m2'], thr=max(th['E_m2'], 2 * fl[k]['E_m2']), ok=bool(v['E_m2'] <= max(th['E_m2'], 2 * fl[k]['E_m2']))) for k, v in rv['detail'].items()}
        res['V_eq'] = float(np.mean([v['E_U4'] + v['E_m2'] for v in rv['detail'].values()]))
        log(f'  gate[{label}] G1/G2 ' + str({k: (round(v['E_U4'], 4), round(v['E_m2'], 4)) for k, v in rv['detail'].items()}))
        if not np.isfinite(res['V_eq']):
            raise FloatingPointError('non-finite rollout moments')
    # G3
    ks = refine.quench_ks(cfg['kinetic']['kmax'], cfg['kinetic']['n_k']); res['G3'] = {}
    for fr, T, kind in va:
        if kind != 'quench':
            continue
        L = 2 * fr.shape[-1]; n = min(gc['quench_chains'], fr.shape[1]); Tq = float(np.unique(np.asarray(T, float))[0])
        mv = refine.mag(fr[torch.as_tensor(ks)])[:, :n] ** 2; lv = np.log(mv.mean(1))
        lm = np.log(model_quench(kernel, fr[0, :n], Tq, ks, f'{label}|{L}'))
        e = float(np.mean(np.abs(lm - lv)))
        fb = float(np.mean([np.mean(np.abs(np.log(mv[:, i].mean(1)) - lv)) for i in [rs.randint(0, n, n) for _ in range(gc['n_boot'])]]))
        thr = max(th['E_q'], 2 * fb)
        res['G3'][f'L{L}'] = dict(E_q=e, floor=fb, thr=thr, ok=bool(np.isfinite(e) and e <= thr), k=ks.tolist(), lm2_model=lm.tolist(), lm2_val=lv.tolist())
        log(f'  gate[{label}] G3 L{L}: E_q {e:.4f} (thr {thr:.3f})')
    # G4
    tc = gc['tau']; cells = []; series = {}
    for fr, T, kind in va:
        if kind != 'eq':
            continue
        L = 2 * fr.shape[-1]; grid, ms = _val_moments(fr, T)
        sel = [i for i, t in enumerate(grid) if abs(t / Tc_est - 1) <= tc['rel_max'] + 1e-9]
        Ts = [float(grid[i]) for i in sel]; mt = model_tau(kernel, L, Ts, tc['chains'], tc['burn'], tc['nrec'], f'{label}|{L}')
        for i, t, (tm, cm, Mm) in zip(sel, Ts, mt):
            s = summarize_series(ms[i]); cells.append(dict(L=L, T=t, tau_model=tm, closed_model=cm, tau_val=float(s['tau_m2']), closed_val=bool(s['tau_m2_closed'])))
            series[(L, t)] = Mm
    use = [c for c in cells if c['closed_model'] and c['closed_val']]
    med = float(np.median([abs(math.log(c['tau_model'] / c['tau_val'])) for c in use])) if len(use) >= 3 else None
    # tau noise floor (r1): chain bootstrap of the validation series of the used cells, median |log tau_b / tau_val|
    fl = []
    for fr, T, kind in va:
        if kind != 'eq':
            continue
        L = 2 * fr.shape[-1]; grid, ms = _val_moments(fr, T)
        for c in [c for c in use if c['L'] == L]:
            mm = ms[int(np.argmin(np.abs(grid - c['T'])))]
            for _ in range(gc.get('n_boot_tau', 50)):
                tb = summarize_series(mm[:, rs.randint(0, mm.shape[1], mm.shape[1])])['tau_m2']; fl.append(abs(math.log(tb / c['tau_val'])))
    fm = []   # r3 (m7): model-side floor, the same chain bootstrap of the model series
    for c in use:
        Mm = series[(c['L'], c['T'])]
        for _ in range(gc.get('n_boot_tau', 50)):
            tb = summarize_series(Mm[:, rs.randint(0, Mm.shape[1], Mm.shape[1])])['tau_m2']; fm.append(abs(math.log(tb / c['tau_model'])))
    ftau = float(np.median(fl)) if fl else None; fmod = float(np.median(fm)) if fm else None
    thr = max(th['E_tau'], 2 * math.hypot(ftau, fmod)) if ftau is not None and fmod is not None else th['E_tau']
    dropped = [dict(L=c['L'], T=c['T'], reason=('model tau not closed' if not c['closed_model'] else '') + (' & ' if not c['closed_model'] and not c['closed_val'] else '')
                    + ('validation tau not closed' if not c['closed_val'] else '')) for c in cells if not (c['closed_model'] and c['closed_val'])]
    res['G4'] = dict(cells=cells, n_used=len(use), n_cells=len(cells), dropped=dropped, E_tau=med, floor=ftau, floor_val=ftau, floor_model=fmod, thr=thr, ok=bool(med is not None and med <= thr),
                     status='resolved' if med is not None else 'unresolved', rule='thr = max(log 1.25, 2 sqrt(f_val^2 + f_model^2)) (r3)')
    log(f'  gate[{label}] G4 E_tau {med} on {len(use)} cells')
    # G5
    if fit_rec is not None:
        acc = fit_rec.get('mala_acceptance'); hc = fit_rec.get('hconv', {})
        res['G5'] = dict(acceptance=acc, hconv_ok=bool(hc.get('ok')), top_positive=bool(fit_rec.get('top_positive')),
                         ok=bool(acc is not None and acc >= gc['min_acc'] and hc.get('ok') and fit_rec.get('top_positive')))
    items = [k for k in ('G1', 'G2', 'G3') if k in res]
    ok = all(all(v['ok'] for v in res[k].values()) for k in items) and res['G4']['ok'] and res.get('G5', dict(ok=True))['ok']
    res['passed'] = bool(ok and not skip_g12)
    return res
