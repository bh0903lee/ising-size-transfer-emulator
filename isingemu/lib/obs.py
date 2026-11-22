"""Observables / dynamics library of the unseen-observables pilot (also used by the dynamic-exponent study).
Imports lib/coarse_emulator.py unchanged as `p2` (model, micro simulator, generator labels). P2 / P2B are the data folders of the
output-structure and large-size pilots (trained nets, curves). Run outputs go below WORK (set_work); nothing is created
at import time."""
import sys, os, json, math, time
import numpy as np, torch
import isingemu  # noqa: E402
P2 = str(isingemu.data_path('pilot_output_structure')); P2B = str(isingemu.data_path('pilot_large_size'))
NETS_DATA = str(isingemu.data_path('pilot_unseen_observables/nets'))
import coarse_emulator as p2  # noqa: E402
DEV = p2.DEV; TC = p2.TC
TS9 = np.array(json.load(open(isingemu.path('../experiments/pilot_output_structure/configs/main.json')))['Ts'])
WORK = os.path.abspath(isingemu.work_path('pilot_unseen_observables')); OUT = os.path.join(WORK, 'raw')


def set_work(d):
    """Output root of the pilot scripts: WORK/raw (runs), WORK/nets, WORK/data_tau* (retrained nets and their data)."""
    global WORK, OUT
    WORK = os.path.abspath(d); OUT = os.path.join(WORK, 'raw')


def net_file(name, seed, tau):
    """Retrained net of this run (WORK/nets) if present, else the released one."""
    f = os.path.join(WORK, 'nets', f'net_{name}_tau{tau}_s{seed}.pt')
    return f if os.path.exists(f) else os.path.join(NETS_DATA, f'net_{name}_tau{tau}_s{seed}.pt')


def load_net(name, seed, tau=2):
    if tau == 2:
        f = os.path.join(P2, f'net_{name}_s{seed}.pt')
        if not os.path.exists(f): f = os.path.join(P2B, f'net_{name}_s{seed}.pt')
    else:
        f = net_file(name, seed, tau)
    net = p2.Emu(**p2.VARS[name]).to(DEV); net.load_state_dict(torch.load(f, map_location=DEV)); return net.eval()


# ---------------- field observables ----------------

SERIES_DTYPE = torch.int32  # int16 overflows: E = 4*sum_bond y_i y_j reaches 8*l^2 = 32768 at L128; A, O overflow at L256
def series_bounds(L):
    """Exact max |value| of the stored integer series for a coarse lattice l = L/2 (|y| <= 1):
    A = 2*sum y -> 2 l^2; E = 4*sum_bond y_i y_j (2 l^2 bonds) -> 8 l^2; O = 4*sum y(tw) y(t) -> 4 l^2."""
    l = L // 2; return dict(A=2 * l * l, E=8 * l * l, O=4 * l * l)
def check_series_dtype(L, dtype=None):
    dtype = dtype or SERIES_DTYPE; mx = torch.iinfo(dtype).max; b = series_bounds(L)
    bad = {k: v for k, v in b.items() if v > mx}
    if bad: raise ValueError(f'series {bad} exceed {dtype} max {mx} at L={L}')
    return b

def bond_sum(y):  # sum over NN bonds of y_i y_j (2 bonds per site), per chain
    return (y * (torch.roll(y, 1, 1) + torch.roll(y, 1, 2))).sum((1, 2))


def cluster_hist(y):
    """Sign clusters (y>0 and y<0 separately; y==0 sites belong to none), periodic NN connectivity.
    Returns [B, N+1] float: number of clusters of each size (summed over both signs)."""
    B, l, _ = y.shape; N = l * l
    idx = torch.arange(N, device=y.device, dtype=torch.long).view(1, l, l).expand(B, l, l)
    hist = torch.zeros(B, N + 1, device=y.device); BIG = N
    off = (torch.arange(B, device=y.device) * N)[:, None]
    for sgn in (1., -1.):
        mask = (y * sgn) > 0
        lab = torch.where(mask, idx, torch.full_like(idx, BIG))
        while True:
            nb = torch.stack([lab, torch.roll(lab, 1, 1), torch.roll(lab, -1, 1), torch.roll(lab, 1, 2), torch.roll(lab, -1, 2)]).min(0).values
            new = torch.where(mask, nb, torch.full_like(nb, BIG))
            flat = new.reshape(B, N); g = torch.where(flat < BIG, flat, torch.zeros_like(flat))  # pointer jumping
            jumped = torch.gather(flat, 1, g); flat = torch.where(flat < BIG, torch.minimum(flat, jumped), flat)
            new = flat.view(B, l, l)
            if torch.equal(new, lab): break
            lab = new
        li = torch.where(mask, lab, torch.full_like(lab, N)).reshape(B, N)
        cnt = torch.zeros(B, N + 1, device=y.device, dtype=torch.long).scatter_add_(1, li, torch.ones_like(li))[:, :N]
        hist.scatter_add_(1, cnt, (cnt > 0).float())
    hist[:, 0] = 0; return hist


class Spatial:
    """Per-chain time accumulators of coarse-field statics."""
    def __init__(s, B, l):
        z = lambda *sh: torch.zeros(*sh, device=DEV, dtype=torch.float64)
        s.l = l; s.n = 0; s.nc = 0; s.Sk = z(B, l, l); s.c1 = z(B); s.cd = z(B); s.c2 = z(B); s.y2 = z(B); s.pv = z(B, 5); s.cl = z(B, l * l + 1)
    def add(s, y):
        s.n += 1; l = s.l; r = torch.roll
        s.Sk += (torch.fft.fft2(y).abs() ** 2 / (l * l)).double()
        s.c1 += (.5 * (y * r(y, 1, 1) + y * r(y, 1, 2))).mean((1, 2)).double()
        s.cd += (.5 * (y * r(r(y, 1, 1), 1, 2) + y * r(r(y, 1, 1), -1, 2))).mean((1, 2)).double()
        s.c2 += (.5 * (y * r(y, 2, 1) + y * r(y, 2, 2))).mean((1, 2)).double()
        s.y2 += (y * y).mean((1, 2)).double()
        s.pv += torch.nn.functional.one_hot((y * 2 + 2).round().long(), 5).double().mean((1, 2))
    def add_cl(s, y): s.nc += 1; s.cl += cluster_hist(y).double()
    def result(s):
        n = s.n; d = dict(Sk=s.Sk / n, c1=s.c1 / n, cd=s.cd / n, c2=s.c2 / n, y2=s.y2 / n, pv=s.pv / n)
        d = {k: v.cpu().numpy() for k, v in d.items()}; d['cl'] = s.cl.cpu().numpy().astype(np.float32); d['ncl'] = s.nc; return d


def emu_init(net, L, B, g):  # identical to coarse_emulator.curve's emulator initial state
    l = L // 2; y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
    k = torch.arange(B, device=DEV) % 3; y[k == 0] = 1.; y[k == 1] = -1.
    return y[:, None].repeat(1, net.hist, 1, 1)


@torch.no_grad()
def eq_run(kind, net, L, Ts, chains, burn_sw, nrec_sw, tau, glabel, out, log=sys.stdout, cl_every_sw=100):
    """Equilibrium run. Emulator: one step = tau sweeps, record every step. Truth: record every sweep (series),
    spatial statics every 2 sweeps, m2/m4 at pilot measurement times (every 2 sweeps). Series stored as SERIES_DTYPE (int32; range checked by check_series_dtype):
    A = 2*sum(y) (= sum of micro spins / 2), E = 4*sum_bonds y_i y_j on the coarse field."""
    if os.path.exists(out): print('exists', out, file=log, flush=True); return
    check_series_dtype(L); g = p2.gen(*glabel); T = np.repeat(Ts, chains); B = len(T); l = L // 2; t0 = time.time()
    m2 = torch.zeros(B, device=DEV); m4 = torch.zeros(B, device=DEV); sp = Spatial(B, l)
    if kind == 'truth':
        sm = p2.Micro(L, T, g); x = sm.init(B); nst = burn_sw + nrec_sw; per = 1; burn = burn_sw
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); ys = emu_init(net, L, B, g)
        assert burn_sw % tau == 0 and nrec_sw % tau == 0; burn = burn_sw // tau; nst = burn + nrec_sw // tau; per = tau
    nrec = nst - burn; A = torch.zeros(nrec, B, dtype=SERIES_DTYPE, device=DEV); E = torch.zeros_like(A)
    for i in range(nst):
        if kind == 'truth':
            x = sm.step(x); y = p2.coarse(x); meas = (i + 1) % 2 == 0  # pilot measures after every 2nd sweep
        else:
            yn = net.step(ys, Tt, g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1); y = yn; meas = True
        if i >= burn:
            j = i - burn; A[j] = (2 * y.sum((1, 2))).round().to(SERIES_DTYPE); E[j] = (4 * bond_sum(y)).round().to(SERIES_DTYPE)
            if meas:
                m = (x if kind == 'truth' else y).mean((1, 2)); m2 += m ** 2; m4 += m ** 4; sp.add(y)
            if ((j + 1) * per) % cl_every_sw == 0: sp.add_cl(y)
        if (i + 1) % max(nst // 10, 1) == 0: print(f'{os.path.basename(out)} {i + 1}/{nst} {time.time() - t0:.0f}s', file=log, flush=True)
    nm = sp.n; sh = (len(Ts), chains)
    r = sp.result(); r.update(A=A.cpu().numpy(), E=E.cpu().numpy(), m2=(m2 / nm).view(sh).cpu().numpy(), m4=(m4 / nm).view(sh).cpu().numpy(),
                              Ts=Ts, chains=chains, tau_rec=(1 if kind == 'truth' else tau), L=L, burn_sw=burn_sw, nrec_sw=nrec_sw,
                              seconds=time.time() - t0, y_last=y.view(len(Ts), chains, l, l)[:, :4].cpu().numpy().astype(np.float32))
    np.savez(out, **r); print('saved', out, f'{time.time() - t0:.0f}s', file=log, flush=True)


@torch.no_grad()
def quench_run(kind, net, L, total_sw, tau, tag, out, temps=(TC, 2.0), nq=1024, tws=(20, 200), log=sys.stdout):
    """Quench from infinite temperature (random micro spins x0, shared by all models; emulators start at coarse(x0)).
    Series [nsteps+1, B] SERIES_DTYPE (int32, range checked) incl. t=0: A, E, O_tw = 4*sum_i y_i(tw) y_i(t) (0 before tw)."""
    if os.path.exists(out): print('exists', out, file=log, flush=True); return
    check_series_dtype(L); gi = p2.gen('obs-quench', 'init', L); T = np.repeat(np.array(temps), nq); B = len(T); t0 = time.time()
    x0 = (torch.randint(0, 2, (B, L, L), device=DEV, generator=gi) * 2 - 1).float(); g = p2.gen('obs-quench', tag, L)
    if kind == 'truth': sm = p2.Micro(L, T, g); x = x0; per = 1
    else: Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); ys = p2.coarse(x0)[:, None].repeat(1, net.hist, 1, 1); per = tau
    assert total_sw % per == 0 and all(w % per == 0 for w in tws); n = total_sw // per
    A = torch.zeros(n + 1, B, dtype=SERIES_DTYPE, device=DEV); E = torch.zeros_like(A); O = torch.zeros(len(tws), n + 1, B, dtype=SERIES_DTYPE, device=DEV)
    y = p2.coarse(x0); A[0] = (2 * y.sum((1, 2))).round().to(SERIES_DTYPE); E[0] = (4 * bond_sum(y)).round().to(SERIES_DTYPE); yw = [None] * len(tws)
    for i in range(1, n + 1):
        if kind == 'truth': x = sm.step(x); y = p2.coarse(x)
        else: y = net.step(ys, Tt, g); ys = torch.cat([y[:, None], ys[:, :-1]], 1)
        A[i] = (2 * y.sum((1, 2))).round().to(SERIES_DTYPE); E[i] = (4 * bond_sum(y)).round().to(SERIES_DTYPE)
        for k, w in enumerate(tws):
            if i * per == w: yw[k] = y.clone()
            if yw[k] is not None: O[k, i] = (4 * (yw[k] * y).sum((1, 2))).round().to(SERIES_DTYPE)
        if i % max(n // 10, 1) == 0: print(f'{os.path.basename(out)} {i}/{n} {time.time() - t0:.0f}s', file=log, flush=True)
    np.savez(out, A=A.cpu().numpy(), E=E.cpu().numpy(), O=O.cpu().numpy(), temps=np.array(temps), nq=nq, tws=np.array(tws), tau_rec=per, L=L,
             total_sw=total_sw, seconds=time.time() - t0)
    print('saved', out, f'{time.time() - t0:.0f}s', file=log, flush=True)


# ---------------- estimators ----------------
def acov_chains(x, maxlag, mu):
    """x: [n, C] array (time, chain). Per-chain autocovariance gamma_c(k) = mean_t (x_t-mu)(x_{t+k}-mu), k < maxlag. Returns [C, maxlag]."""
    xt = torch.as_tensor(np.asarray(x), dtype=torch.float64, device=DEV).T - torch.as_tensor(mu, dtype=torch.float64, device=DEV).reshape(-1, 1)
    n = xt.shape[1]; nf = 1 << int(math.ceil(math.log2(2 * n)))
    out = []
    for c0 in range(0, xt.shape[0], 256):
        f = torch.fft.rfft(xt[c0:c0 + 256], nf); ac = torch.fft.irfft(f * f.conj(), nf)[:, :maxlag]
        out.append(ac / torch.arange(n, n - maxlag, -1, device=DEV, dtype=torch.float64))
    return torch.cat(out).cpu().numpy()


def tau_int(gamma, c=6.):
    """gamma: [maxlag] mean autocovariance. Sokal automatic window. Returns (tau in units of the sampling step, W, ok)."""
    rho = gamma / gamma[0]; cs = 0.5 + np.cumsum(rho[1:]); W = np.arange(1, len(rho))
    ok = W >= c * cs
    if not ok.any(): return float(cs[-1]), len(rho) - 1, False
    k = int(np.argmax(ok)); return float(cs[k]), int(W[k]), True


def cdf_dist(h1, h2, dx):
    """h1, h2: histograms on the same uniform grid (unnormalised). Returns (W1, KS)."""
    c1 = np.cumsum(h1) / h1.sum(); c2 = np.cumsum(h2) / h2.sum(); d = np.abs(c1 - c2); return float(d.sum() * dx), float(d.max())


def chain_hist(A, nbins):
    """A: [n, C] int series of 2*sum(y) in [-(nbins-1)/2, (nbins-1)/2]. Returns per-chain histogram [C, nbins]."""
    a = torch.as_tensor(np.asarray(A).astype(np.int64), device=DEV) + (nbins - 1) // 2; C = a.shape[1]
    off = torch.arange(C, device=DEV)[None] * nbins
    return torch.bincount((a + off).flatten(), minlength=C * nbins).view(C, nbins).cpu().numpy().astype(np.float64)
