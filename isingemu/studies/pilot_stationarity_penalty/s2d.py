"""Stationarity-penalty pilot library. One-step stationarity drift of the output-structure pilot's emulators on
equilibrium coarse frames, stationarity-penalised training (exact for factorised nets, score-function for staged nets),
and a p2.curve replica that also records time series for autocorrelation. Imports lib/coarse_emulator.py unchanged and
reads the pilot nets, data and curves from the data root. All outputs go below OUT
(`--out DIR` on the command line of any script of this pilot; default $ISEMU_WORK/pilot_stationarity_penalty).
Identifiers: p2 = import alias of coarse_emulator; P2DIR / P2BDIR = data directories of the output-structure pilot /
the large-size pilot. The pilot asks two questions: 1, the one-step stationarity drift of the trained nets; 2, training
with a stationarity penalty."""
import os, sys, math, json
import numpy as np, torch
from torch import nn

import isingemu  # noqa: E402
isingemu.use('pilot_stationarity_penalty')
P2DIR = str(isingemu.data_path('pilot_output_structure')); P2BDIR = str(isingemu.data_path('pilot_large_size'))
OUT = os.path.abspath(isingemu.work_path('pilot_stationarity_penalty'))
if '--out' in sys.argv:
    _i = sys.argv.index('--out'); OUT = os.path.abspath(sys.argv[_i + 1]); del sys.argv[_i:_i + 2]
import coarse_emulator as p2  # noqa: E402
DEV = p2.DEV
VALS = torch.tensor([-1., -.5, 0., .5, 1.], device=DEV)
FN = ['m2', 'm4', 'q', 'e1', 'e2', 'e3', 'plaq', 'occ1', 'occ0']; NF = len(FN)
CFG = json.load(open(isingemu.path('../experiments/pilot_output_structure/configs/main.json')))
TG = p2.TG  # 21-point grid + Tc (last)
WIN = [i for i, t in enumerate(TG) if 2.19 < t < 2.61]  # rollout window temperatures present in the data grid


def load(tag):
    return torch.load(os.path.join(P2DIR, f'data_{tag}.pt'))


def r(y, a, b=0):
    return torch.roll(torch.roll(y, a, 1), b, 2) if b else torch.roll(y, a, 1)


def f_frames(y):
    """y [B,l,l] coarse values -> [B,NF] test functions."""
    m = y.mean((1, 2))
    rx, ry = torch.roll(y, 1, 1), torch.roll(y, 1, 2)
    e1 = .5 * (y * rx + y * ry).mean((1, 2))
    e2 = .5 * (y * r(y, 1, 1) + y * r(y, 1, -1)).mean((1, 2))
    e3 = .5 * (y * torch.roll(y, 2, 1) + y * torch.roll(y, 2, 2)).mean((1, 2))
    plaq = (y * rx * ry * r(y, 1, 1)).mean((1, 2))
    a = y.abs()
    return torch.stack([m ** 2, m ** 4, (y * y).mean((1, 2)), e1, e2, e3, plaq,
                        (a == 1).float().mean((1, 2)), (y == 0).float().mean((1, 2))], 1)


def sum_moments(p):
    """p [B,5,N] independent site distributions over VALS -> E[(mean)^2], E[(mean)^4] exactly via cumulants."""
    p = p.double(); p = p / p.sum(1, keepdim=True); v = VALS.double()[None, :, None]; N = p.shape[-1]
    mu = [(p * v ** k).sum(1) for k in (1, 2, 3, 4)]
    m1, m2, m3, m4 = mu
    k1 = m1; k2 = m2 - m1 ** 2; k3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
    k4 = m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
    K1, K2, K3, K4 = (k.sum(-1) for k in (k1, k2, k3, k4))
    S2 = K2 + K1 ** 2; S4 = K4 + 4 * K3 * K1 + 3 * K2 ** 2 + 6 * K2 * K1 ** 2 + K1 ** 4
    return S2 / N ** 2, S4 / N ** 4


def f_exact_factorised(logits):
    """logits [B,5,l,l] of a site-independent model -> exact E[f(y')] [B,NF] (needs l>=3 so that paired sites are distinct)."""
    p = torch.softmax(logits, 1); B, _, l, _ = p.shape
    mu = (p * VALS[None, :, None, None]).sum(1); s2 = (p * VALS[None, :, None, None] ** 2).sum(1)
    em2, em4 = sum_moments(p.reshape(B, 5, l * l))
    rx, ry = torch.roll(mu, 1, 1), torch.roll(mu, 1, 2)
    e1 = .5 * (mu * rx + mu * ry).mean((1, 2))
    e2 = .5 * (mu * r(mu, 1, 1) + mu * r(mu, 1, -1)).mean((1, 2))
    e3 = .5 * (mu * torch.roll(mu, 2, 1) + mu * torch.roll(mu, 2, 2)).mean((1, 2))
    plaq = (mu * rx * ry * r(mu, 1, 1)).mean((1, 2))
    return torch.stack([em2.float(), em4.float(), s2.mean((1, 2)), e1, e2, e3, plaq,
                        (p[:, 0] + p[:, 4]).mean((1, 2)), p[:, 2].mean((1, 2))], 1)


def staged_logp(net, ys, T, y):
    """exact log p(y|ys) of a staged (or factorised) emulator, per sample [B] (sum over sites), differentiable."""
    tgt = (y * 2 + 2).round().long()
    if net.ar == 1: return -nn.functional.cross_entropy(net(ys, T), tgt, reduction='none').sum((1, 2))
    tot = 0.
    for m, known, oh in net.stages(ys.shape[-1]):
        ce = nn.functional.cross_entropy(net(ys, T, y * known, known, oh), tgt, reduction='none'); tot = tot + (ce * m).sum((1, 2))
    return -tot


@torch.no_grad()
def cond_exp(net, ys, T, K, g):
    """E_K[f(y')|ys]: exact for ar=1; Monte Carlo mean over K output samples for staged nets."""
    if net.ar == 1: return f_exact_factorised(net(ys, T))
    B = ys.shape[0]
    yr = ys.repeat(K, 1, 1, 1); Tr = T.repeat(K)
    return f_frames(net.step(yr, Tr, g)).view(K, B, NF).mean(0)


def load_net(name, path=None):
    base = name.split('_s')[0]; net = p2.Emu(**p2.VARS[base]).to(DEV)
    path = path or os.path.join(P2DIR, f'net_{name}.pt')
    net.load_state_dict(torch.load(path, map_location=DEV)); net.eval(); return net


@torch.no_grad()
def train_stats():
    """c_f(T) = E_pi f, sigma_f(T) over all training frames per temperature (cached)."""
    fp = os.path.join(OUT, 'train_stats.npz')
    if os.path.exists(fp): d = np.load(fp); return d['c'], d['sd']
    fr, T = load('train'); nT = len(TG); C = fr.shape[1] // nT
    s1 = torch.zeros(nT, NF, dtype=torch.float64, device=DEV); s2 = torch.zeros_like(s1)
    for t in range(fr.shape[0]):
        f = f_frames((fr[t].to(DEV).float() - 2) / 2).double().view(nT, C, NF); s1 += f.sum(1); s2 += (f * f).sum(1)
    n = fr.shape[0] * C; c = (s1 / n).cpu().numpy(); sd = np.sqrt((s2 / n).cpu().numpy() - c ** 2)
    os.makedirs(os.path.dirname(fp), exist_ok=True); np.savez(fp, c=c, sd=sd); return c, sd


@torch.no_grad()
def drift_diag(net, K=8, seed=0, tmin=2):
    """Per-chain mean over t of g(inputs)-f(y_t) (main) and g-f(y_{t-1}) (aux), on data_val. Returns [chains,NF] x2."""
    vfr, vT = load('val'); vT = vT.to(DEV); g = p2.gen('drift', seed)
    acc = torch.zeros(vfr.shape[1], NF, dtype=torch.float64, device=DEV); acc2 = torch.zeros_like(acc); n = 0
    for t in range(tmin, vfr.shape[0]):
        ys = torch.stack([(vfr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(net.hist)], 1)
        ge = cond_exp(net, ys, vT, K, g).double()
        acc += ge - f_frames((vfr[t].to(DEV).float() - 2) / 2).double(); acc2 += ge - f_frames(ys[:, 0]).double(); n += 1
    return (acc / n).cpu().numpy(), (acc2 / n).cpu().numpy()


def summarise_drift(pc, sd, nboot=1000, rs=None):
    """pc [chains,NF] per-chain drift -> z [nT,NF], se_z [nT,NF], P_val, W_m2, W_e1, and bootstrap draws of P_val."""
    nT = len(TG); C = pc.shape[0] // nT; a = pc.reshape(nT, C, NF)
    d = a.mean(1); se = a.std(1, ddof=1) / np.sqrt(C); z = d / sd; sez = se / sd
    def scal(z): return (z ** 2).sum(1).mean() if z.ndim == 2 else None
    P = float((z ** 2).mean(0).sum()); Wm2 = float(np.sqrt((z[WIN, 0] ** 2).mean())); We1 = float(np.sqrt((z[WIN, 3] ** 2).mean()))
    bs = []
    if nboot:
        rs = rs or np.random.RandomState(1)
        for _ in range(nboot):
            i = rs.randint(0, C, (nT, C)); db = np.take_along_axis(a, i[:, :, None], 1).mean(1) / sd; bs.append((db ** 2).mean(0).sum())
    return dict(z=z, se_z=sez, P=P, W_m2=Wm2, W_e1=We1, P_boot=np.array(bs))


# ---------------------------------------------------------------- penalised training
def penalty_terms(net, ys, T, c, sd, nT, g, K=2):
    """Returns (P_value, surrogate) for the split-half unbiased estimator of sum_f mean_T d_f(T)^2/sd^2.
    c, sd: torch [nT,NF]. Chains are ordered as np.repeat(TG, C)."""
    B = ys.shape[0]; C = B // nT; h = C // 2
    if net.ar == 1:
        ge = f_exact_factorised(net(ys, T)).view(nT, C, NF)
        dA = ge[:, :h].mean(1) - c; dB = ge[:, h:].mean(1) - c
        P = (dA * dB / sd ** 2).mean(0).sum(); return P.detach(), P
    with torch.no_grad():
        yr = ys.repeat(K, 1, 1, 1); Tr = T.repeat(K); y = net.step(yr, Tr, g)
        F = f_frames(y).view(K, B, NF)
    lp = staged_logp(net, yr, Tr, y).view(K, B)
    base = (F.sum(0, keepdim=True) - F) / (K - 1)  # leave-one-out baseline
    sc = ((F - base) * lp[:, :, None]).mean(0).view(nT, C, NF)  # grad of this = unbiased grad of E[f] per input
    Fm = F.mean(0).view(nT, C, NF)
    dA = Fm[:, :h].mean(1) - c; dB = Fm[:, h:].mean(1) - c
    gA = sc[:, :h].mean(1); gB = sc[:, h:].mean(1)
    P = (dA * dB / sd ** 2).mean(0).sum()
    sur = ((dB * gA + dA * gB) / sd ** 2).mean(0).sum()
    return P.detach(), sur


def train(name, seed, iters, lam, log_every=100, logf=None, fr=None, T=None, init=None, lr=2e-3):
    """Mirrors p2.train (same init, optimiser, schedule, minibatch order); adds lam*penalty when lam>0.
    init: optional state_dict to warm-start from (documented deviation); lr: Adam lr (default = that of p2.train)."""
    kw = p2.VARS[name]; torch.manual_seed(seed); net = p2.Emu(**kw).to(DEV)
    if init is not None: net.load_state_dict(init)
    if fr is None: fr, T = load('train')
    T = T.to(DEV); nT = len(TG)
    c, sd = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in train_stats())
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    rs = np.random.RandomState(seed); order = rs.randint(2, fr.shape[0], size=iters)
    g = p2.gen('pen', name, seed, lam); hist = []
    for it in range(iters):
        t = order[it]; ys = torch.stack([(fr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(net.hist)], 1)
        l = net.nll(ys, T, fr[t].to(DEV).long())
        if lam > 0:
            Pv, sur = penalty_terms(net, ys, T, c, sd, nT, g); loss = l + lam * sur
        else: Pv = torch.tensor(float('nan')); loss = l
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % log_every == 0 or it == iters - 1:
            hist.append((it, float(l), float(Pv)))
            if logf: print(f'it {it} nll {float(l):.4f} P {float(Pv):.5f}', file=logf, flush=True)
    net.eval(); return net, hist


@torch.no_grad()
def val_nll(net):
    """Exactly the validation block of p2.train."""
    vfr, vT = load('val'); vT = vT.to(DEV); acc = []
    for t in range(2, vfr.shape[0], 3):
        ys = torch.stack([(vfr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(net.hist)], 1); tg = vfr[t].to(DEV).long()
        if net.ar == 1: ce = nn.functional.cross_entropy(net(ys, vT), tg, reduction='none').mean((1, 2))
        else:
            yn = (tg.float() - 2) / 2; ce = 0
            for m, known, oh in net.stages(8): ce = ce + (nn.functional.cross_entropy(net(ys, vT, yn * known, known, oh), tg, reduction='none') * m).mean((1, 2))
        acc.append(ce)
    pc = torch.stack(acc).mean(0).cpu().numpy(); crit = np.repeat(np.arange(len(TG)), 64) == len(TG) - 1
    return dict(val_nll=float(pc.mean()), val_nll_se=float(pc.std() / np.sqrt(len(pc))), val_nll_Tc=float(pc[crit].mean()),
                val_nll_Tc_se=float(pc[crit].std() / np.sqrt(crit.sum())))


# ---------------------------------------------------------------- rollout replica with time series
def coarse_energy(y): return (y * (torch.roll(y, 1, 1) + torch.roll(y, 1, 2))).mean((1, 2))


def autocov(x, tmax):
    """x [B,n] (already centred) -> per-chain autocovariance [B,tmax+1], a(t)=sum_s x_s x_{s+t}/(n-t) (FFT, float64)."""
    B, n = x.shape; x = x.double(); nf = 1 << int(math.ceil(math.log2(2 * n)))
    X = torch.fft.rfft(x, nf); a = torch.fft.irfft(X * X.conj(), nf)[:, :tmax + 1]
    return a / torch.arange(n, n - tmax - 1, -1, device=x.device, dtype=torch.float64)


@torch.no_grad()
def curve_ts(kind, net, L, Ts, chains, burn, nrec, tag, tmax=None):
    """Identical RNG consumption and m2/m4/half outputs as p2.curve; if tmax, also returns per-chain autocovariances of
    m (centred at 0) and coarse energy E (centred at the per-temperature ensemble mean)."""
    g = p2.gen('roll', tag, L); T = np.repeat(Ts, chains); B = len(T); m2 = torch.zeros(B, device=DEV); m4 = torch.zeros(B, device=DEV)
    h1 = torch.zeros(B, device=DEV); h2 = torch.zeros(B, device=DEV)
    if tmax: Ms = torch.zeros(nrec, B, device=DEV); Es = torch.zeros(nrec, B, device=DEV)
    def rec(i, m, yc):
        nonlocal m2, m4, h1, h2
        m2 += m ** 2; m4 += m ** 4
        if i < burn + nrec // 2: h1 += m ** 2
        else: h2 += m ** 2
        if tmax: Ms[i - burn] = m; Es[i - burn] = coarse_energy(yc)
    if kind == 'truth':
        sm = p2.Micro(L, T, g); x = sm.init(B)
        for i in range(burn + nrec):
            for _ in range(p2.TAU): x = sm.step(x)
            if i >= burn: rec(i, x.mean((1, 2)), p2.coarse(x) if tmax else None)
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); l = L // 2
        y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
        k = torch.arange(B, device=DEV) % 3; y[k == 0] = 1.; y[k == 1] = -1.
        ys = y[:, None].repeat(1, net.hist, 1, 1)
        for i in range(burn + nrec):
            yn = net.step(ys, Tt, g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
            if i >= burn: rec(i, yn.mean((1, 2)), yn)
    sh = (len(Ts), chains)
    out = dict(m2=(m2 / nrec).view(sh).cpu().numpy(), m4=(m4 / nrec).view(sh).cpu().numpy(),
               half=((h1 - h2) / (nrec / 2)).view(sh).mean(1).cpu().numpy())
    if tmax:
        Es = Es.view(nrec, len(Ts), chains); Emean = Es.mean((0, 2), keepdim=True)
        out['E_mean'] = Emean.view(-1).cpu().numpy()
        out['acov_m'] = autocov(Ms.t(), tmax).float().view(*sh, tmax + 1).cpu().numpy()
        out['acov_E'] = autocov((Es - Emean).view(nrec, B).t(), tmax).float().view(*sh, tmax + 1).cpu().numpy()
    return out


def tau_int(rho, c=6.):
    """Sokal automatic window. rho [..., tmax+1] with rho[0]=1. Returns (tau, window, ok) where ok=False if no window found."""
    rho = np.asarray(rho); cs = 0.5 + np.cumsum(rho[..., 1:], -1)  # tau(W) for W=1..tmax
    W = np.arange(1, rho.shape[-1])
    cond = W >= c * cs
    ok = cond.any(-1); idx = np.where(ok, cond.argmax(-1), rho.shape[-1] - 2)
    return np.take_along_axis(cs, idx[..., None], -1)[..., 0], W[idx], ok
