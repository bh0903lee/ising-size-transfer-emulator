"""Coarse-lattice emulator, microscopic reference and the output-structure pilot (exploratory, design fixed before
results). Controlled 2D test of the emulator's structure: identical training data/minibatches for every variant,
constant frame spacing (TAU sweeps) for history, held-out NLL on independent chains, same-size microscopic reference with
the same estimator, chain-bootstrap CIs, crossing reported with bootstrap.

Run as a script (pilot): `python coarse_emulator.py data|truth|<variant> <seed>` in a working directory that holds
cfg.json; all outputs are written to that directory.
"""
import sys, json, math, time, hashlib, os
import numpy as np, torch
from torch import nn
DEV = os.environ.get('ISEMU_DEVICE') or 'cuda'; TC = 2 / math.log(1 + math.sqrt(2)); TAU = 2
def gen(*lab):
    g = torch.Generator(device=DEV); g.manual_seed(int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:8], 'little') % 2**62); return g

class Micro:
    def __init__(s, L, T, g):
        s.L, s.g = L, g; s.beta = (1 / torch.as_tensor(T, dtype=torch.float32, device=DEV))[:, None, None]
        ii, jj = torch.meshgrid(torch.arange(L, device=DEV), torch.arange(L, device=DEV), indexing='ij'); s.par = ((ii + jj) % 2)[None]
    def init(s, B):
        x = (torch.randint(0, 2, (B, s.L, s.L), device=DEV, generator=s.g) * 2 - 1).float()
        k = torch.arange(B, device=DEV) % 3; x[k == 0] = 1.; x[k == 1] = -1.; return x
    def step(s, x):
        for c in (0, 1):
            h = torch.roll(x, 1, 1) + torch.roll(x, -1, 1) + torch.roll(x, 1, 2) + torch.roll(x, -1, 2)
            new = (torch.rand(x.shape, device=DEV, generator=s.g) < torch.sigmoid(2 * s.beta * h)).float() * 2 - 1
            x = torch.where(s.par == c, new, x)
        return x
def coarse(x): B, L, _ = x.shape; return x.view(B, L // 2, 2, L // 2, 2).mean((2, 4))

def stage_masks(l, ar):
    ii, jj = torch.meshgrid(torch.arange(l, device=DEV), torch.arange(l, device=DEV), indexing='ij')
    if ar == 1: lab = torch.zeros_like(ii)
    elif ar == 2: lab = (ii + jj) % 2
    else: lab = (ii % 2) * 2 + (jj % 2)
    return [(lab == s).float()[None] for s in range(ar)]

class Emu(nn.Module):
    """hist frames; rf 3 or 5; ar = number of output stages (1 factorized, 2 checkerboard, 4 four-colour)."""
    def __init__(s, hist=1, rf=3, ar=1, hidden=64):
        super().__init__(); s.hist, s.ar = hist, ar
        cin = hist + 1 + (2 + ar if ar > 1 else 0)
        L = [nn.Conv2d(cin, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        if rf == 5: L += [nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        L += [nn.Conv2d(hidden, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, 5, 1)]; s.net = nn.Sequential(*L)
    def raw(s, ys, T, vis, known, stg):
        B, _, l, _ = ys.shape; t = ((1 / T - 1 / TC) * 8)[:, None, None, None].expand(-1, 1, l, l)
        x = [ys, t]
        if s.ar > 1: x += [vis[:, None], known[:, None].expand(B, 1, l, l), stg[None].expand(B, -1, l, l)]
        return s.net(torch.cat(x, 1))
    def forward(s, ys, T, vis=None, known=None, stg=None):
        return .5 * (s.raw(ys, T, vis, known, stg) + s.raw(-ys, T, None if vis is None else -vis, known, stg).flip(1))
    def stages(s, l):
        ms = stage_masks(l, s.ar); out = []; known = torch.zeros_like(ms[0])
        for k, m in enumerate(ms):
            oh = torch.zeros(s.ar, 1, 1, device=DEV); oh[k] = 1
            out.append((m, known.clone(), oh)); known = known + m
        return out
    def nll(s, ys, T, tgt):  # mean per-site NLL (exact joint likelihood of the staged model)
        if s.ar == 1: return nn.functional.cross_entropy(s(ys, T), tgt)
        yn = (tgt.float() - 2) / 2; tot = 0.
        for m, known, oh in s.stages(ys.shape[-1]):
            ce = nn.functional.cross_entropy(s(ys, T, yn * known, known, oh), tgt, reduction='none'); tot = tot + (ce * m).mean()
        return tot
    @torch.no_grad()
    def step(s, ys, T, g):
        def samp(lg):
            p = torch.softmax(lg, 1).permute(0, 2, 3, 1)
            return (torch.multinomial(p.reshape(-1, 5), 1, generator=g).view(p.shape[:3]).float() - 2) / 2
        if s.ar == 1: return samp(s(ys, T))
        y = torch.zeros_like(ys[:, 0])
        for m, known, oh in s.stages(ys.shape[-1]): y = y + samp(s(ys, T, y, known, oh)) * m
        return y

VARS = {'F3': dict(), 'F3h2': dict(hist=2), 'F5': dict(rf=5), 'C2': dict(ar=2), 'C4': dict(ar=4), 'C4h2': dict(ar=4, hist=2),
        'C4r5': dict(ar=4, rf=5), 'C4r5h2': dict(ar=4, rf=5, hist=2)}
NTR = int(os.environ.get('NTR', 2000))
TG = np.r_[np.linspace(1.6, 3.6, 21), TC]

def make_data(tag, chains, nframes):
    """Continuous coarse trajectories, frames every TAU sweeps. Returns [nframes, B, l, l] int8 (cpu) and T."""
    f = f'data_{tag}.pt'
    if os.path.exists(f): return torch.load(f)
    g = gen('data', tag); T = np.repeat(TG, chains); sm = Micro(16, T, g); x = sm.init(len(T))
    for _ in range(4000): x = sm.step(x)
    fr = []
    for _ in range(nframes):
        fr.append((coarse(x) * 2 + 2).to(torch.int8).cpu())
        for _ in range(TAU): x = sm.step(x)
    d = (torch.stack(fr), torch.as_tensor(T, dtype=torch.float32)); torch.save(d, f); return d

def batches(d, hist):  # yields (ys newest-first, T, tgt); a target index t needs frames t-2..t-1 (max hist 2) so all variants share targets
    fr, T = d; return fr, T.to(DEV)

def train(name, seed, iters):
    kw = VARS[name]; torch.manual_seed(seed); net = Emu(**kw).to(DEV)
    fr, T = make_data('train', 128, NTR); T = T.to(DEV); val = make_data('val', 64, 300)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    rs = np.random.RandomState(seed)  # the SAME target-frame sequence for every variant with the same seed
    order = rs.randint(2, fr.shape[0], size=iters)
    for it in range(iters):
        t = order[it]; ys = torch.stack([(fr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(net.hist)], 1)
        l = net.nll(ys, T, fr[t].to(DEV).long()); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    net.eval(); vfr, vT = val; vT = vT.to(DEV); per_chain = 0
    with torch.no_grad():
        acc = []
        for t in range(2, vfr.shape[0], 3):
            ys = torch.stack([(vfr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(net.hist)], 1); tg = vfr[t].to(DEV).long()
            if net.ar == 1: ce = nn.functional.cross_entropy(net(ys, vT), tg, reduction='none').mean((1, 2))
            else:
                yn = (tg.float() - 2) / 2; ce = 0
                for m, known, oh in net.stages(8): ce = ce + (nn.functional.cross_entropy(net(ys, vT, yn * known, known, oh), tg, reduction='none') * m).mean((1, 2))
            acc.append(ce)
        pc = torch.stack(acc).mean(0).cpu().numpy()  # per chain
    crit = np.repeat(np.arange(len(TG)), 64) == len(TG) - 1
    return net, dict(val_nll=float(pc.mean()), val_nll_se=float(pc.std() / np.sqrt(len(pc))), val_nll_Tc=float(pc[crit].mean()),
                     val_nll_Tc_se=float(pc[crit].std() / np.sqrt(crit.sum())))

@torch.no_grad()
def curve(kind, net, L, Ts, chains, burn, nrec, tag):
    """Per-chain time-averaged m2, m4 for emulator (coarse side L/2) or microscopic truth; one unit = TAU sweeps."""
    g = gen('roll', tag, L); T = np.repeat(Ts, chains); B = len(T); m2 = torch.zeros(B, device=DEV); m4 = torch.zeros(B, device=DEV)
    h1 = torch.zeros(B, device=DEV); h2 = torch.zeros(B, device=DEV)
    if kind == 'truth':
        sm = Micro(L, T, g); x = sm.init(B)
        for i in range(burn + nrec):
            for _ in range(TAU): x = sm.step(x)
            if i >= burn:
                m = x.mean((1, 2)); m2 += m ** 2; m4 += m ** 4
                if i < burn + nrec // 2: h1 += m ** 2
                else: h2 += m ** 2
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); l = L // 2
        y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
        k = torch.arange(B, device=DEV) % 3; y[k == 0] = 1.; y[k == 1] = -1.
        ys = y[:, None].repeat(1, net.hist, 1, 1)
        for i in range(burn + nrec):
            yn = net.step(ys, Tt, g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
            if i >= burn:
                m = yn.mean((1, 2)); m2 += m ** 2; m4 += m ** 4
                if i < burn + nrec // 2: h1 += m ** 2
                else: h2 += m ** 2
    sh = (len(Ts), chains)
    return dict(m2=(m2 / nrec).view(sh).cpu().numpy(), m4=(m4 / nrec).view(sh).cpu().numpy(),
                half=((h1 - h2) / (nrec / 2)).view(sh).mean(1).cpu().numpy())  # first-half minus second-half m2 (stationarity check)

if __name__ == '__main__':
    mode = sys.argv[1]; cfg = json.load(open('cfg.json')); Ts = np.array(cfg['Ts'])
    if mode == 'data': make_data('train', 128, NTR); make_data('val', 64, 300); print('data ok')
    elif mode == 'truth':
        for L in cfg['sizes']:
            t0 = time.time(); c = curve('truth', None, L, Ts, cfg['chains'], cfg['burn'][str(L)], cfg['nrec'][str(L)], 'truth')
            np.savez(f'curve_truth_L{L}.npz', **c); print('truth', L, time.time() - t0, flush=True)
    else:
        name, seed = sys.argv[2], int(sys.argv[3]); t0 = time.time(); net, info = train(name, seed, cfg['iters']); info['train_s'] = time.time() - t0
        torch.save(net.state_dict(), f'net_{name}_s{seed}.pt'); print(name, seed, info, flush=True)
        for L in cfg['sizes']:
            t0 = time.time(); c = curve('emu', net, L, Ts, cfg['chains'], cfg['burn'][str(L)], cfg['nrec'][str(L)], f'{name}_s{seed}')
            np.savez(f'curve_{name}_s{seed}_L{L}.npz', **c); info[f'roll_s_L{L}'] = time.time() - t0; print(name, L, time.time() - t0, flush=True)
        json.dump(info, open(f'info_{name}_s{seed}.json', 'w'))
