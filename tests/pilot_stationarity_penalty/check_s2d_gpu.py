"""Tests for the drift computation, penalty gradient estimators, rollout replica and autocorrelation code.
Run: python tests/pilot_stationarity_penalty/check_s2d_gpu.py  (a script, not collected by unittest; GPU required;
reads the pilot nets and data from the data root). p2 = import alias of coarse_emulator."""
import os, sys, itertools, math, traceback
import numpy as np, torch
import isingemu  # noqa: E402
isingemu.use('pilot_stationarity_penalty')
import s2d  # noqa: E402
import coarse_emulator as p2  # noqa: E402
DEV = s2d.DEV


def test_f_frames_hand():
    one = torch.ones(1, 8, 8, device=DEV); f = s2d.f_frames(one)[0].cpu().numpy()
    assert np.allclose(f, [1, 1, 1, 1, 1, 1, 1, 1, 0])
    ii, jj = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
    cb = ((((ii + jj) % 2) * 2 - 1).float() * .5)[None].to(DEV); f = s2d.f_frames(cb)[0].cpu().numpy()
    assert np.allclose(f, [0, 0, .25, -.25, .25, .25, 1 / 16, 0, 0]), f
    z = torch.zeros(1, 8, 8, device=DEV); z[0, 0, 0] = 1; f = s2d.f_frames(z)[0].cpu().numpy()
    assert np.allclose(f[[0, 2, 3, 7, 8]], [1 / 64 ** 2, 1 / 64, 0, 1 / 64, 63 / 64])


def test_sum_moments_bruteforce():
    g = torch.Generator(device=DEV); g.manual_seed(3)
    p = torch.softmax(torch.randn(2, 5, 3, device=DEV, generator=g), 1)
    m2, m4 = s2d.sum_moments(p); v = s2d.VALS.double().cpu().numpy(); pn = p.double().cpu().numpy(); pn = pn / pn.sum(1, keepdims=True)
    for b in range(2):
        e2 = e4 = 0.
        for c in itertools.product(range(5), repeat=3):
            pr = np.prod([pn[b, c[i], i] for i in range(3)]); s = np.mean([v[ci] for ci in c]); e2 += pr * s ** 2; e4 += pr * s ** 4
        assert abs(e2 - float(m2[b])) < 1e-12 and abs(e4 - float(m4[b])) < 1e-12


def test_exact_vs_mc_factorised():
    net = s2d.load_net('F3_s1'); vfr, vT = s2d.load('val'); idx = torch.arange(0, 1408, 64)  # one chain per T
    ys = ((vfr[10, idx].to(DEV).float() - 2) / 2)[:, None]; T = vT[idx].to(DEV)
    ex = s2d.cond_exp(net, ys, T, 1, None)
    g = p2.gen('test'); n = 20000; acc = torch.zeros(len(idx), s2d.NF, dtype=torch.float64, device=DEV); acc2 = torch.zeros_like(acc)
    for _ in range(n // 1000):
        y = net.step(ys.repeat(1000, 1, 1, 1), T.repeat(1000), g); f = s2d.f_frames(y).double().view(1000, len(idx), -1)
        acc += f.sum(0); acc2 += (f * f).sum(0)
    mc = acc / n; se = torch.sqrt((acc2 / n - mc ** 2) / n)
    zs = ((mc - ex.double()) / (se + 1e-12)).abs()
    assert zs.max() < 5.5, zs.max()  # 22*9 comparisons
    # and the MC path of cond_exp for a staged net is consistent with brute averaging
    net4 = s2d.load_net('C4_s1'); a = s2d.cond_exp(net4, ys, T, 4000, p2.gen('t2')); b = s2d.cond_exp(net4, ys, T, 4000, p2.gen('t3'))
    assert (a - b).abs().max() < 0.05


def enum_states(l=2):
    return (torch.tensor(list(itertools.product(range(5), repeat=l * l)), device=DEV).float().view(-1, l, l) - 2) / 2


def test_staged_logp_normalised_and_reinforce():
    torch.manual_seed(0); net = p2.Emu(ar=4).to(DEV)
    for prm in net.parameters(): prm.data.mul_(2.)  # make it non-trivial
    Y = enum_states(); S = Y.shape[0]
    ys = torch.full((1, 1, 2, 2), .5, device=DEV); ys[0, 0, 0, 1] = -1.; T = torch.tensor([2.3], device=DEV)
    lp = s2d.staged_logp(net, ys.expand(S, -1, -1, -1), T.expand(S), Y)
    assert abs(float(torch.logsumexp(lp, 0))) < 1e-4
    F = s2d.f_frames(Y)
    exact = (torch.exp(lp)[:, None] * F).sum(0)  # E[f]
    w = torch.zeros(s2d.NF, device=DEV); w[0] = 1.; w[3] = .7; w[7] = -.4
    gex = torch.autograd.grad((exact * w).sum(), list(net.parameters())); gex = torch.cat([x.flatten() for x in gex])
    # REINFORCE with leave-one-out baseline, K=2, many inputs (same input repeated)
    g = p2.gen('rf'); K, B = 2, 20000; tot = 0
    for rep in range(10):
        ysr = ys.expand(B, -1, -1, -1); Tr = T.expand(B)
        with torch.no_grad(): y = net.step(ysr.repeat(K, 1, 1, 1), Tr.repeat(K), g)
        Fk = s2d.f_frames(y).view(K, B, -1); base = (Fk.sum(0, keepdim=True) - Fk) / (K - 1)
        lpk = s2d.staged_logp(net, ysr.repeat(K, 1, 1, 1), Tr.repeat(K), y).view(K, B)
        sur = (((Fk - base) * w).sum(-1) * lpk).mean()
        gr = torch.autograd.grad(sur, list(net.parameters())); tot = tot + torch.cat([x.flatten() for x in gr])
    grf = tot / 10
    cos = float((grf @ gex) / (grf.norm() * gex.norm())); rel = float((grf - gex).norm() / gex.norm())
    assert cos > 0.97 and rel < 0.25, (cos, rel)


def test_penalty_estimator_unbiased_and_gradient_matches():
    """For a factorised net, the staged (score-function) penalty surrogate gradient must agree in expectation with the exact one."""
    net = s2d.load_net('F3_s1'); net.train()
    fr, T = s2d.load('train'); T = T.to(DEV); t = 500
    ys = ((fr[t - 1].to(DEV).float() - 2) / 2)[:, None]
    c, sd = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in s2d.train_stats())
    P, sur = s2d.penalty_terms(net, ys, T, c, sd, 22, None)
    gex = torch.cat([x.flatten() for x in torch.autograd.grad(sur, list(net.parameters()))])
    # exact value of E[dA dB] equals dA*dB with exact g: check scalar via the score-function path (treat net as 'staged')
    class Wrap(torch.nn.Module):
        def __init__(s, n): super().__init__(); s.n = n; s.ar = 2; s.hist = 1  # ar!=1 -> MC path
        def step(s, ys, T, g): s.n.ar = 1; out = s.n.step(ys, T, g); return out
    w = Wrap(net); g = p2.gen('pt'); acc = 0; accP = 0; R = 60
    orig = s2d.staged_logp
    try:
        def lpf(nn_, ys_, T_, y_): net.ar = 1; return orig(net, ys_, T_, y_)
        s2d.staged_logp = lpf
        for _ in range(R):
            Pm, surm = s2d.penalty_terms(w, ys, T, c, sd, 22, g, K=4)
            acc = acc + torch.cat([x.flatten() for x in torch.autograd.grad(surm, list(net.parameters()))]); accP += float(Pm)
    finally: s2d.staged_logp = orig; net.ar = 1
    gm = acc / R
    cos = float((gm @ gex) / (gm.norm() * gex.norm()))
    # P from MC has extra variance but is unbiased for the same expected d_A d_B given the batch (dA, dB from independent samples)
    assert cos > 0.8, cos
    assert abs(accP / R - float(P)) < 0.25 * abs(float(P)) + 1e-3, (accP / R, float(P))


def test_curve_replica_bitwise():
    net = s2d.load_net('F3_s1'); Ts = np.array([2.3, 2.5])
    a = p2.curve('emu', net, 8, Ts, 6, 5, 10, 'unit'); b = s2d.curve_ts('emu', net, 8, Ts, 6, 5, 10, 'unit', tmax=4)
    for k in ('m2', 'm4', 'half'): assert np.array_equal(a[k], b[k]), k
    net4 = s2d.load_net('C4h2_s1')
    a = p2.curve('emu', net4, 8, Ts, 6, 5, 10, 'unit'); b = s2d.curve_ts('emu', net4, 8, Ts, 6, 5, 10, 'unit', tmax=4)
    for k in ('m2', 'm4', 'half'): assert np.array_equal(a[k], b[k]), k
    a = p2.curve('truth', None, 8, Ts, 6, 5, 10, 'unit'); b = s2d.curve_ts('truth', None, 8, Ts, 6, 5, 10, 'unit', tmax=4)
    for k in ('m2', 'm4', 'half'): assert np.array_equal(a[k], b[k]), k


def test_autocov_and_tau():
    g = torch.Generator(device=DEV); g.manual_seed(5); phi = .8; B, n = 400, 20000
    e = torch.randn(B, n, device=DEV, generator=g, dtype=torch.float64); x = torch.zeros_like(e); x[:, 0] = e[:, 0] / math.sqrt(1 - phi ** 2)
    for s in range(1, n): x[:, s] = phi * x[:, s - 1] + e[:, s]
    a = s2d.autocov(x, 50); xd = x[:3].cpu().numpy()
    for t in (0, 1, 7, 50):
        d = (xd[:, :n - t] * xd[:, t:]).sum(1) / (n - t); assert np.allclose(d, a[:3, t].cpu().numpy(), rtol=1e-8), t
    rho = (a.mean(0) / a.mean(0)[0]).cpu().numpy()
    assert np.allclose(rho[:10], phi ** np.arange(10), atol=0.01)
    tau, W, ok = s2d.tau_int(rho); assert ok and abs(tau - (1 + phi) / (2 * (1 - phi))) < 0.15, (tau, W)


def test_lambda0_train_matches_p2():
    """lam=0 path of s2d.train equals p2.train's training (short run) up to GPU nondeterminism."""
    cwd = os.getcwd(); os.chdir(s2d.P2DIR)  # p2.train loads data_*.pt relative to cwd (read-only: files exist)
    try:
        net_a, _ = p2.train('F3', 1, 30)
    finally: os.chdir(cwd)
    net_b, _ = s2d.train('F3', 1, 30, 0.)
    for pa, pb in zip(net_a.parameters(), net_b.parameters()): assert torch.allclose(pa, pb, atol=1e-5), (pa - pb).abs().max()


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    sel = sys.argv[1:]; fails = 0
    for t in tests:
        if sel and t.__name__ not in sel: continue
        try: t(); print('PASS', t.__name__, flush=True)
        except Exception: fails += 1; print('FAIL', t.__name__); traceback.print_exc()
    print('failures:', fails); sys.exit(1 if fails else 0)
