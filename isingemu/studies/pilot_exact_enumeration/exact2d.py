"""Exact enumeration of the output-structure pilot's microscopic dynamics on small Lr x Lc periodic Ising lattices.

Dynamics (identical to lib/coarse_emulator.py::Micro.step): one sweep = heat-bath update of the even sublattice
((i+j)%2==0) given the odd one, then of the odd sublattice given the new even one. Local field h_i = sum of the four
torch.roll neighbours (for a length-2 direction the two neighbours coincide and are counted twice, exactly as torch.roll
does). p(s_i=+1|h) = sigmoid(2 beta h). Coarse observable = 2x2 block means (coarse_emulator.coarse), values (k-2)/2, k = #up spins.

State x = (e, o): e = bit pattern of the even-sublattice spins, o = of the odd ones. All bonds join even and odd sites.
  A[o, e'] = prod_{i even} sigmoid(2 beta s'_i h_i(o))   (even half step; o unchanged)
  B[e, o'] = prod_{j odd}  sigmoid(2 beta s'_j h_j(e))   (odd half step; e unchanged)
  pi(e, o) ∝ exp(beta * sum_{i even} s_i h_i(o))        (= exp(beta * sum_bonds s s'), roll double counting included)
Starting from a measure mu0[e,o], after the even step mu1[e',o] = s[o] A[o,e'] with s[o] = sum_e mu0[e,o]; after the odd
step mu2[e',o'] = u[e'] B[e',o'] with u = s A. Each further sweep maps u -> u (B A). Hence the equilibrium coarse flux
  J_t[y, y'] = Pr(Y_0=y, Y_t=y') = (S A (B A)^{t-1} G)[y, y'],  S[y,o] = sum_e pi(e,o) 1[c(e,o)=y],
  G[e,y'] = sum_o B[e,o] 1[c(e,o)=y'].
Coarse label is additive: c(e,o) = Ye[e] + Yo[o] (base-5 digits, one per block, no carries).
Scripts of this pilot write below OUT (`--out DIR` on their command line; default $ISEMU_WORK/exact_enumeration).
"""
import os
import sys

import numpy as np
import torch

import isingemu

OUT = os.path.abspath(isingemu.work_path('exact_enumeration'))
if '--out' in sys.argv:
    _i = sys.argv.index('--out'); OUT = os.path.abspath(sys.argv[_i + 1]); del sys.argv[_i:_i + 2]

TC = 2 / np.log(1 + np.sqrt(2))
DT = torch.float64


class Lattice:
    def __init__(s, Lr, Lc):
        assert Lr % 2 == 0 and Lc % 2 == 0
        s.Lr, s.Lc = Lr, Lc
        sites = [(i, j) for i in range(Lr) for j in range(Lc)]
        s.even = [p for p in sites if sum(p) % 2 == 0]
        s.odd = [p for p in sites if sum(p) % 2 == 1]
        s.nE, s.nO = len(s.even), len(s.odd)
        idxE = {p: k for k, p in enumerate(s.even)}; idxO = {p: k for k, p in enumerate(s.odd)}
        nb = lambda i, j: [((i + 1) % Lr, j), ((i - 1) % Lr, j), (i, (j + 1) % Lc), (i, (j - 1) % Lc)]
        # neighbour incidence (with multiplicity): NE[k, l] = #times odd site l neighbours even site k
        s.NE = np.zeros((s.nE, s.nO)); s.NO = np.zeros((s.nO, s.nE))
        for k, p in enumerate(s.even):
            for q in nb(*p): s.NE[k, idxO[q]] += 1
        for l, p in enumerate(s.odd):
            for q in nb(*p): s.NO[l, idxE[q]] += 1
        assert np.allclose(s.NE, s.NO.T)
        s.spE = 2 * ((np.arange(2 ** s.nE)[:, None] >> np.arange(s.nE)) & 1) - 1   # (Ne, nE)
        s.spO = 2 * ((np.arange(2 ** s.nO)[:, None] >> np.arange(s.nO)) & 1) - 1
        s.br, s.bc = Lr // 2, Lc // 2; s.nb = s.br * s.bc
        s.w = 5 ** np.arange(s.nb - 1, -1, -1)       # block b = I*bc + J, most significant first (C-order reshape)
        blk = lambda p: (p[0] // 2) * s.bc + p[1] // 2
        bE = np.array([blk(p) for p in s.even]); bO = np.array([blk(p) for p in s.odd])
        s.Ye = (((s.spE + 1) // 2) * s.w[bE]).sum(1)
        s.Yo = (((s.spO + 1) // 2) * s.w[bO]).sum(1)
        s.Ny = 5 ** s.nb
        s.digits = (np.arange(s.Ny)[:, None] // s.w[None]) % 5                       # (Ny, nb) k values
        s.vals = (s.digits - 2) / 2.                                                     # block means

    def kernels(s, T):
        """Return pi (Ne,No) normalised, A (No,Ne), B (Ne,No) as float64 numpy."""
        beta = 1. / T
        hE = s.spO @ s.NE.T          # (No, nE): field on even sites given odd config
        hO = s.spE @ s.NO.T          # (Ne, nO)
        logpi = beta * (s.spE @ hE.T)   # (Ne, No)
        logpi = logpi - logpi.max(); pi = np.exp(logpi); pi /= pi.sum()
        def half(h, sp):  # h (Nin, n), sp (Nout, n) -> (Nin, Nout) heat-bath probabilities
            lp = -np.logaddexp(0, -2 * beta * h); lm = -np.logaddexp(0, 2 * beta * h)   # log sigmoid(+-2 beta h)
            up = (sp + 1) // 2
            return np.exp(lp @ up.T + lm @ (1 - up).T)
        return pi, half(hE, s.spE), half(hO, s.spO)

    def SG(s, pi, B):
        Ne, No = pi.shape
        y = s.Ye[:, None] + s.Yo[None, :]
        S = np.bincount((y * No + np.arange(No)[None, :]).ravel(), weights=pi.ravel(), minlength=s.Ny * No).reshape(s.Ny, No)
        G = np.bincount((np.arange(Ne)[:, None] * s.Ny + y).ravel(), weights=B.ravel(), minlength=Ne * s.Ny).reshape(Ne, s.Ny)
        return S, G


class Exact:
    """All exact coarse quantities at one temperature."""
    def __init__(s, lat, T):
        s.lat, s.T = lat, T
        pi, A, B = lat.kernels(T)
        S, G = lat.SG(pi, B)
        s.pi, s.A, s.B = pi, A, B
        s.tA, s.tB = torch.from_numpy(A), torch.from_numpy(B)
        s.tS, s.tG = torch.from_numpy(S), torch.from_numpy(G)
        s.BA = s.tB @ s.tA
        s.pic = S.sum(1)

    def U(s, t):
        """u-measures after t sweeps from each coarse-conditioned start: (Ny, Ne) = S A (BA)^{t-1}."""
        u = s.tS @ s.tA
        for _ in range(t - 1): u = u @ s.BA
        return u

    def J(s, t):
        return (s.U(t) @ s.tG).numpy()

    def J3(s, t):
        """Three-frame joint Pr(Y0=a, Y_t=b, Y_2t=c), shape (Ny,Ny,Ny). Only for small Ny."""
        lat = s.lat; u = s.U(t).numpy()                      # (Ny_a, Ne): measure at time t is u[e] B[e,o]
        Ne, No = s.B.shape; y = lat.Ye[:, None] + lat.Yo[None, :]
        # W[b, e, o] = B[e,o] 1[c(e,o)=b]; s_ab[o] = sum_e u_a[e] W[b,e,o]
        out = np.zeros((lat.Ny, lat.Ny, lat.Ny))
        prop = s.tA.clone()
        for _ in range(t - 1): prop = prop @ s.BA
        PG = (prop @ s.tG).numpy()                             # (No, Ny): from s[o] to final coarse label
        for b in range(lat.Ny):
            W = np.where(y == b, s.B, 0.)                       # (Ne, No)
            sab = u @ W                                          # (Ny_a, No)
            out[:, b, :] = sab @ PG
        return out

    def autocorr_exact(s, f, kmax, tau):
        """E_pi[f(Y_0) f(Y_{k tau})] for k=0..kmax, exact (micro propagation)."""
        f = np.asarray(f, float); tf = torch.from_numpy(f)
        row = (tf @ s.tS) @ s.tA            # (Ne,): measure weighted by f(Y0) after first even half step -> u
        Gf = s.tG @ tf
        out = [float((torch.from_numpy(s.pic) * tf * tf).sum())]
        u = row
        BAt = s.BA
        for k in range(1, kmax + 1):
            # advance tau sweeps: first sweep already partially applied for k=1
            steps = tau if k > 1 else tau - 1
            for _ in range(steps): u = u @ BAt
            out.append(float(u @ Gf))
        return np.array(out)


def stationary(K, init=None):
    """Stationary law of a dense row-stochastic matrix by a direct (LU) solve in float64; returns (p, max residual)."""
    n = K.shape[0]
    a = torch.eye(n, dtype=DT) - torch.from_numpy(K).T; a[-1] = 1.
    b = torch.zeros(n, dtype=DT); b[-1] = 1.
    p = torch.linalg.solve(a, b).numpy(); del a
    if p.min() < -1e-12: raise ValueError('negative stationary entry %g' % p.min())
    p = np.maximum(p, 0); p /= p.sum()
    r = float(np.abs(p @ K - p).max())
    return p, r
