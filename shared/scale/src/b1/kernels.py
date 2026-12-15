"""M3 (parametric local logistic kernel), the 3x3 patch index of the emulator lookup table, the training-patch histogram
and the out-of-training-distribution (OOD) patch fraction.

M3 (pre-registered, PREREGISTRATION_B1.md section 3): for the coarse site with value c, mean of its 4 nearest coarse
neighbours n and mean of its 4 diagonal coarse neighbours d, and t = 8 (1/T - 1/Tc_NN) (the emulator's temperature input),
    logit_k = alpha_k(t) + v_k H + v_k^2 G,   v_k = (k - 2)/2,  k = 0..4,
    alpha = (a0, a1, 0, a1, a0),  a_i = p_i0 + p_i1 t                      (4 parameters)
    H = sum_{f in (c, n, d)} (w_f0 + w_f1 t) f                             (6)
    G = sum_{g in (c^2, n^2, d^2, c n)} (u_g0 + u_g1 t) g                  (8)
18 parameters; the logits are linear in the parameters, so the cross-entropy is convex. Exactly Z2-equivariant:
logit_{4-k}(-y) = logit_k(y). Trained exactly like the emulator (same replayed batches, Adam 2e-3, cosine, same iterations),
initialised at zero."""
import math
import numpy as np
import torch
from torch import nn
from .common import S

NPATCH = 5 ** 9
V = torch.tensor([-1., -.5, 0., .5, 1.])


class LocalLogistic(nn.Module):
    n_params = 18

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(2, 2))     # [a0, a1] x [const, t]
        self.wH = nn.Parameter(torch.zeros(3, 2))        # (c, n, d) x [const, t]
        self.wG = nn.Parameter(torch.zeros(4, 2))        # (c^2, n^2, d^2, c n) x [const, t]

    def forward(self, y, T):
        """y: [B, H, W] coarse field in [-1, 1]; T: [B]. Returns logits [B, 5, H, W] (circular boundaries)."""
        t = ((1 / T - 1 / S.TC_NN) * 8)[:, None, None]
        r = lambda a, b: torch.roll(y, (a, b), (1, 2))
        n = (r(1, 0) + r(-1, 0) + r(0, 1) + r(0, -1)) / 4
        d = (r(1, 1) + r(1, -1) + r(-1, 1) + r(-1, -1)) / 4
        lin = lambda w, f: (w[0] + w[1] * t) * f
        H = lin(self.wH[0], y) + lin(self.wH[1], n) + lin(self.wH[2], d)
        G = lin(self.wG[0], y * y) + lin(self.wG[1], n * n) + lin(self.wG[2], d * d) + lin(self.wG[3], y * n)
        a0 = self.alpha[0, 0] + self.alpha[0, 1] * t; a1 = self.alpha[1, 0] + self.alpha[1, 1] * t
        z = torch.zeros_like(a0)
        al = torch.stack([a0, a1, z, a1, a0], 1)        # [B, 5, 1, 1]
        v = V.to(y.device)[None, :, None, None]
        return al + v * H[:, None] + v * v * G[:, None]

    def flat(self):
        return torch.cat([self.alpha.reshape(-1), self.wH.reshape(-1), self.wG.reshape(-1)]).detach().cpu().numpy()

    def load_flat(self, x):
        x = torch.as_tensor(np.asarray(x, np.float32))
        with torch.no_grad():
            self.alpha.copy_(x[:4].view(2, 2)); self.wH.copy_(x[4:10].view(3, 2)); self.wG.copy_(x[10:18].view(4, 2))
        return self


class M3Trainer:
    """Same optimiser and schedule as shared/main/src/jobs.py::job_train (Adam lr 2e-3, cosine over `iters`)."""

    def __init__(self, iters, lr=2e-3, device=None):
        self.net = LocalLogistic().to(device or S.DEV)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, iters)

    def step(self, y, Tt, tgt):
        loss = torch.nn.functional.cross_entropy(self.net(y, Tt), tgt)
        self.opt.zero_grad(); loss.backward(); self.opt.step(); self.sched.step()
        return float(loss.detach())


# ------------------------------------------------------------------------------------------------ patches

def patch_index(c):
    """Lookup-table index of the 3x3 neighbourhood of every coarse site (identical to sim.EmuSim.step). c: [B, l, l] in 0..4."""
    c = c.long(); ix = torch.zeros_like(c)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ix += torch.roll(c, (-di, -dj), (1, 2)) * 5 ** (3 * (1 + di) + (1 + dj))
    return ix


def negated(ix):
    """Index of the Z2-flipped patch (every category k -> 4 - k)."""
    return NPATCH - 1 - ix


def merged_counts(hist):
    """Z2-merged training counts: count(p) + count(-p) (the emulator is exactly Z2-equivariant)."""
    h = np.asarray(hist, np.int64)
    return h + h[::-1]          # index NPATCH-1-p is the reverse position


def ood_fraction(cats, merged, rare):
    """Fractions of the 3x3 patches of `cats` ([N, l, l] categories) whose merged training count is 0 and < rare."""
    ix = patch_index(torch.as_tensor(np.asarray(cats))).reshape(-1).numpy()
    c = merged[ix]
    return float(np.mean(c == 0)), float(np.mean(c < rare))
