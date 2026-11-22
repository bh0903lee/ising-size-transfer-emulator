"""Shell structure factor and first-moment length of the coarse field (shared by the quench and correlation-length studies)."""
import math

import numpy as np
import torch


def shell_map(l):
    """(shell index per coarse wave vector [l, l] with 0 = not in any shell, |n| per wave vector, J)."""
    f = np.fft.fftfreq(l) * l                        # integer components in (-l/2, l/2]
    nx, ny = np.meshgrid(f, f, indexing='ij'); nn = np.hypot(nx, ny)
    J = l // 2; j = np.rint(nn).astype(np.int64); j[(j > J) | (nn == 0)] = 0
    return j, nn, J


class Q2Meter:
    """Per-chain shell structure factor and the two sums of the first moment (torch, on the device of the field)."""

    def __init__(self, L, device):
        l = L // 2; j, nn, J = shell_map(l)
        self.L, self.l, self.J = L, l, J
        self.j = torch.as_tensor(j.ravel(), device=device)
        self.cnt = torch.bincount(self.j, minlength=J + 1).to(torch.float64)
        self.k = torch.as_tensor((2 * math.pi * nn / L).ravel(), dtype=torch.float64, device=device)

    def __call__(self, phi):
        B = phi.shape[0]
        P = (torch.fft.fft2(phi.to(torch.float64)).abs() ** 2 / self.l ** 2).reshape(B, -1)
        sh = torch.zeros(B, self.J + 1, dtype=torch.float64, device=phi.device).index_add_(1, self.j, P) / self.cnt.clamp(min=1)
        s0 = P.sum(1) - P[:, 0]; s1 = (P * self.k).sum(1)
        return sh[:, 1:].float(), s0.float(), s1.float()


def R_from_sums(s0, s1, L=None):
    """R = 2 pi <s0> / <s1> along the last (chain) axis."""
    return 2 * math.pi * np.asarray(s0, np.float64).mean(-1) / np.asarray(s1, np.float64).mean(-1)


# ------------------------------------------------------------------------------------------------ simulators

