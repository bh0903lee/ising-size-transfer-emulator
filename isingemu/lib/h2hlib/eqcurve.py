"""Continuous equilibrium curves <m2>_L(T) and a_L(T) for a target size L, used by the temperature-gradient LEA
baselines and the driven-protocol relax baseline. The curves are continuous at the edge of the GP-FSS support (a
piecewise fallback sqrt(m2_Ls (Ls/L)^2) would produce an artificial step just above Tc).

Inside the GP-FSS support for L ([T_lo, T_hi] = first / last temperature of a dense scan at which GP-FSS predicts 'ok'):
  m2(T) = log-linear interpolation of the GP-FSS scan predictions.
Outside, ratio-matched continuation from the largest contract size Ls (continuous at the support edge by construction):
  T > T_hi :  m2(T) = m2_GP(T_hi) * m2_Ls(T) / m2_Ls(T_hi)
              (disordered side: when xi << Ls, <m2>_L ~ chi(T) T / L^2, so the RATIO between two temperatures is
              L-independent; the size dependence is carried by the GP-FSS edge value)
  T < T_lo :  m2(T) = m2_GP(T_lo) * m2_Ls(T) / m2_Ls(T_lo)   (ordered side: <m2> ~ m_s(T)^2, ratio L-independent)
a(T) (aligned local magnetisation used by LEA): sqrt(m2(T)); on the ordered side below T_lo
  a(T) = sqrt(m2_GP(T_lo)) * mabs_Ls(T) / mabs_Ls(T_lo)  (uses <|m|>, the small-system estimator of m_s).
m2_Ls, mabs_Ls: chain means of the contract's wide+fine cells at size Ls, interpolated in log.
`fallback(T)` is True outside [T_lo, T_hi]; callers report the fallback fraction.
What it sees: the contract (via GP-FSS and the small-system curves) and the target L. No truth.
"""
import numpy as np


class EqCurve:
    def __init__(s, C, tab, L):
        from .fssw import ok_temperatures
        s.L = int(L); Ls = max(C.sizes); s.Ls = Ls
        w, f = C.eq_cells('wide', Ls), C.eq_cells('fine', Ls)
        T = np.r_[w['T'], f['T']]; o = np.argsort(T)
        s.Tc_ = T[o]; s.lm2 = np.log(np.r_[w['m2c'].mean(1), f['m2c'].mean(1)][o]); s.lma = np.log(np.r_[w['mabsc'].mean(1), f['mabsc'].mean(1)][o])
        s.Tg = ok_temperatures(tab, L)
        if len(s.Tg) < 2:
            raise RuntimeError(f'GP-FSS support for L={L} has < 2 scan points')
        s.lg = np.log([tab[(s.L, round(float(t), 7))]['m2'] for t in s.Tg])
        s.T_lo, s.T_hi = float(s.Tg[0]), float(s.Tg[-1])

    def _ls(s, arr, T):
        return float(np.interp(T, s.Tc_, arr))

    def fallback(s, T):
        return not (s.T_lo <= T <= s.T_hi)

    def m2(s, T):
        if s.T_lo <= T <= s.T_hi:
            return float(np.exp(np.interp(T, s.Tg, s.lg)))
        e = s.T_hi if T > s.T_hi else s.T_lo; le = s.lg[-1] if T > s.T_hi else s.lg[0]
        return float(np.exp(le + s._ls(s.lm2, T) - s._ls(s.lm2, e)))

    def a(s, T):
        if T < s.T_lo:
            return float(np.exp(.5 * s.lg[0] + s._ls(s.lma, T) - s._ls(s.lma, s.T_lo)))
        return float(np.sqrt(s.m2(T)))
