"""Calibration of every simulator for the quench study (pre-registered).

Legend: tc = the Tc-precision study in reference/diag_tc_precision; main = the calibration study using lib/legacy_core;
M1 = calibrated emulator, M2 = uncalibrated emulator, M3 = 18-parameter kernel, M5 = calibrated microscopic simulator
(full method legend in jobs.py).

Common recipe for every calibrated simulator (M1, M3, M5): target critical temperature t_c = T1624 (Binder crossing of the
target at L = 16 and 24, tc fine grid), simulator critical temperature T_ce = Eold (the main-pipeline estimator: geometric
extrapolation of the (16,32), (32,64), (64,128) crossings of the simulator's own curves), amplitude
amp = exp(log<m^2>_target,L16(t_c) - log<m^2>_sim,L16(T_ce)) on the L0 = 16 curves (formula of tc.job_cal).
This is tc's variant 'aT' for the emulators and tc's 'v2' for the classical surrogate. Secondary for the emulators:
tc's 'v2' (T_ce = E256). The log amplitude is the fixed log shift of the Q1 clock fit and of the Q1 predictions
(jobs.fit_clocks, jobs.method_clock); the free-shift variants (M1fs, M3fs, M5fs) and Q2 do not use it.
Input temperatures: Q1 (T = t_c): T_in = T_ce (the tc v2 formula at T = t_c reduces to T_ce exactly; checked in the tests).
Q2 (T = 0.9 t_c): T_in = T_ce * T / t_c = 0.9 T_ce (fixed in the preregistration). Q2 uses no amplitude.
M2 (uncalibrated emulator): T_in = T (target temperature itself), amp = 1, clock = 1."""
import math
import numpy as np
from .common import C, S, p3path, load_json


def target_tc(tsm, sizes=(16, 24)):
    """Binder crossing of the target at the two sizes on the tc fine grid (as tc.job_cal)."""
    Tf = tsm['T_fine']; U = lambda L: C.Curve(Tf, C.cell_U(tsm[f'fine_L{L}_m2c'], tsm[f'fine_L{L}_m4c'])).raw
    return float(C.crossing(Tf, U(sizes[0]), U(sizes[1])))


def amplitude(tsm, wide, tc, Tce, L0=16):
    """exp(log<m^2>_target,L0(t_c) - log<m^2>_sim,L0(T_ce)); wide = the simulator's main-pipeline curves npz."""
    tM = C.Curve(tsm['T_fine'], np.log(tsm[f'fine_L{L0}_m2c'].mean(-1)))
    wM = C.Curve(wide['T_wide'], np.log(wide[f'wide_L{L0}_m2c'].mean(-1)))
    return float(np.exp(tM(tc) - wM(Tce)))


def v2_tin(tsm, wide, tc, Tce, T, L0=16):
    """The tc v2 input-temperature map at target temperatures T (for the test that T_in(t_c) = T_ce)."""
    Tf = tsm['T_fine']
    tU = C.Curve(Tf, C.cell_U(tsm[f'fine_L{L0}_m2c'], tsm[f'fine_L{L0}_m4c']))
    wU = C.Curve(wide['T_wide'], C.cell_U(wide[f'wide_L{L0}_m2c'], wide[f'wide_L{L0}_m4c']))
    return wU.inv(wU(Tce) + tU(np.asarray(T, float)) - tU(tc))


def parse_sim(sim):
    """'e101a' / 'e101v' / 'e101uNN' -> ('emu', 101, 'a'|'v'|'u', target or None); 'm101' -> ('m3', 101, 'a', None);
    'cl' -> ('micro', None, 'a', None)."""
    if sim == 'cl':
        return 'micro', None, 'a', None
    if sim[0] == 'm':
        return 'm3', int(sim[1:]), 'a', None
    if sim[0] == 'e':
        seed = int(sim[1:4]); r = sim[4]
        return 'emu', seed, r, (sim[5:] if r == 'u' else None)
    raise ValueError(sim)


def sim_ids(cfg):
    out = []
    for s in cfg['seeds']:
        out += [f'e{s}a', f'e{s}v'] + [f'e{s}u{t}' for t in cfg['targets']]
    out += [f'm{s}' for s in cfg['seeds']] + ['cl']
    return out


CALIBRATED = ('a', 'v')


def calibrated(sim):
    return parse_sim(sim)[2] in CALIBRATED
