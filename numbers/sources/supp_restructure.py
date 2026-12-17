"""Summary numbers for the restructured supplement of 2026-12-15 (paper/manuscript/review/restructure_20261215).

Every value is derived from keys of other source modules (no new raw files are read), so that the shortened
supplementary tables and prose summarize exactly the per-unit values that the Extended Data tables print in full.
Each count or universal statement the prose makes with these keys is asserted here.

  sr.units.<c>.c.{min,max}, sr.units.<c>.clo.min   claim_scope.py cs.rep.<c>.s<k>.c{,.lo}: range over the scored model seeds
                                                    of the paired contrast |r_FSS|-|r_emu| and its lowest lower 95% limit (tab:units)
  sr.ls.p<P>.E.{min,max}                            n15_drive_sens.py n15.ls.p<P>.l<L>.E.{min,max}: emulator phase-curve error over
                                                    model seeds and sizes L = 16-256 (size scan, sec:sizescan)
  sr.j2.emu.{neg,n}                                 claim_scope.py cs.rep.j<d>.s<k>.r: sign of r of the emulator on J2 = 0.5
"""
import claim_scope
import n15_drive_sens


def values():
    C = claim_scope.values()
    N = n15_drive_sens.values()
    V = {}

    def put(k, v, fmt, src):
        assert f'sr.{k}' not in V, k
        V[f'sr.{k}'] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)

    pc, plo = [], []
    for c in ('nn0', 'nn2', 'j0', 'j1', 'j2', 'potts', 'potts1', 'potts2'):
        seeds = [k for k in (1, 2, 3) if f'cs.rep.{c}.s{k}.c' in C]
        assert len(seeds) == C[f'cs.rep.{c}.nsc']['v'], c
        cs = [C[f'cs.rep.{c}.s{k}.c']['v'] for k in seeds]
        lo = [C[f'cs.rep.{c}.s{k}.c.lo']['v'] for k in seeds]
        assert min(lo) > 0                                   # text: every interval above zero
        put(f'units.{c}.c.min', min(cs), '.3f', f'claim_scope cs.rep.{c}.s*.c, min over scored model seeds')
        put(f'units.{c}.c.max', max(cs), '.3f', f'claim_scope cs.rep.{c}.s*.c, max over scored model seeds')
        put(f'units.{c}.clo.min', min(lo), '.2f', f'claim_scope cs.rep.{c}.s*.c.lo, min over scored model seeds')
        if c.startswith('potts'):
            pc += cs; plo += lo
    # the three Potts datasets together (S3b text): range over the nine units and the lowest lower limit
    assert len(pc) == 9
    put('units.pottsall.c.min', min(pc), '.2f', 'claim_scope cs.rep.potts{,1,2}.s*.c, min over the nine Potts units')
    put('units.pottsall.c.max', max(pc), '.2f', 'same, max')
    put('units.pottsall.clo.min', min(plo), '.2f', 'claim_scope cs.rep.potts{,1,2}.s*.c.lo, min over the nine Potts units')
    for P in (200, 1600):
        Ls = (16, 24, 32, 64, 128, 256)
        lo = min(N[f'n15.ls.p{P}.l{L}.E.min']['v'] for L in Ls)
        hi = max(N[f'n15.ls.p{P}.l{L}.E.max']['v'] for L in Ls)
        put(f'ls.p{P}.E.min', lo, '.3f', f'n15_drive_sens n15.ls.p{P}.l*.E.min, min over L = 16-256')
        put(f'ls.p{P}.E.max', hi, '.3f', f'n15_drive_sens n15.ls.p{P}.l*.E.max, max over L = 16-256')
    r = [C[f'cs.rep.j{d}.s{k}.r']['v'] for d in (0, 1, 2) for k in (1, 2, 3)]
    put('j2.emu.n', len(r), 'w', 'claim_scope cs.rep.j*.s*.r: scored J2 = 0.5 emulator units')
    put('j2.emu.neg', sum(x < 0 for x in r), 'w', 'claim_scope cs.rep.j*.s*.r: units with r < 0')
    assert 0 < V['sr.j2.emu.neg']['v'] < len(r)            # text: the sign varies between units
    return V
