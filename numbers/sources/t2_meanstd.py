"""Table 2 (tab:replication), periodic drive P = 200, L = 128, cycles 8-23: mean and sample standard deviation (ddof = 1)
over the scored model seeds of |r| per contract, for the emulator, the MPNN and the dilated ResNet (author decision
2026-12-10: mean +- std, no significance marks; per-unit values and intervals stay in supplementary tab:units).
Derived only from keys of other sources (no file read here):
  NN contract 0: n3_ml n3.r.p200.{emu,mpnn,dilres}.s<j>   NN contract 2 (emulator only): claim_scope cs.rep.nn2.s<j>.r
  J2 contracts 0-2 and Potts: g1_backbones g1.<task>.{emu,mpnn,dilres}.s<j>.h.r
Keys: t2.<c>.<fam>.{m,sd,n}, c in nn0 nn2 j0 j1 j2 potts potts1 potts2 (Potts datasets 1-3); fam emu mpnn dilres."""
import numpy as np


def values():
    import n3_ml, claim_scope, g1_backbones
    S = {}
    for mod in (n3_ml, claim_scope, g1_backbones):
        S.update(mod.values())
    V = {}

    def put(k, v, fmt, src):
        V[k] = dict(v=v, fmt=fmt, src=src)

    def grp(c, fam, keys):
        keys = [k for k in keys if k in S]
        a = np.abs([S[k]['v'] for k in keys])
        big = a.mean() > 1
        f = '.1f' if big else '.3f'
        put(f't2.{c}.{fam}.m', float(a.mean()), f, 'mean |r| over ' + ', '.join(keys))
        put(f't2.{c}.{fam}.sd', float(a.std(ddof=1)), f, 'sample std (ddof=1) of |r| over ' + ', '.join(keys))
        put(f't2.{c}.{fam}.n', len(a), 'd', 'number of scored model seeds: ' + ', '.join(keys))
        return a

    for fam in ('emu', 'mpnn', 'dilres'):
        grp('nn0', fam, [f'n3.r.p200.{fam}.s{j}' for j in (1, 2, 3)])
    grp('nn2', 'emu', [f'cs.rep.nn2.s{j}.r' for j in (1, 2, 3)])
    for t in ('j0', 'j1', 'j2', 'potts', 'potts1', 'potts2'):
        for fam in ('emu', 'mpnn', 'dilres'):
            grp(t, fam, [f'g1.{t}.{fam}.s{j}.h.r' for j in (1, 2, 3)])
    # consistency: G1 emulator values equal the claim_scope replication values of the same units
    for t in ('j0', 'j1', 'j2', 'potts', 'potts1', 'potts2'):
        for j in (1, 2, 3):
            assert abs(S[f'g1.{t}.emu.s{j}.h.r']['v'] - S[f'cs.rep.{t}.s{j}.r']['v']) < 5e-4, (t, j)
    for j in (1, 2, 3):
        assert abs(S[f'n3.r.p200.emu.s{j}']['v'] - S[f'cs.rep.nn0.s{j}.r']['v']) < 5e-4, j
    assert V['t2.nn0.dilres.n']['v'] == 2 and V['t2.nn2.emu.n']['v'] == 2
    return V
