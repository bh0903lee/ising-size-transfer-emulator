"""Emulator (AR4-RF5) versus MPNN at nearly equal parameter count: cost on one GPU and accuracy on NN training set 0,
on J2 = 0.5 (training sets 0-2 pooled, nine units) and on the Potts training set (main text sec:drive-backbones, figure
fig:backbones, discussion; analysis docs/137).

Reads only frozen outputs (nothing is written):
  accuracy, per unit (keys of other sources, which bind the score files by sha256):
    NN training set 0: n3_ml n3.r.p200.{emu,mpnn}.s<j>, n3.r.p400.{emu,mpnn}.s<j>   (ml_baselines/MAIN_OUT/i9/score_i9.json)
    J2 = 0.5 and Potts: g1_backbones g1.<task>.{emu,mpnn}.s<j>.{h,hs}.r and .h.E   (backbone_j2_potts score + phase_metrics_v2)
      .h.E = phase-curve error (E_m2_phase, cycles 8-23, P = 200). NN training set 0: not computed by the N3 scorer;
      computed post hoc from the stored arrays with the same definition by nn0_phase.py (ph0.*, 2026-12-15).
  one-step held-out NLL (nats per coarse site, same validation split of the small-system data for both models):
    emulator  headtohead/MAIN_OUT/s0/pred, protocol_j2/C_OUT/s<k>/pred, potts/MAIN_OUT_eq/pred: emu_s<j>_selection.json
    MPNN      ml_baselines/MAIN_OUT/s0/pred/mpnn_s<j>_selection.json, backbone_j2_potts/OUT_j2_s<k>/s<k>/pred/j<k>mpnn_s<j>_selection.json,
              backbone_j2_potts/OUT_potts/pred/pmpnn_s<j>_selection.json
    'grid' = lowest val_nll over all candidate checkpoints (MPNN and dilated ResNet: both training-noise levels 0 and
    0.02 of their candidate grid; the emulator has one level); 'sel' = val_nll of the selected checkpoint. dNLL = MPNN - emulator of the same model seed (positive
    favours the emulator), given in units of 1e-4.
  parameters: net_*mpnn*.manifest.json n_params (emulator = n_params / n_params_rel_c4r5; Potts emulator from its
    manifest arch.n_params)
  cost: studies/ml_baselines/bench_nodeB_compiled.json (bench_throughput.py; one shared RTX A6000, both models in
    the same run; compiled MPNN = the production path; random weights): rollout s per step at B = 1320 chains, l = 64
    coarse sites (L = 128), training s per iteration at B = 3456, l = 12.
Means and s.d. over model seeds (ddof = 1); counts are of same-seed pairs.
Keys: bb.<S>.<m>.<fam>.{m,sd,n}, bb.<S>.<m>.mpnnlower, bb.<S>.dnll[.sel].{m,sd,n,emulower}, per unit bb.<t>.<m>.<fam>.s<j>;
S in nn0, j2p (J2 pooled), pottsp (Potts datasets 1-3 pooled); t in nn0, j0, j1, j2, potts, potts1, potts2; m in r200, r400, eph; bb.par.*, bb.rad.*, bb.cost.*.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = 'studies'
BENCH = f'{N}/ml_baselines/bench_nodeB_compiled.json'
BENCH_SHA = '4b246f380f0599127ce4d1fb763b650917e20f74b78cdbffd9568e5963e23adc'   # pinned 2026-12-10
SEEDS = (1, 2, 3)
SEL = {'nn0': (f'{N}/headtohead/MAIN_OUT/s0/pred/emu_s{{j}}_selection.json', f'{N}/ml_baselines/MAIN_OUT/s0/pred/mpnn_s{{j}}_selection.json'),
       'potts': (f'{N}/potts/MAIN_OUT_eq/pred/emu_s{{j}}_selection.json', f'{N}/backbone_j2_potts/OUT_potts/pred/pmpnn_s{{j}}_selection.json')}
# Potts datasets 2 and 3 (studies/potts_c12, contracts 1 and 2; docs/144)
SEL.update({f'potts{k}': (f'{N}/potts_c12/OUT_p{k}_eq/pred/emu_s{{j}}_selection.json',
                          f'{N}/potts_c12/OUT_p{k}_bb/pred/pc{k}mpnn_s{{j}}_selection.json') for k in (1, 2)})
SEL.update({f'j{k}': (f'{N}/protocol_j2/C_OUT/s{k}/pred/emu_s{{j}}_selection.json',
                      f'{N}/backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/j{k}mpnn_s{{j}}_selection.json') for k in range(3)})
# MPNN on NN data sets 1 and 2 (nc12, studies/backbone_nn_c12; emulator of the same data set: headtohead/MAIN_OUT/s<k>)
SEL.update({f'nn{k}': (f'{N}/headtohead/MAIN_OUT/s{k}/pred/emu_s{{j}}_selection.json',
                       f'{N}/backbone_nn_c12/OUT_nc{k}/s{k}/pred/n{k}mpnn_s{{j}}_selection.json') for k in (1, 2)})
MAN = {'nn0': f'{N}/ml_baselines/MAIN_OUT/s0/pred/net_mpnn_s{{j}}.manifest.json',
       'potts': f'{N}/backbone_j2_potts/OUT_potts/pred/net_pmpnn_s{{j}}.manifest.json'}
MAN.update({f'j{k}': f'{N}/backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/net_j{k}mpnn_s{{j}}.manifest.json' for k in range(3)})
MAN.update({f'nn{k}': f'{N}/backbone_nn_c12/OUT_nc{k}/s{k}/pred/net_n{k}mpnn_s{{j}}.manifest.json' for k in (1, 2)})
MAN.update({f'potts{k}': f'{N}/potts_c12/OUT_p{k}_bb/pred/net_pc{k}mpnn_s{{j}}.manifest.json' for k in (1, 2)})
POTTS = ('potts', 'potts1', 'potts2')   # Potts datasets 1-3
TASKS = ('nn0', 'j0', 'j1', 'j2') + POTTS
SYS = {'nn0': ('nn0',), 'j2p': ('j0', 'j1', 'j2'), 'pottsp': POTTS}   # pottsp: Potts datasets 1-3 pooled (as j2p); 'potts' alone = Potts dataset 1


def js(p):
    return json.loads((ROOT / p).read_text())


def values():
    import n3_ml, g1_backbones, t2_meanstd, n16_local_kernel, claim_scope, main_hand, nn0_phase
    S = {}
    for mod in (n3_ml, g1_backbones, t2_meanstd, n16_local_kernel, claim_scope, main_hand, nn0_phase):
        S.update(mod.values())
    sv = lambda k: S[k]['v']
    V = {}

    def put(k, v, fmt, src):
        k = f'bb.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ---- per unit: |r| at P = 200 and 400, phase-curve error at P = 200
    U = {}   # (task, metric, fam, seed) -> value
    for j in SEEDS:
        for f in ('emu', 'mpnn'):
            U['nn0', 'r200', f, j] = abs(sv(f'n3.r.p200.{f}.s{j}'))
            U['nn0', 'r400', f, j] = abs(sv(f'n3.r.p400.{f}.s{j}'))
            for t in ('j0', 'j1', 'j2') + POTTS:
                U[t, 'r200', f, j] = abs(sv(f'g1.{t}.{f}.s{j}.h.r'))
                U[t, 'eph', f, j] = sv(f'g1.{t}.{f}.s{j}.h.E')
                if t not in POTTS:
                    U[t, 'r400', f, j] = abs(sv(f'g1.{t}.{f}.s{j}.hs.r'))
            # NN data set 0: phase-curve error from nn0_phase.py (post hoc 2026-12-15, same definition and window; all
            # emulator and MPNN units are steady state there)
            U['nn0', 'eph', f, j] = sv(f'ph0.{f}.s{j}')
    assert not any(f'g1.{t}.emu.s{j}.hs.r' in S for t in POTTS for j in SEEDS)   # Potts: period 400 not scored
    src = {'r200': '|r|, P = 200, L = 128, cycles 8-23', 'r400': '|r|, P = 400, L = 128, cycles 5-15',
           'eph': 'phase-curve error E_m2_phase, P = 200, L = 128, cycles 8-23'}
    origin = {'nn0': 'n3.r.p<P>.<fam>.s<j> (ml_baselines/MAIN_OUT/i9/score_i9.json)', ('nn0', 'eph'): 'ph0.<fam>.s<j> (nn0_phase.py, post hoc)'}
    for (t, m, f, j), v in U.items():
        put(f'{t}.{m}.{f}.s{j}', v, '.3f', f"{src[m]}: {origin.get((t, m), origin.get(t, f'g1.{t}.<fam>.s<j> (backbone_j2_potts)'))}, {f} model seed {j}")

    # ---- one-step held-out NLL
    NLL = {}
    for t, (pe, pm) in SEL.items():
        for j in SEEDS:
            de, dm = js(pe.format(j=j)), js(pm.format(j=j))
            assert dm['chosen']['noise'] == 0.0
            assert 'per_noise' not in de and sorted(dm['per_noise']) == ['0', '0.02']
            ce = de['candidates']; cm = [c for k in dm['per_noise'] for c in dm['per_noise'][k]['candidates']]
            assert any(abs(c['val_nll'] - de['chosen']['val_nll']) < 1e-12 for c in ce)
            assert any(abs(c['val_nll'] - dm['chosen']['val_nll']) < 1e-12 for c in cm)
            NLL[t, j] = dict(grid=(min(c['val_nll'] for c in ce), min(c['val_nll'] for c in cm)),
                             sel=(de['chosen']['val_nll'], dm['chosen']['val_nll']))
            for kind in ('grid', 'sel'):
                e, mm = NLL[t, j][kind]
                put(f'{t}.dnll{"" if kind == "grid" else ".sel"}.s{j}', 1e4 * (mm - e), '+.1f',
                    f'{pm.format(j=j)} minus {pe.format(j=j)}: val_nll ({"lowest over all candidates, both MPNN training-noise levels" if kind == "grid" else "selected checkpoint"}), x 1e4')
    # the NN training set 0 selected-checkpoint NLLs are the ones of n3_ml (n3.nll.*)
    for f, i in (('emu', 0), ('mpnn', 1)):
        x = [NLL['nn0', j]['sel'][i] for j in SEEDS]
        assert abs(min(x) - sv(f'n3.nll.{f}.min')) < 1e-12 and abs(max(x) - sv(f'n3.nll.{f}.max')) < 1e-12

    # ---- per system: mean, s.d. (ddof = 1), n, counts of same-seed pairs
    def ms(name, x, fmt, s):
        x = np.asarray(x, float)
        put(f'{name}.m', x.mean(), fmt, f'{s}; mean over units'); put(f'{name}.sd', x.std(ddof=1), fmt.lstrip('+'), f'{s}; s.d. (ddof = 1)')
        put(f'{name}.n', len(x), 'd', f'{s}; units')

    for Sn, ts in SYS.items():
        for m in ('r200', 'r400', 'eph'):
            if (ts[0], m, 'emu', 1) not in U:
                continue
            for f in ('emu', 'mpnn'):
                ms(f'{Sn}.{m}.{f}', [U[t, m, f, j] for t in ts for j in SEEDS], '.3f', f'{src[m]}, {f}, {Sn}')
            put(f'{Sn}.{m}.mpnnlower', sum(U[t, m, 'mpnn', j] < U[t, m, 'emu', j] for t in ts for j in SEEDS), 'd',
                f'{src[m]}, {Sn}: same-seed pairs with the MPNN value below the emulator value')
            put(f'{Sn}.{m}.mpnnhigher', sum(U[t, m, 'mpnn', j] > U[t, m, 'emu', j] for t in ts for j in SEEDS), 'd',
                f'{src[m]}, {Sn}: same-seed pairs with the MPNN value above the emulator value')
        for kind, suf in (('grid', ''), ('sel', '.sel')):
            d = [1e4 * (NLL[t, j][kind][1] - NLL[t, j][kind][0]) for t in ts for j in SEEDS]
            ms(f'{Sn}.dnll{suf}', d, '+.1f', f'held-out NLL MPNN - emulator ({kind}), x 1e-4 nats per coarse site, {Sn}')
            put(f'{Sn}.dnll{suf}.emulower', sum(x > 0 for x in d), 'd', f'same: pairs with the emulator NLL lower ({kind})')
            put(f'{Sn}.dnll{suf}.mpnnlower', sum(x < 0 for x in d), 'd', f'same: pairs with the MPNN NLL lower ({kind})')
        put(f'{Sn}.n', 3 * len(ts), 'd', f'units (training sets x model seeds), {Sn}')

    # ---- consistency with existing keys
    for t in ('j0', 'j1', 'j2', 'nn0') + POTTS:
        for f in ('emu', 'mpnn'):
            x = [U[t, 'r200', f, j] for j in SEEDS]
            assert abs(np.mean(x) - sv(f't2.{t}.{f}.m')) < 1e-12 and abs(np.std(x, ddof=1) - sv(f't2.{t}.{f}.sd')) < 1e-12, (t, f)
    assert V['bb.j2p.r200.mpnnlower']['v'] == sv('g1.h.mpnn.j2.d.neg')
    assert V['bb.pottsp.r200.mpnnlower']['v'] == sv('g1.h.mpnn.potts.d.n') - sv('g1.h.mpnn.potts.d.pos')
    assert V['bb.nn0.r200.mpnnlower']['v'] == sv('n3.i9.mpnn.d.n') - sv('n3.i9.mpnn.d.pos')
    # text (docs/137): on J2 the MPNN's lead is confined to |r| at P = 200
    assert V['bb.j2p.r200.mpnnlower']['v'] >= 8 and V['bb.j2p.eph.mpnnlower']['v'] <= 2 and V['bb.j2p.dnll.emulower']['v'] == 9
    assert abs(V['bb.j2p.r400.mpnn.m']['v'] - V['bb.j2p.r400.emu.m']['v']) < V['bb.j2p.r400.emu.sd']['v']   # 'about equal'
    # text: the emulator is more accurate on NN training set 0 and Potts (seed-mean |r| at P = 200; Potts also E_phase)
    assert V['bb.nn0.r200.emu.m']['v'] < V['bb.nn0.r200.mpnn.m']['v'] and V['bb.pottsp.r200.emu.m']['v'] < V['bb.pottsp.r200.mpnn.m']['v']
    assert V['bb.pottsp.eph.emu.m']['v'] < V['bb.pottsp.eph.mpnn.m']['v']

    # ---- parameters and receptive radius
    npar = {}
    for t, p in MAN.items():
        for j in SEEDS:
            d = js(p.format(j=j))
            assert d['arch']['family'] == 'mpnn' and d['arch']['steps'] == 7 and d['arch']['width'] == 32 and d['arch']['noise'] == 0.0
            npar.setdefault(t, set()).add(d['n_params'])
            if t not in POTTS:
                e = d['n_params'] / d['n_params_rel_c4r5']
                assert abs(e - round(e)) < 1e-6; npar.setdefault('emu', set()).add(round(e))
    assert all(len(v) == 1 for v in npar.values()) and npar['nn0'] == npar['nn1'] == npar['nn2'] == npar['j0'] == npar['j1'] == npar['j2'], npar
    assert npar['potts'] == npar['potts1'] == npar['potts2'], npar
    pe = {js(f'{N}/{d}/pred/net_emu_s{j}.manifest.json')['arch']['n_params'] for j in SEEDS
          for d in ('potts/MAIN_OUT_eq', 'potts_c12/OUT_p1_eq', 'potts_c12/OUT_p2_eq')}
    pa = js(f'{N}/potts/MAIN_OUT_eq/pred/net_emu_s1.manifest.json')['arch']
    assert len(pe) == 1 and pa['rf'] == 5 and pa['ar'] == 4 and pa['hist'] == 1
    (emu,), (mp,), (pm,), (pe,) = npar['emu'], npar['nn0'], npar['potts'], pe
    assert emu == sv('n16.gate.ref.np') == 46085
    put('par.emu', emu, ',d', 'MPNN manifests n_params / n_params_rel_c4r5 (= n16 GATE_TABLE C4r5), Ising')
    put('par.mpnn', mp, ',d', 'net_*mpnn_s*.manifest.json n_params (NN training sets 0-2 and J2 training sets 0-2)')
    put('par.potts.emu', pe, ',d', 'potts/MAIN_OUT_eq and potts_c12/OUT_p{1,2}_eq pred/net_emu_s*.manifest.json arch.n_params (equal)')
    put('par.potts.mpnn', pm, ',d', 'backbone_j2_potts/OUT_potts and potts_c12/OUT_p{1,2}_bb pred/net_*mpnn_s*.manifest.json n_params (equal)')
    put('rad.emu', (5 - 1) // 2, 'd', 'coarse-lattice receptive radius of AR4-RF5 per output stage: (RF - 1) / 2')
    put('rad.mpnn', 7, 'd', 'MPNN: seven processor steps of one hop on the eight-neighbour graph (manifest arch.steps)')
    # dilated ResNet (NN training set 0 and J2 training sets 0-2): parameter count and receptive radius from the manifests
    dpar, ddil = set(), set()
    for p_ in [f'{N}/ml_baselines/MAIN_OUT/s0/pred/net_dilres_s{{j}}.manifest.json'] + \
              [f'{N}/backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/net_j{k}dilres_s{{j}}.manifest.json' for k in range(3)]:
        for j in SEEDS:
            d = js(p_.format(j=j))
            assert d['arch']['family'] == 'dilres'
            dpar.add(d['n_params']); ddil.add(tuple(d['arch']['dilations']))
    assert len(dpar) == 1 and ddil == {(1, 2, 4, 8, 4, 2, 1)}, (dpar, ddil)
    put('par.dilres', dpar.pop(), ',d', 'net_*dilres_s*.manifest.json n_params (NN training set 0 and J2 training sets 0-2)')
    put('rad.dilres', sum(ddil.pop()), 'd', 'dilated ResNet: 3x3 convolutions with dilations 1,2,4,8,4,2,1 (manifest arch.dilations); radius = sum of dilations')
    # receptive diameter on the coarse lattice (2 x radius + 1) against the side of the coarse training lattices
    # (author request 2026-12-15, supplementary backbone description; a geometric fact, no causal reading)
    rad = {k: V[f'bb.rad.{k}']['v'] for k in ('emu', 'mpnn', 'dilres')}   # the keys put above
    tsz = {tuple(js(p_.format(j=j))['train_settings']['train_sizes'])
           for p_ in [f'{N}/ml_baselines/MAIN_OUT/s0/pred/net_dilres_s{{j}}.manifest.json'] +
           [f'{N}/backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/net_j{k}dilres_s{{j}}.manifest.json' for k in range(3)] for j in SEEDS}
    assert tsz == {(16, 24)}, tsz
    BLOCK = 2   # coarse field = 2 x 2 block average (main text sec. setup): coarse side = L / 2
    for L_ in (16, 24):
        put(f'coarse.side.L{L_}', L_ // BLOCK, 'd', f'side of the coarse training lattice at L = {L_}: L / 2 (train_sizes of the dilated-ResNet manifests)')
    for k, r in rad.items():
        put(f'diam.{k}', 2 * r + 1, 'd', f'coarse-lattice receptive diameter = 2 x bb.rad.{k} + 1')
    assert 2 * rad['dilres'] + 1 > 2 * rad['mpnn'] + 1 > max(16, 24) // BLOCK > 2 * rad['emu'] + 1   # MPNN (15) also exceeds 12

    # ---- cost on one GPU (same run)
    assert hashlib.sha256((ROOT / BENCH).read_bytes()).hexdigest() == BENCH_SHA, f'{BENCH} changed'
    b = js(BENCH)
    assert b['device'] == 'NVIDIA RTX A6000'
    st = {k: {(x['B'], x['l']): x['s_per_step'] for x in v} for k, v in b['step'].items()}
    re_, rm = st['emu_C4r5'][1320, 64], st['mpnn_compiled'][1320, 64]
    te, tm = b['train']['emu_C4r5'], b['train']['mpnn_compiled']
    assert te['B'] == tm['B'] == 3456 and te['l'] == tm['l'] == 12
    put('cost.roll.emu', re_, '.2f', f'{BENCH} step.emu_C4r5 (B 1320, l 64 = L 128) s_per_step')
    put('cost.roll.mpnn', rm, '.2f', f'{BENCH} step.mpnn_compiled (B 1320, l 64) s_per_step')
    put('cost.roll.ratio', rm / re_, '.1f', 'same: MPNN / emulator')
    put('cost.roll32.ratio', st['mpnn_compiled'][5184, 32] / st['emu_C4r5'][5184, 32], '.1f', f'{BENCH}: B 5184, l 32 (L 64), MPNN / emulator')
    assert (5184, 32) in st['emu_C4r5'] and (5184, 32) in st['mpnn_compiled']
    put('cost.chains32', 5184, ',d', f'{BENCH}: chains of the L = 64 (l = 32) rollout bench (bb.cost.roll32.ratio)')
    put('cost.chains', 1320, ',d', f'{BENCH}: chains of the rollout bench (= chains of the NN training set 0 drive)')
    put('cost.train.emu', te['s_per_iter'], '.2f', f'{BENCH} train.emu_C4r5 s_per_iter (B 3456, l 12)')
    put('cost.train.mpnn', tm['s_per_iter'], '.2f', f'{BENCH} train.mpnn_compiled s_per_iter')
    put('cost.train.ratio', tm['s_per_iter'] / te['s_per_iter'], '.1f', 'same: MPNN / emulator')
    assert abs(b['rel_cost_vs_emu']['mpnn_compiled'][0] - rm / re_) < 1e-9 and abs(b['rel_train_cost_vs_emu']['mpnn_compiled'] - tm['s_per_iter'] / te['s_per_iter']) < 1e-9
    assert 4 <= rm / re_ <= 6 and 4 <= tm['s_per_iter'] / te['s_per_iter'] <= 6   # text: 'four to six times'

    global V_OLD
    V_OLD = dict(V)
    V.update(all_models(S, sv, put, NLL))
    V.update(rollval())
    return V


# ======================================================================================================================
# Rollout-validation score of the selected (rolled-out) checkpoints (full review 2026-12-22, R-09c): the selection
# criterion itself, E_U4 + E_m2 averaged over L = 16 and 24 against the validation chains, as stored at selection time.
#   emulator                 <emu>_selection.json  rollout_val[chosen.name].score
#   MPNN, dilated ResNet     <m>_selection.json    per_noise[chosen.noise].score (= its rollout_val[chosen.name].score)
# Keys bb.veq.<S>.<f>.{min,max} over the units of system S (nn0: NN dataset 1, 3 model seeds; j2: J2 = 0.5 datasets 1-3,
# 9 units; potts: Potts datasets 1-3, 9 units), f in emu, dilres, mpnn.
VEQ_SYS = {'nn0': ('nn0',), 'j2': ('j0', 'j1', 'j2'), 'potts': POTTS}
# review report section 5.3.2 (min, max per system and family, four decimals)
VEQ_REPORT = {('nn0', 'emu'): (0.0136, 0.0164), ('nn0', 'dilres'): (0.0160, 0.0174), ('nn0', 'mpnn'): (0.0177, 0.0197),
              ('j2', 'emu'): (0.0179, 0.0252), ('j2', 'dilres'): (0.0145, 0.0216), ('j2', 'mpnn'): (0.0170, 0.0233),
              ('potts', 'emu'): (0.0099, 0.0126), ('potts', 'dilres'): (0.0104, 0.0153), ('potts', 'mpnn'): (0.0117, 0.0204)}


def rollval():
    W = {}
    sc, vsha, nsplit = {}, {}, {}
    for t in TASKS:
        for j in SEEDS:
            for f, path in (('emu', SEL[t][0]), ('mpnn', SEL[t][1]), ('dilres', DSEL[t])):
                s = js(path.format(j=j)); ch = s['chosen']
                if f == 'emu':
                    rv, split = s['rollout_val'], s['split']
                    assert s['criterion'] == 'rollout_val' and 'per_noise' not in s
                else:
                    pn = [v for k, v in s['per_noise'].items() if float(k) == float(ch['noise'])]
                    assert len(pn) == 1 and pn[0]['chosen']['name'] == ch['name'] and pn[0]['chosen']['val_nll'] == ch['val_nll']
                    # overall rule: the training-noise level with the lower rollout-validation score
                    assert pn[0]['score'] == min(v['score'] for v in s['per_noise'].values())
                    rv, split = pn[0]['rollout_val'], pn[0].get('split')
                    assert abs(pn[0]['score'] - rv[ch['name']]['score']) < 1e-12
                x = rv[ch['name']]
                # same criterion for every family: two validation entries (L = 16, 24), score = mean over the two sizes of E_U4 + E_m2
                assert sorted(x['detail']) == ['entry0_L16', 'entry1_L24']
                assert abs(x['score'] - sum(e['E_U4'] + e['E_m2'] for e in x['detail'].values()) / 2) < 1e-9
                # the selected checkpoint has the lowest score of its candidate grid, or is tied with it within the rule
                assert x['score'] <= min(v['score'] for v in rv.values()) + 1e-12 or ch['name'] in (s if f == 'emu' else pn[0]).get('tied_within_k_se', (s if f == 'emu' else pn[0]).get('tied', [])), (t, f, j)
                if split is not None:   # same validation split sizes for every family where the file records them
                    assert [(e['kind'], e['n_train'], e['n_val'], e['overlap']) for e in split if e['kind'] == 'eq'] == [('eq', 3456, 1152, 0)] * 2, (t, f, j)
                    # and the same validation chains for every family and model seed of a dataset
                    assert vsha.setdefault(t, [e['val_idx_sha256'] for e in split]) == [e['val_idx_sha256'] for e in split], (t, f, j)
                    nsplit[f] = nsplit.get(f, 0) + 1
                    assert f == 'emu' or t in POTTS
                sc[t, f, j] = x['score']
    # the emulator files record the split for every unit; the backbone files record it on the Potts datasets only (there
    # it is identical to the emulator's). On NN and J2 = 0.5 the backbone selection files carry no split record, so the
    # identity of the validation chains is not checked here for those units.
    assert nsplit == {'emu': 21, 'mpnn': 9, 'dilres': 9}, nsplit
    for S_, ts in VEQ_SYS.items():
        for f in ('emu', 'dilres', 'mpnn'):
            v = [sc[t, f, j] for t in ts for j in SEEDS]
            src = {'emu': 'emu_s*_selection.json rollout_val[chosen].score', 'mpnn': '*mpnn_s*_selection.json per_noise[chosen.noise].score',
                   'dilres': '*dilres_s*_selection.json per_noise[chosen.noise].score'}[f]
            for q, fn in (('min', min), ('max', max)):
                assert f'bb.veq.{S_}.{f}.{q}' not in W
                W[f'bb.veq.{S_}.{f}.{q}'] = dict(v=float(fn(v)), fmt='.4f', src=f'rollout-validation score of the selected checkpoints, {S_} ({len(v)} units), {src}: {q}')
            lo, hi = VEQ_REPORT[S_, f]
            assert abs(min(v) - lo) < 5.1e-5 and abs(max(v) - hi) < 5.1e-5, (S_, f, min(v), max(v))
    # text: the scores do not separate the backbones from the emulator - the dilated ResNet range overlaps the emulator
    # range on every system, and lies below the emulator's largest value on J2 = 0.5
    g = lambda S_, f, q: W[f'bb.veq.{S_}.{f}.{q}']['v']
    assert all(g(S_, 'dilres', 'min') < g(S_, 'emu', 'max') for S_ in VEQ_SYS)
    assert g('j2', 'dilres', 'max') < g('j2', 'emu', 'max')
    return W


# ======================================================================================================================
# All one-step transition models per data set (figure fig:backbones, 2026-12-10): emulator, MPNN, dilated ResNet,
# 18- and 22-parameter kernels on each data set (NN 0, 1, 2; J2 = 0.5 0, 1, 2; Potts), and the non-neural local
# kernels with their own emulator checkpoint (own reference, cycles 24-47; n16).
# Status of a (data set, metric, method) cell: 'ok' (values of the steady-state units), 'notrun' (method not trained or
# protocol not run on this data set), 'refns' (periodic stationarity of the reference not established on the window),
# 'notcomputed' (the quantity was not computed for this data set: NLL of the 18- and 22-parameter kernels; the
# phase-curve error of NN data set 0 was added post hoc on 2026-12-15, nn0_phase.py). Units whose own periodic stationarity is not established are left out and counted
# in n (n of N planned).
# Keys: bb.<t>.<m>.<f>.{m,sd,n,N} (learned, three model seeds) or .v (kernel, one fit) and per unit .s<j>;
#       bb.<t>.<m>.<f>.status (0 ok, 1 not run, 2 reference not steady, 3 not computed) for the figure;
#       bb.<t>.dnlld[.sel].s<j>, bb.<t>.dnlld.{m,sd} (dilated ResNet minus emulator, same model seed, x 1e-4);
#       bb.<t>.dnll.{m,sd} for t in j0, j1, j2 (MPNN, per data set);
#       bb.lk.<K>.<m> (n16 kernel sub-column; K in C4r5 B1 B2 B3 B3p B4c B4; m r200 r400 eph; .st), bb.lk.<K>.dnll[.sel].
# t in nn0 nn1 nn2 j0 j1 j2 potts; m in r200 r400 eph; f in emu mpnn dilres m3 m3c4.
# ======================================================================================================================
T7 = ('nn0', 'nn1', 'nn2', 'j0', 'j1', 'j2', 'potts', 'potts1', 'potts2')
F5 = ('emu', 'mpnn', 'dilres', 'm3', 'm3c4')
STATUS = {'ok': 0, 'notrun': 1, 'refns': 2, 'notcomputed': 3}
REP = {'nn1': f'{N}/protocol/REP_OUT_s1/score.json', 'nn2': f'{N}/protocol/REP_OUT_s2/score.json'}
LK = ('C4r5', 'B1', 'B2', 'B3', 'B3p', 'B4c', 'B4')
DSEL = {'nn0': f'{N}/ml_baselines/MAIN_OUT/s0/pred/dilres_s{{j}}_selection.json', 'potts': f'{N}/backbone_j2_potts/OUT_potts/pred/pdilres_s{{j}}_selection.json'}
DSEL.update({f'j{k}': f'{N}/backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/j{k}dilres_s{{j}}_selection.json' for k in range(3)})
DSEL.update({f'potts{k}': f'{N}/potts_c12/OUT_p{k}_bb/pred/pc{k}dilres_s{{j}}_selection.json' for k in (1, 2)})


def all_models(S, sv, put0, NLL):
    import g1_backbones
    W = {}
    NNFLOOR = {}

    def put(k, v, fmt, src):
        assert f'bb.{k}' not in W, k
        W[f'bb.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    U, ST, SRC = {}, {}, {}   # U[(t, m, f, j)] value (|r| or E; j = 0 for a kernel fit), ST[(t, m, f)] status
    PK = {'r200': 'hyst_L128', 'r400': 'hystslow_L128'}
    EMU = {1: 'emu', 2: 'emu_s2', 3: 'emu_s3'}
    # ---- NN data set 0 (ml_baselines i9 score: emulator, MPNN, dilated ResNet; kernels from the protocol score, identical)
    s9 = js(f'{N}/ml_baselines/MAIN_OUT/i9/score_i9.json')['protocols']
    for m, pk, tag in (('r200', 'hyst_L128', 'p200'), ('r400', 'hystslow_L128', 'p400')):
        cyc = s9[pk]['cycles']; assert cyc['truth_test']['passed']
        for f in ('emu', 'mpnn', 'dilres'):
            ST['nn0', m, f] = 'ok'
            for j in SEEDS:
                k = f'n3.r.{tag}.{f}.s{j}'
                u = EMU[j] if f == 'emu' else f'{f}_s{j}'
                if k in S:
                    assert cyc['methods'][u]['stationary_test']['passed']
                    U['nn0', m, f, j] = abs(sv(k))
                else:   # dilated ResNet model seed 1 at P = 200: periodic stationarity not established
                    assert (f, tag, j) == ('dilres', 'p200', 1) and not cyc['methods'][u]['stationary_test']['passed']
        for f in ('m3', 'm3c4'):
            c = cyc['methods'][f]; assert c['stationary_test']['passed']
            assert abs(c['rel_A_m'] - sv(f'mt.tp.r.{"hyst" if tag == "p200" else "hystslow"}.{f}')) < 1e-12
            ST['nn0', m, f] = 'ok'; U['nn0', m, f, 0] = abs(c['rel_A_m'])
        SRC['nn0', m] = f'{N}/ml_baselines/MAIN_OUT/i9/score_i9.json {pk} (= n3.r.*, mt.tp.r.*)'
    # ---- NN data sets 1 and 2 (protocol REP_OUT_s1/s2): emulator and the two parametric kernels; MPNN from the nc12 score
    #      (backbone_nn_c12/OUT_nc<k>/i9/score_i9.json, against the same references; its verdicts equal REP_OUT's, asserted
    #      here); phase-curve error at P = 200 from nc12 nc_post.json (G1 phase_metrics.compute, as for J2 and Potts)
    import nc12
    nc12.load()   # sha256 pins and structure checks of the nc12 outputs
    for t, p in REP.items():
        k = int(t[2])
        sc = js(p)['protocols']
        sn = js(f'{N}/backbone_nn_c12/OUT_nc{k}/i9/score_i9.json')['protocols']
        ph = js(f'{N}/backbone_nn_c12/OUT_nc{k}/i9/nc_post.json')['phase']['protocols']['hyst_L128']
        for m, pk in PK.items():
            cyc, cn = sc[pk]['cycles'], sn[pk]['cycles']
            assert cyc['truth_test']['passed'] == cn['truth_test']['passed']
            for u in (['emu', 'emu_s2', 'emu_s3', 'm3', 'm3c4'] if cyc['truth_test']['passed'] else []):
                assert cyc['methods'][u]['stationary_test']['passed'] == cn['methods'][u]['stationary_test']['passed']
                if cyc['methods'][u]['stationary_test']['passed']:
                    assert abs(cyc['methods'][u]['rel_A_m'] - cn['methods'][u]['rel_A_m']) < 1e-9
            ST[t, m, 'dilres'] = 'notrun'
            if not cyc['truth_test']['passed']:
                assert (t, m) == ('nn1', 'r200')
                for f in ('emu', 'mpnn', 'm3', 'm3c4'):
                    ST[t, m, f] = 'refns'
                continue
            for f in ('emu', 'm3', 'm3c4'):
                ST[t, m, f] = 'ok'
                for j in (SEEDS if f == 'emu' else (0,)):
                    c = cyc['methods'][EMU[j] if f == 'emu' else f]
                    if c['stationary_test']['passed']:
                        U[t, m, f, j] = abs(c['rel_A_m'])
            ST[t, m, 'mpnn'] = 'ok'
            for j in SEEDS:
                c = cn['methods'][f'n{k}mpnn_s{j}']
                if c['stationary_test']['passed']:
                    U[t, m, 'mpnn', j] = abs(c['rel_A_m'])
            SRC[t, m] = f'{p} {pk}; MPNN: backbone_nn_c12/OUT_nc{k}/i9/score_i9.json'
        # phase-curve error at P = 200 (steady-state units only; data set 1: reference not periodic-stationary)
        pm = ph['methods']
        if not sn['hyst_L128']['cycles']['truth_test']['passed']:
            assert t == 'nn1' and all(v['class'] == 'finite_window' for v in pm.values())
            for f in ('emu', 'mpnn', 'm3', 'm3c4'):
                ST[t, 'eph', f] = 'refns'
        else:
            for f in ('emu', 'mpnn', 'm3', 'm3c4'):
                ST[t, 'eph', f] = 'ok'
                for j in (SEEDS if f in ('emu', 'mpnn') else (0,)):
                    u = EMU[j] if f == 'emu' else f'n{k}mpnn_s{j}' if f == 'mpnn' else f
                    if pm[u]['class'] == 'steady_state':
                        assert sn['hyst_L128']['cycles']['methods'][u]['stationary_test']['passed']
                        U[t, 'eph', f, j] = pm[u]['E_m2_phase']
            fl = {round(v['noise_floor'], 12) for u, v in pm.items() if u not in ('relax', 'fss_t')}
            assert len(fl) == 1
            NNFLOOR[t] = pm['emu']['noise_floor']
            SRC[t, 'eph'] = f'backbone_nn_c12/OUT_nc{k}/i9/nc_post.json phase hyst_L128'
        ST[t, 'eph', 'dilres'] = 'notrun'
        if t == 'nn2':
            for j in SEEDS:
                k = f'cs.rep.nn2.s{j}.r'
                assert (k in S) == (('nn2', 'r200', 'emu', j) in U)
                if k in S:
                    assert abs(abs(sv(k)) - U['nn2', 'r200', 'emu', j]) < 1e-12
    # ---- J2 = 0.5 data sets 0-2 and Potts (backbone_j2_potts scores with phase_metrics_v2; loaded with g1's binding checks)
    for t in ('j0', 'j1', 'j2') + POTTS:
        sp, sc, ph, units, emu = g1_backbones.load(t)
        for m, pk in list(PK.items()) + [('eph', 'hyst_L128')]:
            if pk not in sc['protocols']:
                assert t in POTTS and m == 'r400'
                for f in F5:
                    ST[t, m, f] = 'notrun'
                continue
            cyc = sc['protocols'][pk]['cycles']; pe = ph['protocols'][pk]['methods']
            assert cyc['truth_test']['passed']
            gk = {'r200': 'h.r', 'r400': 'hs.r', 'eph': 'h.E'}[m]
            for f in ('emu', 'mpnn', 'dilres'):
                ST[t, m, f] = 'ok'
                for j in SEEDS:
                    U[t, m, f, j] = abs(sv(f'g1.{t}.{f}.s{j}.{gk}'))
                    u = emu[j] if f == 'emu' else units[f, j]
                    assert pe[u]['class'] == 'steady_state'
                    raw = cyc['methods'][u]['rel_A_m'] if m != 'eph' else pe[u]['E_m2_phase']
                    assert abs(abs(raw) - U[t, m, f, j]) < 1e-12
            for f in ('m3', 'm3c4'):
                if t in POTTS:
                    ST[t, m, f] = 'notrun'; continue
                ST[t, m, f] = 'ok'
                if pe[f]['class'] == 'steady_state':
                    U[t, m, f, 0] = abs(cyc['methods'][f]['rel_A_m'] if m != 'eph' else pe[f]['E_m2_phase'])
                else:   # 22-parameter kernel at P = 400 on J2: its periodic stationarity is not established
                    assert (f, m) == ('m3c4', 'r400') and not cyc['methods'][f]['stationary_test']['passed']
            SRC[t, m] = f'{sp} + phase_metrics_v2.json {pk}'
        if t == 'j0':   # the J2 data set 0 kernels equal those of the protocol_j2 score quoted in the text
            assert abs(U['j0', 'r200', 'm3', 0] - abs(sv('mt.j2.r.m3'))) < 1e-12 and abs(U['j0', 'r200', 'm3c4', 0] - abs(sv('mt.j2.r.m3c4'))) < 1e-12
    # NN data set 0: phase-curve error at P = 200 from nn0_phase.py (post hoc 2026-12-15, after the Audit audit of figure 1:
    # same definition, reference and window as the other data sets; steady-state classes from score_i9.json)
    for f in F5:
        ST['nn0', 'eph', f] = 'ok'
        if f in ('m3', 'm3c4'):
            U['nn0', 'eph', f, 0] = sv(f'ph0.{f}.v'); continue
        for j in SEEDS:
            u = EMU[j] if f == 'emu' else f'{f}_s{j}'
            assert bool(sv(f'ph0.{f}.s{j}.st')) == s9['hyst_L128']['cycles']['methods'][u]['stationary_test']['passed']
            if sv(f'ph0.{f}.s{j}.st'):
                U['nn0', 'eph', f, j] = sv(f'ph0.{f}.s{j}')
    SRC['nn0', 'eph'] = 'nn0_phase.py (ph0.*; ml_baselines/MAIN_OUT/i9 and protocol/MAIN_OUT arrays, post hoc)'
    NNFLOOR['nn0'] = sv('ph0.floor')
    # NN data sets 0 and 2 pooled (figure 1(d), introduction): same-seed pairs with both units steady state; the emulator has
    # the smaller phase-curve error in every pair (asserted: the introduction says 'all')
    pr = [(t, j) for t in ('nn0', 'nn2') for j in SEEDS if (t, 'eph', 'emu', j) in U and (t, 'eph', 'mpnn', j) in U]
    assert pr == [('nn0', 1), ('nn0', 2), ('nn0', 3), ('nn2', 2)], pr
    put('nnp.eph.npairs', len(pr), 'd', 'phase-curve error, P = 200: same-seed pairs of the emulator and the MPNN, NN data sets 0 and 2, both steady state')
    put('nnp.eph.mpnnhigher', sum(U[t, 'eph', 'mpnn', j] > U[t, 'eph', 'emu', j] for t, j in pr), 'd', 'same: pairs with the MPNN value above the emulator value')
    assert W['bb.nnp.eph.mpnnhigher']['v'] == W['bb.nnp.eph.npairs']['v']
    ne = [sum((t, 'eph', f, j) in U for t in ('nn0', 'nn2') for j in SEEDS) for f in ('emu', 'mpnn')]
    assert ne == [5, 5], ne
    put('nnp.eph.n', ne[0], 'd', 'phase-curve error, P = 200: steady-state units per model (emulator = MPNN), NN data sets 0 and 2 (figure 1(d))')
    assert all((t, m, f) in ST for t in T7 for m in ('r200', 'r400', 'eph') for f in F5)
    # the learned-simulator values are the t2 / earlier bb keys
    for t in ('nn0', 'j0', 'j1', 'j2') + POTTS:
        for f in ('emu', 'mpnn', 'dilres'):
            x = [U[t, 'r200', f, j] for j in SEEDS if (t, 'r200', f, j) in U]
            assert abs(np.mean(x) - sv(f't2.{t}.{f}.m')) < 1e-12 and len(x) == sv(f't2.{t}.{f}.n')
    x = [U['nn2', 'r200', 'emu', j] for j in SEEDS if ('nn2', 'r200', 'emu', j) in U]
    assert abs(np.mean(x) - sv('t2.nn2.emu.m')) < 1e-12 and len(x) == sv('t2.nn2.emu.n') == 2

    desc = {'r200': '|r|, P = 200, L = 128, cycles 8-23', 'r400': '|r|, P = 400, L = 128, cycles 5-15', 'eph': 'phase-curve error, P = 200, L = 128, cycles 8-23'}
    for (t, m, f), st in ST.items():
        put(f'{t}.{m}.{f}.status', STATUS[st], 'd', f'{desc[m]}, {t}, {f}: 0 ok, 1 not run, 2 reference not periodic-stationary, 3 not computed')
        if st != 'ok':
            continue
        s = f'{desc[m]}: {SRC[t, m]}, {f}'
        if f in ('m3', 'm3c4'):
            put(f'{t}.{m}.{f}.n', int((t, m, f, 0) in U), 'd', s + ': steady-state fits (of one)')
            if (t, m, f, 0) in U:
                put(f'{t}.{m}.{f}.v', U[t, m, f, 0], '.2f', s)
            continue
        x = [U[t, m, f, j] for j in SEEDS if (t, m, f, j) in U]
        for j in SEEDS:
            if (t, m, f, j) in U and f'bb.{t}.{m}.{f}.s{j}' not in V_OLD:
                put(f'{t}.{m}.{f}.s{j}', U[t, m, f, j], '.3f', s + f' model seed {j}')
        if f'bb.{t}.{m}.{f}.m' not in V_OLD:
            fmt = '.1f' if np.mean(x) > 1 else '.3f'
            put(f'{t}.{m}.{f}.m', float(np.mean(x)), fmt, s + ': mean over steady-state model seeds')
            if len(x) > 1:
                put(f'{t}.{m}.{f}.sd', float(np.std(x, ddof=1)), fmt, s + ': s.d. (ddof = 1)')
            put(f'{t}.{m}.{f}.n', len(x), 'd', s + ': steady-state model seeds (of three)')
        else:
            assert abs(V_OLD[f'bb.{t}.{m}.{f}.m']['v'] - np.mean(x)) < 1e-12 and V_OLD[f'bb.{t}.{m}.{f}.n']['v'] == len(x)
    # ---- dilated ResNet held-out NLL against the emulator of the same model seed (same files and definitions as the MPNN)
    for t, pd in DSEL.items():
        pe = SEL[t][0]
        for j in SEEDS:
            de, dd = js(pe.format(j=j)), js(pd.format(j=j))
            assert dd['chosen']['noise'] == 0.0
            assert sorted(dd['per_noise']) == ['0', '0.02']
            cd = [c for k in dd['per_noise'] for c in dd['per_noise'][k]['candidates']]
            assert any(abs(c['val_nll'] - dd['chosen']['val_nll']) < 1e-12 for c in cd)
            e_grid, e_sel = NLL[t, j]['grid'][0], NLL[t, j]['sel'][0]
            put(f'{t}.dnlld.s{j}', 1e4 * (min(c['val_nll'] for c in cd) - e_grid), '+.1f', f'{pd.format(j=j)} minus {pe.format(j=j)}: lowest val_nll over all candidates (both training-noise levels), x 1e4')
            put(f'{t}.dnlld.sel.s{j}', 1e4 * (dd['chosen']['val_nll'] - e_sel), '+.1f', f'same, selected checkpoints, x 1e4')
        for suf in ('', '.sel'):
            d = [W[f'bb.{t}.dnlld{suf}.s{j}']['v'] for j in SEEDS]
            put(f'{t}.dnlld{suf}.m', float(np.mean(d)), '+.1f', f'dilated ResNet minus emulator held-out NLL{suf}, {t}: mean over model seeds, x 1e-4')
            put(f'{t}.dnlld{suf}.sd', float(np.std(d, ddof=1)), '.1f', 'same, s.d. (ddof = 1)')
            put(f'{t}.dnlld{suf}.emulower', sum(v > 0 for v in d), 'd', 'same: pairs with the emulator NLL lower')
    x = [js(DSEL['nn0'].format(j=j))['chosen']['val_nll'] for j in SEEDS]
    assert abs(min(x) - sv('n3.nll.dilres.min')) < 1e-12 and abs(max(x) - sv('n3.nll.dilres.max')) < 1e-12
    for t in ('nn1', 'nn2', 'j0', 'j1', 'j2'):
        for suf in ('', '.sel'):
            d = [V_OLD[f'bb.{t}.dnll{suf}.s{j}']['v'] for j in SEEDS]
            put(f'{t}.dnll{suf}.m', float(np.mean(d)), '+.1f', f'MPNN minus emulator held-out NLL{suf}, {t}: mean over model seeds, x 1e-4')
            put(f'{t}.dnll{suf}.sd', float(np.std(d, ddof=1)), '.1f', 'same, s.d. (ddof = 1)')
    # ---- non-neural local kernels (n16): own reference, cycles 24-47, one fit each, compared with one emulator checkpoint
    for K in LK:
        for m, key in (('r200', 'p200.r'), ('r400', 'p400.r'), ('eph', 'p200.E')):
            v = sv(f'n16.{K}.{key}')
            put(f'lk.{K}.{m}', abs(v), '.3f', f'n16.{K}.{key} ({"|r|" if m != "eph" else "phase-curve error"}; own reference, cycles 24-47)')
            put(f'lk.{K}.{m}.st', int(sv(f'n16.{K}.{key.split(".")[0]}.st')), 'd', f'n16.{K}.{key.split(".")[0]}.st: 1 steady-state, 0 finite-window')
        if K != 'C4r5':
            put(f'lk.{K}.dnll', 1e4 * sv(f'n16.gate.{K}.gapmin'), '.0f', f'n16.gate.{K}.gapmin x 1e4: lowest validation NLL over the ridge grid minus the mean of the three emulator checkpoints')
            put(f'lk.{K}.dnll.sel', 1e4 * sv(f'n16.gate.{K}.gap'), '.0f', f'n16.gate.{K}.gap x 1e4: selected ridge strength')
    put('dnlld.emulower.all', sum(W[f'bb.{t}.dnlld.emulower']['v'] for t in DSEL), 'd', 'dilated ResNet: pairs (all data sets) with the emulator lowest NLL lower')
    put('dnlld.absmax', 1e-4 * max(abs(W[f'bb.{t}.dnlld.s{j}']['v']) for t in DSEL for j in SEEDS), '.4f', 'dilated ResNet: max |lowest val_nll - emulator lowest val_nll| over all pairs (nats per coarse site)')
    assert sv('g1.h.dilres.big.ratio.min') > 10   # text: 'by more than a factor of ten'
    put('dnlld.n.all', 3 * len(DSEL), 'd', 'dilated ResNet: pairs (data sets x model seeds)')
    # text (sec. 3.6): B1-B3 range written as B3.gapmin--B1.gapmin; the two kernels without same-step conditioning share one printed value
    gm = {K: sv(f'n16.gate.{K}.gapmin') for K in ('B1', 'B2', 'B3', 'B4', 'B4c')}
    assert gm['B3'] <= gm['B2'] <= gm['B1'] and f"{gm['B4']:.4f}" == f"{gm['B4c']:.4f}", gm
    put('dnll.absmax', 1e-4 * max(abs(V_OLD[f'bb.{t}.dnll.s{j}']['v']) for t in SEL for j in SEEDS), '.4f', 'MPNN: max |lowest val_nll - emulator lowest val_nll| over all pairs, NN 0-2, J2 0-2, Potts (nats per coarse site)')
    # rolled-out (selected) checkpoints: the same differences for the checkpoints that were rolled out at L = 128
    put('dnll.sel.absmax', 1e-4 * max(abs(V_OLD[f'bb.{t}.dnll.sel.s{j}']['v']) for t in SEL for j in SEEDS), '.4f', 'MPNN: max |selected val_nll - emulator selected val_nll| over all pairs, NN 0-2, J2 0-2, Potts (nats per coarse site)')
    put('dnlld.sel.absmax', 1e-4 * max(abs(W[f'bb.{t}.dnlld.sel.s{j}']['v']) for t in DSEL for j in SEEDS), '.4f', 'dilated ResNet: max |selected val_nll - emulator selected val_nll| over all pairs (nats per coarse site)')
    # text (sec. 3.6): the rolled-out fits of the three smaller kernels span B3.gap--B1.gap; the rolled-out B3' fit lies inside
    # that range, its lowest-NLL ridge strength fails the small-system check, and the rolled-out B1-B3' fits pass it
    gs = {K: sv(f'n16.gate.{K}.gap') for K in ('B1', 'B2', 'B3', 'B3p')}
    assert gs['B3'] <= gs['B2'] <= gs['B1'] and gs['B3'] <= gs['B3p'] <= gs['B1'], gs
    t3 = js(f'{N}/local_kernel/OUT/SELECTION.json')['families']
    assert all(t3[K]['chosen']['passed'] for K in ('B1', 'B2', 'B3', 'B3p'))
    assert not min(t3['B3p']['table'], key=lambda x: x['val_nll_gap'])['passed']
    # text (per data set, no pooling): on each J2 data set the MPNN's mean |r| at P = 200 is below the emulator's, at P = 400
    # the two means differ by less than one s.d. of the emulator, and its mean phase-curve error is above the emulator's
    g = lambda k: (V_OLD.get(f'bb.{k}') or W[f'bb.{k}'])['v']
    for t in ('j0', 'j1', 'j2'):
        assert g(f'{t}.r200.mpnn.m') < g(f'{t}.r200.emu.m') and g(f'{t}.eph.mpnn.m') > g(f'{t}.eph.emu.m')
        assert abs(g(f'{t}.r400.mpnn.m') - g(f'{t}.r400.emu.m')) < g(f'{t}.r400.emu.sd')
    put('lk.eph.floor', sv('n16.p200.floor.E'), '.3f', 'n16.p200.floor.E: noise floor of the phase-curve error, P = 200, own reference')
    for t in ('j0', 'j1', 'j2') + POTTS:
        put(f'{t}.eph.floor', sv(f'g1.{t}.floor.h'), '.3f', f'g1.{t}.floor.h: noise floor of the phase-curve error, P = 200')
    for t, fl in NNFLOOR.items():
        put(f'{t}.eph.floor', fl, '.3f', (f'backbone_nn_c12 nc_post.json phase hyst_L128 noise_floor ({t})' if t != 'nn0' else 'ph0.floor (nn0_phase.py)') + ': noise floor of the phase-curve error, P = 200')
    assert [W[f'bb.lk.{K}.r200.st']['v'] for K in LK] == [1, 1, 1, 1, 0, 1, 1]   # B3' at P = 200: finite-window (open symbol)
    assert all(W[f'bb.lk.{K}.r400.st']['v'] == 1 for K in LK)
    # text: the selected emulator NLLs of the kernel study are the three NN data set 0 emulators of this figure
    ref = js(f'{N}/local_kernel/OUT/SELECTION.json')['reference']['val_nll']
    assert all(abs(ref[f'emu_s{j}'] - NLL['nn0', j]['sel'][0]) < 1e-9 for j in SEEDS)
    return W


V_OLD = {}


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for k, e in values().items():
        if '.s1' in k or '.s2' in k or '.s3' in k:
            continue
        print(k, format(e['v'], e['fmt'] if e['fmt'] != 'w' else 'd'))
