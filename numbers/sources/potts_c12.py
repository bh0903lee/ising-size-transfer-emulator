"""Three-state Potts model, datasets 2 and 3 (studies/potts_c12, contract seeds 1 and 2; PLAN r2) and the statements
about the three Potts datasets together (dataset 1 = contract 0 = n4_potts.py). Values of docs/144.

Reads only frozen outputs, every input pinned by sha256 (nothing is written):
  studies/potts_c12/OUT_p{1,2}_eq/score.json, OUT_p{1,2}_proto/score.json      scored files (same scorer as dataset 1)
  OUT_p{1,2}_proto/{truth,pred}/*_hyst_L128.npz, pred/small_hyst_L{8,16,24}.npz       window-mean m^2 (locked arrays)
  OUT_p{1,2}_eq/pred/emu_s{1,2,3}_selection.json                                       edge flags of the final selection
  OUT_p{1,2}_eq/work/runner/events.jsonl                                               GPU job time (run_ok wall_s)
Per-dataset keys use the definitions of n4_potts.dataset_values: pc.p1.* (dataset 2), pc.p2.* (dataset 3), with the same
suffixes as n4.* (dataset 1). Pooled keys pc.* give counts by sign and interval position and ranges over the nine units
(no pooled interval; PLAN section 7). Independent verification: studies/verification/potts_c12 (point estimates and
interval positions asserted below against its recomputation).
Dataset numbering: manuscript datasets 1, 2, 3 = contracts 0, 1, 2 (docs/144 'data set 0, 1, 2').
Note (docs/144 section 5, verification section 7): the time-resolved FSS prediction of dataset 3 comes from a
different Monte Carlo realization of the same small-system runs (same inputs and random labels, run on another GPU model);
datasets 1 and 2 share one prediction file. Asserted below.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import n4_potts

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
C = 'studies/potts_c12'
DS = {'p1': (f'{C}/OUT_p1_eq', f'{C}/OUT_p1_proto'), 'p2': (f'{C}/OUT_p2_eq', f'{C}/OUT_p2_proto')}
D0 = ('studies/potts/MAIN_OUT_eq', 'studies/potts/MAIN_OUT_proto')
PRE = {'d0': 'n4', 'p1': 'pc.p1', 'p2': 'pc.p2'}       # key prefix per dataset (manuscript datasets 1, 2, 3)
PIN = {   # pinned 2026-12-16 (docs/144)
    f'{C}/OUT_p1_eq/score.json': '15bab5840e863fbfe009c12ff819eb8730c1b4e6f2e4c7954902e70c35d3f135',
    f'{C}/OUT_p1_proto/score.json': '48d0d8398b7276c3ca16c958b48637bcc2161ef58b3c7ac6828a6a113c1206e5',
    f'{C}/OUT_p1_proto/truth/truth_hyst_L128.npz': '58fa06de1f91100db7b09ba2b728ae1f2b3fd5b10ad89b87171b44416a83dbf2',
    f'{C}/OUT_p1_proto/pred/emu_hyst_L128.npz': 'dd69b0c0eb4da447f2d01b2fc96cf82a3899aacfd81660f6b1fea22761c0f3f4',
    f'{C}/OUT_p1_proto/pred/emu_s2_hyst_L128.npz': '82a6f53c6dc11bca38b00c460c37397b99d1493cd87f09891adda70d68b57ff4',
    f'{C}/OUT_p1_proto/pred/emu_s3_hyst_L128.npz': '11f1e43e15cea64e115c8f4cf1ddd71272e9e878000978b51d65a975fde195ff',
    f'{C}/OUT_p1_proto/pred/fss_t_hyst_L128.npz': 'fc08fdd0f2d2832225a29d7402fd8af4af5c94eaa882315b6110d25717555395',
    f'{C}/OUT_p1_proto/pred/relax_hyst_L128.npz': 'a6d2f9d49edb4b16f04df1224d3c0e9fad4aa1dc30814a48942e02aeba6eb5a1',
    f'{C}/OUT_p1_proto/pred/small_hyst_L8.npz': '19c297becb79c9f32b263effb284ce7a570e5a91be87fcb4e895f2ba2b3ddc6c',
    f'{C}/OUT_p1_proto/pred/small_hyst_L16.npz': '0e7c20277da279e8489fcbad11291893406971cc875b8da0896401d61014ace0',
    f'{C}/OUT_p1_proto/pred/small_hyst_L24.npz': 'b303ea07ec4d5ae2c482ce2b94bdff933e3aef7f4e9b75dba521eff48ced92e4',
    f'{C}/OUT_p1_eq/pred/emu_s1_selection.json': 'd6e4effb82e7d939cc4b0cf85a8a956bcfadcf1004c52cc9c165b1247793b1bd',
    f'{C}/OUT_p1_eq/pred/emu_s2_selection.json': 'aec6b5ad8010b9aa898f6ee01e64ff4c449c0fef2712db8294e86ba85493d488',
    f'{C}/OUT_p1_eq/pred/emu_s3_selection.json': '3919bd5f1894a50d7331ec28e0c38864de503ca1da620ed6d5417efc97c18dcf',
    f'{C}/OUT_p1_eq/work/runner/events.jsonl': 'aa91dc555b585c3394bc239ea0ac24243ddbd8f3b2bd352d1bbd6c55f14f1f4f',
    f'{C}/OUT_p2_eq/score.json': '97ee01258b32e76c4bb4bc80359773e9785dcbed2d881f172ed9efa5cde90d60',
    f'{C}/OUT_p2_proto/score.json': '29209626ffecce2edbdce3ed01f3fda4c33e73ad25c995a85591514cdf9c3a46',
    f'{C}/OUT_p2_proto/truth/truth_hyst_L128.npz': '529ece51e2d14c54c4da68333b5abe9737fb73846bc6a6e08e568b803d33acae',
    f'{C}/OUT_p2_proto/pred/emu_hyst_L128.npz': '6fda4f6a8e09fea7bdb900c2e083f6113838d408e7b3d6bc52fab32025a10426',
    f'{C}/OUT_p2_proto/pred/emu_s2_hyst_L128.npz': 'c3841ef5eafcf64cccff78371d065829d88cf95b5ceea7034106d290843a9355',
    f'{C}/OUT_p2_proto/pred/emu_s3_hyst_L128.npz': '0fe2fc4a3266f4f5b3d774e2d74979c17bbe7115d1f68b062684ebdfbebdfce5',
    f'{C}/OUT_p2_proto/pred/fss_t_hyst_L128.npz': 'afaea9b810d529eed5bb1f1a1fc8a65e6b8686e715f3a11f2916b42fa2aebb4e',
    f'{C}/OUT_p2_proto/pred/relax_hyst_L128.npz': '73f13e490921d497890c3f5f0248b96543e32b184dda90d996c232c86b748c5b',
    f'{C}/OUT_p2_proto/pred/small_hyst_L8.npz': '19c297becb79c9f32b263effb284ce7a570e5a91be87fcb4e895f2ba2b3ddc6c',
    f'{C}/OUT_p2_proto/pred/small_hyst_L16.npz': '6af88b1e2e80b8324215568738fe41dae2a85b66c047d5e24921506b548e0599',
    f'{C}/OUT_p2_proto/pred/small_hyst_L24.npz': 'a5b0f25320870f12a589a6d77fe3c8164a3dbca9de23da315762d1ed913f7e82',
    f'{C}/OUT_p2_eq/pred/emu_s1_selection.json': '44d60c98ce7a2aa0cc53da3051fa81771737cc6960375e6a6c44c7a7e9fc4dbd',
    f'{C}/OUT_p2_eq/pred/emu_s2_selection.json': 'ad8792af728ca0d9e74eae6ab2f498f099996dbd7a784271915373fcefa353d5',
    f'{C}/OUT_p2_eq/pred/emu_s3_selection.json': '013ea48c99a9d974b610e01bbe8166db71ec881edf18213df4310a242b43e6c2',
    f'{C}/OUT_p2_eq/work/runner/events.jsonl': '3e7a14da2e50f23e689c8c6e9aec8ee6bede6d8d9b472c39393d6f6d17b06cd4',
    'studies/verification/potts_c12/eq_recomputed.json': '68ee516a5cb209b5574ff4772eafb001277344d3e96518d5deb3fcbf7c4b0a13',
    'studies/verification/potts_c12/proto_recomputed.json': 'fee0715b619d05fac1000356a619d7699174533bc9e75cb12f204f760ed34b2d',
}
SEEDS = (1, 2, 3)
EMU = {1: 'emu1', 2: 'emu2', 3: 'emu3'}


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def js(p):
    return json.loads((ROOT / p).read_text())


_CACHE = {}


def per_dataset():
    """{ds: values of n4_potts.dataset_values} for the three Potts datasets (dataset 1 = n4_potts.values())."""
    if not _CACHE:
        for p, h in PIN.items():
            assert sha(p) == h, f'{p} changed since docs/144'
        _CACHE['d0'] = n4_potts.values()
        for d, (eq, pr) in DS.items():
            _CACHE[d] = n4_potts.dataset_values(ROOT / eq, ROOT / pr, f'{eq}/score.json', f'{pr}/score.json', PRE[d])
    return _CACHE


def values():
    D = per_dataset()
    A = {}
    for d in D.values():
        A.update(d)
    V = {k: v for d in ('p1', 'p2') for k, v in D[d].items()}

    def put(k, v, fmt, src):
        k = f'pc.{k}'
        assert k not in V and k not in A, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    g = lambda d, k: A[f'{PRE[d]}.{k}']['v']
    DD = ('d0', 'p1', 'p2')
    src3 = 'n4.* (dataset 1), pc.p1.* (dataset 2), pc.p2.* (dataset 3)'

    def rng(name, vals, fmt, s):
        put(f'{name}.min', min(vals), fmt, f'{s}; min'); put(f'{name}.max', max(vals), fmt, 'same, max')

    def same(name, key, fmt, s):
        """one printed value for the three datasets (asserted equal at the printed precision)"""
        xs = [g(d, key) for d in DD]
        assert len({format(x, fmt) for x in xs}) == 1, (key, xs)
        put(name, xs[0], fmt, f'{s}: {key} of the three datasets, equal at the printed precision ({", ".join(format(x, ".4g") for x in xs)})')

    # ---------------- identity of the three studies (same protocol, chains, scorer settings)
    cps = {d: js(f'{(D0 if d == "d0" else DS[d])[1]}/cfg_effective.json') for d in DD}
    ces = {d: js(f'{(D0 if d == "d0" else DS[d])[0]}/cfg_effective.json') for d in DD}
    for d in DD:
        assert ces[d]['targets']['chains'] == 96 and cps[d]['eval']['chains'] == cps[d]['tierB']['chains'] == 1320
        assert cps[d]['periodic'] == cps['d0']['periodic'] and cps[d]['protocols'] == cps['d0']['protocols']
    same('p.amp', 'p.amp', '.2f', 'drive amplitude / Tc')
    same('p.tmid', 'p.tmid', '.3f', 'drive centre')
    same('p.ampabs', 'p.ampabs', '.4f', 'drive amplitude')

    # ---------------- periodic drive (period 200, L = 128, cycles 8-23)
    r = {(d, s): g(d, f'p.r.{EMU[s]}') for d in DD for s in SEEDS}
    lo = {(d, s): g(d, f'p.r.{EMU[s]}.lo') for d in DD for s in SEEDS}
    hi = {(d, s): g(d, f'p.r.{EMU[s]}.hi') for d in DD for s in SEEDS}
    put('p.r.n', len(r), 'd', f'{src3}: emulator units (three datasets x three model seeds)')
    put('p.r.neg', sum(x < 0 for x in r.values()), 'd', 'same: r < 0 (point estimate)')
    put('p.r.belowres', sum(hi[k] < 0 for k in r), 'd', 'same: 95% interval below zero')
    put('p.r.unres', sum(lo[k] <= 0 <= hi[k] for k in r), 'w', 'same: interval includes zero')
    assert V['pc.p.r.neg']['v'] == 9 and V['pc.p.r.belowres']['v'] == 8 and V['pc.p.r.unres']['v'] == 1
    assert [k for k in r if lo[k] <= 0 <= hi[k]] == [('p2', 3)]
    rng('p.r', list(r.values()), '+.3f', f'{src3}: r of the emulator units')
    rng('p.absr', [abs(x) for x in r.values()], '.3f', 'same, |r|')
    rng('p.wm2.emu', [g(d, f'p.wm2.{EMU[s]}') for d in DD for s in SEEDS], '.4f', f'{src3}: window-mean m^2 of the emulator units')
    rng('p.wm2.truth', [g(d, 'p.wm2.truth') for d in DD], '.4f', f'{src3}: window-mean m^2 of the L = 128 reference')
    rng('p.wm2.L24', [g(d, 'p.wm2.L24') for d in DD], '.3f', f'{src3}: window-mean m^2 at L = 24')
    rng('p.Em2.emu', [g(d, f'p.Em2.{EMU[s]}') for d in DD for s in SEEDS], '.3f', f'{src3}: E^log_m2 (full record) of the emulator units')
    same('p.floor', 'p.floor', '.3f', 'noise floor of E^log_m2')
    efl = [g(d, f'p.Em2.{EMU[s]}') / g(d, 'p.floor') for d in DD for s in SEEDS]
    rng('p.Efl', efl, '.1f', f'{src3}: E^log_m2 / noise floor of the same dataset')
    assert 1.5 <= min(efl) and max(efl) <= 2.5   # text: 'about twice the noise floor'
    same('p.supp', 'p.supp', '.0f', 'L24 / L128 window-mean m^2 (suppression factor)')
    same('p.fold.fss', 'p.fold.fss', '.0f', 'time-resolved FSS predicted / reference loop area')
    rng('p.fold.relax', [g(d, 'p.fold.relax') for d in DD], '.0f', f'{src3}: relaxation model predicted / reference loop area')
    same('p.Aref.e3', 'p.Aref.e3', '.1f', 'reference loop area x 1e3')
    assert max(g(d, 'p.Aref.e3') for d in DD) < 5   # below the minimum normalizing area 0.005 of the phase-curve test
    rng('p.fss.r', [g(d, 'p.r.fss') for d in DD], '+.2f', f'{src3}: r of time-resolved FSS')
    # paired contrast |r_FSS| - |r_emu| (claim_scope cs.rep.potts*.s<k>.c are the same values per unit, asserted there);
    # spread over the model seeds of a dataset
    sp = []
    for d in DD:
        cs = [-g(d, f'p.c.{EMU[s]}') for s in SEEDS]       # n4.p.c.* stored as |r_emu| - |r_FSS|
        assert all(c > 0 for c in cs) and all(-g(d, f'p.c.{EMU[s]}.hi') > 0 for s in SEEDS)
        sp.append(max(cs) - min(cs))
    put('p.c.spread.max', max(sp), '.3f', f'{src3}: max over datasets of (max - min over model seeds) of |r_FSS| - |r_emu|')
    # time-resolved FSS: datasets 1 and 2 share one prediction file; dataset 3's is another Monte Carlo realization of the same
    # small-system runs (same inputs and random labels; different GPU model); its window-mean m^2 differs by about 1 %
    f0 = (ROOT / D0[1] / 'pred/fss_t_hyst_L128.npz').read_bytes(); f1 = (ROOT / DS['p1'][1] / 'pred/fss_t_hyst_L128.npz').read_bytes()
    f2 = (ROOT / DS['p2'][1] / 'pred/fss_t_hyst_L128.npz').read_bytes()
    assert f0 == f1 and f2 != f0
    dw = g('p2', 'p.wm2.fss') / g('d0', 'p.wm2.fss') - 1
    assert 0 < dw < 0.02
    put('p.fss.dwm2.pct', 100 * dw, '.0f', 'window-mean m^2 of time-resolved FSS, dataset 3 / dataset 1 - 1, x 100')
    # check of the phase-curve test normalized by the actual reference area (the test normalizes by max(|A|, 0.005)):
    # half-window change and slope per cycle of the per-cycle loop areas, divided by the own window-mean area, for the
    # reference and the three emulator units; 95% percentile interval over 300 stratified chain resamples (as the dataset-1
    # check of studies/verification/n4_potts/recompute_proto.py); every interval end within the test bounds
    tol = cps['d0']['periodic']
    worst = 0.0
    for d in DD:
        for k, v in trend(ROOT / (D0 if d == 'd0' else DS[d])[1], cps[d]).items():
            for lim, keyp in ((tol['delta_cycle'], 'slope'), (tol['delta_window'], 'half')):
                ci = v[keyp]
                assert max(abs(ci[0]), abs(ci[1])) < lim, (d, k, keyp, ci)
                worst = max(worst, max(abs(ci[0]), abs(ci[1])) / lim)
    put('p.ownarea.worst', worst, '.2f', 'largest interval end of the own-area-normalized area trend, as a fraction of its bound (all datasets, reference and emulator units)')

    # ---------------- equilibrium (common declared support with GP-FSS; Delta = E_GPFSS - E_emu, positive favours the emulator)
    for L in (64, 128):
        for d in DD:
            assert g(d, f'e.cells{L}.gp') == g('d0', f'e.cells{L}.gp') and g(d, f'e.ncommon{L}') == g(d, f'e.cells{L}.gp')
            assert all(g(d, f'e.cells{L}.s{s}') == g('d0', f'e.cells{L}.s1') for s in SEEDS)
        dl = {(d, s): (g(d, f'e.d{L}.s{s}'), g(d, f'e.d{L}.s{s}.lo'), g(d, f'e.d{L}.s{s}.hi')) for d in DD for s in SEEDS}
        b = f'e.d{L}'
        put(f'{b}.n', len(dl), 'd', f'{src3}: units with a paired m^2 contrast at L = {L}')
        put(f'{b}.pos', sum(x[0] > 0 for x in dl.values()), 'd', 'same: Delta > 0 (favours the emulator)')
        put(f'{b}.neg', sum(x[0] < 0 for x in dl.values()), 'w', 'same: Delta < 0 (favours GP-FSS)')
        put(f'{b}.pos.res', sum(x[1] > 0 for x in dl.values()), 'w', 'same: interval above zero')
        put(f'{b}.neg.res', sum(x[2] < 0 for x in dl.values()), 'w', 'same: interval below zero')
        put(f'{b}.unres', sum(x[1] <= 0 <= x[2] for x in dl.values()), 'w', 'same: interval includes zero')
        rng(b, [x[0] for x in dl.values()], '+.3f', f'{src3}: Delta_HH for m^2 at L = {L}')
        rng(f'e.nstat{L}', [g(d, f'e.nstat{L}') for d in DD], 'd', f'{src3}: stationary common grid points at L = {L}')
        # restriction to the stationary common grid points: every positive contrast shrinks
        for k, x in dl.items():
            if x[0] > 0:
                assert g(k[0], f'e.dstat{L}.s{k[1]}') < x[0], (L, k)
        put(f'{b}.npos.shrink', sum(1 for k, x in dl.items() if x[0] > 0 and g(k[0], f'e.dstat{L}.s{k[1]}') < x[0]), 'w', 'same: positive contrasts that are smaller on the stationary common grid points')
    # text: at L = 64 most units favour the emulator (seven, five with intervals above zero); the two that favour GP-FSS are
    # model seeds 1 and 3 of dataset 3, both with intervals below zero; at L = 128 the sign is mixed
    neg64 = [(d, s) for d in DD for s in SEEDS if g(d, f'e.d64.s{s}') < 0]
    assert neg64 == [('p2', 1), ('p2', 3)] and all(g(d, f'e.d64.s{s}.hi') < 0 for d, s in neg64)
    assert V['pc.e.d64.pos']['v'] == 7 and V['pc.e.d64.pos.res']['v'] == 5
    assert V['pc.e.d128.pos']['v'] == 5 and V['pc.e.d128.neg']['v'] == 4 and V['pc.e.d128.neg.res']['v'] == 2 and V['pc.e.d128.pos.res']['v'] == 4
    for s in (1, 3):
        put(f'e.d64.p2s{s}', g('p2', f'e.d64.s{s}'), '+.4f', f'pc.p2.e.d64.s{s} (dataset 3, model seed {s}; four decimals: the upper end of seed 1 is -0.0001)')
        put(f'e.d64.p2s{s}.lo', g('p2', f'e.d64.s{s}.lo'), '.4f', 'same, ci95[0]'); put(f'e.d64.p2s{s}.hi', g('p2', f'e.d64.s{s}.hi'), '.4f', 'same, ci95[1]')
    # largest |Delta| at L = 128: dataset 3, model seed 3 (GP-FSS more accurate)
    big = max(((d, s) for d in DD for s in SEEDS), key=lambda k: abs(g(k[0], f'e.d128.s{k[1]}')))
    assert big == ('p2', 3) and g('p2', 'e.d128.s3.hi') < 0 and V['pc.e.d128.min']['v'] == g('p2', 'e.d128.s3')
    put('e.d128.min.lo', g('p2', 'e.d128.s3.lo'), '.3f', 'pc.p2.e.d128.s3.lo'); put('e.d128.min.hi', g('p2', 'e.d128.s3.hi'), '.3f', 'pc.p2.e.d128.s3.hi')
    du = [abs(g(d, f'e.dU128.s{s}')) for d in DD for s in SEEDS]
    put('e.dU.maxabs', max(g(d, 'e.dU.maxabs') for d in DD), '.3f', f'{src3}: max |Delta E_U4| over datasets, model seeds and both sizes')
    assert max(du) <= V['pc.e.dU.maxabs']['v'] + 1e-15
    rng('e.gpTlo', [g(d, 'e.gpTlo') for d in DD], '.3f', f'{src3}: lowest declared GP-FSS temperature at L = 128')
    rng('e.gpThi', [g(d, 'e.gpThi') for d in DD], '.3f', f'{src3}: highest declared GP-FSS temperature at L = 128')
    rng('e.Em2.gp', [g(d, 'e.Em2.gp') for d in DD], '.3f', f'{src3}: GP-FSS E_m2 at L = 128 on its declared support')
    # best emulator at L = 128 against the noise floor of the same dataset
    for d, i in zip(DD, (1, 2, 3)):
        best = min(g(d, f'e.Em2.s{s}') for s in SEEDS)
        put(f'e.best128.d{i}', best, '.3f', f'{PRE[d]}.e.Em2.s*: smallest emulator E_m2 at L = 128, dataset {i}')
        put(f'e.floor128.d{i}', g(d, 'e.floor128'), '.3f', f'{PRE[d]}.e.floor128: noise floor of E_m2 at L = 128, dataset {i}')
    rt = [V[f'pc.e.best128.d{i}']['v'] / V[f'pc.e.floor128.d{i}']['v'] for i in (1, 2, 3)]
    assert max(rt[:2]) < 1.6 and rt[2] > 2   # text: close to the floor on datasets 1 and 2, not on dataset 3
    put('e.best128.d3.ratio', rt[2], '.1f', 'pc.e.best128.d3 / pc.e.floor128.d3')
    # edge of the candidate grid after its extension (final selection), nine emulator checkpoints
    fl = []
    for d in DD:
        for s in SEEDS:
            fl.append(js(f'{(D0 if d == "d0" else DS[d])[0]}/pred/emu_s{s}_selection.json')['edge_flags_final'])
    put('e.edge', sum(bool(f) for f in fl), 'w', 'potts{,_c12} OUT eq pred/emu_s*_selection.json edge_flags_final non-empty (of nine)')
    put('e.edge.lr', sum('lr_max' in f for f in fl), 'w', 'same, flag lr_max')
    put('e.edge.iter', sum('iters_max' in f for f in fl), 'w', 'same, flag iters_max')
    assert V['pc.e.edge']['v'] == 5
    # tab:h2h Potts block: mean and SD (ddof = 1) over the three datasets, as for the NN block
    for m, tag in (('s1', 's1'), ('s2', 's2'), ('s3', 's3'), ('gp', 'gp')):
        for k, key in (('E_m2_L64', 'e.Em2_64'), ('E_U4_L64', 'e.EU4_64'), ('E_m2_L128', 'e.Em2'), ('E_U4_L128', 'e.EU4')):
            xs = [g(d, f'{key}.{tag}') for d in DD]
            put(f'hh.{m}.{k}', float(np.mean(xs)), '.3f', f'{src3}: {key}.{tag}, mean over the three datasets')
            put(f'hh.{m}.{k}.sd', float(np.std(xs, ddof=1)), '.3f', 'same, SD over datasets (ddof = 1)')

    # ---------------- independent verification (studies/verification/potts_c12): point estimates and interval positions
    ve = js('studies/verification/potts_c12/eq_recomputed.json'); vp = js('studies/verification/potts_c12/proto_recomputed.json')
    for d, k in zip(DD, ('ds0', 'ds1', 'ds2')):
        for s in SEEDS:
            for L in (64, 128):
                c = ve[k][f'L{L}']['contrasts'][f'emu_s{s}']['E_m2']
                assert abs(c['delta'] - g(d, f'e.d{L}.s{s}')) < 5e-4
                assert (c['ci95'][0] > 0) == (g(d, f'e.d{L}.s{s}.lo') > 0) and (c['ci95'][1] < 0) == (g(d, f'e.d{L}.s{s}.hi') < 0)
            u = vp[k]['units'][{1: 'emu', 2: 'emu_s2', 3: 'emu_s3'}[s]]
            assert abs(u['r'] - g(d, f'p.r.{EMU[s]}')) < 5e-4 and (u['r_ci95'][1] < 0) == (g(d, f'p.r.{EMU[s]}.hi') < 0)
        assert ve[k]['L128']['n_common_stationary'] == g(d, 'e.nstat128') and ve[k]['L64']['n_common_stationary'] == g(d, 'e.nstat64')

    # ---------------- GPU job time of the equilibrium and drive runs (runner records; dataset 1: cost_actuals cost.n4)
    G4 = re.compile(r'^(eq:contract|eq:sel:|eq:selfinal:|eq:roll:|eq:truth_pass1:|eq:truth_ext:|proto:classical|proto:roll:|proto:truth)')
    host = {}
    for d in ('p1', 'p2'):
        ev = [json.loads(x) for x in (ROOT / DS[d][0] / 'work/runner/events.jsonl').read_text().splitlines()]
        ok = [e for e in ev if e['ev'] == 'run_ok']
        assert len({e['job'] for e in ok}) == len(ok) == 44 and not [e for e in ev if e['ev'] in ('run_fail', 'stale_reclaimed')]
        host[d] = {e['worker'].split(':')[0] for e in ok if G4.match(e['job'])}
        put(f'cost.{d}', sum(e['wall_s'] for e in ok if G4.match(e['job'])) / 3600, '.0f', f'{DS[d][0]}/work/runner/events.jsonl run_ok wall_s of the GPU jobs (h)')
        # the other jobs (classical fits, lock, scoring, decisions) are CPU-only, as for dataset 1 in cost.cpu (Audit integration audit 2026-12-16, I-06)
        cj = [e for e in ok if not G4.match(e['job'])]; assert len(cj) == 9
        put(f'cost.{d}.cpu', sum(e['wall_s'] for e in cj) / 3600, '.2f', f'{DS[d][0]}/work/runner/events.jsonl run_ok wall_s of the nine CPU-only jobs (CPU job-hours)')
    assert host == {'p1': {'nodeA'}, 'p2': {'nodeC'}}   # dataset 3: RTX PRO 6000 Blackwell cards; dataset 2: RTX A6000
    import cost_actuals
    n4 = cost_actuals.values()['cost.n4']['v']
    put('cost.potts', n4 + V['pc.cost.p1']['v'] + V['pc.cost.p2']['v'], ',.0f', 'cost.n4 + pc.cost.p1 + pc.cost.p2: Potts study, equilibrium and drive, three datasets (h)')
    return V


def trend(out, cfg, nb=300, seed=4242):
    """Area trend of the window (reference and the three emulator units), normalized by the own window-mean area."""
    p = next(q for q in cfg['protocols'] if q['name'] == 'hyst'); per, n = p['period'], p['n_periods']
    W = np.arange(p['window_start'], n)
    res = {}
    rng = np.random.default_rng(seed)
    for k, f in (('truth', 'truth/truth_hyst_L128.npz'), ('emu', 'pred/emu_hyst_L128.npz'), ('emu_s2', 'pred/emu_s2_hyst_L128.npz'), ('emu_s3', 'pred/emu_s3_hyst_L128.npz')):
        with np.load(out / f) as z:
            t, T, m = z['t'].astype(float), z['T'].astype(float), z['m'].astype(np.float64) ** 2
        cyc = ((t - 1) // per).astype(int)
        S = np.zeros((n, len(t)))
        for c in range(n):   # shoelace operator: signed area of cycle c of the closed polygon (T, m2)
            ix = np.where(cyc == c)[0]; x = T[ix]
            S[c, ix] = 0.5 * (np.roll(x, 1) - np.roll(x, -1))
        Ach = S @ m                                  # per-chain signed per-cycle areas
        B = m.shape[1]

        def st(a):
            Aw = a[W]; cc = np.arange(len(W)); h = len(W) // 2; den = abs(Aw.mean())
            return np.polyfit(cc, Aw, 1)[0] / den, (Aw[-h:].mean() - Aw[:h].mean()) / den
        bs = []
        for _ in range(nb):
            idx = np.empty(B, int)
            for gi in range(3):
                mem = np.arange(gi, B, 3); idx[gi::3] = rng.choice(mem, len(mem), replace=True)
            bs.append(st(np.abs(Ach[:, idx].mean(1))))
        bs = np.array(bs)
        res[k] = dict(slope=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), half=np.percentile(bs[:, 1], [2.5, 97.5]).tolist())
    return res
