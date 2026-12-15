"""Writes the 18 configs of rf_match_j2 (PLAN.md section 2) for the FROZEN studies/ml_baselines/mlb.py (through
rf_match_j2/rf_mlb.py -> backbone_j2_potts/j2_mlb.py). Run once before the freeze:
    python -B make_cfgs.py        (refuses to overwrite a config that differs unless --force)

Tasks (arm x contract x stage):  cfg_<arm><k>.json -> OUT_<arm><k>   and   cfg_<arm><k>_p400.json -> OUT_<arm><k>_p400
  arm a   emulator AR4-RF9 (fmodel.FEmu rf 9, 'depth' layout, width 64; coarse radius 4)       family alias r<k>rf9
  arm ap  emulator AR4-RF9 with a similar parameter budget (width = fmodel.width_for_params(target = AR4-RF5 count))  r<k>rf9p
  arm b   MPNN, 2 processor steps (radius 2), width = smallest width with parameters >= the N3 / G1 MPNN    r<k>mp2
  k = J2 = 0.5 contract 0, 1, 2; stage p200 = protocol hyst (P = 200, L = 128), stage p400 = protocol hystslow (P = 400).
Contract run, protocol run and emulator selection settings are those of G1 (backbone_j2_potts/cfg_j2_s<k>.json; asserted
equal here): i5 run = protocol_j2/C_OUT/s<k> (method emu_s1 = the AR4-RF5 emulator's recipe, = N13's recipe),
i9 run = protocol_j2/I9_OUT_s<k>. Noise grid: arm a / ap {0} (emulator recipe); arm b {0, 0.02} (G1 / N3 MPNN).
Model seeds 1-3, bootstrap counts and execution options are G1's. The 'g1' block keeps its name because the reused G1
code reads it (expect_J2, mem_GiB, est_s, max_gpu_h); 'rf' is this study's own block.
"""
import importlib.util
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent; CN = H.parent
G1C = {k: json.loads((CN / 'backbone_j2_potts' / f'cfg_j2_s{k}.json').read_text()) for k in (0, 1, 2)}
N3 = json.loads((CN / 'ml_baselines' / 'cfg_main.json').read_text())
PLAN = 'studies/rf_match_j2/PLAN.md r3'
CONTRACTS = (0, 1, 2)
ARMS = ('a', 'ap', 'b')
I5_RUN = '../protocol_j2/C_OUT/s{k}'          # relative to studies/ml_baselines (mlb.rpath)
I9_RUN = '../protocol_j2/I9_OUT_s{k}'
G1_REF = '../backbone_j2_potts/OUT_j2_s{k}/i9'  # radius-7 MPNN units j<k>mpnn_s<j> (locked + scored, read by rf_post.py only)
LEDGER = '../rf_match_j2/LOCK_LEDGER_GLOBAL.txt'
STAGE_PROT = dict(p200=['hyst'], p400=['hystslow'])
C4R5_PARAMS = 46085          # AR4-RF5 (the emulator of the comparison; mlblib.models.C4R5_PARAMS)
MPNN7_PARAMS = 47653         # N3 / G1 MPNN (width 32, 7 steps)


def _fmodel():
    sp = importlib.util.spec_from_file_location('mk_fmodel', CN / 'factorial' / 'fmodel.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def _mpnn_params(w, steps):
    sys.path.insert(0, str(CN / 'ml_baselines'))
    import mlblib  # noqa: F401
    from mlblib.models import MPNNKernel
    return MPNNKernel(width=w, steps=steps).n_params


def widths():
    """Widths for a similar parameter budget by ONE rule (N13's -D4P rule, fmodel.width_for_params): the smallest width whose parameter count is
    >= the target. RF9: target = AR4-RF5 (46,085). MPNN radius 2: target = the radius-7 MPNN (47,653)."""
    fm = _fmodel()
    w9 = fm.width_for_params(dict(hist=1, rf=9, ar=4), C4R5_PARAMS)
    wm = next(w for w in range(8, 256) if _mpnn_params(w, 2) >= MPNN7_PARAMS)
    return dict(rf9p=w9, rf9p_params=fm.FEmu(hist=1, rf=9, ar=4, hidden=w9).n_params(), rf9_params=fm.FEmu(hist=1, rf=9, ar=4).n_params(),
                mp2=wm, mp2_params=_mpnn_params(wm, 2), mp7_params=_mpnn_params(32, 7))


W = dict(rf9p=40, mp2=58)    # = widths() (asserted in main and in the tests)
ARCH = dict(a=dict(family='femu', rf=9, ar=4, hist=1, hidden=64, rf_mode='depth'),
            ap=dict(family='femu', rf=9, ar=4, hist=1, hidden=W['rf9p'], rf_mode='depth'),
            b=dict(family='mpnn', width=W['mp2'], steps=2, compile=True))
ALIAS = dict(a='r{k}rf9', ap='r{k}rf9p', b='r{k}mp2')
NOISE = dict(a=[0.0], ap=[0.0], b=[0.0, 0.02])
FAM = dict(a='femu', ap='femu', b='mpnn')

# Cost (PLAN.md section 9), A6000 GPU-h per task (3 units), from measured job times:
#   emulator RF5 on these J2 runs (protocol_j2 I9_OUT_s<k>/pred/emu*_info.json): hyst 5.4 h, hystslow 5.9 h per unit;
#   N13 (drive_structure/OUT, A6000): RF9 / RF5 rollout time ratio 1.98 (2.77 / 1.40 h), RF9 training 3.2-5.0 h (mean 4.1);
#   G1 MPNN radius 7 (backbone_j2_potts/OUT_j2_s*/queue/done, A5000): select 10.7 + build 4.8 + hyst 7.4 + hystslow 7.9 h
#   per unit; A5000 -> A6000 x 0.77 (G1 PLAN), radius-2 width-58 step cost / radius-7 width-32 = 2 x 58^2 / (7 x 32^2) = 0.94.
#   arm ap: assumed half-way between RF5 and RF9 (train 3.2 h, rollout x 1.5).
EST = dict(a=dict(p200=3 * (4.1 + 5.4 * 1.98), p400=3 * 5.9 * 1.98),
           ap=dict(p200=3 * (3.2 + 5.4 * 1.5), p400=3 * 5.9 * 1.5),
           b=dict(p200=3 * (10.7 + 4.8 + 7.4) * 0.77 * 0.94, p400=3 * 7.9 * 0.77 * 0.94))
EST_S = dict(select_femu=2400, build_femu=10800, select_mpnn=G1C[0]['g1']['est_s']['select_mpnn'], build_mpnn=G1C[0]['g1']['est_s']['build_mpnn'])
MEM = dict(train_femu=12, roll_femu=10, train_mpnn=14, roll_mpnn=18)   # planned peak GiB (admission only; one job per 48 GB card)


def task(arm, k, stage):
    return f'{arm}{k}' + ('' if stage == 'p200' else '_p400')


def cfg(arm, k, stage):
    a = ALIAS[arm].format(k=k); t = task(arm, k, stage); est = round(EST[arm][stage], 1)
    g = G1C[k]
    return dict(lock_note=f'rf_match_j2 {t}: arm {arm} ({a}) on the J2 = 0.5 contract {k}, stage {stage} ({PLAN})',
                i5_runs={str(k): I5_RUN.format(k=k)}, i9_run=I9_RUN.format(k=k), i9_contract_seed=k, ref_method='emu_s1',
                contract_seeds=[k], model_seeds=list(g['model_seeds']), families={a: dict(ARCH[arm])}, noise_grid=list(NOISE[arm]),
                nboot=g['nboot'], nboot_i9=g['nboot_i9'], ledger=LEDGER,
                exec=dict(fwd_chunk={a: 0}, ckpt_interval_s=g['exec']['ckpt_interval_s'], device='cuda'),
                g1=dict(task=t, plan=PLAN, expect_J2=0.5, max_gpu_h=round(2 * est), est_gpu_h=est, mem_GiB=dict(MEM), est_s=dict(EST_S),
                        note='block name kept for the reused G1 code (j2_mlb.check_cfg reads expect_J2 / smoke; bq.plan_j2 reads mem_GiB / est_s / max_gpu_h)'),
                i9_protocols=list(STAGE_PROT[stage]),
                rf=dict(study='rf_match_j2', arm=arm, contract=k, stage=stage, unit_alias=a,
                        expect_i5_run=f'studies/protocol_j2/C_OUT/s{k}', expect_i9_run=f'studies/protocol_j2/I9_OUT_s{k}',
                        ref_emu=dict(units={'1': 'emu', '2': 'emu_s2', '3': 'emu_s3'}, note='AR4-RF5 emulator units of the protocol run (same model seed)'),
                        ref_mpnn7=dict(base=G1_REF.format(k=k), alias=f'j{k}mpnn', note='G1 radius-7 MPNN units (same model seed), locked + scored'),
                        stage1_out=None if stage == 'p200' else f'OUT_{task(arm, k, "p200")}',
                        alias_note=f'family key {a} is this study\'s alias (unit names {a}_s<j> = RNG labels of the evaluation rollouts and file prefixes; unique under studies)'))


def all_cfgs():
    return {f'cfg_{task(a, k, s)}.json': cfg(a, k, s) for a in ARMS for k in CONTRACTS for s in ('p200', 'p400')}


def main():
    w = widths()
    assert (w['rf9p'], w['mp2']) == (W['rf9p'], W['mp2']), w
    assert w['rf9_params'] == 119941 and w['mp7_params'] == MPNN7_PARAMS, w
    for k in CONTRACTS:
        g = G1C[k]
        assert g['i5_runs'] == {str(k): I5_RUN.format(k=k)} and g['i9_run'] == I9_RUN.format(k=k) and g['ref_method'] == 'emu_s1', g
        assert g['families'][f'j{k}mpnn'] == N3['families']['mpnn'] == dict(family='mpnn', width=32, steps=7, compile=True)
        assert g['noise_grid'] == [0.0, 0.02] and g['model_seeds'] == [1, 2, 3] and g['g1']['expect_J2'] == 0.5
    for n, c in all_cfgs().items():
        p = H / n; txt = json.dumps(c, indent=1) + '\n'
        if p.exists() and p.read_text() != txt and '--force' not in sys.argv:
            raise SystemExit(f'{n} exists and differs (use --force before the freeze only)')
        if not p.exists() or p.read_text() != txt:
            p.write_text(txt); print('wrote', n)
        else:
            print('unchanged', n)
    print(json.dumps(w))


if __name__ == '__main__':
    main()
