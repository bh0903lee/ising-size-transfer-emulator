"""Audit N3 counterexamples (audit/new_experiments_20261019/reproduce_findings.py, mode N3), copied and run
against the FIXED studies/ml_baselines code. Changes vs the original script: import path -> live ml_baselines (not
the audit snapshot); the original asserts encoded the defective behaviour and are replaced by recording the outcome and
asserting that no wrong win / no accepted stale lock occurs. Fixture inputs are byte-identical to Audit's."""
import json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
P3 = Path('.')
sys.path.insert(0, str(P3 / 'studies' / 'ml_baselines'))
import mlb
RESULT = {}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'N3_counterexamples_fixed.json'

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, indent=2))

with tempfile.TemporaryDirectory(prefix='N3_') as td:
    root = Path(td)
    cfg = {'families': {'dilres': {}, 'mpnn': {}}, 'model_seeds': [1, 2, 3], 'contract_seeds': [0], 'i5_runs': {'0': str(root / 'external')},
           'decision': {'i5_stat': 'E_m2_L128'}}
    ec = {'methods': {f'emu_s{s}': {'type': 'p2', 'seed': s} for s in (1, 2, 3)}}
    dump(root / 'external/cfg_effective.json', ec)
    pairs = {}
    for f in cfg['families']:
        for s in cfg['model_seeds']:
            pairs[f'{f}_s{s}__vs__emu_s{s}'] = {'E_m2_L128': {'delta': 2.3, 'se': 1., 'ci95': [.34, 4.26]}}
    dump(root / 's0/score_i5.json', {'equilibrium': {'pair_contrasts': pairs}})
    mlb.stage_decide(cfg, root); missing = json.loads((root / 'decision.json').read_text())
    dump(root / 'i9/score_i9.json', {'primaries': {}})
    mlb.stage_decide(cfg, root); unavailable = json.loads((root / 'decision.json').read_text())
    RESULT['holm_missing_file'] = {
        'I9_file_missing': {k: missing['I5_dilres_vs_emu'][k] for k in ('p_holm', 'verdict')} | {'status': missing['_status'], 'validity': missing['_validity'], 'family': missing['_holm_family']['tests']},
        'I9_file_present_but_all_unavailable': {k: unavailable['I5_dilres_vs_emu'][k] for k in ('p_holm', 'verdict')} | {'status': unavailable['_status'], 'validity': unavailable['_validity']}}
    assert missing['I5_dilres_vs_emu']['verdict'] == unavailable['I5_dilres_vs_emu']['verdict'] == 'no reliable ordering'
    assert missing['I5_dilres_vs_emu']['p_holm'] == unavailable['I5_dilres_vs_emu']['p_holm']
    # Same inputs, but with the score binding treated as VALID (isolates the family-size defect from the binding fix):
    for f in ('s0/score_i5.json', 'i9/score_i9.json'):
        o = json.loads((root / f).read_text()); o.update(schema='mlb_score_v2', task='i5' if 's0' in f else 'i9', contract_seed=0); dump(root / f, o)
    with patch.object(mlb, 'binding_problems', return_value=[]):
        mlb.stage_decide(cfg, root); unav_b = json.loads((root / 'decision.json').read_text())
        (root / 'i9/score_i9.json').unlink(); mlb.stage_decide(cfg, root); miss_b = json.loads((root / 'decision.json').read_text())
    RESULT['holm_family_with_valid_binding'] = {'I9_file_missing': {k: miss_b['I5_dilres_vs_emu'][k] for k in ('p_holm', 'verdict')},
                                                'I9_file_present_but_all_unavailable': {k: unav_b['I5_dilres_vs_emu'][k] for k in ('p_holm', 'verdict')},
                                                'family_size': miss_b['_holm_family']['size']}
    assert miss_b['I5_dilres_vs_emu']['p_holm'] == unav_b['I5_dilres_vs_emu']['p_holm']
    assert miss_b['_holm_family']['size'] == 4

    # Audit stale-lock fixture: rollout info points to checkpoint A, current net/manifest = B. Real stage_lock.
    out = root / 'stale'; ext = root / 'external'; con = ext / 'contract'
    dump(con / 'contract.json', {})
    lc = dict(cfg, families={'dilres': {}}, model_seeds=[1], i9_contract_seed=0, ledger=str(root / 'ledger.txt'))
    tg = {'sizes': [128]}
    dump(ext / 'cfg_effective.json', dict(ec, targets=tg))
    pred = out / 's0/pred'; pred.mkdir(parents=True)
    for rel in mlb.expected(lc, 'i5', 0):
        p = out / 's0' / rel
        if p.suffix == '.npz': np.savez(p, m2=np.ones((1, 3)), m4=np.ones((1, 3)))
        elif p.suffix == '.pt': p.write_bytes(b'NEW_CHECKPOINT_B')
        else: dump(p, {})
    newhash = mlb.lock.sha256(pred / 'net_dilres_s1.pt')
    dump(pred / 'net_dilres_s1.manifest.json', {'net_sha256': newhash})
    dump(pred / 'dilres_s1_info_eq128.json', {'manifest': {'net_sha256': 'OLD_CHECKPOINT_A'}})
    cp = root / 'config.json'; dump(cp, lc)
    try:
        with patch.object(mlb.h2h, 'shared_code', return_value=[]):
            mlb.stage_lock(lc, out, cp, 'i5', 0)
        RESULT['stale_rollout_lock_accepted'] = {'lock_created': True}
    except mlb.ProvenanceError as e:
        RESULT['stale_rollout_lock_accepted'] = {'lock_created': (out / 's0' / 'LOCK.json').exists(), 'refused': str(e)[:600]}
    assert not (out / 's0' / 'LOCK.json').exists()
    # the same fixture with a self-consistent v2 manifest (only the net bytes differ from the rollout parent) is covered
    # with real stages in tests/test_provenance.py::test_audit_counterexample_net_replaced_after_rollout
dump(OUT, RESULT); print(json.dumps(RESULT, indent=1)[:4000])
