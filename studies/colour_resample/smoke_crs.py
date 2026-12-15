"""End-to-end CPU smoke of E3 (tiny sizes; numbers are NOT results). Writes only under --out (scratch).

  CUDA_VISIBLE_DEVICES= python -B smoke_crs.py --out DIR

  1 stand-in N13 nets (N13 has not run): AR4-RF5-retrain seeds 1-2 carry the I5 AR4-RF5 weights, AR1-RF5 seeds 1-2 and
    AR1-RF9 seed 1 are randomly initialised; N13-style manifests under DIR/n13 (exercises the loader and its checks)
  2 the frozen dxi pipeline through crs_dxi (plan, small, emu, baseline, lock, truth, score) with ALL nine arms of
    cfg.json (intact, cut-rep, cut-prev, four partial cuts, AR1-RF5, AR1-RF9) through the N14b group-recording runner,
    P 40/80, 24 chains in G = 8 groups, L = 16; then the group estimator (sgr_post) and the group short-range table
  3 crs_post: score (contrasts, gap fractions; point values asserted equal to the frozen scorer's), view, spatial
    (N14 wsp.py unchanged on the view + parity-resolved short-distance table), plot
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crs_dxi  # noqa: E402
import crs_post  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from h2hlib import lock  # noqa: E402


I5_NET = crs_dxi.NEXT / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred' / 'net_emu_s{seed}.pt'


def fake_n13_net(d, key, seed, st, cfg, over=None):
    """A stand-in N13 net with an N13-style manifest (the dstr._manifest fields that crs_dxi.load_fmodel checks).
    AR4-RF5 keys get the weights of the I5 AR4-RF5 checkpoint of the same seed (p2.Emu and fmodel.FEmu share the
    state_dict layout), so the stand-in is a trained model; other structures are randomly initialised (untrained)."""
    d = Path(d); d.mkdir(parents=True, exist_ok=True); torch.manual_seed(1000 + seed)
    net = crs_dxi.fmodel.FEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'])
    if (st['ar'], st['rf'], st['hist']) == (4, 5, 1):
        net.load_state_dict(torch.load(str(I5_NET).format(seed=1 + (seed - 1) % 3), map_location='cpu'), strict=True)
    torch.save(net.state_dict(), d / 'net.pt')
    man = dict(schema='dstr_net_manifest_v2', method=f'{key}_s{seed}', key=key, struct=key, seed=seed, **st, contract_id=cfg['contract_id'], contract_J2=0.0,
               train_sizes=[16, 24], train_on_quench=True, net_sha256=lock.sha256(d / 'net.pt'), note='SMOKE stand-in')
    man.update(over or {}); (d / 'net.manifest.json').write_text(json.dumps(man, indent=1))
    return d / 'net.pt'


SMOKE_SEEDS = {'AR4-RF5-retrain': [1, 2], 'AR1-RF5': [1, 2], 'AR1-RF9': [1]}


def tiny_cfg(root, seeds=None):
    """The production cfg with stand-in nets, fewer seeds and tiny sizes (L 16, 24 chains in 8 groups, P 40 / 80)."""
    c = json.loads((HERE / 'cfg.json').read_text()); c['n13'] = dict(c['n13'], standin=True); c['contract'] = str((crs_dxi.dxi.HERE / c['contract']).resolve()); c['net_sha256'] = {}
    for name, m in c['models'].items():
        m['seeds'] = list((seeds or SMOKE_SEEDS).get(name, m['seeds'][:1])); m['net'] = str(root / 'n13' / '{key}_s{seed}' / 'net.pt')
        for s in m['seeds']:
            p = fake_n13_net(root / 'n13' / f"{m['key']}_s{s}", m['key'], s, m['struct'], c); c['net_sha256'][f"{m['key']}_s{s}"] = lock.sha256(p)
    crs_dxi.build(c)
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=4, window_start=2, rec_every=2)], burn=40, chains=24, groups=dict(c['groups'], G=8),
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[8, 16, 32], target_L=16, big_L=32, s_pairs=[[8, 16], [16, 32]], s_pairs_small=[[12, 16]],
             emu_big=dict(L=32, seeds=[], P=[], chains=6), nboot=24, n_halfsplit=6)
    c['emu'] = dict(c['emu'], L=16)
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True); T = {}
    c = tiny_cfg(root); cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(c, indent=1)); out = root / 'E3' / 'OUT'; arg = ['--cfg', str(cp), '--out', str(out)]
    t0 = time.time()
    for st in ('plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score'):
        r = crs_dxi.main([st] + arg); assert r in (0, None), (st, r)
    T['dxi_tiny_s'] = time.time() - t0
    L1 = json.loads((out / 'LOCK.json').read_text()); sc = json.loads((out / 'score.json').read_text())
    assert all(str(p) in L1['code'] for p in crs_dxi.EXTRA_LIBS), 'study files not locked'
    assert all(any(k == mc['net'] for k in L1['code']) for mc in c['kernels'].values()), 'nets not locked'
    assert sorted(sc['P']['80']['models']) == sorted(f'{r}_L16' for r in c['kernels'])
    t0 = time.time(); res = crs_post.stage_score(out); T['post_score_s'] = time.time() - t0
    view, dest = root / 'E3' / 'OUT_VIEW', root / 'E3' / 'OUT_SPAT'
    t0 = time.time(); sh = crs_post.stage_spatial(out, view, dest, jobs=1, nboot=24); T['spatial_s'] = time.time() - t0
    ws = json.loads((dest / 'why_spatial.json').read_text())
    fams = sorted({x['family'] for x in ws['comparisons']}); assert fams == sorted(v['view'] for v in c['arms'].values()), fams
    assert ws['checks']['identities_all_passed'] and ws['checks']['stationarity']['runs_unknown'] == 0 and not ws['meta']['skipped_unparsable']
    assert sorted(len(e['seeds']) for e in ws['seed_spread'] if e['P'] == 80) == [1] + [2] * 8 and len(sh['arms']) == 9 * 2
    assert crs_post.REPORT_NOTE in (out / 'e3_score.md').read_text()   # narrow re-audit A
    pm = res['P']['80']['primary']; assert pm['name'] == 'F_rep' and pm['seed_interval_status'] in ('evaluated', 'unequal_seed_sets') and pm['estimand'] == crs_post.ESTIMAND_F and pm['seeds_num'] == [1, 2] and pm['seeds_den'] == [1, 2] and len(pm['common_seeds']['per_seed']) == 2
    assert res['P']['80']['gap_fraction']['F_rep_RF9']['E_m2_phase']['seeds_den'] == [1]
    sg = json.loads((dest / 'sgr.json').read_text()); assert sg['identity_ok'] and sorted(sg['P']['80']['families']) == sorted(v['view'] for v in c['arms'].values())
    assert all(np.load(f)['SkG'].shape[:2] == (23, 8) for f in (out / 'pred').glob('emu_s*_P80_L16.npz'))
    assert any(u['q']['d10'][0]['df'] is not None for u in sh['units'])   # tiny lattice (l = 8): some g(d) of untrained nets can be <= 0 (no log ratio)
    crs_post.stage_plot(out, dest); assert (dest / 'fig_e3.pdf').stat().st_size > 1000
    summ = dict(timing_s=T, lock_predictions=len(L1['predictions']), lock_code_files=len(L1['code']),
                units_P80={k: dict(r=u['r']['point'], E_m2_phase=u['E_m2_phase']['point']) for k, u in res['P']['80']['units'].items()}, primary_P80={k: res['P']['80']['primary'][k] for k in ('point', 'ci95', 'gap_resolved')},
                wsp=dict(runs=len(ws['runs']), comparisons=len(ws['comparisons']), families=fams))
    (root / 'SMOKE_SUMMARY.json').write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    print('SMOKE OK (tiny settings, stand-in nets: numbers are not results)')


if __name__ == '__main__':
    main()
