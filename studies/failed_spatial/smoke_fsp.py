"""End-to-end CPU smoke of E7 (tiny sizes; numbers are NOT results). Writes only under --out (scratch).

  CUDA_VISIBLE_DEVICES= python -B smoke_fsp.py --out DIR

  1 the frozen dxi pipeline through fsp_dxi (plan, small, emu, baseline, lock, truth, score) with the N14b group-recording
    runner: stand-in AR4-RF5-retrain nets seeds 1-2 (N13 has not run; I5 weights), the real kernel-18, kernel-22 and
    dilated ResNet seed 1-2 checkpoints, and the four real N16 gate-passing families (B1, B2, B3, B3p; addn16, audit 12-05)
    (N16 has not run: a fake selection output whose gate-passing family carries the 22-parameter kernel's weights;
    a second, gate-failing family must NOT be added), P 40/80, 24 chains in G = 8 groups, L = 16
  2 fsp_post: views, N14 wsp.py unchanged on the view, N14b group estimator (sgr_post), comparison table with the group
    intervals, figure
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fsp_dxi  # noqa: E402
import fsp_post  # noqa: E402


M3C4 = fsp_dxi.NEXT / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred' / 'net_m3c4.pt'


def fake_n16(root, cfg, fams=(('B0', True), ('B3', False))):
    """A stand-in for N16's selection output (N16 has not run): for each (family, gate_passed) a 'param' (lk_b0) net
    with the weights of the I9 22-parameter kernel and an N16-style manifest, a SELECTION.json, and cfg_dxi.json as
    lk.py dxicfg writes it. Returns the path of cfg_dxi.json."""
    import torch
    from h2hlib import lock
    root = Path(root); sd = root / 'OUT'; (sd / 'sel').mkdir(parents=True, exist_ok=True); K = {}
    for i, (fam, ok) in enumerate(fams, 1):
        net = sd / f'net_{fam}.pt'; torch.save(torch.load(M3C4, map_location='cpu'), net)
        man = dict(type='param', ar=4, family=fam, net_sha256=lock.sha256(net), contract_id=cfg['contract_id'], contract_J2=0.0, train_sizes=[16, 24], note='E7 test stand-in')
        net.with_name(net.stem + '.manifest.json').write_text(json.dumps(man))
        K[f'emu_s{i}'] = dict(type='lk_b0', family=fam, net=str(net), sha256=man['net_sha256'], candidate='stand-in', gate_passed=ok, best_attempted=True)
        (sd / 'sel' / f'{fam}.gate.json').write_text(json.dumps(dict(family=fam, passed=ok)))
    (sd / 'SELECTION.json').write_text(json.dumps(dict(active_components={'L16': {}, 'L24': {}}, families={f: dict(chosen=dict(name=f'{f}_stand-in', passed=o)) for f, o in fams},   # N16's schema (audit 12-05 check)
                                                       nets={f: dict(net=K[f'emu_s{i}']['net'], sha256=K[f'emu_s{i}']['sha256']) for i, (f, o) in enumerate(fams, 1)})))
    p = root / 'cfg_dxi.json'; p.write_text(json.dumps(dict(kernels=K, selection_dir=str(sd), selection_sha256=lock.sha256(sd / 'SELECTION.json')), indent=1))
    return p


I5_NET = fsp_dxi.NEXT / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred' / 'net_emu_s{seed}.pt'


def fake_n13_net(d, key, seed, st, cfg, over=None):
    """Stand-in N13 net (N13 has not run): fmodel.FEmu with the weights of the I5 AR4-RF5 checkpoint of the same seed and
    an N13-style manifest (the fields sgr.load_fmodel checks)."""
    import torch
    from h2hlib import lock
    d = Path(d); d.mkdir(parents=True, exist_ok=True); net = fsp_dxi.sgr.fmodel.FEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'])
    net.load_state_dict(torch.load(str(I5_NET).format(seed=1 + (seed - 1) % 3), map_location='cpu'), strict=True); torch.save(net.state_dict(), d / 'net.pt')
    man = dict(schema='dstr_net_manifest_v2', key=key, seed=seed, **st, contract_id=cfg['contract_id'], contract_J2=0.0, train_sizes=[16, 24], train_on_quench=True,
               net_sha256=lock.sha256(d / 'net.pt'), note='E7 stand-in')
    man.update(over or {}); (d / 'net.manifest.json').write_text(json.dumps(man, indent=1))
    return d / 'net.pt'


def tiny_cfg(root, drop=('emu_s23',), n16=True, seeds=(1, 2)):
    """The production cfg with tiny sizes (L 16, 24 chains in G = 8 groups, P 40 / 80): reference family = stand-in
    AR4-RF5-retrain nets seeds 1-2 (pinned), both parametric kernels, dilated ResNet seeds 1-2 and (n16) one stand-in N16
    family that passes the gate (and one that does not) via addn16. n16 = 'real' (audit 12-05, after the production addn16):
    keep the production N16 roles (N16's real gate-passing nets B1, B2, B3, B3p and its real SELECTION.json); n16 = True:
    replace them by the stand-in selection; n16 = False: no N16 role."""
    from h2hlib import lock
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    c = json.loads((HERE / 'cfg.json').read_text()); c['n13'] = dict(c['n13'], standin=True); c['contract'] = str((fsp_dxi.dxi.HERE / c['contract']).resolve())
    if n16 != 'real':   # strip the production N16 roles (added by addn16 on 2026-12-05)
        for r in [r for r, mc in c['kernels'].items() if mc['type'] in fsp_dxi.LK_TYPES]:
            c['kernels'].pop(r); c['role_map'].pop(r); c['emu']['seeds'].remove(int(r[len('emu_s'):]))
        c['n16'] = dict(c['n16'], added=[]); c.pop('selection_dir', None); c.pop('selection_sha256', None)
    for m in c['models'].values():
        m['seeds'] = list(seeds); m['net'] = str(root / 'n13' / '{key}_s{seed}' / 'net.pt')
        for s_ in m['seeds']:
            c['net_sha256'][f"{m['key']}_s{s_}"] = lock.sha256(fake_n13_net(root / 'n13' / f"{m['key']}_s{s_}", m['key'], s_, m['struct'], c))
    for r in [r for r, mc in c['kernels'].items() if mc['type'] != 'fmodel']:
        if r in drop:
            c['kernels'].pop(r); c['role_map'].pop(r)
        else:
            c['kernels'][r] = dict(c['kernels'][r], net=str((fsp_dxi.dxi.HERE / c['kernels'][r]['net']).resolve()))
    fsp_dxi.build(c)
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=4, window_start=2, rec_every=2)], burn=40, chains=24, groups=dict(c['groups'], G=8),
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[8, 16, 32], target_L=16, big_L=32, s_pairs=[[8, 16], [16, 32]], s_pairs_small=[[12, 16]],
             emu_big=dict(L=32, seeds=[], P=[], chains=6), nboot=24, n_halfsplit=6)
    c['emu'] = dict(c['emu'], L=16)
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    if n16 is True:
        c['n16'] = dict(c['n16'], cfg_dxi=str(fake_n16(root / 'n16', c)))
    cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(c, indent=1))
    if n16:
        assert fsp_dxi.addn16(cp) == 0   # 'real': idempotent check against N16's own cfg_dxi.json / SELECTION.json
    return json.loads(cp.read_text()), cp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True); T = {}
    c, cp = tiny_cfg(root, n16='real'); out = root / 'E7' / 'OUT'; arg = ['--cfg', str(cp), '--out', str(out)]   # audit 12-05: the real N16 selection set
    assert c['n16']['added'] == ['B1', 'B2', 'B3', 'B3p'] and all(c['kernels'][f'emu_s3{i}']['type'] == 'lk' for i in range(1, 5))
    t0 = time.time()
    for st in ('plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score'):
        r = fsp_dxi.main([st] + arg); assert r in (0, None), (st, r)
    T['dxi_tiny_s'] = time.time() - t0
    L1 = json.loads((out / 'LOCK.json').read_text()); sc = json.loads((out / 'score.json').read_text())
    assert all(str(p) in L1['code'] for p in fsp_dxi.EXTRA_LIBS), 'study files not locked'
    assert all(mc['net'] in L1['code'] for mc in c['kernels'].values()) and any(k.endswith('net_dilres_s1.manifest.json') for k in L1['code'])
    assert any(k.endswith('local_kernel/OUT/SELECTION.json') for k in L1['code']) and any(k.endswith('local_kernel/lk_dxi.py') for k in L1['code'])
    assert sorted(sc['P']['80']['models']) == sorted(f'{r}_L16' for r in c['kernels'])
    import numpy as np
    d = np.load(out / 'pred' / 'emu_s21_P80_L16.npz'); assert d['Sk'].shape[1:] == (8, 5) and d['SkA'].shape == d['Sk'].shape   # the record I9 / N3 lacked
    assert d['SkG'].shape[:2] == (23, 8) and all(np.load(f)['SkG'].shape[:2] == (23, 8) for f in (out / 'truth').glob('truth_P*_L*.npz'))   # N14b group record
    dest = root / 'E7' / 'SPAT'; t0 = time.time(); fsp_post.stage_spatial([out], dest, root / 'E7' / 'VIEWS', jobs=1, nboot=24); T['spatial_s'] = time.time() - t0
    ws = json.loads((dest / 'why_spatial.json').read_text()); fams = sorted({x['family'] for x in ws['comparisons']})
    assert fams == ['dilres', 'emu', 'kern', 'kernc', 'lkBone', 'lkBthree', 'lkBthreep', 'lkBtwo'], fams
    assert ws['checks']['identities_all_passed'] and ws['checks']['stationarity']['runs_unknown'] == 0 and not ws['meta']['skipped_unparsable']
    tb = fsp_post.stage_table(dest); fsp_post.stage_plot(dest); assert (dest / 'fig_e7.pdf').stat().st_size > 1000
    sg = json.loads((dest / 'sgr.json').read_text()); assert len(sg) == 1 and next(iter(sg.values()))['identity_ok']
    assert all(r.get('interval_source', '').startswith('N14b group') for r in tb['rows']) and all('df' in v for r in tb['rows'] if 'vs_reference' in r for v in r['vs_reference']['window'].values())
    assert len(tb['rows']) == 8 * 2 and sum(r['is_reference'] for r in tb['rows']) == 2 and all(('vs_reference' in r) != r['is_reference'] for r in tb['rows'])
    summ = dict(timing_s=T, lock_predictions=len(L1['predictions']), lock_code_files=len(L1['code']), wsp=dict(runs=len(ws['runs']), comparisons=len(ws['comparisons']), families=fams),
                rows_P80={r['family']: dict(seeds=r['seeds'], first_R=r['I']['window']['first_R']['first_nonconsistent'], I_all=r['I']['window']['I_all']['log_ratio']) for r in tb['rows'] if r['P'] == 80})
    (root / 'SMOKE_SUMMARY.json').write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    print('SMOKE OK (tiny settings: numbers are not results)')


if __name__ == '__main__':
    main()
