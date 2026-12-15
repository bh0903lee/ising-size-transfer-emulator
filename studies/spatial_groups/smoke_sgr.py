"""End-to-end CPU smoke of N14b (tiny sizes; numbers are NOT results). Writes only under --out (scratch).

  CUDA_VISIBLE_DEVICES= python -B smoke_sgr.py --out DIR

  1 stand-in N13 nets (N13 has not run): AR4-RF5-retrain seeds 1-2 with the weights of the I5 AR4-RF5 checkpoints and
    N13-style manifests (exercises the loader and its checks), plus the real I5 checkpoint seed 1 (model AR4-RF5-I5)
  2 the frozen dxi pipeline through sgr.py (plan, small, emu, baseline, lock, truth, score) with the group-recording
    runner: P 40/80, 24 chains in G = 8 groups, L = 16; every npz carries SkG
  3 sgr_post: group quantities (identity with wsp.summarize asserted), Welch / bootstrap comparisons, table, figure
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sgr  # noqa: E402
import sgr_post  # noqa: E402
import torch  # noqa: E402
from h2hlib import lock  # noqa: E402

I5_NET = sgr.NEXT / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred' / 'net_emu_s{seed}.pt'


def fake_n13_net(d, key, seed, st, cfg, over=None):
    d = Path(d); d.mkdir(parents=True, exist_ok=True); torch.manual_seed(1000 + seed)
    net = sgr.fmodel.FEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'])
    if (st['ar'], st['rf'], st['hist']) == (4, 5, 1):
        net.load_state_dict(torch.load(str(I5_NET).format(seed=1 + (seed - 1) % 3), map_location='cpu'), strict=True)
    torch.save(net.state_dict(), d / 'net.pt')
    man = dict(schema='dstr_net_manifest_v2', method=f'{key}_s{seed}', key=key, struct=key, seed=seed, **st, contract_id=cfg['contract_id'], contract_J2=0.0,
               train_sizes=[16, 24], train_on_quench=True, net_sha256=lock.sha256(d / 'net.pt'), note='SMOKE stand-in')
    man.update(over or {}); (d / 'net.manifest.json').write_text(json.dumps(man, indent=1))
    return d / 'net.pt'


def tiny_cfg(root, seeds=(1, 2)):
    c = json.loads((HERE / 'cfg.json').read_text()); c['n13'] = dict(c['n13'], standin=True); c['contract'] = str((sgr.dxi.HERE / c['contract']).resolve()); c['net_sha256'] = {}
    for m in c['models'].values():
        if m.get('type') == 'p2':    # the real I5 checkpoints (seed 1 only in the smoke)
            m['seeds'] = [1]; m['net'] = str((sgr.dxi.HERE / m['net']).resolve()); continue
        m['seeds'] = list(seeds); m['net'] = str(Path(root) / 'n13' / '{key}_s{seed}' / 'net.pt')
        for s in m['seeds']:
            p = fake_n13_net(Path(root) / 'n13' / f"{m['key']}_s{s}", m['key'], s, m['struct'], c); c['net_sha256'][f"{m['key']}_s{s}"] = lock.sha256(p)
    sgr.build(c)
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=4, window_start=2, rec_every=2)], burn=40, chains=24, groups=dict(c['groups'], G=8),
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[8, 16, 32], target_L=16, big_L=32, s_pairs=[[8, 16], [16, 32]], s_pairs_small=[[12, 16]],
             emu_big=dict(L=32, seeds=[], P=[], chains=6), nboot=24, n_halfsplit=6)
    c['emu'] = dict(c['emu'], L=16)
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True); T = {}
    c = tiny_cfg(root); cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(c, indent=1)); out = root / 'N14b' / 'OUT'; arg = ['--cfg', str(cp), '--out', str(out)]
    t0 = time.time()
    for st in ('plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score'):
        r = sgr.main([st] + arg); assert r in (0, None), (st, r)
    T['dxi_tiny_s'] = time.time() - t0
    L1 = json.loads((out / 'LOCK.json').read_text())
    assert all(str(p) in L1['code'] for p in sgr.EXTRA_LIBS), 'study files not locked'
    import numpy as np
    assert sorted(c['kernels']) == ['emu_s101', 'emu_s102', 'emu_s201'] and c['kernels']['emu_s201']['type'] == 'p2'
    for f in list((out / 'pred').glob('emu_s*_P*_L16.npz')) + list((out / 'truth').glob('truth_P*_L*.npz')):
        d = np.load(f); assert d['SkG'].shape[:2] == (23, 8) and list(d['SkG_nper']) == [3] * 8, f
    dest = root / 'N14b' / 'SGR'; t0 = time.time(); sgr_post.main(['run', '--out', str(out), '--dest', str(dest), '--nboot', '200']); T['post_s'] = time.time() - t0
    res = json.loads((dest / 'sgr.json').read_text()); assert res['identity_maxrel'] < 1e-5, res['identity_maxrel']
    u = res['P']['80']['units']['emu_s101']; assert u['spectral']['I_R4']['window']['df'] > 1 and 'width_ratio' in u['spectral']['I_R4']['window']
    assert sorted(res['P']['80']['families']) == ['emu', 'emuifive'] and res['P']['80']['families']['emu']['seeds'] == [1, 2]
    assert u['heat_minus_cool']['I_all']['df'] > 1
    sgr_post.main(['plot', '--dest', str(dest)]); assert (dest / 'fig_sgr.pdf').stat().st_size > 1000
    summ = dict(timing_s=T, lock_predictions=len(L1['predictions']), identity_maxrel=res['identity_maxrel'],
                I_R8_window_P80={k: {x: v['spectral']['I_R8']['window'][x] for x in ('log_ratio', 'lo', 'hi', 'df', 'width_ratio')} for k, v in res['P']['80']['units'].items()})
    (root / 'SMOKE_SUMMARY.json').write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    print('SMOKE OK (tiny settings, stand-in nets: numbers are not results)')


if __name__ == '__main__':
    main()
