"""End-to-end smoke test of N18 (tiny sizes; numbers are NOT results). Writes only under --out. Never uses the
production OUT, the production rng_root or production truth.

  python -B smoke_pw.py --out DIR      (GPU if visible, else CPU)

  1 selection pipeline on the real contract 0 with tiny settings (pool 2048 pairs, 2 G epochs, 20 D iterations with a
    4-channel network, tiny gates): reference gate of the main model (cfg main_model, now C4r5 net_emu_s1 of contract 0, hist 1, h2h loader) FIRST; G-wbce, G-ce, G-k5 (seed 1) train +
    gate; D (seeds 1, 2) train; sampler-check parts of the reference em20 (direct calls); then one train record is
    truncated and the real worker (pw_worker -> frozen lk_worker, claims, child processes `pw.py ... --claim --token`)
    redoes it and runs the candidate parts (dpmpp2m2, dpmpp2m4: tiny stand-ins for em2000 / dpmpp2m32, 64, 128), the
    sampler decision (dcheck) and the D gates; select -> SELECTION.json, GATE_TABLE.md, nets + manifests
  2 dxicfg for run A (G family + main model seeds 1-3) and run B (D family + main model seeds 1-3)
  3 the frozen dxi pipeline through pw_dxi (plan, small, emu, baseline, lock, truth, score) on a tiny driven configuration
    (P 40/80, 12 chains, L <= 64, rng_root 'prior_work_smoke_A' / '_B', separate as in production), with the main model C4r5 seeds 1-3 (net_emu_s1..s3, hist 1) as roles emu_s7-9; LOCK.json contains the pw / pwlib / lk /
    lklib files, the nets and the selection and sampler-check records; pw_post writes score_families.{json,md} with the
    model-vs-model pairs, per seed and pooled over the three seeds
Smoke-only options (never in cfg_pw.json): tiny pool / epochs / iterations / network width / samplers, val_nll off on
CPU, tau_frames 300, quench records <= 544 sweeps, rollout chains 4, sampler-check n_boot 20 and margin_frac 1000 (so
that a candidate is chosen and run B is exercised; the 'none' branch is tested in tests_pw 12).
"""
import argparse
import json

import numpy as np
import torch
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pw  # noqa: E402
import pw_dxi  # noqa: E402


MAIN = json.loads((HERE / 'cfg_pw.json').read_text())['main_model']          # the main model's identity (one cfg entry)
KEY = MAIN['key']; SMOKE_REF = f'{KEY}_s{MAIN["seeds"][0]}'
PAIRS = dict(A=(['G-wbce', 'G-ce', 'G-k5'], [['G-wbce', KEY], ['G-wbce', 'G-ce']]), B=(['D'], [['D', KEY]]))


def smoke_cfg(root):
    """The tiny selection cfg (smoke only; output root/OUT)."""
    cfg = json.loads((HERE / 'cfg_pw.json').read_text())
    cfg.update(out=str(root / 'OUT'), contract=str((HERE / '..' / 'local_kernel' / cfg['contract']).resolve()), val_nll=pw.DEV == 'cuda')
    R = SMOKE_REF; cfg['refs'] = {R: cfg['refs'][R]}     # one reference gate (main model seed 1, C4r5) in the smoke; ref_spec keeps seeds 1-3
    cfg['pool'] = dict(cfg['pool'], n_pairs=2048, n_val_pairs=256)
    cfg['gao_train'] = dict(cfg['gao_train'], max_epochs=2)
    cfg['diff_train'] = dict(cfg['diff_train'], iters=20, log_every=10, ckpt_every=10)
    for f in ('G-wbce', 'G-ce', 'G-k5'):
        cfg['families'][f]['seeds'] = [1]
    cfg['families']['D'].update(nf=4, seeds=[1, 2], sampler_ref='em20', sampler_candidates=['dpmpp2m2', 'dpmpp2m4'])
    cfg['samplercheck'] = dict(cfg['samplercheck'], n_boot=20, margin_frac=1000.)
    cfg['rollout'] = dict(chains=4, burn=50, nrec=100)
    cfg['gate'] = dict(cfg['gate'], n_halfsplit=4, quench_chains=32, tau_chains=8, tau_burn=50, tau_frames=300)
    cfg['gate_quench_t'] = [t for t in cfg['gate_quench_t'] if t <= 544]
    return cfg


def tiny_dxi(cfg, out, root, run, dest):
    """dxicfg from the smoke selection, then the tiny driven configuration (smoke only) -> dest."""
    fams, pairs = PAIRS[run]
    t = json.loads((HERE / f'cfg_dxi_{run}_template.json').read_text()); b = t['estimated_budget_operator_stop']
    if b.get('by_sampler'):                          # smoke samplers (dpmpp2m2 / 4) get the NFE-32 budget (smoke only)
        b['by_sampler'] = {s: b['by_sampler']['dpmpp2m32'] for s in cfg['families']['D']['sampler_candidates']}
    tp = root / f'cfg_dxi_{run}_template_smoke.json'; tp.write_text(json.dumps(t, indent=1))
    pw.cmd_dxicfg(cfg, out, tp, root / f'cfg_dxi_{run}_filled.json')
    c = json.loads((root / f'cfg_dxi_{run}_filled.json').read_text()); c['contract'] = cfg['contract']; c['rng_root'] = f'prior_work_smoke_{run}'
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=5, window_start=2, rec_every=2)], burn=40, chains=12,
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[16, 32, 64], target_L=32, big_L=64, s_pairs=[[16, 32], [32, 64]], s_pairs_small=[[12, 16]],
             emu=dict(L=32, seeds=c['emu']['seeds']), emu_big=dict(L=64, seeds=[], P=[], chains=6), nboot=24, n_halfsplit=6, pw_pairs=pairs)
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    Path(dest).write_text(json.dumps(c, indent=1)); return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    ap.add_argument('--cfg-only', action='store_true', help='launcher smoke: write OUT_DIR/cfg_pw.json (output OUT_DIR/OUT) and stop')
    ap.add_argument('--dxi-cfg-only', action='store_true', help='launcher smoke: from OUT_DIR/cfg_pw.json + OUT_DIR/OUT/SELECTION.json write OUT_DIR/cfg_dxi_A.json, cfg_dxi_B.json')
    a = ap.parse_args()
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True); T = {}
    if root == (HERE / 'OUT').resolve() or root.parent == HERE and root.name.startswith('OUT') or not any('smoke' in x.lower() for x in root.parts):
        raise SystemExit('smoke writes only into a directory with "smoke" in its path, never into a production output directory')
    if a.cfg_only:
        (root / 'cfg_pw.json').write_text(json.dumps(smoke_cfg(root), indent=1)); print('wrote', root / 'cfg_pw.json'); return
    if a.dxi_cfg_only:
        cfg = json.loads((root / 'cfg_pw.json').read_text())
        for run in 'AB':
            tiny_dxi(cfg, root / 'OUT', root, run, root / f'cfg_dxi_{run}.json'); print('wrote', root / f'cfg_dxi_{run}.json')
        return
    cfg = smoke_cfg(root); R = SMOKE_REF
    cp = root / 'cfg_pw_smoke.json'; cp.write_text(json.dumps(cfg, indent=1)); out = root / 'OUT'; out.mkdir(exist_ok=True)
    t0 = time.time(); ctx = pw.Ctx(cfg); T['load_contract_s'] = time.time() - t0
    assert pw.refs_missing(cfg, out) == [R] and pw.cmd_select(cfg, out) == 2
    vis = {j['id'] for j in pw.job_list(cfg, out, visible=True)}; assert 'dcheck_D' not in vis and 'dgate_D_s1' not in vis and not any(x.startswith('dpart') for x in vis)
    t0 = time.time(); pw.cmd_ref_gate(ctx, cfg, out, R); T['ref_gate_s'] = time.time() - t0
    rg = json.loads((out / 'ref' / f'{R}.gate.json').read_text()); assert rg['hist'] == 1 and rg['provenance']['loader'] == 'h2h' and rg['net_sha256'] == MAIN['sha256']['1']
    for f in ('G-wbce', 'G-ce', 'G-k5'):
        t0 = time.time(); pw.cmd_train(ctx, cfg, out, f, 1); T[f'train_{f}_s'] = time.time() - t0
        t0 = time.time(); pw.cmd_gate(ctx, cfg, out, f, 1); T[f'gate_{f}_s'] = time.time() - t0
    for s in (1, 2):
        t0 = time.time(); pw.cmd_train(ctx, cfg, out, 'D', s); T[f'train_D_{s}_s'] = time.time() - t0
    try:
        pw.cmd_gate(ctx, cfg, out, 'D', 1); raise AssertionError('D gate ran before the sampler check')
    except RuntimeError:
        pass
    for pt in ('eq', 'tau', 'quench'):
        t0 = time.time(); pw.cmd_dpart(ctx, cfg, out, 'D', 'em20', pt); T[f'dpart_em20_{pt}_s'] = time.time() - t0
    try:
        pw.cmd_dcheck(ctx, cfg, out, 'D'); raise AssertionError('sampler decision before all parts')
    except RuntimeError:
        pass
    # the REAL worker redoes a truncated train record (G-ce), runs the candidate parts, the decision and the D gates (child processes)
    import pw_worker
    fj = out / 'sel' / 'G-ce_s1.json'; txt = fj.read_text(); fj.write_text(txt[:len(txt) // 3])
    assert pw.gate_status(out, 'G-ce', 1) == 'corrupt' and pw.cmd_select(cfg, out) == 2
    t0 = time.time(); wrc = pw_worker.run(cp, out, None, test=True, opts=dict(poll_s=1, hb_s=5, wait_s=1)); T['worker_s'] = time.time() - t0
    assert wrc == 0 and all(j['status'] == 'done' for j in pw.job_list(cfg, out)) and not list((out / 'fail').iterdir()), wrc
    assert pw.cmd_select(cfg, out) == 0
    chk = json.loads((out / 'sel' / 'D_samplercheck.json').read_text()); assert chk['decision'] == 'dpmpp2m2' and chk['run_B'] and set(chk['comparisons']) == {'dpmpp2m2', 'dpmpp2m4'}
    assert all(len(r['rows']) >= 6 and all(x['status'] in ('pass', 'fail', 'not_verifiable') for x in r['rows']) and all(np.isfinite(x['se']) for x in r['rows'] if x['component'] != 'tau')
               and not any(x['status'] == 'not_verifiable' and x['component'] != 'tau' for x in r['rows']) for r in chk['comparisons'].values())
    assert 'signed diff' in (out / 'GATE_TABLE.md').read_text()
    sel = json.loads((out / 'SELECTION.json').read_text()); assert (out / 'GATE_TABLE.md').exists() and sel['nets']['D'] and sel['samplercheck']['D']['sampler'] == chk['sampler']
    assert all(sel['families']['D']['table'][i]['sampler'] == 'dpmpp2m2' for i in range(2))
    # ---------------------------------------------------------------- dxi cfgs and tiny driven runs
    res = dict(timing_s=T, selection={f: dict(chosen=v['chosen']['name'], V_eq=v['chosen']['V_eq'], passed=v['chosen']['passed'], sampler=v['chosen'].get('sampler')) for f, v in sel['families'].items()},
               samplercheck=dict(decision=chk['decision'], agree={k: v['agree'] for k, v in chk['comparisons'].items()},
                                 max_abs_diff={k: max(abs(r['diff']) for r in v['rows'] if np.isfinite(r['diff'])) for k, v in chk['comparisons'].items()},
                                 status={k: v['components'] for k, v in chk['comparisons'].items()}), dxi={})
    MM = [f'{KEY}_s{s}' for s in MAIN['seeds']]; EMR = dict(zip(MAIN['roles'], MM))
    dxi = pw_dxi.install()
    for run, (fams, pairs) in PAIRS.items():
        p = root / f'cfg_dxi_{run}_tiny.json'; c = tiny_dxi(cfg, out, root, run, p)
        assert all(c['role_map'][r] == f and c['kernels'][r]['type'] == 'p2' and c['kernels'][r]['variant'] == 'C4r5' for r, f in EMR.items()) and [c['role_map'][r] for r in sorted(c['role_map']) if r not in EMR] == fams
        if run == 'B':
            assert c['kernels']['emu_s1']['type'] == 'pw_diff' and c['kernels']['emu_s1']['sampler'] == chk['sampler']
        dout = root / f'DXI_{run}' / 'OUT'; arg = ['--cfg', str(p), '--out', str(dout)]
        assert dxi.kernel_of is pw_dxi.kernel_of, 'N18 hooks not installed (pw_post must restore them)'
        dxi._KERNELS.clear(); t0 = time.time()
        for st in ('plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score'):
            r = dxi.main([st] + arg); assert r in (0, None), (run, st, r)
        T[f'dxi_{run}_s'] = time.time() - t0
        L1 = json.loads((dout / 'LOCK.json').read_text()); code = L1['code']
        assert all(str(x) in code for x in pw_dxi.EXTRA_LIBS), 'libraries not locked'
        assert str(out / 'SELECTION.json') in code and str(out / 'sel' / 'D_samplercheck.json') in code and any('/check/' in k for k in code) and str(out / 'ref' / f'{R}.gate.json') in code
        assert all(any(k.endswith(f'net_emu_s{s}.pt') for k in code) and any(k.endswith(f'net_emu_s{s}.manifest.json') for k in code) for s in MAIN['seeds'])
        assert not any('drive_structure/OUT/' in k for k in code)                      # no N13 net while the main model is C4r5
        assert all(any(k.endswith(Path(mc['net']).name) for k in code) for mc in c['kernels'].values())
        import pw_post
        pw_post.main(['--out', str(dout)]); sf = json.loads((dout / 'score_families.json').read_text())
        assert sorted(sf['P']['80']['models']) == sorted(f'{f}_L32' for f in fams + MM) and 'seed_range' not in sf['P']['80'] and 'n18' in sf
        per, pool = pw_post.expand(dict(pw_pairs=pairs, pw_groups=c['pw_groups']))
        for P in sf['P']:
            mp = sf['P'][P]['model_pairs']; M = sf['P'][P]['models']
            assert sorted(mp) == sorted([f'{x}_vs_{y}' for x, y in per] + [f'{x}_vs_{y} (pooled)' for x, y in pool])
            for v in mp.values():
                eb = np.mean([M[f'{m}_L32']['E_m2']['point'] for m in v['members']]) if v.get('pooled') else M[f"{v['b']}_L32"]['E_m2']['point']
                assert abs(v['dE_m2']['point'] - (M[f"{v['a']}_L32"]['E_m2']['point'] - eb)) < 1e-9 and v['dE_m2']['ci95'] is not None
        assert all(not sf['P']['80']['models'][f'{f}_L32']['reference_model'] for f in fams) and all(sf['P']['80']['models'][f'{m}_L32']['reference_model'] for m in MM)
        assert '(pooled: mean of 3 seeds)' in (dout / 'score_families.md').read_text() and any('/check/' in k and k.endswith('.npz') for k in code)
        for r_, m in EMR.items():
            pe = json.loads(np.load(dout / 'pred' / f'{r_}_P80_L32.npz')['meta'].item()); assert pe['net_sha256'] == c['kernels'][r_]['sha256']
        sc = json.loads((dout / 'score.json').read_text())
        res['dxi'][run] = dict(pooled_P80={k: v['dE_m2']['point'] for k, v in sf['P']['80']['model_pairs'].items() if v.get('pooled')}, r_P80={m: sc['P']['80']['models'][m]['r']['point'] for m in sorted(sc['P']['80']['models'])}, lock_predictions=len(L1['predictions']), lock_code_files=len(code))
    # ---------------------------------------------------------------- fault injection (Audit N18-02): NaN weights of a pw net
    from h2hlib import lock as _lock
    for run, role in (('A', 'emu_s1'), ('B', 'emu_s1')):
        c = json.loads((root / f'cfg_dxi_{run}_tiny.json').read_text()); fd = root / f'FAULT_{run}'; fd.mkdir(exist_ok=True)
        src = dxi.inh.resolve_from(dxi.HERE, c['kernels'][role]['net']); sd = torch.load(src, map_location='cpu')
        for k in sd:
            if sd[k].is_floating_point():
                sd[k] = torch.full_like(sd[k], float('nan'))
        net = fd / 'net_nan.pt'; torch.save(sd, net); man = json.loads(src.with_name(src.stem + '.manifest.json').read_text())
        man['net_sha256'] = _lock.sha256(net); (fd / 'net_nan.manifest.json').write_text(json.dumps(man))
        c['kernels'][role].update(net=str(net), sha256=man['net_sha256']); c['role_map'] = {role: c['role_map'][role]}; c['emu']['seeds'] = [int(role.split('_s')[1])]
        fc = fd / 'cfg.json'; fc.write_text(json.dumps(c, indent=1)); fo = fd / 'OUT'; arg = ['--cfg', str(fc), '--out', str(fo)]
        dxi._KERNELS.clear(); assert dxi.main(['plan'] + arg) in (0, None); rc = dxi.main(['emu'] + arg)
        fails = sorted(x.name for x in (fo / 'fail').iterdir()) if (fo / 'fail').is_dir() else []
        preds = sorted(x.name for x in (fo / 'pred').iterdir() if x.name.startswith(role)) if (fo / 'pred').is_dir() else []
        dones = sorted(x.name for x in (fo / 'done').iterdir() if x.name.startswith(role)) if (fo / 'done').is_dir() else []
        txt = '\n'.join(x.read_text() for x in (fo / 'fail').iterdir()) if fails else ''
        assert rc not in (0, None) and fails and not preds and not dones and 'non-finite' in txt, (run, rc, fails, preds, dones)
        res.setdefault('fault_injection', {})[run] = dict(rc=rc, fail_records=len(fails), pred_files=len(preds), done_files=len(dones))
    dxi._KERNELS.clear()
    res['timing_s'] = T
    (root / 'SMOKE_SUMMARY.json').write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))
    print('SMOKE OK (tiny settings: numbers are not results)')


if __name__ == '__main__':
    main()
