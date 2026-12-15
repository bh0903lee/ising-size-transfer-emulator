"""End-to-end smoke test of N16 (tiny sizes; numbers are NOT results). Writes only under --out (default: scratch).

  python -B smoke_lk.py --out DIR      (GPU if visible, else CPU)

  1 selection pipeline on the real contract 0 with tiny settings: reference gate of the frozen C4r5 emu_s1 checkpoint
    FIRST, an unconverged fit continued, fit + gate of the families (default B0, B3p, B4c) at two lam values, select
    (reference rule, edge rule); then a fit record is truncated and the real worker (claims, child processes) redoes it
    and runs any edge-expansion candidate; select again, GATE_TABLE.md, nets + manifests
  2 dxicfg: the dxi cfg template filled from SELECTION.json
  3 the frozen dxi pipeline through lk_dxi (plan, small, emu, baseline, lock, truth, score) on a tiny driven
    configuration (P 40/80, 12 chains, L <= 64): LOCK.json contains the lklib files, the nets and the selection records;
    score.json has every role; lk_post.py writes score_families.{json,md}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lk  # noqa: E402
import lk_dxi  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True); T = {}
    cfg = json.loads((HERE / 'cfg_lk.json').read_text())
    cfg.update(out=str(root / 'OUT'), lam=[0.0, 1e-5], contract=str((HERE / cfg['contract']).resolve()), val_nll=lk.DEV == 'cuda')
    cfg['refs'] = {'emu_s1': str((HERE / cfg['refs']['emu_s1']).resolve())}
    cfg['train'] = dict(cfg['train'], n_frames=int(os.environ.get('LK_SMOKE_FRAMES', 1))); cfg['rollout'] = dict(chains=4, burn=50, nrec=100)
    cfg['gate'] = dict(cfg['gate'], n_halfsplit=4, quench_chains=32, tau_chains=8, tau_burn=50, tau_frames=300)
    fams = os.environ.get('LK_SMOKE_FAMILIES', 'B0,B3p,B4c').split(','); cfg['families'] = {f: cfg['families'][f] for f in fams}
    cfg['primary'] = {k: [f for f in v if f in fams] for k, v in cfg['primary'].items()}
    # smoke only: 'converged' after 4 iterations (window 3, any decrease); the production rule is in cfg_lk.json
    cfg['optimizer'] = dict(cfg['optimizer'], maxiter=int(os.environ.get('LK_SMOKE_ITERS', 8)), window=3, tol_window=1e9); cfg['gate_quench_t'] = [t for t in cfg['gate_quench_t'] if t <= 544]
    (root / 'cfg_lk_smoke.json').write_text(json.dumps(cfg, indent=1)); out = root / 'OUT'; out.mkdir(exist_ok=True)
    t0 = time.time(); ctx = lk.Ctx(cfg); T['load_contract_s'] = time.time() - t0
    assert lk.refs_missing(cfg, out) == ['emu_s1'] and lk.cmd_select(cfg, out) == 2          # reference gate first
    t0 = time.time(); lk.cmd_ref_gate(ctx, cfg, out, 'emu_s1'); T['ref_gate_emu_s1_s'] = time.time() - t0
    # unconverged path: 2 iterations -> converged False, status 'unconverged'; the next call continues the fit
    f0 = fams[-1]; c2 = dict(cfg, optimizer=dict(cfg['optimizer'], maxiter=2)); _, r = lk.cmd_fit(ctx, c2, out, f0, 0.0)
    assert not r['converged'] and lk.cand_status(out, f0, 0.0) == 'unconverged'
    _, r = lk.cmd_fit(ctx, cfg, out, f0, 0.0); assert r['converged'] and r['warm_start'] and r['nit'] > 2, r['stop']
    for fam in cfg['families']:
        for lam in cfg['lam']:
            t0 = time.time(); lk.cmd_fit(ctx, cfg, out, fam, lam); T[f'fit_{fam}_{lam:g}_s'] = time.time() - t0
            t0 = time.time(); lk.cmd_gate(ctx, cfg, out, fam, lam); T[f'gate_{fam}_{lam:g}_s'] = time.time() - t0
    rc = lk.cmd_select(cfg, out); assert rc in (0, 3), rc
    # the REAL worker (lk_worker.run -> child processes `lk.py cand --claim --token`) redoes a truncated record (Audit r1
    # F03) and runs the edge-expansion candidates, if select asked for any
    import lk_worker
    fj = out / 'sel' / f'{lk.cand_name(fams[0], 0.0)}.json'; txt = fj.read_text(); fj.write_text(txt[:len(txt) // 3])
    assert lk.cand_status(out, fams[0], 0.0) == 'corrupt' and lk.cmd_select(cfg, out) == 2
    t0 = time.time(); wrc = lk_worker.run(root / 'cfg_lk_smoke.json', out, gpu=None, test=True, opts=dict(poll_s=1, hb_s=5, wait_s=1)); T['worker_s'] = time.time() - t0
    assert wrc == 0 and all(j['status'] == 'done' for j in lk.job_list(cfg, out)) and not list((out / 'fail').iterdir()), wrc
    rc = lk.cmd_select(cfg, out)
    assert rc == 0, rc
    assert (out / 'GATE_TABLE.md').exists() and all(lk.cand_status(out, f, l) == 'done' for f in fams for l in lk.grid(cfg, f, out))
    tpl = json.loads((HERE / 'cfg_dxi_template.json').read_text())
    tpl['role_map'] = {f'emu_s{i + 1}': f for i, f in enumerate(fams)}; tpl['emu'] = dict(tpl['emu'], seeds=list(range(1, len(fams) + 1)))
    tpl['n16_pairs'] = [[fams[1], fams[2]], [fams[1], 'C4r5'], [fams[0], 'C4r5']]                 # e.g. B3p vs B4c, B3p vs emulator, B0 vs emulator
    (root / 'cfg_dxi_template_smoke.json').write_text(json.dumps(tpl, indent=1))
    lk.cmd_dxicfg(cfg, out, root / 'cfg_dxi_template_smoke.json', root / 'cfg_dxi_filled.json')
    # ---------------------------------------------------------------- tiny driven run through the frozen dxi pipeline
    c = json.loads((root / 'cfg_dxi_filled.json').read_text())
    c['contract'] = cfg['contract']
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=5, window_start=2, rec_every=2)], burn=40, chains=12,
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[16, 32, 64], target_L=32, big_L=64, s_pairs=[[16, 32], [32, 64]], s_pairs_small=[[12, 16]],
             emu=dict(L=32, seeds=c['emu']['seeds']), emu_big=dict(L=64, seeds=[], P=[], chains=6), nboot=24, n_halfsplit=6)
    assert c['role_map']['emu_s9'] == 'C4r5' and c['kernels']['emu_s9']['type'] == 'p2' and 9 in c['emu']['seeds']        # the emulator is a role of the same run
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    cp = root / 'cfg_dxi_tiny.json'; cp.write_text(json.dumps(c, indent=1)); dout = root / 'DXI' / 'OUT'; arg = ['--cfg', str(cp), '--out', str(dout)]
    dxi = lk_dxi.install(); t0 = time.time()
    for st in ('plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score'):
        r = dxi.main([st] + arg); assert r in (0, None), (st, r)
    T['dxi_tiny_s'] = time.time() - t0
    L1 = json.loads((dout / 'LOCK.json').read_text()); sc = json.loads((dout / 'score.json').read_text())
    assert all(str(p) in L1['code'] for p in lk_dxi.EXTRA_LIBS), 'lklib not locked'
    assert str(out / 'SELECTION.json') in L1['code'] and str(out / 'ref' / 'emu_s1.gate.json') in L1['code'] and any(k.endswith('.gate.json') and '/sel/' in k for k in L1['code'])
    import lk_post
    lk_post.main(['--out', str(dout)]); sf = json.loads((dout / 'score_families.json').read_text())
    assert sorted(sf['P']['80']['models']) == sorted(f'{f}_L32' for f in fams + ['C4r5']) and 'seed_range' not in sf['P']['80'] and 'emu_s' not in (dout / 'score_families.md').read_text()
    for P in sf['P']:                                    # model-vs-model contrasts: paired difference == difference of the score.json points
        mp = sf['P'][P]['model_pairs']; assert sorted(mp) == sorted(f'{a}_vs_{b}' for a, b in c['n16_pairs'])
        for k, v in mp.items():
            ea, eb = sf['P'][P]['models'][f"{v['a']}_L32"], sf['P'][P]['models'][f"{v['b']}_L32"]
            assert abs(v['dE_m2']['point'] - (ea['E_m2']['point'] - eb['E_m2']['point'])) < 1e-9 and abs(v['d_abs_r']['point'] - (abs(ea['r']['point']) - abs(eb['r']['point']))) < 1e-9
            assert v['eligibility']['scope'] == ('steady_state' if (ea['eligibility']['stationary_both'] and eb['eligibility']['stationary_both']) else 'finite_window')
    assert 'Model-vs-model paired contrasts' in (dout / 'score_families.md').read_text()
    assert all(any(k.endswith(Path(mc['net']).name) for k in L1['code']) for mc in c['kernels'].values())          # every net (kernels and the emulator) is locked
    models = sorted(sc['P']['80']['models']); assert models == sorted(f'emu_s{k}_L32' for k in c['emu']['seeds']), models
    rows = {m: sc['P']['80']['models'][m]['r']['point'] for m in models}
    sel = json.loads((out / 'SELECTION.json').read_text())
    summ = dict(timing_s=T, selection={f: dict(chosen=v['chosen']['name'], V_eq=v['chosen']['V_eq'], passed=v['chosen']['passed']) for f, v in sel['families'].items()},
                primary=sel.get('primary'), tiny_dxi_r_P80=rows, lock_predictions=len(L1['predictions']), lock_code_files=len(L1['code']))
    (root / 'SMOKE_SUMMARY.json').write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    print('SMOKE OK (tiny settings: numbers are not results)')


if __name__ == '__main__':
    main()
