"""N17 tiny end-to-end pipeline test (CPU): predict -> lock -> refusals -> truth after lock -> score, at L = 16 with
12 chains and P = 200 x 8 periods, using the smoke fit (smoke/fit_A1.json). An 'existing' reference is built inside
the test (its own micro truth and a C4r5 emulator rollout, both at L = 16) so that the existing-reference path and the
paired sGLE - emulator contrasts are exercised. Numbers are plumbing only.
Run: H2H_DEVICE=cpu nice python -B pipeline_tiny.py   (writes pipeline_tiny_out/ and pipeline_tiny.log)"""
import json
import os

import numpy as np
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(NEXT / 'headtohead')); sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
os.environ.setdefault('H2H_DEVICE', 'cpu')
OUT = HERE / 'pipeline_tiny_out'; LOG = HERE / 'pipeline_tiny.log'
PY = sys.executable
L, CH, BURN, P, NP, WS = 16, 12, 30, 200, 8, 4


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


def run(stage, cfg, expect_ok=True, extra=(), rc=None, msg=None):
    """Run one n17 stage. Refusals are checked by exit code AND by the refusal message (r3, m14), so a crash does not
    pass as a refusal."""
    r = subprocess.run([PY, '-B', str(HERE / 'n17.py'), stage, '--cfg', str(cfg), '--out', str(OUT), *extra], capture_output=True, text=True,
                       env=dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2'))
    ok = r.returncode == 0; txt = r.stdout + r.stderr
    good = ok == expect_ok and (rc is None or r.returncode == rc) and (msg is None or msg in txt)
    log(f'stage {stage}: rc {r.returncode} (expected {"ok" if expect_ok else f"refusal rc {rc} with {msg!r}"})' + ('' if good else '\n' + txt[-4000:]))
    assert good, f'stage {stage} rc {r.returncode}'
    return r


def main():
    import score
    dxi = score.import_dxi()
    import h2h
    from h2hlib.contract import Contract
    if OUT.exists():
        shutil.rmtree(OUT)
    LOG.write_text(''); OUT.mkdir()
    base = json.loads((HERE / 'cfg_n17sgle_smoke.json').read_text())
    sc = dict(base['eval']['scoring'], nboot=60, n_halfsplit=10, periodic=dict(base['eval']['scoring']['periodic'], nb=40))
    em = {'emu_s1': {str(P): dict(path=f'pipeline_tiny_out/ref/pred/emu_s1_P{P}_L{L}.npz', cfg='pipeline_tiny_out/ref/cfg_effective.json')}}
    ev = dict(base['eval'], L=L, chains=CH, truth_chains=CH, burn=BURN, periods=[[P, NP]], window={str(P): [WS, 2]}, scoring=sc,
              budget=dict(base['eval']['budget'], precheck=False),
              references=[dict(name='fresh', kind='fresh', required=True, emu=em),
                          dict(name='tiny_existing', kind='existing', required=True, dir='pipeline_tiny_out/ref', scoring_cfg='cfg_effective.json',
                               emu=em, periods=[P])])
    cfg = dict(base, status='FROZEN-TINY-TEST (pipeline_tiny.py only)', eval=ev); cfgp = OUT / 'cfg_tiny.json'
    cfgp.write_text(json.dumps(cfg, indent=1))
    import n17
    from h2hlib import lock as hlock
    cl = n17.load_cfg(cfgp)   # r2a (B01): stage outputs carry the lineage of this run
    fit = json.loads((HERE / 'tests' / 'fixtures' / 'fit_A1_smoke_r5.json').read_text()); fit['lineage'] = n17.stamp(cl)   # the r1-r2 smoke fit (plumbing only)
    (OUT / 'fit_A1.json').write_text(json.dumps(fit))
    (OUT / 'selection.json').write_text(json.dumps(dict(scope='final', chosen='A1', label='tiny test: smoke fit A1 (no gate)', candidates={},
                                                        lineage=n17.stamp(cl, [OUT / 'fit_A1.json']))))
    # the 'existing' reference: its own truth and an emulator rollout (C4r5, contract 0, seed 1) at L = 16
    ref = OUT / 'ref'; (ref / 'truth').mkdir(parents=True); (ref / 'pred').mkdir()
    p = score.proto(cfg, P)
    rcfg = dict(sc, periods=[dict(P=P, n=NP, window_start=WS, rec_every=2)], drive=ev['drive'], burn=BURN)
    (ref / 'cfg_effective.json').write_text(json.dumps(rcfg, indent=1))
    t0 = time.time(); C = Contract(HERE / base['contract'], verify=False)
    k, _ = h2h.load_trained(dict(type='p2', variant=base['emu']['variant']), HERE / base['emu']['net'], C)
    r = dxi.run_driven('emu', k, L, p, CH, BURN, ('pipeline_tiny', 'emu_s1', P, L)); dxi.savez_det(ref / 'pred' / f'emu_s1_P{P}_L{L}.npz', **r)
    dg, _ = hlock.create(ref / 'LOCK.json', ref, ['pred/*.npz'], [], ref / 'cfg_effective.json', ['truth/**'])   # the reference's own lock (as dxi)
    r = dxi.run_driven('truth', None, L, p, CH, BURN, ('pipeline_tiny', 'ref_truth', P, L)); dxi.savez_det(ref / 'truth' / f'truth_P{P}_L{L}.npz', **r, lock_sha=dg)
    hlock.write_truth_manifest(ref, [f'truth/truth_P{P}_L{L}.npz'], dg)
    log(f'existing reference built ({time.time() - t0:.0f} s)')
    # pipeline
    run('score', cfgp, expect_ok=False, rc=1, msg='score refused: lock not verified')           # no lock yet
    run('predict', cfgp)
    run('truth', cfgp, expect_ok=False, rc=1, msg='truth refused: lock not verified')           # truth before the lock
    emf = ref / 'pred' / f'emu_s1_P{P}_L{L}.npz'; hid = Path(str(emf) + '.hidden'); emf.rename(hid)
    run('lock', cfgp, expect_ok=False, rc=5, msg='lock waits')                                  # M6 emulator file missing -> wait
    assert json.loads((OUT / 'lock_pending.json').read_text())['missing'][0]['what'] == 'emulator prediction emu_s1'
    hid.rename(emf)
    fa = OUT / 'fit_A1.json'; keep = fa.read_bytes(); fa.write_bytes(keep.replace(b'"Tc_est"', b'"note": "changed", "Tc_est"', 1))
    run('lock', cfgp, expect_ok=False, rc=1, msg='lineage problems')                            # r2a (B01): prediction of another fit
    fa.write_bytes(keep)
    run('lock', cfgp)
    lk = json.loads((OUT / 'LOCK.json').read_text())['files']
    assert any(k.endswith(f'emu_s1_P{P}_L{L}.npz') for k in lk) and any('access_predict' in k for k in lk), 'LOCK coverage (M6, m4)'
    run('lock', cfgp, expect_ok=False, rc=1, msg='written once')                                # written once
    run('predict', cfgp, expect_ok=False, rc=1, msg='LOCK.json exists')                         # nothing but truth / score after the lock
    run('fit', cfgp, expect_ok=False, rc=1, msg='LOCK.json exists', extra=('--cand', 'A1'))
    run('truth', cfgp)
    rtf = ref / 'truth' / f'truth_P{P}_L{L}.npz'; hid = Path(str(rtf) + '.hidden'); rtf.rename(hid)
    run('score', cfgp, expect_ok=False, rc=5, msg='score waits')                                # M5: required reference missing -> wait
    assert json.loads((OUT / 'score_pending.json').read_text())['missing'][0]['what'] == 'truth'
    hid.rename(rtf)
    keep = rtf.read_bytes(); z = dict(np.load(rtf)); z['m'] = z['m'] * 1.01; dxi.savez_det(rtf, **z)
    run('score', cfgp, expect_ok=False, rc=1, msg='provenance failure')                         # r2a (M02): changed reference truth
    rtf.write_bytes(keep)
    side = json.loads((OUT / 'truth' / f'truth_P{P}_L{L}.npz.json').read_text())
    assert side['lock_sha256'] == score.sha256(OUT / 'LOCK.json'), 'truth sidecar lock sha'
    assert side['rng_label'][1] == 'truth|' + side['lock_sha256'][:16]
    run('score', cfgp)
    S = json.loads((OUT / 'score.json').read_text())
    assert [R['reference'] for R in S['primary']] == ['fresh'] and [R['reference'] for R in S['reevaluation_existing_refs']] == ['tiny_existing']   # audit 12-05 N17-01
    assert all(o['truth'] and R['kind'] == 'fresh' for R in S['primary'] for o in R['P'].values())
    assert all(v['path'].startswith(os.path.relpath(OUT / 'truth', score.P3)) for R in S['primary'] for k, v in R['files'].items() if k.startswith('truth_'))
    md = (OUT / 'score.md').read_text(); assert md.index('# PRIMARY') < md.index('# RE-EVALUATION ON EXISTING REFERENCES')
    for R in S['primary'] + S['reevaluation_existing_refs']:
        o = R['P'][str(P)]
        assert f'sgle_A1_L{L}' in o['models'] and all('class' in u for u in o['units'].values())
        log(f"{R['reference']}: truth stationary {o['truth']['stationarity']['passed']}; units " +
            ', '.join(f"{k} {u['class']} {u['failed_sides']}" for k, u in o['units'].items()))
        for cls in ('steady_state', 'finite_window'):
            for row in o['paired'][cls]:
                log(f"  paired [{cls}] dE_m2 {row['dE_m2']['point']:.3f} {row['dE_m2']['ci95']} d|r| {row['d_abs_r']['point']:.3f}; failed sides {row['failed_sides']}")
    assert all(sum(len(R['P'][str(P)]['paired'][c]) for c in ('steady_state', 'finite_window')) == 1 for R in S['primary'] + S['reevaluation_existing_refs'])   # M6: both references
    o = S['primary'][0]['P'][str(P)]
    assert 'init' in o['models'][f'sgle_A1_L{L}'] and len(o['per_phase'][f'sgle_A1_L{L}']['abs_log_m2_ratio']) > 0   # M1 outputs
    # tamper: a locked file changes -> score refused; restored -> accepted
    sel = OUT / 'selection.json'; keep = sel.read_bytes(); sel.write_bytes(keep + b' ')
    run('score', cfgp, expect_ok=False, rc=1, msg='lock not verified'); sel.write_bytes(keep); run('score', cfgp)
    log('PIPELINE OK')


if __name__ == '__main__':
    main()
