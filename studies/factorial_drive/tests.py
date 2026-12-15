"""N11 factorial_drive tests.   CUDA_VISIBLE_DEVICES=0 python -B tests.py [name ...] [--scratch DIR]
Scratch directory (r2b): --scratch DIR, else $FDRIVE_TEST_SCRATCH, else $TMPDIR (or /tmp)/fdrive_tests_<user>. Never the
production OUT.

  inventory   515 factorial models + 3 calibration emulators; every checkpoint exists and matches its done record; job counts
  schedule    protocol dicts = I9 cfg entries / dxi.proto_of; t and T of proto.schedule = the reference npz; windows; periodic block
  metrics     scorer on the I9 prediction files reproduces I9 score.json rel_A_m / rel_A_e (1e-9, I9 float32 convention;
              production float64 convention reported); areas() = proto.cycle_areas
  n9          scorer on the N9 emulator predictions (P1600/L128, P6400/L128, P1600/L256, seeds 1-3) reproduces N9 r, E_m2
              (= our E_m2_phase), m2_ratio (production float64 convention, |diff| <= 1e-8)
  step_eval   rollout at constant T = factorial evaluate._curve_chunk, bitwise (hist 1 and hist 2 models)
  step_i9     rollout = proto.run_protocol on a short periodic protocol, bitwise (FEmu hist 1 / hist 2; FEmu.from_p2 vs FieldEmu)
  resume      interrupted + resumed rollout = uninterrupted rollout, bitwise
  claims      claim / stale-takeover rules; NAS clock offset
  freeze      r2 (Audit F06/F07), CPU: a changed external cfg (window_start, periodic block) gives a warning (configuration
              hashes are not pinned in the released code) and its content is used; an unpinned external input is refused;
              code_files / freeze list contain the external cfgs and every imported repository module; freeze_problems
              (missing manifest, missing transitive file, changed file: warnings; inventory digest: a problem)
  deps        r2, CPU, clean subprocess: every repository module loaded after a model load, a rollout and a scoring pass
              is in fdrive.LIBS / OWN (the freeze and LOCK lists cover all direct and transitive imports)
  meta        r2, CPU: meta_problems (window_start, burn, L, chains, net sha256, RNG label, job; source-study files)
  cpu_pipeline r2, CPU, 1 job (rf3_ar1_h1_nll_s1 x hyst x L128, 12 chains; record arrays taken from the reference, meta as run_job):
              publish -> lock -> verify -> score; LOCK holds the
              external cfg hashes and the resolved settings; a changed window / stationarity setting or a prediction with
              another meta is refused at score time (a changed code list gives a warning)
  smoke       GPU: worker -> per-group lock -> score on 6 real jobs with 12 chains (tier1 incl. calibration hyst, tier2_big
              P1600 L256 hist 1 and the nllm_r1 extra), refusals (incomplete group, extra file, changed code)
Tests that need files which are not released (the 515 factorial checkpoints with their job records, raw reference and
prediction arrays) or a CUDA GPU print 'SKIP <name>: <reason>' and do not count as failures.
"""
import json, os, subprocess, sys, time, warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

import fdrive as F

PY = sys.executable
def _scratch(argv):
    if '--scratch' in argv:
        return Path(argv[argv.index('--scratch') + 1]).resolve()
    if os.environ.get('FDRIVE_TEST_SCRATCH'):
        return Path(os.environ['FDRIVE_TEST_SCRATCH']).resolve()
    import getpass
    return (Path(os.environ.get('TMPDIR') or '/tmp') / f'fdrive_tests_{getpass.getuser()}').resolve()


SCR = _scratch(sys.argv)
assert SCR != F.PROD_OUT.resolve() and F.PROD_OUT.resolve() not in SCR.parents, 'scratch must not be the production OUT'
cfg = F.load_cfg()


class Skip(Exception):
    """The test cannot run with the released files or on this device (printed as SKIP, not a failure)."""


def have_factorial():
    return (F.res(cfg['factorial']['store']) / 'done').is_dir()


def _need_factorial():
    if not have_factorial():
        raise Skip('factorial checkpoints and job records not released')


def _need_files(*rels):
    miss = [r for r in rels if not F.res(r).exists()]
    if miss:
        raise Skip(f'raw arrays not released (e.g. {Path(miss[0]).name})')


def _warns(fn, text):
    """fn() runs to the end and issues a warning that contains text; returns fn's value."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); r = fn()
    assert any(text in str(x.message) for x in w), (text, [str(x.message)[:200] for x in w]); return r


def t_inventory():
    _need_factorial()
    M, J = F.models(cfg), F.jobs(cfg); fac = [m for m in M if m['kind'] == 'factorial']
    assert len(fac) == 515 and sum(m['grid'] for m in fac) == 480 and len(M) == 518
    store = F.res(cfg['factorial']['store'])
    for m in fac:
        rec = json.loads((store / 'done' / f"{Path(m['net']).parent.name}.json").read_text())['outputs'][m['net']]['sha256']
        assert F.sha256(store / m['net']) == rec, m['id']
    for m in M[-3:]:
        assert F.sha256(F.res(m['net'])) == m['sha256']
    c = {}
    for j in J:
        c[j['tier']] = c.get(j['tier'], 0) + 1
    assert c == dict(tier1=1030, tier2=160, tier2_big=30, calib=4), c
    order = [j['group'] for j in J]; assert order == sorted(order, key=cfg['groups'].index)
    for g in cfg['groups']:
        G = [j for j in J if j['group'] == g]; k = sum(j['tier'] == 'calib' for j in G)
        assert all(j['tier'] == 'calib' for j in G[:k]) and [j['cost'] for j in G[k:]] == sorted([j['cost'] for j in G[k:]], reverse=True)
    big = {(j['model']['struct'], j['model']['arm']) for j in J if j['tier'] == 'tier2_big'}
    assert ('rf5_ar4_h1', 'nllm_r1') in big and ('rf9_ar4_h2', 'nllm_r1') in big and len(big) == 6
    assert len({j['id'] for j in J}) == len(J)
    return dict(models=len(M), jobs=c)


def t_schedule():
    P = F.protocols(cfg); i9 = json.loads(F.res(cfg['i9_cfg']).read_text()); n9 = json.loads(F.res(cfg['n9_cfg']).read_text())
    for n in ('hyst', 'hystslow'):
        q = next(x for x in i9['protocols'] if x['name'] == n); assert P[n] == q and P[n]['burn'] == F.proto.burn_of(q, i9['eval']) == 6000
    sys.path.insert(0, str(F.NEXT / 'driven_xi')); import dxi  # noqa: E402  (read-only)
    for per in (1600, 6400):
        assert P[f'P{per}'] == dxi.proto_of(n9, per)
    assert F.periodic_cfg(cfg) == n9['periodic']
    _need_files(*[rf['file'] for rf in cfg['references'].values()])
    out = {}
    for key, rf in cfg['references'].items():
        assert F.sha256(F.res(rf['file'])) == rf['sha256'], key
        d = np.load(F.res(rf['file'])); p = P[key.split('_L')[0]]; Tk, rec, ts = F.schedule(p)
        assert np.array_equal(d['t'], ts) and np.array_equal(d['T'], Tk[rec]) and d['m'].shape == (len(rec), cfg['chains'])
        out[key] = dict(nrec=len(rec), window=[F.window(p)[0], F.window(p)[-1]], blocks=p['burn'] + len(Tk))
    assert F.window(P['hyst']) == list(range(8, 24)) and F.window(P['hystslow']) == list(range(5, 16))
    assert F.window(P['P1600']) == list(range(10, 20)) and F.window(P['P6400']) == list(range(6, 12))
    return out


def t_metrics():
    _need_files(*[cfg['references'][f'{n}_L128']['file'] for n in ('hyst', 'hystslow')], '../protocol/MAIN_OUT/pred/emu_hyst_L128.npz')
    P = F.protocols(cfg); sc = json.loads(F.res(cfg['calib']['i9_score']).read_text())['protocols']; out = {}
    for n in ('hyst', 'hystslow'):
        p = P[n]; t = np.load(F.res(cfg['references'][f'{n}_L128']['file'])); ref32, ref = F.Rep(t, p, f64=False), F.Rep(t, p)
        Y = (t['m'][:, :50].astype(float) ** 2)
        assert np.allclose(F.areas(t['t'], t['T'], Y, p), np.stack([F.proto.cycle_areas(t['t'], t['T'], y, p) for y in Y.T], 1), rtol=0, atol=1e-13)
        for meth in ('emu', 'emu_s2', 'emu_s3'):
            d = np.load(F.NEXT / 'protocol' / 'MAIN_OUT' / 'pred' / f'{meth}_{n}_L128.npz'); e = F.errs(F.Rep(d, p, f64=False), ref32)
            e64 = F.errs(F.Rep(d, p), ref); s = sc[f'{n}_L128']['cycles']['methods'][meth]
            assert abs(e['r'] - s['rel_A_m']) <= 1e-9 and abs(e['r_e'] - s['rel_A_e']) <= 1e-9, (n, meth, e['r'], s['rel_A_m'])
            assert abs(e64['r'] - s['rel_A_m']) <= 1e-6
            out[f'{n}/{meth}'] = dict(r=float(e['r']), i9=s['rel_A_m'], diff_f32=float(e['r'] - s['rel_A_m']), diff_f64=float(e64['r'] - s['rel_A_m']),
                                      E_m2_phase=float(e64['E_m2_phase']), m2_ratio=float(e64['m2_ratio']))
    return out


def t_n9():
    _need_files(*[cfg['references'][k]['file'] for k in ('P1600_L128', 'P6400_L128', 'P1600_L256')], '../driven_xi_long/OUT/pred/emu_s1_P1600_L128.npz')
    P = F.protocols(cfg); sc = json.loads((F.NEXT / 'driven_xi_long' / 'OUT' / 'score.json').read_text())['P']; worst = {}
    for per, L in ((1600, 128), (6400, 128), (1600, 256)):
        p = P[f'P{per}']; ref = F.Rep(np.load(F.res(cfg['references'][f'P{per}_L{L}']['file'])), p)
        for s_ in (1, 2, 3):
            e = F.errs(F.Rep(np.load(F.NEXT / 'driven_xi_long' / 'OUT' / 'pred' / f'emu_s{s_}_P{per}_L{L}.npz'), p), ref)
            n = sc[str(per)]['models'][f'emu_s{s_}_L{L}']
            for a, b in (('r', 'r'), ('E_m2_phase', 'E_m2'), ('m2_ratio', 'm2_ratio')):
                d = abs(float(e[a]) - n[b]['point']); worst[a] = max(worst.get(a, 0.), d); assert d <= 1e-8, (per, L, s_, a, d)
    return dict(max_abs_diff=worst, n_runs=9)


def _net(mid):
    m = next(x for x in F.models(cfg) if x['id'] == mid); return F.load_model(cfg, m)[0]


def t_step_eval():
    """Constant-T driven rollout (amp 0, every block recorded) vs evaluate._curve_chunk with the same generator label:
    the per-chain sums of m^2 and m^4 over the record must be bitwise equal (same initial state, same history
    handling, same random numbers, same float32 arithmetic)."""
    import evaluate, fcore  # noqa: E402  (factorial, read-only)
    _need_factorial(); out = {}
    for mid in ('rf5_ar4_h1_nllm_s1', 'rf3_ar2_h2_nll_s1', 'rf9_ar4_h2_nllm_r1_s2'):
        net = _net(mid); L, B, burn, nrec = 16, 24, 30, 60; lab = ('test_step_eval', mid)
        st = evaluate._curve_chunk('emu', net, L, np.full(B, 2.3), burn, nrec, fcore.gen(*lab, device=F.DEV), False, (), 1, None, mid, F.DEV)
        p = dict(name='const', kind='periodic', T_mid=2.3, amp=0., period=2 * nrec, n_periods=1, rec_every=1, burn=burn)
        r = F.rollout(net, L, p, B, lab); m = torch.as_tensor(r['m'], device=F.DEV); m2 = torch.zeros(B, device=F.DEV); m4 = torch.zeros_like(m2)
        for x in m:
            m2 += x ** 2; m4 += x ** 4
        assert torch.equal(m2, st['m2']) and torch.equal(m4, st['m4']), mid
        out[mid] = dict(hist=net.hist, bitwise=True, mean_m2=float(m2.mean() / nrec))
    return out


def t_step_i9():
    from h2hlib.kernels import load_p2_emu  # noqa: E402
    p = dict(name='tst', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=2, burn=20)
    path = F.res(cfg['calib']['nets']['emu_s1']['net']); out = {}
    cases = [('FieldEmu_vs_FEmu', lambda: load_p2_emu(path), lambda: _net('i9_emu_s1')), ('FEmu_h1', lambda: _net('rf7_ar2_h1_r1_s3'), None),
             ('FEmu_h2', lambda: _net('rf5_ar4_h2_nllm_s4'), None)]
    if not have_factorial():          # the calibration emulator is released, the factorial checkpoints are not
        print('SKIP step_i9/FEmu_h1, FEmu_h2: factorial checkpoints and job records not released', flush=True); cases = cases[:1]
    for name, k_i9, k_own in cases:
        k_i9 = k_i9(); k_own = k_own() if k_own else k_i9
        a = F.proto.run_protocol('emu', k_i9, 16, p, 12, p['burn'], 'tag'); b = F.rollout(k_own, 16, p, 12, ('protocol', 'tag', 'tst', 16))
        assert all(np.array_equal(a[q], b[q]) for q in ('t', 'T', 'm', 'ec')), name
        out[name] = 'bitwise'
    return out


def t_resume():
    net = _net('rf3_ar4_h2_nllm_r1_s5' if have_factorial() else 'i9_emu_s1')   # hist 2 factorial model, else the released emulator
    p = dict(name='tst', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=2, burn=20)
    ck = SCR / 'resume_ck.pt'
    if ck.exists():
        ck.unlink()
    full = F.rollout(net, 16, p, 12, ('resume',))
    try:
        F.rollout(net, 16, p, 12, ('resume',), ckpt=ck, stop_after=37); raise AssertionError('no interrupt')
    except F.Interrupted:
        pass
    assert ck.exists(); res = F.rollout(net, 16, p, 12, ('resume',), ckpt=ck)
    assert all(np.array_equal(full[q], res[q]) for q in ('m', 'ec')); ck.unlink()
    return 'bitwise'


def t_claims():
    """Claim rules on the NAS (OUT under the factorial_drive folder is on the NAS; this test uses a scratch dir under
    SCR, so it checks the logic, and nas_now on the NAS separately)."""
    out = SCR / 'claims_out'; subprocess.run(['rm', '-rf', str(out)], check=True); (out / 'jobs').mkdir(parents=True)
    j = dict(id='jobX'); d = F.claim(out, j, 'A', 1800); assert d is not None
    assert F.claim(out, j, 'B', 1800) is None                                       # live owner (this process)
    F._put_json(d / 'owner.json', dict(host=F.HOST, pid=2 ** 22 + 12345, token='A', t=0)); assert F.claim(out, j, 'B', 1800) is not None
    d = out / 'jobs' / 'jobX'; F._put_json(d / 'owner.json', dict(host='otherhost', pid=1, token='B', t=0))
    assert F.claim(out, j, 'C', 1800) is None                                       # foreign, fresh
    old = F.nas_now(out) - 4000
    for f in [*d.iterdir(), d]:
        os.utime(f, (old, old))
    assert F.claim(out, j, 'C', 1800) is not None                                   # foreign, stale
    (d / 'released.C').write_text('x'); assert F.claim(out, j, 'D', 1800) is not None   # released
    nas = F.HERE / 'OUT_bench'; fresh = not (nas / 'jobs').exists(); (nas / 'jobs').mkdir(parents=True, exist_ok=True)
    skew = F.nas_now(nas) - time.time()
    if fresh:
        (nas / 'jobs').rmdir()
    return dict(rules='ok', nas_clock_minus_host_s=round(skew, 1))


def t_smoke():
    if not torch.cuda.is_available():
        raise Skip('needs a CUDA GPU')
    _need_factorial()
    out = SCR / 'smoke_out'
    if out.exists():
        subprocess.run(['rm', '-rf', str(out)], check=True)
    out.mkdir(parents=True)
    ids = ['rf3_ar1_h1_nll_s1__hyst_L128', 'rf3_ar1_h2_nllm_r1_s2__hyst_L128', 'i9_emu_s1__hyst_L128', 'rf7_ar2_h1_r1_s1__hystslow_L128',
           'rf5_ar4_h1_nllm_s3__P1600_L256', 'rf5_ar4_h1_nllm_r1_s3__P1600_L256']
    c = {k: v for k, v in cfg.items() if k != '_path'}; c.update(chains=12, only_jobs=ids, global_ledger=str(out / 'GLOBAL_LEDGER.txt'), nboot=200,
                                                                n_halfsplit=20, score_procs=4)
    c['jobs'] = dict(c['jobs'], ckpt_every_s=30); cp = out / 'cfg_smoke.json'; cp.write_text(json.dumps(c, indent=1))
    sc = F.load_cfg(cp); assert len(F.jobs(sc)) == 6 and {j['group'] for j in F.jobs(sc)} == {'tier1', 'tier2_big'}
    sc['groups'] = ['tier1', 'tier2_big']; c['groups'] = sc['groups']; cp.write_text(json.dumps(c, indent=1)); sc = F.load_cfg(cp)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    try:
        F.stage_lock(sc, out, 'tier1'); raise AssertionError('lock with missing predictions')
    except RuntimeError as e:
        assert 'missing' in str(e)
    t0 = time.time()
    r = subprocess.run([PY, '-B', str(F.HERE / 'fdrive.py'), 'worker', '--cfg', str(cp), '--out', str(out)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    wall = time.time() - t0; S = {}
    for g in sc['groups']:
        F.stage_lock(sc, out, g); v = F.verify_lock(sc, out, g); assert v['ok'], v; S[g] = F.stage_score(sc, out, g)
        try:
            F.stage_lock(sc, out, g); raise AssertionError('second lock')
        except RuntimeError as e:
            assert 'exists' in str(e)
    bad = out / 'pred' / 'extra.npz'; bad.write_bytes(b'x'); assert not any(F.verify_lock(sc, out, g)['ok'] for g in sc['groups']); bad.unlink()
    assert all(F.verify_lock(sc, out, g)['ok'] for g in sc['groups'])
    c2 = dict(c, nboot=201); cp2 = out / 'cfg_changed.json'; cp2.write_text(json.dumps(c2, indent=1)); sc2 = F.load_cfg(cp2)
    lk = json.loads((out / 'LOCK_tier1.json').read_text()); assert sc2['_path'] not in lk['code']
    assert all(str(F.res(r)) in lk['code'] for r in F.ext_cfgs(sc)) and lk['effective'] == F.effective(sc)       # r2
    assert all(json.loads((out / 'score' / f'{k}.json').read_text())['runs'][j['model']['id']]['meta_check'] == 'full' for j in F.jobs(sc) for k in [j['key']])
    _warns(lambda: F.verify_lock(sc2, out, 'tier1'), 'is not the locked config')     # a different cfg file: a warning (configs are not pinned)
    s = dict(groups={k: v for g in S.values() for k, v in g['keys'].items()})
    tab = (out / 'score' / 'table.tsv').read_text().splitlines()
    secs = {d.stem: json.loads(d.read_text())['seconds'] for d in (out / 'done').glob('*.json')}
    return dict(worker_wall_s=wall, job_seconds=secs, table_rows=len(tab) - 1, groups={k: dict(n=v['n_runs'], n_stationary=v['n_stationary'])
                                                                                       for k, v in s['groups'].items()},
                calibration_12_chains=s['groups']['hyst_L128']['calibration'])


def _raises(fn, text, exc=(RuntimeError, SystemExit)):
    try:
        fn()
    except exc as e:
        assert text in str(e), (text, str(e)[:300]); return True
    raise AssertionError(f'no refusal ({text})')


class _patched_bytes:
    """In-memory change of one file's content (no file is touched): Path.read_bytes / read_text of `path` return `data`."""

    def __init__(s, path, data):
        s.path, s.data = str(path), data

    def __enter__(s):
        s.rb, s.rt = Path.read_bytes, Path.read_text; me = s
        Path.read_bytes = lambda self: me.data if str(self) == me.path else me.rb(self)
        Path.read_text = lambda self, *a, **k: me.data.decode() if str(self) == me.path else me.rt(self, *a, **k)
        F._PIN.clear()

    def __exit__(s, *a):
        Path.read_bytes, Path.read_text = s.rb, s.rt; F._PIN.clear()


def t_freeze():
    out = {}; P0 = F.protocols(cfg)
    # (1) Audit F06 reproduction: N9 P1600 window_start 10 -> 11 and the I9 periodic block, in memory. Configuration hashes
    # are not pinned in the released code: the change gives a warning and the changed content is what the process uses
    n9p, i9p = F.res(cfg['n9_cfg']), F.res(cfg['i9_cfg'])
    c = json.loads(n9p.read_text()); [r.update(window_start=11) for r in c['periods'] if r['P'] == 1600]
    with _patched_bytes(n9p, json.dumps(c).encode()):
        P1 = _warns(lambda: F.protocols(cfg), 'differs from the pin'); assert P1['P1600']['window_start'] == 11
        F._PIN.clear(); assert _warns(lambda: F.effective(cfg), 'differs from the pin')['windows']['P1600'] == [11, 19]
    c = json.loads(i9p.read_text()); c['periodic']['delta_cycle'] = 0.5
    with _patched_bytes(i9p, json.dumps(c).encode()):
        assert _warns(lambda: F.periodic_cfg(cfg), 'differs from the pin')['delta_cycle'] == 0.5
    assert F.protocols(cfg) == P0 and F.window(P0['P1600']) == list(range(10, 20))
    # the content read first is cached: a later change of the file cannot change what the process uses
    F._PIN.clear(); F.protocols(cfg)
    with _patched_bytes(n9p, b'{}') as _:
        pass
    F.protocols(cfg); rb = Path.read_bytes; Path.read_bytes = lambda self: (_ for _ in ()).throw(AssertionError('re-read')) if str(self) == str(n9p) else rb(self)
    try:
        assert F.protocols(cfg) == P0
    finally:
        Path.read_bytes = rb
    # (2) an external input without a pin is refused; a pin that does not match a redirected copy gives a warning
    SCR.mkdir(parents=True, exist_ok=True); alt = SCR / 'n9_cfg_alt.json'; alt.write_text(json.dumps(json.loads(n9p.read_text())))
    c2 = dict(cfg, n9_cfg=str(alt)); _raises(lambda: F.protocols(c2), 'without a sha256 pin')
    c3 = dict(c2, pinned_inputs=dict(cfg['pinned_inputs'], **{str(alt): '0' * 64})); assert _warns(lambda: F.protocols(c3), 'differs from the pin') == P0
    c4 = {k: v for k, v in cfg.items() if k != 'pinned_inputs'}; _raises(lambda: F.models(c4), 'without a sha256 pin')
    # (3) the lists
    cf = set(F.code_files(cfg)); fl = F.freeze_list(cfg)
    for r in F.ext_cfgs(cfg):
        assert str(F.res(r)) in cf and fl[os.path.relpath(F.res(r), F.REPO)] == F.sha256(F.res(r))
    for need in ('studies/protocol/MAIN_OUT/cfg_effective.json', 'studies/driven_xi_long/cfg.json', 'studies/factorial/configs/full.json',
                 'studies/protocol/proto.py', 'studies/headtohead/h2h.py', 'studies/inhomog/inh.py', 'studies/pilot2/p2.py',
                 'studies/factorial/fcore.py', 'studies/factorial/evaluate.py', 'studies/factorial/train.py', 'studies/factorial/analysis.py',
                 'studies/factorial/r1.py', 'studies/headtohead/h2hlib/sim.py', 'studies/headtohead/h2hlib/kernels.py',
                 'studies/factorial_drive/fdrive.py', 'studies/factorial_drive/cfg.json'):
        assert need in fl, need
    assert F.loaded_repo_files() <= cf and all(Path(x).is_file() for x in cf)
    ef = F.effective(cfg); assert ef['windows'] == dict(hyst=[8, 23], hystslow=[5, 15], P1600=[10, 19], P6400=[6, 11]) and ef['periodic']['delta_cycle'] == 0.05
    assert ef['protocols']['P1600']['window_start'] == 10 and set(ef['inputs']) == set(F.ext_cfgs(cfg))
    assert ef['inputs'] == {r: F.sha256(F.res(r)) for r in F.ext_cfgs(cfg)}                    # the hashes of the content used
    # (4) freeze_problems: code / config manifest differences are warnings; data problems (inventory digest) are returned
    mf = SCR / 'manifest_test.json'; mf.write_text(json.dumps(dict(files=fl))); base = F.freeze_problems(cfg, mf)
    if have_factorial():
        assert base == [], base
        bad_inv = dict(cfg, factorial=dict(cfg['factorial'], inventory_sha256='0' * 64))
        assert F.freeze_problems(bad_inv, mf) == ['factorial checkpoint inventory (done records) differs from cfg factorial.inventory_sha256']
        assert F.inventory_digest(cfg) == cfg['factorial']['inventory_sha256']
    else:
        print('SKIP freeze/inventory digest: factorial checkpoints and job records not released', flush=True)
        assert len(base) == 1 and base[0].startswith('external input'), base            # the missing done records only
    assert _warns(lambda: F.freeze_problems(cfg, SCR / 'no_such_manifest.json'), 'no_such_manifest.json missing') == base
    for drop in ('studies/protocol/MAIN_OUT/cfg_effective.json', 'studies/driven_xi_long/cfg.json', 'studies/headtohead/h2hlib/sim.py',
                 'studies/pilot2/p2.py', 'studies/factorial/fcore.py'):
        mf.write_text(json.dumps(dict(files={k: v for k, v in fl.items() if k != drop})))
        assert _warns(lambda: F.freeze_problems(cfg, mf), f'not in the manifest: {drop}') == base, drop
    for chg in ('studies/protocol/proto.py', 'studies/driven_xi_long/cfg.json'):
        mf.write_text(json.dumps(dict(files=dict(fl, **{chg: '0' * 64})))); assert _warns(lambda: F.freeze_problems(cfg, mf), f'differs from the manifest: {chg}') == base
    mf.write_text(json.dumps(dict(files=fl)))
    with _patched_bytes(n9p, b'{"periods": []}'):
        assert any(x.startswith('external input') for x in F.freeze_problems(cfg, mf))
    return dict(required_files=len(fl))


def t_deps():
    """Clean process on CPU: load a factorial model and a calibration emulator, roll both out, score (Rep, errs,
    periodic_test, half_split, bootstrap): every repository module then loaded must be declared (OWN + LIBS)."""
    code = r"""
import json, sys, numpy as np
sys.path.insert(0, %r)
import fdrive as F
cfg = F.load_cfg(); M = F.models(cfg); p = dict(name='tst', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=6, rec_every=2, burn=10, window_start=2)
R = []
for m in ((M[0], M[-1]) if (F.res(cfg['factorial']['store']) / 'done').is_dir() else (M[-2], M[-1])):   # factorial + calibration, else two calibration emulators
    net, _ = F.load_model(cfg, m); R.append(F.rollout(net, 16, p, 12, ('deps', m['id'])))
c = dict(cfg, nboot=20, n_halfsplit=4); a, b = (F.Rep(d, p, F.weights(F.rng(c, 'x', i), 12, 20)) for i, d in enumerate(R))
F.summarize(F.errs(a, b), F.errs(a, b, boot=True)); F.half_split(c, R[0], p, 'k')
F.periodic_test(R[0]['t'], R[0]['T'], R[0]['m'], R[0]['ec'], p, F.window(p), F.periodic_cfg(cfg), F.rng(c, 'stat'))
F.effective(cfg); F.jobs(cfg)
decl = {str(x.resolve()) for x in F.OWN + F.LIBS}; L = F.loaded_repo_files()
print('RESULT ' + json.dumps(dict(loaded=len(L), undeclared=sorted(L - decl), declared_not_loaded=sorted(x for x in decl - L if x.endswith('.py')))))
""" % str(F.HERE)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')
    r = subprocess.run([PY, '-B', '-c', code], env=env, capture_output=True, text=True, cwd=str(SCR)); assert r.returncode == 0, r.stderr[-3000:]
    o = json.loads(next(x for x in r.stdout.splitlines() if x.startswith('RESULT '))[7:])
    assert o['undeclared'] == [], o['undeclared']
    assert [Path(x).name for x in o['declared_not_loaded']] == ['tests.py'], o['declared_not_loaded']      # no stale entry in LIBS
    return dict(loaded_repo_modules=o['loaded'])


def t_meta():
    P = F.protocols(cfg); p = P['P1600']; exp = dict(job='a__P1600_L128', L=128, chains=4, net_sha256='ab', rng_label="('factorial_drive', 'a', 'P1600', 128)")
    mk = lambda **kw: dict(m=np.zeros((3, kw.pop('B', 4))), meta=np.array(json.dumps(dict(dict(job=exp['job'], L=128, chains=4, net_sha256='ab', rng_label=exp['rng_label'],
                                                                                              protocol=p), **kw), sort_keys=True)))
    assert F.meta_problems(mk(), p, exp) == ([], 'full')
    for kw, word in ((dict(protocol=dict(p, window_start=11)), 'protocol'), (dict(protocol=dict(p, burn=2000)), 'protocol'), (dict(protocol=dict(p, n_periods=21)), 'protocol'),
                     (dict(L=256), 'L:'), (dict(chains=1320), 'chains'), (dict(net_sha256='cd'), 'net_sha256'), (dict(rng_label='x'), 'rng_label'),
                     (dict(job='b'), 'job'), (dict(B=5), 'chains in the file')):
        bad, lev = F.meta_problems(mk(**kw), p, exp); assert len(bad) == 1 and word in bad[0], (kw, bad)
    assert F.meta_problems(mk(), dict(p, window_start=11), exp)[0]            # scoring window changed after the prediction
    assert F.meta_problems(dict(m=np.zeros((3, 4))), p, exp) == (['no meta in an own prediction'], 'none')
    assert F.meta_problems(dict(m=np.zeros((3, 4))), p) == ([], 'none')
    # source-study files: N9 prediction and truth carry the protocol; I9 files carry no meta (t/T compared in the scorer)
    out = {}
    if not F.res('../driven_xi_long/OUT/pred/emu_s1_P1600_L128.npz').exists():
        print('SKIP meta/source-study files: raw arrays not released', flush=True); return dict(source_files='not released')
    for rel, pn in (('../driven_xi_long/OUT/pred/emu_s1_P1600_L128.npz', 'P1600'), (cfg['references']['P1600_L128']['file'], 'P1600'),
                    (cfg['references']['P6400_L128']['file'], 'P6400'), (cfg['references']['P1600_L256']['file'], 'P1600'),
                    ('../protocol/MAIN_OUT/pred/emu_hyst_L128.npz', 'hyst'), (cfg['references']['hyst_L128']['file'], 'hyst')):
        z = np.load(F.res(rel)); d = {k: z[k] for k in ('m', 'meta') if k in z.files}; bad, lev = F.meta_problems(d, P[pn])
        assert bad == [] and lev == ('protocol' if pn.startswith('P') else 'none'), (rel, bad, lev); out[Path(rel).name] = lev
        if lev == 'protocol':
            assert F.meta_problems(d, dict(P[pn], window_start=P[pn]['window_start'] + 1))[0]
    return out


def t_cpu_pipeline():
    """One tier-1 job (12 chains) through publish -> lock -> verify -> score on CPU, then the r2 refusals."""
    _need_factorial(); _need_files(cfg['references']['hyst_L128']['file'])
    out = SCR / 'cpu_pipeline_out'
    if out.exists():
        subprocess.run(['rm', '-rf', str(out)], check=True)
    out.mkdir(parents=True); jid = 'rf3_ar1_h1_nll_s1__hyst_L128'
    c = {k: v for k, v in cfg.items() if k != '_path'}
    c.update(chains=12, only_jobs=[jid], global_ledger=str(out / 'GLOBAL_LEDGER.txt'), nboot=100, n_halfsplit=10, score_procs=2, groups=['tier1'])
    cp = out / 'cfg_cpu.json'; cp.write_text(json.dumps(c, indent=1)); sc = F.load_cfg(cp); assert [j['id'] for j in F.jobs(sc)] == [jid]
    # the prediction: a full rollout takes hours on CPU, so the record arrays are the first 12 chains of the hyst reference
    # (same t/T and shapes as a real prediction), stored with the meta run_job writes (job_meta) through publish()
    j = F.jobs(sc)[0]; z = np.load(F.res(cfg['references']['hyst_L128']['file'])); p = F.protocols(sc)['hyst']
    arrs = dict(meta=F.job_meta(sc, j, p, F.sha256(F.net_path(sc, j['model']))), t=z['t'], T=z['T'], m=z['m'][:, :12], ec=z['ec'][:, :12])
    F.publish(out, j, arrs, dict(seconds=0., host=F.HOST, gpu='', device='cpu (synthetic record for the test)'))
    F.stage_lock(sc, out, 'tier1'); L = json.loads((out / 'LOCK_tier1.json').read_text()); v = F.verify_lock(sc, out, 'tier1'); assert v['ok'], v
    for r in F.ext_cfgs(sc):
        assert L['code'][str(F.res(r))] == F.sha256(F.res(r))
    assert L['effective'] == F.effective(sc) and L['effective']['windows']['hyst'] == [8, 23] and set(F.code_files(sc)) <= set(L['code'])
    S = F.stage_score(sc, out, 'tier1'); g = json.loads((out / 'score' / 'hyst_L128.json').read_text())
    run = g['runs']['rf3_ar1_h1_nll_s1']; assert run['meta_check'] == 'full' and g['periodic'] == F.periodic_cfg(sc) and g['window'] == list(range(8, 24))
    # (a) scoring window changed after the lock (as Audit F06, but past the pin: protocols() itself is replaced)
    keepP, keepC, keepV = F.protocols, F.periodic_cfg, F.verify_lock
    try:
        F.protocols = lambda cf: {n: (dict(p, window_start=9) if n == 'hyst' else p) for n, p in keepP(cf).items()}
        v2 = F.verify_lock(sc, out, 'tier1'); assert not v2['ok'] and any('resolved protocols' in x for x in v2['problems']), v2
        _raises(lambda: F.stage_score(sc, out, 'tier1'), 'lock does not verify')
        F.verify_lock = lambda *a: dict(ok=True, problems=[], lock_sha256='x', group='tier1')        # first gate removed on purpose
        _raises(lambda: F.stage_score(sc, out, 'tier1'), 'prediction meta does not match the scoring configuration', exc=Exception)   # second gate
        F.protocols, F.verify_lock = keepP, keepV
        F.periodic_cfg = lambda cf: dict(keepC(cf), delta_cycle=0.5)
        v3 = F.verify_lock(sc, out, 'tier1'); assert not v3['ok'] and any('resolved protocols' in x for x in v3['problems'])
    finally:
        F.protocols, F.periodic_cfg, F.verify_lock = keepP, keepC, keepV
    # (b) external cfg content changed after the lock (in memory): a warning (configuration hashes are not pinned), and
    # verify_lock refuses because the resolved settings differ from the locked ones
    n9p = F.res(cfg['n9_cfg']); cc = json.loads(n9p.read_text()); cc['periods'][0]['window_start'] += 1
    with _patched_bytes(n9p, json.dumps(cc).encode()):
        v4 = _warns(lambda: F.verify_lock(sc, out, 'tier1'), 'differs from the pin'); assert not v4['ok'] and any('resolved protocols' in x for x in v4['problems']), v4
    # (c) a repository module loaded now but absent from the LOCK code list: a warning (code is not pinned)
    keepL = F.loaded_repo_files
    try:
        extra_mod = next(str(p) for p in sorted((F.NEXT / 'why_spatial').glob('*.py')) + sorted((F.NEXT / 'driven_xi').glob('*.py')) if str(p) not in L['code'])
        F.loaded_repo_files = lambda: keepL() | {extra_mod}         # a module that was not loaded when the LOCK was written
        v5 = _warns(lambda: F.verify_lock(sc, out, 'tier1'), 'not in the LOCK code list'); assert v5['ok'], v5
    finally:
        F.loaded_repo_files = keepL
    # everything restored: the lock verifies again
    assert F.verify_lock(sc, out, 'tier1')['ok']
    # (d) a prediction file whose meta names another window is refused even if lock and settings agree
    bad = dict(arrs, meta=F.job_meta(sc, j, dict(p, window_start=9), F.sha256(F.net_path(sc, j['model']))))
    assert F.meta_problems(bad, p, dict(job=j['id'], L=128, chains=12, net_sha256=F.sha256(F.net_path(sc, j['model'])), rng_label=repr(F.rng_label(sc, j))))[0]
    return dict(n_code_files_locked=len(L['code']), stationary=run['stationary'], r=run['metrics']['r']['point'])


TESTS = dict(inventory=t_inventory, schedule=t_schedule, metrics=t_metrics, n9=t_n9, step_eval=t_step_eval, step_i9=t_step_i9, resume=t_resume, claims=t_claims,
             freeze=t_freeze, deps=t_deps, meta=t_meta, cpu_pipeline=t_cpu_pipeline, smoke=t_smoke)

if __name__ == '__main__':
    argv = sys.argv[1:]; skip = {argv.index('--scratch') + 1} if '--scratch' in argv else set()
    names = [a for i, a in enumerate(argv) if not a.startswith('--') and i not in skip] or list(TESTS)
    SCR.mkdir(parents=True, exist_ok=True); ok = True
    for n in names:
        t0 = time.time()
        try:
            r = TESTS[n](); print(f'PASS {n} ({time.time() - t0:.0f}s): {json.dumps(r, default=str)[:3000]}', flush=True)
        except Skip as e:
            print(f'SKIP {n}: {e}', flush=True)
        except Exception as e:
            ok = False; import traceback; traceback.print_exc(); print(f'FAIL {n}: {e!r}', flush=True)
    print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
