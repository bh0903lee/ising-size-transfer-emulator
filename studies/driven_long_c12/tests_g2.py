"""G2 CPU tests (no GPU, nothing written outside this folder).  python -B tests_g2.py 2>&1 | tee tests_g2_cpu.log
1. make_cfgs.py --check: the (provisional) configs equal the generation from N9 cfg.json + models.json; while
   models.json is provisional no cfg_c*.json exists in this folder (only SCRATCH_plan/cfg_c*.provisional.json).
2. run_g2.sh refuses the provisional checkpoint set (before any tmux / dxi call).
3. dxi.py plan is RE-RUN here on the configs (r4: contracts 1, 2) into fresh scratch folders: 36 jobs each, exit 0.
4. sk_c012.py on the N9 output under the name N9 reproduces every N9 row of driven_xi_long/SK_OUT/sk_long.json (same
   structure; values to 1e-12 relative, the BLAS thread count changes the last digits);
   sk_long.py and driven_xi_long/ unchanged.
5. eligibility.py (driven_addons, unchanged) called with the explicit arguments of post_g2.sh (minus --recheck, for
   time) on the N9 output into a scratch dest: its class counts equal those of the registered N9 run.
6. freeze_g2.py --check on a synthetic repository (transitive nested entries, unlisted closure files, eligibility);
   6e (2026-12-05) absolute NAS paths in nested manifests are checked under a repository copy's root.
7. make_cfgs.py --check is read-only (a stale production cfg is reported, nothing changes).
8. the traced closure covers the lazy model imports, checkpoints and contracts.
r4 (Audit final audit 12-05, PLAN.md 16): 2 final-but-unfrozen launcher refused at the freeze check (and nodeB GPU 5);
2c (nodeC production, user decision 2026-12-05) host / GPU 4-7 / GPUS2 / mirror guard of run_g2.sh;
9 models.json final = C4r5 nets of contracts 1, 2 (sha = file = N12 cfg), each loads through the frozen dxi.kernel_of;
10 evidence for dropping contract 0 (N9 = same nets, same design); 11 card pinning with a faked nvidia-smi (dead index
3): UUID workers, busy check by index; 12 watcher: quarantine, raw m/ec alarm -> STOP, budget report only;
13 post_g2.sh finite check order and the budget wording.
Audit code re-audit 12-05: 11d-11f the wcmd loop EXECUTED with a fake nvidia-smi / python: a busy query with rc 255 and
empty stdout starts no worker (R04), the worker gets H2H_DEVICE=cuda over an inherited cpu (R02), rc 6 stops the loop;
14 quarantine before EVERY claim (R03): the counterexample (quarantine written while job 1 runs -> the same dxi worker
took job 2) now stops after job 1, also when only the fail records exist (written synchronously); exit 6 from the
wrapper; no CUDA with H2H_DEVICE=cuda -> rc 3 before a claim (R02); 15 the six provenance manifests of contracts 1, 2 are
required by the freeze and a changed / unlisted manifest is refused (R05).
Scratch outputs are removed at the end. Tests that need unreleased files (models.json, the launch scripts, PLAN.md, raw N9
arrays) print SKIP with the reason and are not failures."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; NEXT = H.parent; SK = NEXT / 'driven_xi_long'; PY = sys.executable
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
tree = lambda d: {str(p.relative_to(d)): p.stat().st_mtime_ns for p in Path(d).rglob('*') if p.is_file()}
ok = True
def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  {info}' if info else ''), flush=True)
print('tests_g2', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()))
def skip(name, reason):
    print(f'SKIP {name}: {reason}', flush=True)
# released subset: models.json (launch model list), run_g2.sh / post_g2.sh / g2_launch_lib.sh (launch scripts), PLAN.md and the
# raw N9 arrays are not released; the tests that need them are skipped with the reason
MODELS, RUN, LIB = (H / 'models.json').exists(), (H / 'run_g2.sh').exists(), (H / 'g2_launch_lib.sh').exists()
RAWN9 = (SK / 'OUT' / 'pred').is_dir() and (SK / 'OUT' / 'truth').is_dir()
if MODELS:
    final = json.loads((H / 'models.json').read_text())['final'] is True
    r = subprocess.run([PY, '-B', str(H / 'make_cfgs.py'), '--check'], capture_output=True, text=True); check('1a configs = make_cfgs.py output', r.returncode == 0, r.stdout.strip())
    KS = sorted(json.loads((H / 'models.json').read_text())['contracts'], key=int)   # r4: ['1', '2']
else:   # the released final configurations cfg_c1/c2.json
    skip('1a configs = make_cfgs.py output', 'launch model list models.json not released'); final = True; KS = ['1', '2']
cfgs = [H / f'cfg_c{k}.json' for k in KS] if final else [H / 'SCRATCH_plan' / f'cfg_c{k}.provisional.json' for k in KS]
check('1b provisional: configs only in SCRATCH_plan; final: cfg_c1/c2 here and no cfg_c0.json', (not final and not any((H / f'cfg_c{k}.json').exists() for k in (0, 1, 2)))
      or (final and all(c.exists() for c in cfgs) and not (H / 'cfg_c0.json').exists()))
if RUN:
    if not final:
        r = subprocess.run(['bash', str(H / 'run_g2.sh')], capture_output=True, text=True)
        check('2 run_g2.sh refuses the provisional set', r.returncode != 0 and ('provisional' in r.stdout or 'run on nodeA' in r.stdout), (r.stdout + r.stderr).strip()[-200:])
    else:   # r4: final but not frozen -> refused at freeze_g2.py --check, before any tmux / dxi / nvidia-smi call
        assert not (H / 'FREEZE_MANIFEST.json').exists(), 'test 2 assumes the unfrozen build'
        r = subprocess.run(['bash', str(H / 'run_g2.sh')], capture_output=True, text=True)
        check('2 run_g2.sh (final, unfrozen) refuses at the freeze check; no OUT_c* created', r.returncode != 0 and 'freeze does not verify' in r.stdout and not any(H.glob('OUT_c*')), (r.stdout + r.stderr).strip()[-200:])
        r = subprocess.run(['bash', str(H / 'run_g2.sh')], capture_output=True, text=True, env=dict(__import__('os').environ, GPUS2='0 5'))
        check('2b run_g2.sh refuses nodeB GPU 5', r.returncode != 0 and 'GPU 5 of nodeB is excluded' in r.stdout)
    # 2c (user decision 2026-12-05: production device = nodeC GPUs 4-7, repository mirror /home/user/mirror). The launcher text in a
    # stand-in repository (fake python: the final / make_cfgs / freeze checks answer 0; fake hostname and tmux first in PATH):
    # nodeA refused; nodeC with GPUS1 outside 4-7 refused; GPUS2 (nodeB) refused; nodeC with the default GPUS1 (4 5 6 7)
    # from a copy that is not /home/user/mirror refused (the root is the script's own location; no NAS path). Nothing started.
    import os, re
    hg = H / 'SCRATCH_hostguard'; shutil.rmtree(hg, ignore_errors=True); hd = hg / 'p3' / 'studies' / 'driven_long_c12'; hd.mkdir(parents=True); hb = hg / 'bin'; hb.mkdir()
    rs0 = (H / 'run_g2.sh').read_text(); (hd / 'run_g2.sh').write_text(re.sub(r'^PY=.*$', f'PY={hb}/fakepy', rs0, count=1, flags=re.M))
    (hb / 'fakepy').write_text(f'#!/usr/bin/env bash\necho "py $*" >> {hg}/calls.log\nexit 0\n'); (hb / 'hostname').write_text('#!/usr/bin/env bash\necho "$FAKE_HOST"\n')
    (hb / 'tmux').write_text(f'#!/usr/bin/env bash\necho "tmux $*" >> {hg}/calls.log\nexit 1\n')
    for f in ('fakepy', 'hostname', 'tmux'):
        (hb / f).chmod(0o755)
    res = []
    for host, extra, msg in (('nodeA', {}, 'refusing: run on nodeC'), ('nodeC', dict(GPUS1='3 4'), 'GPUs 4-7 only (got 3)'), ('nodeC', dict(GPUS1='4 0'), 'GPUs 4-7 only (got 0)'),
                             ('nodeC', dict(GPUS2='1'), 'GPUS2 (nodeB) is not used'), ('nodeC', {}, f'mirror /home/user/mirror (this copy: {(hg / "p3").resolve()})')):
        env = {k: v for k, v in os.environ.items() if k not in ('GPUS1', 'GPUS2')}; env.update(PATH=f"{hb}:{os.environ['PATH']}", FAKE_HOST=host, **extra)
        r = subprocess.run(['bash', str(hd / 'run_g2.sh')], capture_output=True, text=True, env=env, timeout=60); res.append((host, extra, r.returncode, msg in r.stdout, r.stdout.strip()[-120:]))
    calls = (hg / 'calls.log').read_text()
    check('2c nodeC guard: nodeA / GPUs outside 4-7 / GPUS2 refused; default GPUS1 4-7 reaches the mirror check (copy != /home/user/mirror refused); no NAS path; freeze check first; no tmux, no OUT_c*',
          all(rc == 1 and hit for _, _, rc, hit, _ in res) and '/nas' not in rs0 and 'GPUS1="${GPUS1-4 5 6 7}"' in rs0 and calls.count('freeze_g2.py --check') == 4
          and 'tmux' not in calls and not any(hd.glob('OUT_c*')), str([(h, e, rc, hit) for h, e, rc, hit, _ in res]))
    shutil.rmtree(hg, ignore_errors=True)
else:
    skip('2, 2b, 2c run_g2.sh guards', 'launch script not released')
before_dxi = tree(NEXT / 'driven_xi' / 'OUT') if (NEXT / 'driven_xi' / 'OUT').exists() else {}
new_plan = not (H / 'SCRATCH_plan').exists(); (H / 'SCRATCH_plan').mkdir(exist_ok=True)
for k, c in zip(KS, cfgs):
    o = H / 'SCRATCH_dry' / f'c{k}'; shutil.rmtree(o, ignore_errors=True); o.mkdir(parents=True)
    r = subprocess.run([PY, '-B', 'dxi.py', 'plan', '--cfg', str(c), '--out', str(o)], capture_output=True, text=True, cwd=str(NEXT / 'driven_xi'),
                       env=dict(__import__('os').environ, CUDA_VISIBLE_DEVICES=''))
    lines = r.stdout.strip().splitlines()
    check(f'3 dxi plan c{k}', r.returncode == 0 and len(lines) == 37 and lines[-1].startswith('dropped:'), f'{len(lines) - 1} jobs ' + r.stderr[-200:])
    (H / 'SCRATCH_plan' / f'plan_c{k}.txt').write_text(r.stdout)
shutil.rmtree(H / 'SCRATCH_dry', ignore_errors=True)
if RAWN9:
    before = tree(SK); s0 = sha(SK / 'sk_long.py'); od = H / 'SCRATCH_sk'; shutil.rmtree(od, ignore_errors=True)
    t0 = time.time(); r = subprocess.run([PY, '-B', str(H / 'sk_c012.py'), '--map', f'N9={SK / "OUT"}', '--out', str(od)], capture_output=True, text=True)
    check('4a wrapper ran', r.returncode == 0, f'{time.time() - t0:.0f} s ' + r.stderr[-500:])
    if r.returncode == 0:
        new = json.loads((od / 'SK_OUT' / 'sk_long.json').read_text())['rows']; ref = [x for x in json.loads((SK / 'SK_OUT' / 'sk_long.json').read_text())['rows'] if x['study'] == 'N9']
        def close(x, y):   # BLAS reductions depend on the thread count: values agree to ~1e-15 relative, not bitwise
            if isinstance(x, float) and isinstance(y, float):
                return x == y or (x != x and y != y) or abs(x - y) <= 1e-12 * max(abs(x), abs(y))
            if isinstance(x, list) and isinstance(y, list):
                return len(x) == len(y) and all(close(u, v) for u, v in zip(x, y))
            if isinstance(x, dict) and isinstance(y, dict):
                return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
            return x == y
        check('4b N9 rows reproduced (identical structure, values to 1e-12 relative)', close(new, ref), f'{len(new)} rows vs {len(ref)}; exact: {new == ref}')
    check('4c sk_long.py and driven_xi_long/ unchanged', sha(SK / 'sk_long.py') == s0 and tree(SK) == before)
    shutil.rmtree(od, ignore_errors=True)
    de = H / 'SCRATCH_elig'; shutil.rmtree(de, ignore_errors=True)
    r = subprocess.run([PY, '-B', str(NEXT / 'driven_addons' / 'eligibility.py'), '--out', str(SK / 'OUT'), '--name', 'N9check', '--dest', str(de)],
                       capture_output=True, text=True, env=dict(__import__('os').environ, CUDA_VISIBLE_DEVICES=''))
    got = de / 'N9check' / 'OUT' / 'eligibility.json'; reg = NEXT / 'driven_addons' / 'out' / 'N9' / 'OUT' / 'eligibility.json'
    if r.returncode == 0 and got.exists() and reg.exists():
        a, b = json.loads(got.read_text()), json.loads(reg.read_text())
        check('5 eligibility with explicit arguments', a['analysis_class'] == b['analysis_class'] and a['status_change_counts'].keys() == b['status_change_counts'].keys(),
              json.dumps(a['status_change_counts']))
    else:
        check('5 eligibility with explicit arguments', False, (r.stdout + r.stderr)[-300:])
    shutil.rmtree(de, ignore_errors=True)
else:
    skip('4-5 sk_c012.py and eligibility on the N9 output', 'raw arrays not released (N9 output driven_xi_long/OUT)')
# 6. freeze checker (Audit r2-A G2-B01; the r2 inline checker accepted all of these): synthetic repository
sys.path.insert(0, str(H)); import freeze_g2 as F
root = H / 'SCRATCH_freeze'; shutil.rmtree(root, ignore_errors=True); here = root / 'studies' / 'driven_long_c12'; here.mkdir(parents=True)
dep = root / 'studies/headtohead/h2hlib/sim.py'; dep.parent.mkdir(parents=True); dep.write_text('ORIGINAL')
traced = ['studies/headtohead/h2hlib/sim.py', 'studies/pilot2/p2.py']; (root / traced[1]).parent.mkdir(parents=True); (root / traced[1]).write_text('p2')
for f in F.DIRECT:
    q = root / f; q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text(json.dumps({'files': {traced[0]: sha(dep)}}) if f.endswith('FREEZE_MANIFEST.json') else 'x')
(here / 'models.json').write_text(json.dumps({'final': True, 'contracts': {}}))
man = {f: sha(root / f) for f in F.DIRECT + traced}; (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
check('6a complete freeze verifies', F.check(root, here, traced) == [], str(F.check(root, here, traced)))
dep.write_text('CHANGED'); man[traced[0]] = sha(dep); (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
b6 = F.check(root, here, traced); check('6b changed dependency behind an unchanged nested manifest is rejected', any('listed in' in x for x in b6), str(b6))
dep.write_text('ORIGINAL'); man[traced[0]] = sha(dep)
m2 = {k: v for k, v in man.items() if 'eligibility' not in k}; (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': m2}))
b6 = F.check(root, here, traced); check('6c eligibility.py not listed -> rejected', any('not listed' in x and 'eligibility' in x for x in b6), str(b6))
(here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
b6 = F.check(root, here, traced + ['shared/scale/src/b1/quench.py']); check('6d closure file traced now but not listed -> rejected', any('quench.py' in x for x in b6), str(b6))
# 6e (nodeC mirror, 2026-12-05): a nested entry recorded as an absolute NAS path is checked as the same relative path under
# the copy's root (rule of pw_freeze_check.inner_entries); a changed or missing mapped file is still rejected; an absolute path
# outside the NAS repository is not mapped (missing); on the NAS itself (root = NAS_P3) the path is left as recorded
NAS_KEEP = F.NAS_P3; F.NAS_P3 = '/original/repository'   # the released code has no original root (NAS_P3 = '.'): a synthetic absolute one
nasdep = F.NAS_P3 + '/' + traced[0]; nm = root / 'studies/driven_xi/FREEZE_MANIFEST.json'
nm.write_text(json.dumps({'files': {nasdep: sha(dep)}})); man['studies/driven_xi/FREEZE_MANIFEST.json'] = sha(nm); (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
e1 = F.check(root, here, traced); dep.write_text('CHANGED'); e2 = F.check(root, here, traced); dep.write_text('ORIGINAL')
dep.rename(dep.with_suffix('.bak')); e3 = F.check(root, here, traced); dep.with_suffix('.bak').rename(dep)
nm.write_text(json.dumps({'files': {'/elsewhere/studies/headtohead/h2hlib/sim.py': sha(dep)}})); man['studies/driven_xi/FREEZE_MANIFEST.json'] = sha(nm); (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
e4 = F.check(root, here, traced)
check('6e copy: absolute NAS path in a nested manifest -> same relative path under the copy root (verifies); changed -> rejected; missing -> rejected; non-NAS absolute path not mapped; on the NAS root unchanged',
      e1 == [] and any('changed (listed in studies/driven_xi/FREEZE_MANIFEST.json)' in x for x in e2) and any('missing (listed in' in x for x in e3)
      and any('/elsewhere/' in x and 'missing' in x for x in e4) and F.nas_to_copy(nasdep, F.NAS_P3) == nasdep and F.nas_to_copy(nasdep, root) == str(root / traced[0])
      and F.nas_to_copy('studies/x.py', root) == 'studies/x.py', str([e1, e2, e3, e4]))
F.NAS_P3 = NAS_KEEP
shutil.rmtree(root, ignore_errors=True)
if MODELS:
    # 7. make_cfgs.py --check is read-only (Audit r2-A G2-m01)
    stale = H / 'cfg_c0.json'; created = not stale.exists()   # r4: in final mode a leftover cfg_c0.json is reported too
    if created:
        stale.write_text('{"stale": true}')
    before = tree(H); r = subprocess.run([PY, '-B', str(H / 'make_cfgs.py'), '--check'], capture_output=True, text=True); after = tree(H)
    check('7 --check reports a stale cfg_c0.json and changes nothing', r.returncode != 0 and ('exists while' in r.stdout or 'is not run' in r.stdout) and before == after and stale.exists(), r.stdout.strip()[-200:])
    if created:
        stale.unlink()
    # 8. the real closure trace covers the lazy model imports and the checkpoints
    req = F.required()
    check('8 traced closure includes p2.py, shared/main/src, checkpoints, contracts, eligibility, N9 cfg',
          all(any(x in f for f in req) for x in ('pilot2/p2.py', 'shared/main/src/sim.py', 'net_emu_s1.pt', 'contract.json', 'driven_addons/eligibility.py', 'driven_xi_long/cfg.json')), f'{len(req)} files')
else:
    skip('7-8 make_cfgs.py --check and traced closure', 'launch model list models.json not released')
# 9-13: Audit final audit 12-05 (PLAN.md 16)
if MODELS:
    import os
    M = json.loads((H / 'models.json').read_text()); DX = NEXT / 'driven_xi'
    okm = final and M['type'] == 'p2' and M['variant'] == 'C4r5' and set(M['contracts']) == {'1', '2'}; det = []
    for k, c in M['contracts'].items():
        n12 = json.loads((NEXT / 'driven_short_long' / f'cfg_c{k}.json').read_text())['kernels']
        okm &= c['contract'] == f'../headtohead/MAIN_OUT/s{k}/contract' and sha(DX / c['contract'] / 'contract.json') == c['contract_id'] and sorted(c['units']) == ['emu_s1', 'emu_s2', 'emu_s3']
        for u, e in c['units'].items():
            okm &= e['net'] == f'../headtohead/MAIN_OUT/s{k}/pred/net_{u}.pt' and sha(DX / e['net']) == e['sha256'] == n12[u]['sha256'] and n12[u]['type'] == 'p2' and n12[u]['variant'] == 'C4r5'
            det.append(e['sha256'][:8])
    check('9a models.json final: C4r5 (p2), contracts exactly 1 and 2, I5 head-to-head nets MAIN_OUT/s<k>/pred/net_emu_s1-3.pt, sha = file = N12 (frozen) cfg_c<k>', okm, ' '.join(det))
    tr = subprocess.run([PY, '-B', '-c', r'''
    import json, sys
    sys.path.insert(0, sys.argv[1]); import dxi
    for f in sys.argv[2:]:
        cfg = json.load(open(f))
        for n in sorted(cfg['kernels']):
            dxi._KERNELS.clear(); k, s = dxi.kernel_of(cfg, n); print(f.split('/')[-1], n, k.hist, s[:8])
    ''', str(DX)] + [str(x) for x in cfgs], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    check('9b every net loads through the FROZEN dxi.kernel_of (h2h.load_trained provenance: headline, contract id of cfg, hist 1)', tr.returncode == 0 and len(tr.stdout.split('\n')) >= 6,
          tr.stdout.strip().replace('\n', '; ') + tr.stderr[-300:])
    base = json.loads((SK / 'cfg.json').read_text())
    def flat(o, p=''):
        return {**{q: v for k_, x in o.items() for q, v in flat(x, f'{p}.{k_}').items()}} if isinstance(o, dict) else {p: o}
    fb = flat(base); dif = {k: sorted(q for q in set(fb) | set(flat(json.loads(c.read_text()))) if fb.get(q) != flat(json.loads(c.read_text())).get(q)) for k, c in zip(sorted(M['contracts'], key=int), cfgs)}
    n9net = {u: e['sha256'] for u, e in base['kernels'].items()}; h2h0 = {u: sha(DX / f'../headtohead/MAIN_OUT/s0/pred/net_{u}.pt') for u in n9net}
    check('10 (G2-02 evidence) N9 = contract 0 with the C4r5 nets of MAIN_OUT/s0; G2 cfgs differ from N9 only in name/rng_root/contract/kernels/notes/budget/plan; N9 DONE with lock + truth manifest',
          n9net == h2h0 and all(set(q.split('.')[1] for q in v) <= {'name', 'rng_root', 'contract', 'contract_id', 'kernels', 'kernels_note', 'stop_rule', 'plan'} for v in dif.values())
          and (SK / 'OUT' / 'DONE').exists() and (SK / 'OUT' / 'LOCK.json').exists() and (SK / 'OUT' / 'truth' / 'TRUTH_MANIFEST.json').exists(), json.dumps({k: sorted({q.split('.')[1] for q in v}) for k, v in dif.items()}))
else:
    skip('9-10 models.json and N9 evidence', 'launch model list models.json not released')
# 11. card pinning with a FAKED nvidia-smi (nodeA: index 3 dead, rc 255)
fk = H / 'SCRATCH_fakesmi'; shutil.rmtree(fk, ignore_errors=True); fk.mkdir(); fs = fk / 'nvidia-smi'
fs.write_text('#!/usr/bin/env bash\n# fake: args -i <idx> --query-gpu=index,uuid --format=csv,noheader\n'
              'i=$2; case $i in 3) echo "Unable to determine the device handle for GPU0000:1E:00.0: Unknown Error"; exit 255;; [0-7]) printf "%s, GPU-0000000%s-aaaa-bbbb-cccc-dddddddddddd\\n" $i $i;; *) echo "No devices were found"; exit 6;; esac\n')
fs.chmod(0o755)
r = subprocess.run([PY, '-B', str(H / 'g2_ops.py'), 'cards', '--gpus', '0 1 2 3 4 5 6 7 9'], capture_output=True, text=True, env=dict(os.environ, G2_NVIDIA_SMI=str(fs)))
got = [l.split() for l in r.stdout.strip().splitlines()]
check('11a g2_ops cards: per-index query, dead index 3 and unknown 9 skipped, index -> UUID kept', r.returncode == 0 and [int(g) for g, _ in got] == [0, 1, 2, 4, 5, 6, 7] and all(u == f'GPU-0000000{g}-aaaa-bbbb-cccc-dddddddddddd' for g, u in got),
      r.stdout.strip().replace('\n', '; ') + ' | ' + r.stderr.strip().replace('\n', '; ')[:200])
if RUN:
    w = subprocess.run(['bash', '-c', f'HERE={H}; CODE={DX}; PY={PY}; . {H}/g2_launch_lib.sh; wcmd 4 GPU-00000004-aaaa-bbbb-cccc-dddddddddddd nodeA "$(ord 4)"; echo; ord 5'], capture_output=True, text=True)
    wc, o5 = w.stdout.strip().splitlines()[0], w.stdout.strip().splitlines()[-1]
    check('11b worker loop: CUDA_VISIBLE_DEVICES=<UUID>, busy check nvidia-smi -i <INDEX>, quarantine file checked, contracts 1 2 only, g2_worker.py worker (frozen dxi.main + claim-time quarantine)',
          'CUDA_VISIBLE_DEVICES=GPU-00000004-aaaa-bbbb-cccc-dddddddddddd ' in wc and 'nvidia-smi -i 4 --query-compute-apps' in wc and '-i GPU-' not in wc and 'QUARANTINE_$(hostname)_GPU-00000004' in wc
          and 'for k in 1 2;' in wc and 'g2_worker.py worker' in wc and o5 == '2 1' and 'CUDA_VISIBLE_DEVICES=4' not in wc, wc[:160])
    rs = (H / 'run_g2.sh').read_text()
    check('11c run_g2.sh: KS 1 2, workers only from g2_ops cards (UUID), watch window, no numeric CUDA_VISIBLE_DEVICES=$g, card map and worker logs tagged with the real host (nodeC), no nodeA literal in the code', 'KS="1 2"' in rs and 'g2_ops.py" cards' in rs and 'win $SES watch' in rs
          and 'CUDA_VISIBLE_DEVICES=$1' not in rs and 'cards_$H.tsv' in rs and 'wcmd $g $u $H ' in rs and 'nodeA' not in rs.split('set -euo pipefail')[1])
else:
    skip('11b-11c worker loop and run_g2.sh', 'launch script not released (run_g2.sh, g2_launch_lib.sh)')
shutil.rmtree(fk, ignore_errors=True)
# 12. watcher: quarantine after failures of 2 distinct jobs on one card; finite alarm; budget report
R = H / 'SCRATCH_watch'; shutil.rmtree(R, ignore_errors=True)
for k in (1, 2):
    for s_ in ('fail', 'done', 'pred', 'truth'):
        (R / f'OUT_c{k}' / s_).mkdir(parents=True)
    (R / f'cfg_c{k}.json').write_text(json.dumps(dict(stop_rule=dict(max_gpu_h=1))))
U = 'GPU-00000005-aaaa-bbbb-cccc-dddddddddddd'; card = f'nodeA:{U}'
(R / 'OUT_c1' / 'fail' / 'emu_s1_P1600_L256.ab12cd34.json').write_text(json.dumps(dict(host='nodeA', gpu=U, card=card, error='x')))
(R / 'OUT_c1' / 'fail' / 'emu_s1_P1600_L256.ef56ab78.json').write_text(json.dumps(dict(host='nodeA', gpu=U, card=card, error='same job again')))
ok_m = lambda p: np.savez(p, m=np.zeros((4, 3), np.float32), ec=np.ones((4, 3), np.float32), S30=np.full((4, 3), np.nan, np.float32))
import numpy as np
ok_m(R / 'OUT_c2' / 'pred' / 'emu_s2_P3200_L128.npz'); (R / 'OUT_c2' / 'done' / 'emu_s2_P3200_L128.json').write_text(json.dumps(dict(seconds_this_attempt=7200)))
run = lambda: subprocess.run([PY, '-B', str(H / 'g2_ops.py'), 'watch', '--once', '--root', str(R)], capture_output=True, text=True)
r1 = run(); q = list(R.glob('QUARANTINE_*'))
(R / 'OUT_c2' / 'fail' / 'small_P1600_L8.00aa11bb.json').write_text(json.dumps(dict(host='nodeA', gpu=U, card=card, error='another job')))
r2 = run(); q2 = [p.name for p in R.glob('QUARANTINE_*')]
check('12a one job failing twice on a card: no quarantine; a second DISTINCT job (other contract): QUARANTINE_nodeA_<UUID> (the name run_g2 workers check)',
      r1.returncode == 0 and not q and q2 == [f'QUARANTINE_nodeA_{U}'], str(q2))
check('12b S30 NaN alone is not an alarm (only raw m/ec); GPU-h over the estimated budget is REPORTED, nothing stopped', r2.returncode == 0 and not (R / 'OUT_c2' / 'STOP').exists()
      and 'c2: 2.0 GPU-h done / estimated budget 1  BUDGET EXCEEDED' in r2.stdout, [x for x in r2.stdout.splitlines() if 'c2:' in x])
z = dict(np.load(R / 'OUT_c2' / 'pred' / 'emu_s2_P3200_L128.npz')); z['ec'][1, 2] = np.inf
np.savez(R / 'OUT_c2' / 'truth' / 'truth_P3200_L128.npz', **z); (R / 'OUT_c2' / 'done' / 'truth_P3200_L128.json').write_text('{}')
np.savez(R / 'OUT_c2' / 'pred' / 'emu_s3_P3200_L128.npz', m=np.zeros(3)); (R / 'OUT_c2' / 'done' / 'emu_s3_P3200_L128.pending.x.json').write_text('{}')
r3 = run(); nf = json.loads((R / 'OUT_c2' / 'NONFINITE.json').read_text()) if (R / 'OUT_c2' / 'NONFINITE.json').exists() else {}
check('12c inf in raw ec of a finished truth file: ALARM, OUT_c2/STOP + NONFINITE.json, exit 2; pending records not checked; OUT_c1 untouched',
      r3.returncode == 2 and (R / 'OUT_c2' / 'STOP').exists() and [b['file'] for b in nf.get('bad', [])] == ['truth/truth_P3200_L128.npz'] and not (R / 'OUT_c1' / 'STOP').exists(), json.dumps(nf)[:200])
shutil.rmtree(R, ignore_errors=True)
if RUN:
    # 13. post_g2.sh: finite check of every job file before eligibility / S(k); budget wording
    ps = (H / 'post_g2.sh').read_text(); pl = (H / 'PLAN.md').read_text(); cf = [json.loads(c.read_text())['stop_rule']['note'] for c in cfgs]
    check('13 post_g2.sh runs g2_ops finite per contract before eligibility and S(k), contracts 1 2; cfg/PLAN call max_gpu_h an estimated budget (operator stop), not a kill switch',
          'KS="1 2"' in ps and ps.index('g2_ops.py" finite --cfg') < ps.index('driven_addons/eligibility.py" --out') < ps.index('$PY -B "$HERE/sk_c012.py"') and all('ESTIMATED BUDGET (operator stop)' in n and 'NOT an automatic kill switch' in n for n in cf)
          and 'estimated budget (operator stop)' in pl and 'Audit final audit 12-05' in pl)
else:
    skip('13 post_g2.sh', 'launch script not released (post_g2.sh, PLAN.md)')
# 11d-11f (Audit re-audit 12-05 R04 / R02): the wcmd loop EXECUTED with a fake nvidia-smi and a fake python (sleep stubbed)
def run_wcmd(tag, busy_rc, py_rc):
    d = H / 'SCRATCH_wcmd' / tag; shutil.rmtree(d, ignore_errors=True); (d / 'bin').mkdir(parents=True)
    for k in (1, 2):
        (d / f'OUT_c{k}' / 'logs').mkdir(parents=True)
    (d / 'bin' / 'nvidia-smi').write_text(f'#!/usr/bin/env bash\necho "$*" >> {d}/nvsmi.log\n'
        f'case " $* " in *"--query-compute-apps"*) if [ {busy_rc} -ne 0 ]; then touch {d}/OUT_c1/STOP {d}/OUT_c2/STOP; exit {busy_rc}; fi; exit 0;; esac\nexit 0\n')
    (d / 'bin' / 'fakepy').write_text(f'#!/usr/bin/env bash\necho "CVD=$CUDA_VISIBLE_DEVICES DEV=${{H2H_DEVICE-unset}} ARGS=$*" >> {d}/py.log\nexit {py_rc}\n')
    for f in ('nvidia-smi', 'fakepy'):
        (d / 'bin' / f).chmod(0o755)
    w = subprocess.run(['bash', '-c', f'HERE={d}; CODE={d}; PY={d}/bin/fakepy; . {H}/g2_launch_lib.sh; wcmd 4 GPU-00000004-aaaa nodeA "1 2"'], capture_output=True, text=True).stdout.strip()
    r = subprocess.run(['bash', '-c', 'sleep() { :; }; ' + w], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, PATH=f"{d / 'bin'}:{os.environ['PATH']}", H2H_DEVICE='cpu'))
    py = (d / 'py.log').read_text().splitlines() if (d / 'py.log').exists() else []
    logs = ''.join(p.read_text() for p in sorted(d.glob('OUT_c*/logs/*.log')))
    return r, py, logs
if LIB:
    r, py, logs = run_wcmd('busy255', 255, 0)
    check('11d busy query rc 255 with empty stdout: treated as busy, NO worker started (R04 counterexample)', r.returncode == 0 and py == [] and 'busy query failed (rc 255)' in logs, f'{py} {logs[-160:]}')
    r, py, logs = run_wcmd('idle', 0, 0)
    check('11e idle card: worker = g2_worker.py with CUDA_VISIBLE_DEVICES=<UUID> and H2H_DEVICE=cuda over an inherited H2H_DEVICE=cpu (R02), both contracts',
          r.returncode == 0 and len(py) == 2 and all(l.startswith('CVD=GPU-00000004-aaaa DEV=cuda ARGS=-B ') and 'g2_worker.py worker --cfg' in l for l in py), str(py)[:300])
    r, py, logs = run_wcmd('rc6', 0, 6)
    check('11f wrapper exit 6 (quarantined before a claim): the loop stops at once (no further worker, no other contract)', r.returncode == 0 and len(py) == 1 and 'QUARANTINED before a claim' in logs, str(py)[:200])
    shutil.rmtree(H / 'SCRATCH_wcmd', ignore_errors=True)
else:
    skip('11d-11f worker loop', 'launch script not released (g2_launch_lib.sh)')
# 14. quarantine before EVERY claim (Audit re-audit 12-05 R03): Audit's counterexample, in the real dxi.worker control flow
QS = H / 'SCRATCH_quar'
Q14 = r"""
import json, os, shutil, sys
from pathlib import Path
from unittest.mock import patch
H, S, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
shutil.rmtree(S, ignore_errors=True); o = S / 'OUT_c1'; (o / 'fail').mkdir(parents=True); (S / 'OUT_c2' / 'fail').mkdir(parents=True)
os.environ['G2_ROOT'] = str(S); sys.path.insert(0, str(H))
import g2_worker, g2_ops
dxi = g2_worker.dxi
if mode != 'unwrapped':
    g2_worker.install()
card = 'testhost:GPU-aaaa'; q = S / g2_ops.qname(card)
js = [dict(id=str(i), stage='emu', blocks=1, chains=1, L=1, family='emu', file=f'{i}.npz') for i in (1, 2)]; taken = []; done = set()
def run(cfg, out, j, *a):
    taken.append(j['id'])
    if j['id'] == '1':   # while job 1 runs: failures of two distinct jobs of this card are recorded elsewhere
        for n in ('old1', 'old2'):
            (o / 'fail' / f'{n}.abcd.json').write_text(json.dumps(dict(card=card)))
        if mode in ('watcher', 'unwrapped'):   # the watcher writes the quarantine file during job 1
            assert g2_ops.quarantine(S) == [q.name]
    return {}, {}
def finish(out, j, *a):
    done.add(j['id']); return True
kw = dict(card_id=lambda: card, dropped=lambda *a: [], jobs=lambda *a: js, is_done=lambda o, j: j['id'] in done, exhausted=lambda *a: False,
          failed_cards=lambda *a: set(), fatal=lambda *a: False, claim=lambda *a: S / 'claim', run_job=run, finish=finish, release=lambda *a: None)
cfg = {'jobs': {'stale_s': 1, 'heartbeat_s': 60, 'poll_s': 0, 'min_free_gb': 0}}
with patch.multiple(dxi, **kw):
    if mode == 'main':   # the wrapper's exit code through g2_worker.main (dxi.main replaced by the worker call only)
        with patch.object(dxi, 'main', lambda argv: dxi.worker(cfg, o, ['emu'], wait=False)):
            rc = g2_worker.main(['worker', '--cfg', 'x', '--out', str(o)])
    else:
        rc = dxi.worker(cfg, o, ['emu'], wait=False)
print(json.dumps(dict(taken=taken, rc=rc, quarantine_file=q.exists())))
"""
def q14(mode, dev='cpu'):
    r = subprocess.run([PY, '-B', '-c', Q14, str(H), str(QS / mode), mode], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE=dev))
    try:
        return json.loads(r.stdout.strip().splitlines()[-1]), r
    except Exception:
        return None, r
res, r = q14('unwrapped')
check('14a counterexample reproduced on the plain frozen worker: quarantine written during job 1, the same worker still takes job 2', res == dict(taken=['1', '2'], rc=0, quarantine_file=True), f'{res} {r.stderr[-300:]}')
res, r = q14('watcher')
check('14b g2_worker: quarantine file written during job 1 -> no claim of job 2, rc 3 (card unusable)', res == dict(taken=['1'], rc=3, quarantine_file=True), f'{res} {r.stderr[-300:]}')
res, r = q14('records')
check('14c g2_worker: only the fail records (no watcher yet) -> counted before the next claim, QUARANTINE file written now, no job 2', res == dict(taken=['1'], rc=3, quarantine_file=True), f'{res} {r.stderr[-300:]}')
res, r = q14('main')
check('14d g2_worker.main returns 6 (quarantined) so the wcmd loop stops', res == dict(taken=['1'], rc=6, quarantine_file=True), f'{res} {r.stderr[-300:]}')
FC = r"""
import json, sys
from pathlib import Path
from unittest.mock import patch
H, S = Path(sys.argv[1]), Path(sys.argv[2]); S.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(H))
import os; os.environ['G2_ROOT'] = str(S)
import g2_worker; dxi = g2_worker.dxi; g2_worker.install(); claims = []
assert dxi.DEV == 'cuda', dxi.DEV
js = [dict(id='1', stage='emu', blocks=1, chains=1, L=1, family='emu', file='1.npz')]
kw = dict(dropped=lambda *a: [], jobs=lambda *a: js, is_done=lambda o, j: False, exhausted=lambda *a: False, failed_cards=lambda *a: set(),
          fatal=lambda *a: False, claim=lambda *a: claims.append(a[1]['id']) or None)
with patch.multiple(dxi, **kw):
    rc = dxi.worker({'jobs': {'stale_s': 1, 'heartbeat_s': 60, 'poll_s': 0, 'min_free_gb': 0}}, S, ['emu'], wait=False)
print(json.dumps(dict(rc=rc, claims=claims)))
"""
r = subprocess.run([PY, '-B', '-c', FC, str(H), str(QS / 'forced_cuda')], capture_output=True, text=True, timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cuda'))
check('14e H2H_DEVICE=cuda without a usable CUDA device: no CPU fallback, CUDA preflight fails before a claim -> rc 3 (R02)',
      r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1]) == dict(rc=3, claims=[]) and 'CUDA preflight failed' in r.stdout, (r.stdout + r.stderr)[-300:])
shutil.rmtree(QS, ignore_errors=True)
if MODELS:
    # 15. the freeze requires the provenance manifests of the nets (Audit re-audit 12-05 R05)
    req = F.required(); mans = [f'studies/headtohead/MAIN_OUT/s{k}/pred/net_emu_s{s}.manifest.json' for k in (1, 2) for s in (1, 2, 3)]
    check('15a freeze_g2.required lists the six net_emu_s{1,2,3}.manifest.json of contracts 1, 2 and g2_worker.py', all(m in req for m in mans) and 'studies/driven_long_c12/g2_worker.py' in req, f'{len(req)} files')
else:
    skip('15a freeze_g2.required (real repository)', 'launch model list models.json not released')
root = H / 'SCRATCH_freeze5'; shutil.rmtree(root, ignore_errors=True); here = root / 'studies' / 'driven_long_c12'; here.mkdir(parents=True)
for f in F.DIRECT:
    q = root / f; q.parent.mkdir(parents=True, exist_ok=True); q.write_text(json.dumps({'files': {}}) if f.endswith('FREEZE_MANIFEST.json') else 'x')
pd = root / 'studies/headtohead/MAIN_OUT/s1'; (pd / 'pred').mkdir(parents=True); (pd / 'contract').mkdir()
(pd / 'contract' / 'contract.json').write_text('{}'); (pd / 'pred' / 'net_emu_s1.pt').write_text('net'); mf = pd / 'pred' / 'net_emu_s1.manifest.json'; mf.write_text('{"net_sha256": "a"}')
(here / 'models.json').write_text(json.dumps({'final': True, 'contracts': {'1': {'contract': '../headtohead/MAIN_OUT/s1/contract', 'units': {'emu_s1': {'net': '../headtohead/MAIN_OUT/s1/pred/net_emu_s1.pt'}}}}}))
rq = F.required(root, here, []); man = {f: sha(root / f) for f in rq}; (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': man}))
b0 = F.check(root, here, [])
mf.write_text('{"net_sha256": "b"}'); b1 = F.check(root, here, [])
mf.write_text('{"net_sha256": "a"}'); (here / 'FREEZE_MANIFEST.json').write_text(json.dumps({'files': {k: v for k, v in man.items() if not k.endswith('.manifest.json')}})); b2 = F.check(root, here, [])
check('15b synthetic freeze: verifies; a changed net manifest -> refused; a manifest without the net manifest -> refused (not listed)',
      'studies/headtohead/MAIN_OUT/s1/pred/net_emu_s1.manifest.json' in rq and b0 == [] and b1 == ['changed: studies/headtohead/MAIN_OUT/s1/pred/net_emu_s1.manifest.json']
      and b2 == ['not listed: studies/headtohead/MAIN_OUT/s1/pred/net_emu_s1.manifest.json'], f'{b0} {b1} {b2}')
shutil.rmtree(root, ignore_errors=True)
if new_plan:
    shutil.rmtree(H / 'SCRATCH_plan', ignore_errors=True)
print('ALL PASS' if ok else 'FAILURES'); sys.exit(0 if ok else 1)
