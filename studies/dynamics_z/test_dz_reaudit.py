"""Tests for the Audit RE-audit (2026-10-19) R5-01 fix: the analysis entry (analyze_main.tau / e2 / main) accepts a file only if it is
the REGISTERED job (expected identity from jobs_main.txt + pinned model registry, exact int32 shapes); failed units are kept and make
every decision / seed mean that uses them NOT_ASSESSABLE.  CPU only:
    DZ_DEVICE=cpu CUDA_VISIBLE_DEVICES='' python test_dz_reaudit.py        scratch: $DZ_SCRATCH (default ./_test_reaudit_tmp)
Part A: real registered plan (jobs_main.txt, run device cuda), L32 eq + all quench sizes, synthetic arrays at the registered shapes.
Part B: small registered plan (own jobs file) through the full analyze_main.main() incl. E1/E2/E3/layer D seed means.
Files are synthetic (save_final with an identity); the point is what the analysis entry accepts, not physics."""
import os, sys, json, shutil, copy, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
_P2 = os.path.normpath(os.path.join(HERE, '..', 'pilot2'))
if not all(os.path.exists(os.path.join(_P2, f)) for f in ('net_C4r5_s1.pt', 'net_C4r5h2_s1.pt')):  # the registered plan uses the pilot nets
    print('SKIP test_dz_reaudit: pilot checkpoint not released'); sys.exit(0)
if not os.path.exists(os.path.join(HERE, 'jobs_main.txt')):
    print('SKIP test_dz_reaudit: job records not released (jobs_main.txt)'); sys.exit(0)
TMP = os.environ.get('DZ_SCRATCH', os.path.join(HERE, '_test_reaudit_tmp')); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
os.environ['DZ_NETS'] = os.path.join(TMP, 'nets'); os.environ.setdefault('DZ_DEVICE', 'cpu')  # fake trained H2 s2/s3 live here (Part B)
os.environ['DZ_RAW'] = os.path.join(TMP, 'raw_default')
import numpy as np, torch
import dz, analyze_main as an
fails = []
def check(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name, str(info)[:300], flush=True)
    if not cond: fails.append(name)
rs = np.random.RandomState(20261019)

# fake 'trained' C4r5h2 s2/s3 = copies of the pilot s1 net with an ok training manifest (only so Part B has every model verifiable)
os.makedirs(os.environ['DZ_NETS'])
for s in (2, 3):
    f = os.path.join(os.environ['DZ_NETS'], f'net_C4r5h2_s{s}.pt'); shutil.copy(dz.MODELS[('C4r5h2', 1)]['path'], f)
    json.dump(dict(status='ok', net_sha256=dz.sha256_file(f)), open(f.replace('.pt', '.manifest.json'), 'w'))


def eq_arrays(nr, C, L, phi=0.6, sd=0.3):
    m = np.zeros((nr, C)); e = rs.randn(nr, C) * sd * np.sqrt(1 - phi ** 2); m[0] = rs.randn(C) * sd
    for t in range(1, nr): m[t] = phi * m[t - 1] + e[t]
    A = np.round(m * L * L / 2).astype(np.int32); return A, np.zeros_like(A)


def q_arrays(n1, C, L, A0):
    t = 2.0 * np.arange(n1); m2 = 1e-3 * np.maximum(t, 1) ** (1.75 / 2.17)
    A = np.round(np.sqrt(m2)[:, None] * rs.randn(n1, C) * L * L / 2).astype(np.int32); A[0] = A0; return A


def write(mode, tag, L, path=None, ident=None, **arrays):
    ent = an.expected()[(mode, tag, L)]; ident = ident or ent['identity']; path = path or (an.eqf if mode == 'eq' else an.qf)(tag, L)
    if not arrays:
        if mode == 'eq': A, E = eq_arrays(*ent['shapes']['A'], L); arrays = dict(A=A, E=E)
        else: arrays = dict(A=q_arrays(*ent['shapes']['A'], L, A0_REF[L]))
    j = ent['job']; extra = dict(L=L, chains=ident['chains'], tag=ident['tag'], prefix=ident['prefix'], rec_sw=2)
    extra.update(dict(burn_sw=ident['burn_sw'], nrec_sw=ident['nrec_sw']) if mode == 'eq' else dict(total_sw=ident['total_sw'], batch=ident['batch']))
    dz.save_final(path, ident, **arrays, **extra); return path


def cp(src, dst):
    for x in ('', '.meta.json'): shutil.copy(src + x, dst + x)


def rm(path):
    for x in ('', '.meta.json'):
        if os.path.exists(path + x): os.remove(path + x)


def ok(r): return r['gate']['checks'].get('file_valid') is True
def rej(r): return r['gate']['passed'] is False and r['gate']['checks'].get('file_valid') is False and not np.isfinite(r['point'])


# =========================== Part A: real registered plan ===========================
an.R = os.path.join(TMP, 'rawA'); os.makedirs(an.R); an.EXPECTED = None; an.JOBS = os.path.join(HERE, 'jobs_main.txt'); an.RUN_DEVICE_TYPE = 'cuda'
EX = an.expected()
check('A expected manifest: 48 registered units (50 jobs - 2 train) from jobs_main.txt', len(EX) == 48 and all(k[0] in ('eq', 'quench') for k in EX), len(EX))
check('A expected manifest: all models in the plan verifiable (pinned sha / fake training manifest)', not [k for k, v in EX.items() if v['error']],
      [k for k, v in EX.items() if v['error']])
e1 = EX[('eq', 'I5H1_s1', 32)]
check('A expected I5H1_s1 L32 identity = registered job (emu, I5 net, 192 chains, 6000/72000, cuda)',
      e1['identity']['kind'] == 'emu' and e1['identity']['chains'] == 192 and e1['identity']['burn_sw'] == 6000 and e1['identity']['nrec_sw'] == 72000
      and e1['identity']['device_type'] == 'cuda' and e1['model']['file_sha256'] == dz.MODELS[('I5H1', 1)]['sha256'] and e1['shapes']['A'] == (36000, 192))
L = 32; stash = os.path.join(TMP, 'stashA'); os.makedirs(stash)
for tag in ('truth', 'I5H1_s1', 'I5H1_s2', 'C4r5_s1', 'C4r5_s2'): write('eq', tag, L); cp(an.eqf(tag, L), os.path.join(stash, tag))
write('eq', 'I5H1_s1', 64, path=os.path.join(stash, 'I5H1_s1_L64'))
def restore(tag): cp(os.path.join(stash, tag), an.eqf(tag, L))

r = an.tau('I5H1_s1', L, 3); check('A0 positive control: registered I5H1_s1 L32 file accepted (file_valid)', ok(r) and np.isfinite(r['point']), r['gate'])
r = an.tau('truth', L, 3); check('A0 positive control: registered truth L32 accepted', ok(r))
# 1 truth -> model rename (registered truth job, cuda identity) and Audit's own cpu truth file
cp(os.path.join(stash, 'truth'), an.eqf('I5H1_s1', L)); r = an.tau('I5H1_s1', L, 3); check('A1 truth file renamed to I5H1_s1 rejected', rej(r), r['gate'].get('error'))
ident = dz.eq_identity('truth', None, L, 32, 1000, 8192, 'truth', 'dz-eq'); a = rs.binomial(L * L, .5, size=(4096, 32)).astype(np.int32) - L * L // 2
dz.save_final(an.eqf('I5H1_s1', L), ident, A=a, E=np.zeros_like(a)); r = an.tau('I5H1_s1', L, 3)
check('A1b Audit R5-01 file (kind=truth, 32 chains, cpu) as I5H1_s1 rejected', rej(r)); restore('I5H1_s1')
# 2 model seed swap
cp(os.path.join(stash, 'I5H1_s2'), an.eqf('I5H1_s1', L)); r = an.tau('I5H1_s1', L, 3); check('A2 I5H1_s2 file at I5H1_s1 rejected', rej(r), r['gate'].get('error'))
cp(os.path.join(stash, 'C4r5_s2'), an.eqf('C4r5_s1', L)); r = an.tau('C4r5_s1', L, 3); check('A2 C4r5_s2 file at C4r5_s1 rejected', rej(r))
restore('I5H1_s1'); restore('C4r5_s1')
# 3 pilot H1 <-> I5 H1 swap (both directions), and a pilot-net run carrying the I5 tag
cp(os.path.join(stash, 'C4r5_s1'), an.eqf('I5H1_s1', L)); r = an.tau('I5H1_s1', L, 3); check('A3 pilot C4r5_s1 file at I5H1_s1 rejected', rej(r))
cp(os.path.join(stash, 'I5H1_s1'), an.eqf('C4r5_s1', L)); r = an.tau('C4r5_s1', L, 3); check('A3 I5H1_s1 file at pilot C4r5_s1 rejected', rej(r))
restore('C4r5_s1')
idp = dict(e1['identity'], net_state_sha256=EX[('eq', 'C4r5_s1', 32)]['identity']['net_state_sha256'])
write('eq', 'I5H1_s1', L, ident=idp); r = an.tau('I5H1_s1', L, 3); check('A3 I5H1_s1 tag but pilot-net state sha rejected', rej(r), r['gate'].get('error'))
# 4 different net SHA (weights perturbed by 1e-6)
net = dz.load('I5H1', 1)
with torch.no_grad(): next(net.parameters()).view(-1)[0] += 1e-6
idn = dict(e1['identity'], net_state_sha256=dz.state_sha(net)); write('eq', 'I5H1_s1', L, ident=idn); r = an.tau('I5H1_s1', L, 3)
check('A4 different net state sha (1e-6 weight change) rejected', rej(r) and 'net_state_sha256' in r['gate']['error'])
# 5 different L
cp(os.path.join(stash, 'I5H1_s1_L64'), an.eqf('I5H1_s1', L)); r = an.tau('I5H1_s1', L, 3); check('A5 registered L64 file at the L32 path rejected', rej(r))
# 6 short record: identity says 36000 sweeps; identity says 72000 but only 30000 records stored
ids = dict(e1['identity'], nrec_sw=36000); A, E = eq_arrays(18000, 192, L); write('eq', 'I5H1_s1', L, ident=ids, A=A, E=E)
r = an.tau('I5H1_s1', L, 3); check('A6 short record (identity nrec 36000 != registered 72000) rejected', rej(r) and 'nrec_sw' in r['gate']['error'])
A, E = eq_arrays(30000, 192, L); write('eq', 'I5H1_s1', L, A=A, E=E); r = an.tau('I5H1_s1', L, 3)
check('A6 short record (identity 72000, array 30000 rows) rejected', rej(r) and 'shape' in r['gate']['error'])
# 7 different chain array
A, E = eq_arrays(36000, 191, L); write('eq', 'I5H1_s1', L, A=A, E=E); r = an.tau('I5H1_s1', L, 3); check('A7 191-chain array under a 192-chain identity rejected', rej(r))
A, E = eq_arrays(36000, 192, L); write('eq', 'I5H1_s1', L, A=A, E=E[:, :100]); r = an.tau('I5H1_s1', L, 3); check('A7 E array with other chain count rejected', rej(r))
write('eq', 'I5H1_s1', L, A=A.astype(np.int64), E=E); r = an.tau('I5H1_s1', L, 3); check('A7 int64 array (not the runner output) rejected', rej(r))
idc = dict(e1['identity'], chains=96); A, E = eq_arrays(36000, 96, L); write('eq', 'I5H1_s1', L, ident=idc, A=A, E=E)
r = an.tau('I5H1_s1', L, 3); check('A7 self-consistent 96-chain file rejected (registered 192)', rej(r))
restore('I5H1_s1'); r = an.tau('I5H1_s1', L, 3); check('A restored registered file accepted again', ok(r))
# unknown / unverifiable model, device mismatch, unreadable
r = an.tau('I5H1_s9', L, 3); check('A unknown model tag (not in the plan) -> failed unit', rej(r) and 'not in the registered plan' in r['gate']['error'])
r = an.tau('C4r5h2_s1', 128, 3); check('A unregistered (model, L) unit -> failed unit', rej(r))
idd = dict(e1['identity'], device_type='cpu'); write('eq', 'I5H1_s1', L, ident=idd); r = an.tau('I5H1_s1', L, 3); check('A run device cpu != registered cuda rejected', rej(r))
open(an.eqf('I5H1_s1', L), 'wb').write(b'garbage'); r = an.tau('I5H1_s1', L, 3); check('A unreadable file -> failed unit', rej(r)); restore('I5H1_s1')
orig = dz.MODELS[('I5H1', 2)]['path']; dz.MODELS[('I5H1', 2)]['path'] = os.path.join(TMP, 'missing.pt'); an.EXPECTED = None
r = an.tau('I5H1_s2', L, 3); check('A model file not verifiable -> every unit of that model failed', rej(r) and 'model not verifiable' in r['gate']['error'])
dz.MODELS[('I5H1', 2)]['path'] = orig; an.EXPECTED = None
r = an.tau('I5H1_s2', L, 3); check('A model restored -> accepted', ok(r))

# ---- E2 on the real plan (6144 chains, paired) ----
A0_REF = {Lq: rs.randint(-Lq * Lq // 2, Lq * Lq // 2, size=6144).astype(np.int32) for Lq in (32, 64, 128)}
tags = [f'C4r5_s{s}' for s in (1, 2, 3)]
for Lq in (32, 64, 128):
    for t in ['truth'] + tags: write('quench', t, Lq); cp(an.qf(t, Lq), os.path.join(stash, f'q_{t}_{Lq}'))
res = an.e2(tags, 7000); dec = {k: v['dz_mean']['decision'] for k, v in res.items()}
check('A E2 positive control: all registered, paired -> no NOT_ASSESSABLE', all(d != 'NOT_ASSESSABLE' for d in dec.values()) and
      all(u['checks'].get('paired_initial_conditions') for v in res.values() for u in v['units'].values()), dec)
A = np.load(an.qf('C4r5_s2', 128))['A']; perm = rs.permutation(A.shape[1]); write('quench', 'C4r5_s2', 128, A=A[:, perm])
res = an.e2(tags, 7000); u = res['L128_16-256']['units']['C4r5_s2_L128']
check('A E2 permuted chain order (valid identity) -> not paired, NOT_ASSESSABLE', u['passed'] is False and u['checks']['paired_initial_conditions'] is False
      and res['L128_16-256']['dz_mean']['decision'] == 'NOT_ASSESSABLE' and 'C4r5_s2_L128' in res['L128_16-256']['dz_mean']['failing_units']
      and res['L64_16-256']['dz_mean']['decision'] != 'NOT_ASSESSABLE')
check('A E2 per-seed: other seeds still assessed, failed seed NOT_ASSESSABLE', res['L128_16-256']['dz_seed']['C4r5_s2']['decision'] == 'NOT_ASSESSABLE'
      and res['L128_16-256']['dz_seed']['C4r5_s1']['decision'] != 'NOT_ASSESSABLE')
cp(os.path.join(stash, 'q_C4r5_s2_128'), an.qf('C4r5_s2', 128))
A = np.load(an.qf('C4r5_s3', 64))['A']; write('quench', 'C4r5_s3', 64, A=A[:, :6143])  # chain count != registered (identity says 6144)
qid = dict(an.expected()[('quench', 'C4r5_s1', 32)]['identity'], chains=5888); write('quench', 'C4r5_s1', 32, ident=qid, A=q_arrays(513, 5888, 32, A0_REF[32][:5888]))
res = an.e2(tags, 7000)
check('A E2 6143-chain array -> failed unit, no new W', res['L64_16-256']['units']['C4r5_s3_L64']['checks']['file_valid'] is False
      and res['L64_16-256']['dz_mean']['decision'] == 'NOT_ASSESSABLE')
check('A E2 self-consistent 5888-chain file -> failed unit (not silently unpaired)', res['L32_16-256']['units']['C4r5_s1_L32']['checks']['file_valid'] is False
      and res['L32_16-256']['dz_mean']['decision'] == 'NOT_ASSESSABLE')
cp(os.path.join(stash, 'q_C4r5_s3_64'), an.qf('C4r5_s3', 64)); cp(os.path.join(stash, 'q_C4r5_s1_32'), an.qf('C4r5_s1', 32))
cp(os.path.join(stash, 'q_truth_128'), an.qf('C4r5_s1', 128)); res = an.e2(tags, 7000)
check('A E2 truth quench renamed to C4r5_s1 rejected', res['L128_16-256']['units']['C4r5_s1_L128']['checks']['file_valid'] is False)
cp(os.path.join(stash, 'q_C4r5_s1_128'), an.qf('C4r5_s1', 128))
rm(an.qf('truth', 32)); res = an.e2(tags, 7000)
check('A E2 truth unit missing -> whole size NOT_ASSESSABLE (no reference)', res['L32_16-256']['dz_mean']['decision'] == 'NOT_ASSESSABLE'
      and all(not u['passed'] for u in res['L32_16-256']['units'].values()))
shutil.rmtree(an.R)

# =========================== Part B: small plan through analyze_main.main() ===========================
an.R = os.path.join(TMP, 'rawB'); os.makedirs(an.R); jf = os.path.join(TMP, 'jobs_small.txt'); Ls = (32, 64, 128); S = (1, 2, 3)
lines = [f'eq truth 0 {l} 64 40 8000' for l in Ls] + [f'eq {m} {s} {l} 64 40 8000' for m in ('C4r5', 'I5H1') for s in S for l in Ls]
lines += [f'eq C4r5h2 {s} {l} 64 40 8000' for s in S for l in (32, 64)]
lines += [f'quench {m} {s} {l} 256 1024' for m in ('truth', 'C4r5', 'I5H1') for s in ((0,) if m == 'truth' else S) for l in Ls]
open(jf, 'w').write('train 2\ntrain 3\n' + '\n'.join(lines) + '\n')
an.JOBS = jf; an.EXPECTED = an.build_expected(jf, 'cpu'); A0_REF = {l: rs.randint(-l * l // 2, l * l // 2, size=256).astype(np.int32) for l in Ls}
for (mode, tag, l) in an.EXPECTED: write(mode, tag, l)
outB = os.path.join(TMP, 'outB1'); os.makedirs(outB); o = an.main(outB, mem_cap=False)
decs = dict(E1=o['E1']['dz_mean']['decision'], **{f'E2 {k}': v['dz_mean']['decision'] for k, v in o['E2'].items()},
            **{f'E3 {k}': v['decision'] for k, v in o['E3'].items()}, DE1=o['D_I5H1']['E1']['dz_mean']['decision'],
            **{f'D logr {L_}': o['D_I5H1'][f'logr_L{L_}']['status'] for L_ in (32, 64)})
check('B1 all registered files: no unverifiable unit, no NOT_ASSESSABLE anywhere', not o['expected_jobs']['unverifiable_units'] and
      all(d != 'NOT_ASSESSABLE' for d in decs.values()), decs)
check('B1 expected_jobs_used.json written', os.path.exists(os.path.join(outB, 'expected_jobs_used.json')))
# corrupt one unit per estimand family (all at once), rerun main
cp(an.eqf('I5H1_s3', 128), an.eqf('I5H1_s2', 128))          # layer D E1: seed swap
cp(an.eqf('truth', 32), an.eqf('C4r5h2_s3', 32))             # E3 L32: truth -> H2 rename
rm(an.eqf('I5H1_s1', 64))                                    # layer D logr L64: missing
cp(an.eqf('I5H1_s1', 32), an.eqf('C4r5_s1', 32))             # E1 + E3 L32: I5 H1 -> pilot H1
A = np.load(an.qf('C4r5_s2', 128))['A']; write('quench', 'C4r5_s2', 128, A=A[:, ::-1].copy())  # E2: chain order reversed
outB2 = os.path.join(TMP, 'outB2'); os.makedirs(outB2); o = an.main(outB2, mem_cap=False)
check('B2 E1 (pilot) NOT_ASSESSABLE, failing unit listed, seed mean not re-averaged', o['E1']['dz_mean']['decision'] == 'NOT_ASSESSABLE'
      and 'C4r5_s1_L32' in o['E1']['dz_mean']['failing_units'] and not np.isfinite(o['E1']['dz_mean']['point']), o['E1']['dz_mean'])
check('B2 E1 per-seed: s2/s3 still assessed, s1 NOT_ASSESSABLE', o['E1']['dz_seed']['C4r5_s1']['decision'] == 'NOT_ASSESSABLE'
      and o['E1']['dz_seed']['C4r5_s2']['decision'] != 'NOT_ASSESSABLE')
e2p = o['E2']['L128_16-256']['dz_mean']
check('B2 E2 primary NOT_ASSESSABLE (chain order not paired)', e2p['decision'] == 'NOT_ASSESSABLE' and 'C4r5_s2_L128' in e2p['failing_units'], e2p)
e3 = o['E3']['L32']
check('B2 E3 L32 NOT_ASSESSABLE, failing H2 s3 + C4r5 s1 kept, B_h / B_c not re-averaged', e3['decision'] == 'NOT_ASSESSABLE'
      and {'C4r5h2_s3_L32', 'C4r5_s1_L32'} <= set(e3['failing_units']) and not np.isfinite(e3['B_h']['point']) and not np.isfinite(e3['B_c']['point']), e3['failing_units'])
check('B2 E3 L64 unaffected', o['E3']['L64']['decision'] != 'NOT_ASSESSABLE')
d = o['D_I5H1']
check('B2 layer D E1 NOT_ASSESSABLE with I5H1_s2_L128, seed mean nan', d['E1']['dz_mean']['decision'] == 'NOT_ASSESSABLE'
      and 'I5H1_s2_L128' in d['E1']['dz_mean']['failing_units'] and not np.isfinite(d['E1']['dz_mean']['point']))
check('B2 layer D logr L64 NOT_ASSESSABLE (missing I5H1_s1), B_i5 nan; L32 REPORTED', d['logr_L64']['status'] == 'NOT_ASSESSABLE'
      and 'I5H1_s1_L64' in d['logr_L64']['failing_units'] and not np.isfinite(d['logr_L64']['B_i5']['point']) and d['logr_L32']['status'] == 'REPORTED')
check('B2 layer D E2 unaffected by pilot quench damage', d['E2']['L128_16-256']['dz_mean']['decision'] != 'NOT_ASSESSABLE')

shutil.rmtree(TMP, ignore_errors=True)
print('ALL PASS' if not fails else f'FAILED: {fails}'); sys.exit(1 if fails else 0)
