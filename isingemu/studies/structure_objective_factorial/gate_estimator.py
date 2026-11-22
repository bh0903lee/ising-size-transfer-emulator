"""Estimator gate of the r1 objective on the exact 625-state system under production settings (fixed block design).

  python gate_estimator.py OUT.jsonl ar C K shift BLOCK [stats]      # one prespecified block of NREP_BLOCK updates
  python gate_estimator.py combine OUT.jsonl KEY                       # judge a setting from exactly NBLOCKS blocks
     ar     1 or 4;  C chains per temperature (production 384 -> 128 per group);  K credit window (= production K/tau x gate tau)
     shift  reference = exact G + shift * scale for every statistic (mismatch in units of the production stat_scales)
     BLOCK  block id 0..NBLOCKS-1 (own persistent chains and generator label)
     stats  'all' (8 statistics incl. rho(1), production weights) or 'lin' (only the linear statistic e)
Fixed design: NBLOCKS = 8 independent blocks x UPDATES_PER_BLOCK = 500 successive persistent updates each, fixed before
the run; a setting is judged ONLY from exactly 8 valid blocks (`validate_blocks`: ids 0..7 matching the stored id, 500
updates each, identical gex / R_exact / lambda2 / setting fingerprint / code hash, finite) -> otherwise status
'invalid_design' and no verdict; never from more or fewer blocks -> no optional stopping. Statistics are computed at BLOCK level: each block gives one mean gradient, one bias-along-exact value and one mean
R_unbiased; means and SEs over the 8 block values (df = 7).
Gate criteria (preregistration):
  (a) block-level z^2 mean <= 2 x E[t_7^2] = 2.8 and fraction |z| > 3 <= 0.05 (t_7: P(|t| > 3) = 0.02);
  (b) |b| <= max(0.15, 2 SE_b) and |b| + 2 SE_b <= 0.5 (a 50 % bias cannot pass);
  (c) block-mean R_unbiased within 3 SE of the exact R.
Blocks are written to $GATE_BLOCKS_DIR (default: $ISEMU_WORK/gate/blocks); the released blocks are read with
GATE_BLOCKS_DIR=<data root>/structure_objective_factorial/estimator_check/blocks_r4.
Fixed: W = 32, lags (1, 4, 16), production stat_scales, temperatures (2.3, 2.7), sticky slowly-mixing nets.
"""
import os, sys, json, math, time
import numpy as np
import torch

import isingemu
isingemu.use('structure_objective_factorial')
HERE = os.path.dirname(os.path.abspath(__file__))
import fcore, exact2x2  # noqa: E402
from rollout_stats import R1Objective  # noqa: E402

DEV = 'cuda'
SCALES = {"U4": 0.01, "logm2": 0.02, "e": 0.005, "logS1": 0.03, "logS11": 0.03, "rho": 0.02}
LAGS = (1, 4, 16)        # odd lag 1 included
NBLOCKS, NREP_BLOCK = 8, 500
UPDATES_PER_BLOCK = NREP_BLOCK
TEMPS = [2.3, 2.7]


def main():
    fcore.require_cuda()
    out, ar, C, K, shift, block = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
    which = sys.argv[7] if len(sys.argv) > 7 else 'all'
    if not 0 <= block < NBLOCKS:
        raise SystemExit(f'block id must be in 0..{NBLOCKS - 1}')
    nrep = NREP_BLOCK
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    net = exact2x2.sticky_net(ar, device=DEV)
    S = exact2x2.all_states(DEV, torch.float64)
    obs = fcore.Obs(LAGS)
    weights = {n: 1.0 for n in SCALES}
    if which == 'lin':
        weights = {n: (1.0 if n == 'e' else 0.0) for n in SCALES}
    names = fcore.stat_names(obs)
    key = lambda n: 'rho' if n.startswith('rho') else n
    w = torch.tensor([weights[key(n)] for n in names], dtype=torch.float64, device=DEV)
    sc = torch.tensor([SCALES[key(n)] for n in names], dtype=torch.float64, device=DEV)
    net.double()
    lam2 = [exact2x2.lambda2(net, T, S) for T in TEMPS]
    with torch.no_grad():
        G0 = torch.stack([fcore.stats_from_moments(exact2x2.moments(exact2x2.full_kernel(net, T, S), S, obs), obs) for T in TEMPS])
    ref = G0 + shift * sc
    Rex, gex = 0., 0.
    for i, T in enumerate(TEMPS):
        fun = lambda P, i=i: (w * ((fcore.stats_from_moments(exact2x2.moments(P, S, obs), obs) - ref[i]) / sc) ** 2).mean() / len(TEMPS)
        v, gr, _ = exact2x2.exact_grad(net, T, S, fun)
        Rex += v
        gex = gex + gr
    net.float()
    cfg = dict(lags=list(LAGS), stat_weights=weights, stat_scales=SCALES, sizes=[4], temps=TEMPS, chains=C, K={'4': K}, W=32,
               burn={'4': 400}, mem_gb=1.0)
    refs = {4: dict(fnames=np.array(obs.fnames), temps=np.array(TEMPS), stats=ref.cpu().numpy())}
    part = str(block)
    obj = R1Objective(net, refs, cfg, f'gate4|ar{ar}|C{C}|K{K}|{shift}|{which}|block{block}', DEV)
    ests, Ru, Rp = [], [], []
    for r in range(nrep):
        for p in net.parameters():
            p.grad = None
        d = obj.step(net, 1.0)
        ests.append(torch.cat([p.grad.reshape(-1) for p in net.parameters()]).double())
        Ru.append(d['R_unbiased'])
        Rp.append(d['R_plugin'])
    E = torch.stack(ests)
    key = f'ar{ar}_C{C}_K{K}_sh{shift}_{which}'
    bdir = blocks_dir_default()
    os.makedirs(bdir, exist_ok=True)
    fp = dict(ar=ar, C=C, K=K, shift=shift, stats=which, W=32, lags=list(LAGS), temps=TEMPS, scales=SCALES, nrep=nrep)
    torch.save(dict(E=E.cpu(), gex=gex.cpu(), Ru=Ru, Rp=Rp, Rex=Rex, lam2=lam2, seconds=time.time() - t0, block=block,
                    fingerprint=fp, code_hash=code_fingerprint()),
               os.path.join(bdir, f'{key}_block{block}.pt'))
    res = dict(ar=ar, C=C, K=K, shift=shift, stats=which, lambda2=lam2, R_exact=Rex, block=block,
               **metrics(E, gex, Ru, Rp), seconds=time.time() - t0, peak_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
               note='single block: update-level statistics, NOT a gate judgement (see combine)')
    print(json.dumps(res), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(res) + '\n')


def metrics(E, gex, Ru, Rp):
    nrep = E.shape[0]
    mu, sd = E.mean(0), E.std(0)
    se = sd / math.sqrt(nrep)
    z = (mu - gex) / se.clamp_min(1e-30)
    b = float((mu - gex) @ gex / gex.norm() ** 2)
    bse = float((((E - gex) @ gex) / gex.norm() ** 2).std() / math.sqrt(nrep))
    r = dict(nrep=nrep, R_unbiased_mean=float(np.mean(Ru)), R_unbiased_se=float(np.std(Ru, ddof=1) / math.sqrt(nrep)),
             R_plugin_mean=float(np.mean(Rp)), grad_norm_exact=float(gex.norm()),
             rel_err=float((mu - gex).norm() / gex.norm()), rel_err_se=float(se.norm() / gex.norm()),
             cosine=float(torch.nn.functional.cosine_similarity(mu, gex, 0)), mean_z2=float((z ** 2).mean()),
             frac_absz_gt3=float((z.abs() > 3).double().mean()), robust_z2=float((z ** 2).median() / 0.4549),
             bias_along_exact=b, bias_along_exact_se=bse, snr_single=float(gex.norm() / sd.norm()))
    return r


def blocks_dir_default():
    return os.environ.get('GATE_BLOCKS_DIR') or str(isingemu.work_path('gate/blocks'))


def code_fingerprint():
    """sha256 of the files that define the estimator and this gate (rollout_stats.py, fcore.py, fmodel.py, exact2x2.py,
    gate_estimator.py)."""
    import hashlib
    hh = hashlib.sha256()
    for f in ('rollout_stats.py', 'fcore.py', 'fmodel.py', 'exact2x2.py', 'gate_estimator.py'):
        hh.update(open(os.path.join(HERE, f), 'rb').read())
    return hh.hexdigest()


def validate_blocks(files, key):
    """Enforce the fixed design. Returns (ok, problems, loaded blocks). Requirements: exactly NBLOCKS files with ids
    0..NBLOCKS-1, each E.shape[0] == UPDATES_PER_BLOCK, stored block id == filename id, identical gex / Rex / lambda2 /
    fingerprint across blocks, identical code_hash when present (blocks without it are accepted only if ALL lack it),
    finite arrays and R values."""
    problems = []
    have = sorted(files)
    if have != list(range(NBLOCKS)):
        problems.append(f'blocks present {have}, required 0..{NBLOCKS - 1}')
        return False, problems, []
    P = []
    for b in have:
        try:
            P.append(torch.load(files[b]))
        except Exception as e:
            problems.append(f'block {b}: unreadable ({e!r})')
    if problems:
        return False, problems, []
    ref = P[0]
    for b, p in zip(have, P):
        E = p['E']
        if E.shape[0] != UPDATES_PER_BLOCK:
            problems.append(f'block {b}: {E.shape[0]} updates != {UPDATES_PER_BLOCK}')
        if p.get('block') != b:
            problems.append(f'block {b}: stored id {p.get("block")} != filename id')
        if not (torch.isfinite(E).all() and torch.isfinite(p['gex']).all() and np.isfinite(p['Ru']).all() and np.isfinite(p['Rp']).all()):
            problems.append(f'block {b}: non-finite values')
        if E.shape[1] != ref['E'].shape[1] or not torch.equal(p['gex'], ref['gex']) or p['Rex'] != ref['Rex'] or p['lam2'] != ref['lam2']:
            problems.append(f'block {b}: gex / Rex / lambda2 differ from block 0 (different net or setting)')
        if p.get('fingerprint') != ref.get('fingerprint'):
            problems.append(f'block {b}: setting fingerprint differs')
        if p.get('code_hash') != ref.get('code_hash'):
            problems.append(f'block {b}: code hash differs')
        if len(p['Ru']) != UPDATES_PER_BLOCK or len(p['Rp']) != UPDATES_PER_BLOCK:
            problems.append(f'block {b}: R diagnostics length != {UPDATES_PER_BLOCK}')
    if ref.get('fingerprint') is not None:
        fp = ref['fingerprint']
        exp = dict(ar=fp['ar'], C=fp['C'], K=fp['K'], shift=fp['shift'], stats=fp['stats'])
        kk = f"ar{exp['ar']}_C{exp['C']}_K{exp['K']}_sh{exp['shift']}_{exp['stats']}"
        if kk != key:
            problems.append(f'fingerprint {kk} != key {key}')
    return not problems, problems, P


def gate_pass(r, R_exact):
    """Gate criteria on block-level statistics (df = NBLOCKS - 1)."""
    nu = NBLOCKS - 1
    a = r['mean_z2'] <= 2 * nu / (nu - 2) and r['frac_absz_gt3'] <= 0.05
    b = abs(r['bias_along_exact']) <= max(0.15, 2 * r['bias_along_exact_se']) and \
        abs(r['bias_along_exact']) + 2 * r['bias_along_exact_se'] <= 0.5
    c = abs(r['R_unbiased_mean'] - R_exact) <= 3 * r['R_unbiased_se']
    return dict(a_z2=a, b_bias=b, c_R=c, passed=bool(a and b and c))


def combine(out, key, blocks_dir=None):
    """Judge one setting from exactly NBLOCKS prespecified blocks; block-level means and SEs."""
    import glob
    bdir = blocks_dir or blocks_dir_default()
    files = {int(f.rsplit('_block', 1)[1][:-3]): f for f in glob.glob(os.path.join(bdir, f'{key}_block*.pt'))}
    ok, problems, P = validate_blocks(files, key)
    if not ok:
        r = dict(key=key, status='invalid_design', problems=problems, blocks_present=sorted(files), required=NBLOCKS,
                 updates_per_block=UPDATES_PER_BLOCK, note='no gate verdict')
        print(json.dumps(r), flush=True)
        with open(out, 'a') as fh:
            fh.write(json.dumps(r) + '\n')
        return r
    legacy = P[0].get('code_hash') is None
    gex = P[0]['gex'].double()
    Rex = P[0]['Rex']
    M = torch.stack([p['E'].double().mean(0) for p in P])                      # [B, params] block mean gradients
    bias_b = ((M - gex) @ gex / gex.norm() ** 2).numpy()                        # per-block bias along exact
    Ru_b = np.array([np.mean(p['Ru']) for p in P])
    Rp_b = np.array([np.mean(p['Rp']) for p in P])
    B = len(P)
    mu = M.mean(0)
    se = M.std(0, unbiased=True) / math.sqrt(B)
    z = (mu - gex) / se.clamp_min(1e-30)
    r = dict(key=key, status='complete', blocks=B, updates_per_block=[p['E'].shape[0] for p in P], R_exact=Rex,
             lambda2=P[0]['lam2'], R_unbiased_mean=float(Ru_b.mean()), R_unbiased_se=float(Ru_b.std(ddof=1) / math.sqrt(B)),
             R_unbiased_blocks=Ru_b.tolist(), R_plugin_mean=float(Rp_b.mean()), grad_norm_exact=float(gex.norm()),
             rel_err=float((mu - gex).norm() / gex.norm()), cosine=float(torch.nn.functional.cosine_similarity(mu, gex, 0)),
             mean_z2=float((z ** 2).mean()), frac_absz_gt3=float((z.abs() > 3).double().mean()),
             bias_along_exact=float(bias_b.mean()), bias_along_exact_se=float(bias_b.std(ddof=1) / math.sqrt(B)),
             bias_blocks=bias_b.tolist(), snr_single=float(gex.norm() / torch.cat([p['E'] for p in P]).double().std(0).norm()),
             seconds=sum(p['seconds'] for p in P), design=dict(nblocks=NBLOCKS, updates_per_block=UPDATES_PER_BLOCK),
             code_hash=P[0].get('code_hash'), legacy_blocks_without_hash=legacy, blocks_dir=os.path.basename(os.path.normpath(bdir)))
    r['gate'] = gate_pass(r, Rex)
    print(json.dumps(r), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(r) + '\n')
    return r


if __name__ == '__main__':
    if sys.argv[1] == 'combine':
        combine(sys.argv[2], sys.argv[3])
    else:
        main()
