"""EXP-2 colour_resample_small: independent colour resampling at the TRAINING sizes (L = 16, 24). Runner.

Design: Everything that defines the L = 128
experiment (E3, studies/colour_resample) is IMPORTED or READ, never copied or edited:
  * drive, periods, cycle windows, burn, chain count, J2, contract, nets + pinned hashes, arm definitions, rng_root:
    colour_resample/OUT/cfg_effective.json (hash pinned in cfg_small.json);
  * net loading with every provenance check and the intervention: crs_dxi.kernel_of (N13's own loader through
    spatial_groups/sgr.load_fmodel; crs.selfcheck; crs.ColourCut for the cut arm; the intact arm is the base kernel);
  * rollout: the frozen driven_xi/dxi.run_driven (initial state kernel_init_eq, burn at T_0, block-held schedule,
    record alignment, per-chain m, ec, mode powers), RNG label (rng_root, role, 'P<P>', L) exactly as dxi.run_job.
    Role names are E3's: emu_s<100 code + seed> (intact code 1, cut-rep code 2).
  The only change against E3 is L (16, 24 instead of 128) and the arm subset (intact, cut-rep).
Equilibrium points (cfg_small.json eq): h2hlib.rollout.eq_curve, kernel and microscopic reference with the same sizes,
temperatures, chains, burn and record length.

Usage (python -B):
  crs_small.py check                               design + provenance checks, job list, reference availability (CPU)
  crs_small.py run --out OUT [--worker i --nworkers n]   run this worker's share of the jobs (resumable; never overwrites)
  crs_small.py anchor --out OUT --chains B         sanity anchor: the SAME code path with the original rule on the net
                                                   and RNG label of an existing original-rule small-system rollout
                                                   (N15 drive_sensitivity Lscan_16_24, emu_s1, P = 200, L = 16)
Smoke options for run: --chains B --seeds 1 --sizes 16 --periods 200 --arms intact cut-rep --no-eq --eq-nrec N --eq-burn N
(a run whose chain count / eq lengths differ from cfg_small.json is marked smoke=true in every output).
Outputs: OUT/pred/<role>_P<P>_L<L>.npz (dxi arrays + meta), OUT/eq/<role>_L<L>.npz, OUT/eq/ref_L<L>.npz, OUT/done/<id>.json.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
CRS = NEXT / 'colour_resample'
sys.path.insert(0, str(CRS))
import crs_dxi  # noqa: E402  (frozen adapter; import only; its install() is NOT called, so dxi.run_driven stays dxi's own)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from h2hlib.rollout import eq_curve  # noqa: E402
from h2hlib.sim import DEV, TAU  # noqa: E402

dxi = crs_dxi.dxi
RUN_DRIVEN = dxi.run_driven
assert RUN_DRIVEN.__module__ == 'dxi', 'dxi.run_driven was replaced'
HOST = socket.gethostname()
N15 = NEXT / 'drive_sensitivity' / 'OUT_Lscan_16_24'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_design(verify=True):
    """(design = cfg_small.json, base = the frozen E3 cfg). Raises unless the base cfg / lock hashes equal the pinned
    ones, the base cfg passes crs_dxi.check_cfg and the design is a subset of it."""
    d = json.loads((HERE / 'cfg_small.json').read_text()); b = d['base']
    cp, lp = (HERE / b['cfg']).resolve(), (HERE / b['lock']).resolve()
    if verify and (sha256(cp) != b['cfg_sha256'] or sha256(lp) != b['lock_sha256']):
        raise RuntimeError('the E3 cfg_effective.json / LOCK.json differ from the hashes pinned in cfg_small.json')
    cfg = json.loads(cp.read_text()); crs_dxi.check_cfg(cfg)
    bad = [a for a in d['arms'] if a not in cfg['arms'] or cfg['arms'][a]['model'] != 'AR4-RF5-retrain']
    if bad or 'intact' not in d['arms'] or cfg['arms']['intact'].get('cut') or cfg['arms']['cut-rep']['cut'] != dict(mode='rep', assign=[0, 1, 2, 3]):
        raise RuntimeError(f'arms {bad}: not E3 arms of AR4-RF5-retrain / intact or cut-rep definition changed')
    if not set(d['seeds']) <= set(cfg['models']['AR4-RF5-retrain']['seeds']) or not set(d['periods']) <= {r['P'] for r in cfg['periods']}:
        raise RuntimeError('seeds / periods are not a subset of E3')
    if not set(d['sizes']) <= set(cfg['small_sizes']) or d['chains'] != cfg['chains']:
        raise RuntimeError('sizes must be small_sizes of E3 (reference runs exist) and chains must equal E3')
    return d, cfg


def role_of(cfg, arm, seed):
    r = f"emu_s{100 * int(cfg['arms'][arm]['code']) + int(seed)}"
    if cfg['role_map'][r] != dict(arm=arm, seed=int(seed), model='AR4-RF5-retrain'):
        raise RuntimeError(f'{r}: role_map mismatch')
    return r


def jobs_of(d, cfg, a=None):
    """Drive jobs (arm, seed, P, L), equilibrium jobs (arm, seed, L) and the equilibrium reference (L). cost = rough
    relative seconds (forward passes x site factor), only used to balance the workers."""
    g = lambda k, default: default if a is None or getattr(a, k, None) is None else getattr(a, k)
    arms, seeds, sizes, periods = g('arms', d['arms']), g('seeds', d['seeds']), g('sizes', d['sizes']), g('periods', d['periods'])
    chains = g('chains', d['chains']); J = []
    passes = lambda arm: 10 if cfg['arms'][arm].get('cut') else 4   # forward passes per step (ColourCut.passes for assign 0,1,2,3)
    for L in sizes:
        for arm in arms:
            for s in seeds:
                role = role_of(cfg, arm, s)
                for P in periods:
                    p = dxi.proto_of(cfg, P); nb = cfg['burn'] + p['period'] * p['n_periods'] // TAU
                    J.append(dict(kind='drive', id=f'{role}_P{P}_L{L}', role=role, arm=arm, seed=s, P=P, L=L, chains=chains, blocks=nb,
                                  file=f'pred/{role}_P{P}_L{L}.npz', cost=nb * passes(arm) * (1 + (L / 16) ** 2) / 2))
                if g('eq', True):
                    e = d['eq']; nb = g('eq_burn', e['burn']) + g('eq_nrec', e['nrec']); ch = g('chains', e['chains'])
                    J.append(dict(kind='eq', id=f'eq_{role}_L{L}', role=role, arm=arm, seed=s, L=L, chains=ch, burn=g('eq_burn', e['burn']),
                                  nrec=g('eq_nrec', e['nrec']), blocks=nb, file=f'eq/{role}_L{L}.npz', cost=nb * passes(arm) * (1 + (L / 16) ** 2)))
        if g('eq', True):
            e = d['eq']
            J.append(dict(kind='eqref', id=f'eq_ref_L{L}', role='ref', L=L, chains=g('chains', e['chains']), burn=g('eq_burn', e['burn']),
                          nrec=g('eq_nrec', e['nrec']), blocks=g('eq_burn', e['burn']) + g('eq_nrec', e['nrec']), file=f'eq/ref_L{L}.npz', cost=1.))
    smoke = chains != d['chains'] or g('eq_burn', d['eq']['burn']) != d['eq']['burn'] or g('eq_nrec', d['eq']['nrec']) != d['eq']['nrec']
    for j in J:
        j['smoke'] = bool(smoke)
    return J


def share(J, i, n):
    """Deterministic balance: jobs by decreasing cost, each to the currently least-loaded worker."""
    load = [0.] * n; mine = []
    for j in sorted(J, key=lambda j: (-j['cost'], j['id'])):
        w = min(range(n), key=lambda k: (load[k], k)); load[w] += j['cost']
        if w == i:
            mine.append(j)
    return mine


def publish(out, rel, arrs):
    """Deterministic npz (dxi.savez_det) published by exclusive hard link: an existing result is never overwritten."""
    dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True); (out / 'tmp').mkdir(exist_ok=True)
    tmp = out / 'tmp' / f'{dst.stem}.{HOST}.{os.getpid()}.npz'; dxi.savez_det(tmp, **arrs)
    try:
        os.link(tmp, dst); new = True
    except FileExistsError:
        new = False
    tmp.unlink(); return new


def reference_check(d, cfg, verbose=False):
    """The microscopic references of the drive: E3's locked pred/small_P<P>_L<L>.npz. Membership + hash through the E3
    lock; meta protocol / burn / chains must equal the protocol this experiment runs. Returns {(P, L): path}."""
    from h2hlib import lock
    out = (HERE / d['base']['out']).resolve(); Lk = lock.Locked(out / 'LOCK.json', out); ok = {}
    for P in d['periods']:
        for L in d['sizes']:
            rel = d['reference'].format(P=P, L=L); p = Lk.path(rel); m = json.loads(str(np.load(p)['meta']))
            want = dict(burn=cfg['burn'], chains=cfg['chains'], family='micro', protocol=dxi.proto_of(cfg, P))
            bad = [k for k, v in want.items() if m.get(k) != v]
            if bad:
                raise RuntimeError(f'{rel}: reference meta differs from the protocol in {bad}')
            ok[(P, L)] = p
            if verbose:
                print(f'reference P{P} L{L}: {p}  locked hash ok; protocol, burn {m["burn"]}, chains {m["chains"]} match; rng {m["rng_label"]}')
    return ok


def run_job(d, cfg, out, j, log):
    t0 = time.time(); dev = torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'
    meta = dict(job=j['id'], kind=j['kind'], L=j['L'], chains=j['chains'], smoke=j['smoke'], study='colour_resample_small')
    if j['kind'] == 'eqref':
        e = d['eq']; label = (e['label'], 'ref', j['L'])
        c = eq_curve('truth', None, j['L'], e['T'], j['chains'], j['burn'], j['nrec'], 'ref', J2=cfg['J2'], label=e['label'])
        meta.update(T=e['T'], burn=j['burn'], nrec=j['nrec'], family='micro', rng_label=repr(label)); arrs = dict(c, T=np.asarray(e['T'], float))
    else:
        kernel, sha = crs_dxi.kernel_of(cfg, j['role'])     # provenance checks; selfcheck + ColourCut for the cut arm
        cut = cfg['kernels'][j['role']].get('cut')
        if (cut is None) != (j['arm'] == 'intact') or (cut is not None and not isinstance(kernel, crs_dxi.crs.ColourCut)):
            raise RuntimeError(f"{j['id']}: kernel / arm mismatch")
        meta.update(role=j['role'], arm=j['arm'], seed=j['seed'], cut=cut, net_sha256=sha, family='emu',
                    passes_per_step=int(getattr(kernel, 'passes', getattr(kernel, 'ar', 4))))
        if j['kind'] == 'drive':
            p = dxi.proto_of(cfg, j['P']); label = (cfg['rng_root'], j['role'], f"P{j['P']}", j['L']); (out / 'ckpt').mkdir(exist_ok=True)
            r = RUN_DRIVEN('emu', kernel, j['L'], p, j['chains'], cfg['burn'], label, J2=cfg['J2'], ckpt=out / 'ckpt' / f"{j['id']}.pt",
                           ckpt_min_s=cfg['jobs']['ckpt_min_s'], seg_max=cfg['jobs']['seg_max'], chunk=cfg['fft_chunk'],
                           log=(lambda s: log(f"{j['id']}: {s}")) if os.environ.get('CRS_SMALL_VERBOSE') else None)
            meta.update(burn=cfg['burn'], protocol=p, rng_label=repr(label)); arrs = r
        else:
            e = d['eq']; label = (e['label'], j['role'], j['L'])
            c = eq_curve('emu', kernel, j['L'], e['T'], j['chains'], j['burn'], j['nrec'], j['role'], label=e['label'])
            meta.update(T=e['T'], burn=j['burn'], nrec=j['nrec'], rng_label=repr(label)); arrs = dict(c, T=np.asarray(e['T'], float))
    crs_dxi.sgr.check_finite(arrs, j['L'])   # a non-finite result is never published
    new = publish(out, j['file'], dict(arrs, meta=json.dumps(meta, sort_keys=True)))
    rec = dict(meta, host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=dev, seconds=time.time() - t0, blocks=j['blocks'],
               published=new, sha256=sha256(out / j['file']), finished_utc=time.strftime('%F %T', time.gmtime()))
    (out / 'done').mkdir(exist_ok=True); tmp = out / 'done' / f".{j['id']}.{os.getpid()}.tmp"; tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, out / 'done' / f"{j['id']}.json"); return rec


def stage_run(a):
    d, cfg = load_design(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); (out / 'logs').mkdir(exist_ok=True)
    reference_check(d, cfg); J = jobs_of(d, cfg, a)
    if DEV != 'cuda' and not J[0]['smoke']:
        raise RuntimeError('the full run needs a GPU (H2H_DEVICE=cuda); device is ' + DEV)
    mine = share(J, a.worker, a.nworkers)
    eff = dict(design=d, args={k: v for k, v in vars(a).items() if k != 'fn'}, n_jobs=len(J), smoke=J[0]['smoke'], device=DEV)
    ce = out / 'run_effective.json'
    if not ce.exists():
        tmp = out / f'.run_effective.{HOST}.{os.getpid()}.tmp'; tmp.write_text(json.dumps(dict(eff, args=None, jobs=[j['id'] for j in J]), indent=1, sort_keys=True))
        try:
            os.link(tmp, ce)
        except FileExistsError:
            pass
        tmp.unlink()
    if json.loads(ce.read_text())['jobs'] != [j['id'] for j in J]:
        raise RuntimeError(f'{ce}: this OUT was started with another job list')

    def log(s):
        print(f"{time.strftime('%F %T')} w{a.worker}/{a.nworkers} {s}", flush=True)
    log(f'device {DEV} ({torch.cuda.get_device_name() if DEV == "cuda" else "cpu"}), {len(mine)}/{len(J)} jobs, smoke={J[0]["smoke"]}')
    for j in mine:
        if (out / 'STOP').exists():
            log('STOP file: leaving'); return 0
        if (out / j['file']).exists() and (out / 'done' / f"{j['id']}.json").exists():
            log(f"{j['id']}: done already"); continue
        r = run_job(d, cfg, out, j, log)
        log(f"{j['id']}: {r['seconds']:.1f} s, {1e3 * r['seconds'] / r['blocks']:.2f} ms/block, chains {j['chains']}")
    log('worker finished'); return 0


def stage_check(a):
    d, cfg = load_design(); print('design ok; base cfg', d['base']['cfg_sha256'][:16], 'lock', d['base']['lock_sha256'][:16], '; device', DEV)
    try:
        n = crs_dxi.freeze_check(CRS / 'FREEZE_MANIFEST.json', CRS / 'cfg.json'); print(f'E3 freeze manifest: {n} files unchanged (crs.py, crs_dxi.py, dxi.py, libraries, nets)')
    except Exception as e:   # reported, not fatal: the manifest belongs to E3
        print('E3 freeze manifest check FAILED:', str(e)[:500])
    reference_check(d, cfg, verbose=True)
    for arm in d['arms']:
        for s in d['seeds']:
            r = role_of(cfg, arm, s); k = cfg['kernels'][r]; p = dxi.inh.resolve_from(dxi.HERE, k['net'])
            print(f"{arm:8s} seed {s} role {r}: {p.relative_to(NEXT)} sha256 {'ok' if sha256(p) == k['sha256'] else 'MISMATCH'} cut {k.get('cut')}")
    J = jobs_of(d, cfg, a); print(f'{len(J)} jobs: ' + ', '.join(f"{k} {sum(j['kind'] == k for j in J)}" for k in ('drive', 'eq', 'eqref')))
    for P in d['periods']:
        p = dxi.proto_of(cfg, P); print(f"P{P}: n_periods {p['n_periods']}, window cycles {p['window_start']}..{p['n_periods'] - 1}, rec_every {p['rec_every']}, blocks {cfg['burn']} + {P * p['n_periods'] // TAU}")
    return 0


def stage_anchor(a):
    """Original sampling rule through THIS runner's code path (RUN_DRIVEN, publish) on the net, protocol and RNG label
    of an existing original-rule rollout at a training size: N15 Lscan_16_24, emu_s1 (the main AR4-RF5 model, seed 1),
    P = 200, L = 16 (existing file: 1,320 chains, RTX A6000). crs_small_post.py anchor compares the statistics."""
    out = Path(a.out).resolve(); (out / 'anchor').mkdir(parents=True, exist_ok=True)
    cfg = json.loads((N15 / 'cfg_effective.json').read_text()); role, P, L = 'emu_s1', 200, 16
    kernel, sha = crs_dxi._orig_kernel_of(cfg, role); p = dxi.proto_of(cfg, P); label = (cfg['rng_root'], role, f'P{P}', L); t0 = time.time()
    ex = json.loads(str(np.load(N15 / f'pred/{role}_P{P}_L{L}.npz')['meta']))
    if ex['protocol'] != p or ex['net_sha256'] != sha or ex['rng_label'] != repr(label) or ex['burn'] != cfg['burn']:
        raise RuntimeError('anchor: the existing file is not this protocol / net / label')
    out_keep = None
    if a.keep:   # the same net through crs.ColourCut mode 'keep' (generic sampler, one replica) from the same generator state
        crs_dxi.crs.selfcheck(kernel); out_keep = RUN_DRIVEN('emu', crs_dxi.crs.ColourCut(kernel, 'keep'), L, p, a.chains, cfg['burn'], label, J2=cfg['J2'], chunk=cfg['fft_chunk'])
    r = RUN_DRIVEN('emu', kernel, L, p, a.chains, cfg['burn'], label, J2=cfg['J2'], chunk=cfg['fft_chunk'])
    if out_keep is not None:
        same = all(np.array_equal(r[k], out_keep[k], equal_nan=True) for k in r); print(f"ColourCut 'keep' vs intact sampler over the whole rollout: {'bit-identical' if same else 'DIFFERENT'}", flush=True)
        if not same:
            raise RuntimeError("anchor: ColourCut 'keep' differs from the intact sampler")
    meta = dict(job=f'anchor_{role}_P{P}_L{L}', chains=a.chains, burn=cfg['burn'], protocol=p, net_sha256=sha, rng_label=repr(label), family='emu', device=DEV)
    f = out / 'anchor' / f'{role}_P{P}_L{L}_B{a.chains}.npz'
    if f.exists():
        f.unlink()   # anchor outputs are scratch of the smoke, inside this experiment's own OUT
    dxi.savez_det(f, meta=json.dumps(meta, sort_keys=True), **r)
    print(f'anchor rollout {f} ({time.time() - t0:.0f} s, device {DEV}, chains {a.chains})', flush=True); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--chains', type=int); p.add_argument('--seeds', type=int, nargs='+'); p.add_argument('--sizes', type=int, nargs='+')
        p.add_argument('--periods', type=int, nargs='+'); p.add_argument('--arms', nargs='+'); p.add_argument('--no-eq', dest='eq', action='store_false', default=None)
        p.add_argument('--eq-burn', type=int); p.add_argument('--eq-nrec', type=int)
    p = sub.add_parser('check'); common(p); p.set_defaults(fn=stage_check)
    p = sub.add_parser('run'); common(p); p.add_argument('--out', required=True); p.add_argument('--worker', type=int, default=0); p.add_argument('--nworkers', type=int, default=1); p.set_defaults(fn=stage_run)
    p = sub.add_parser('anchor'); p.add_argument('--out', required=True); p.add_argument('--chains', type=int, required=True); p.add_argument('--keep', action='store_true'); p.set_defaults(fn=stage_anchor)
    a = ap.parse_args(argv)
    if getattr(a, 'chains', None) and a.chains % 3:
        raise SystemExit('chains must be a multiple of 3 (initial-state strata)')
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
