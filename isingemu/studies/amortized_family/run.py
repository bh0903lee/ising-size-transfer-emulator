"""Amortized family-emulator pipeline. Usage:

  python run.py CONFIG.json STAGE [STAGE ...] [--out DIR]
  stages: design tref data train eval fss ctxcurve summary   (or: all)

Outputs go to DIR (default: config['out'], relative to the working directory).
Resume and provenance rules:
  * every stage has a fingerprint = hash(its config section, upstream fingerprints); fingerprints.json stores them and
    a stage REFUSES to run if its stored fingerprint differs (changed config -> use a new out directory);
  * every output embeds the fingerprint of the stage that wrote it; summary refuses stale outputs;
  * outputs are written atomically and the manifest entry is written before the output, so a present output always
    has its manifest records; a unit is skipped only if its final output (prediction json) exists;
  * checkpoints are bound to their training manifest (data-file sha256, training block ids, fingerprint) and to their
    own sha256; load_model() verifies all of these.
Tref gate: systems whose tref status is not 'refined' (or Tref not finite) abort the run (tref.on_fail =
'abort', default) or are excluded explicitly (on_fail = 'exclude', listed in excluded.json and in the summary).
Information contract per method is in fam/model.py MODES, INFO below and every prediction file.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('amortized_family')
HERE = Path(__file__).resolve().parent

from fam import data, evaluate, fss_bridge, score, systems, train as trainmod  # noqa: E402
from fam.model import MODES, oracle_code  # noqa: E402
from fam.systems import System, by_split, check_manifest, code_true, family_design  # noqa: E402
from fam.util import (DEV, TAU, assert_finite_T, atomic_savez, atomic_torch_save, dump_json, fingerprint, load_json,  # noqa: E402
                      set_determinism, sha_file)

INFO = {f'family_{m}': ('Conditional C4r5 emulator trained on training systems only; system code: ' + s['sees'] +
                        '. Query temperatures T = Tref_small * (1 + offsets) (Tref_small: L8/L16 micro U4 crossing). '
                        'No target-system training, no calibration, no large-size data.')
        for m, s in MODES.items()}
INFO.update({
    'gp_fss': 'small-system GP/polynomial FSS (small-only, selection on small validation chains) fitted per target '
              'on its own micro L = 8, 16, 24 moment summaries (role fsssmall, tag fine).',
    'gp_fss_tcscan': 'small-system GP/polynomial FSS fitted on the Tref scan data only (role tcscan, stage 1, all tref '
                     'sizes on one T grid) that every method already paid for: no additional target-specific simulation.',
    'gp_fss_x': 'as gp_fss with a budget ladder: L = 8, 16, 24 micro budget (site updates) = multiple x of one amortised '
                'context realisation (role fsssmall, tag x<multiple>); abstains when fss gates fail.',
    'truth_micro': 'Same-size microscopic heat-bath reference (role truth), same estimator and chain layout.',
})
STAGE_DEPS = dict(design=[], tref=['design'], data=['tref'], train=['data'], truth=['tref'], eval=['train', 'truth'],
                  fss=['data'], ctxcurve=['train'])


OUT_OVERRIDE = None


def out_dir(cfg):
    d = Path(OUT_OVERRIDE or cfg['out']).resolve()
    d.mkdir(parents=True, exist_ok=True)
    fss_bridge.OUT_ROOT = d
    return d


# ---------------------------------------------------------------------- fingerprints
def stage_config(cfg, stage):
    if stage == 'design':
        return dict(cfg=cfg['design'], box=[systems.JY_TRAIN, systems.J2_TRAIN, systems.MIN_SEP, systems.N_LHS_CANDIDATES])
    if stage == 'truth':
        return {k: cfg['eval'][k] for k in ('sizes', 'offsets', 'chains', 'burn', 'nrec')}
    if stage == 'eval':
        return dict(eval=cfg['eval'], modes=cfg['modes'], seeds=cfg['seeds'], m6=cfg.get('m6', {}),
                    m6_defaults=score.M6_RULES)  # decision rules are fixed with the evaluation
    if stage == 'fss':
        return dict(fss=cfg['fss'], sizes=cfg['eval']['sizes'], offsets=cfg['eval']['offsets'])
    if stage == 'train':
        return dict(train=cfg['train'])
    return cfg[stage]


# ---------------------------------------------------------------------- parallel workers (main run)
import contextlib  # noqa: E402
import fcntl  # noqa: E402
import os  # noqa: E402


@contextlib.contextmanager
def locked(path):
    """Exclusive inter-process lock for read-modify-write of shared json files (manifest, fingerprints, timing)."""
    with open(str(path) + '.lock', 'w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def shard():
    """FAMILY_SHARD = 'k/N' -> (k, N); default (0, 1). Work items are split deterministically between N workers."""
    s = os.environ.get('FAMILY_SHARD', '0/1')
    k, n = (int(x) for x in s.split('/'))
    if not 0 <= k < n:
        raise ValueError(s)
    return k, n


def assign(items, costs):
    """Deterministic longest-processing-time assignment of the FULL item list (independent of what is done):
    returns the set of indices owned by this worker."""
    k, n = shard()
    load, own = [0.] * n, set()
    for i in sorted(range(len(items)), key=lambda i: (-costs[i], repr(items[i]))):
        j = min(range(n), key=lambda j: (load[j], j))
        load[j] += costs[i]
        if j == k:
            own.add(i)
    return own


def fp(cfg, stage):
    return fingerprint(dict(stage=stage, cfg=stage_config(cfg, stage), up={d: fp(cfg, d) for d in STAGE_DEPS[stage]}))


def claim_fp(cfg, stage):
    """Record the stage fingerprint, or refuse if the directory holds outputs of a different configuration."""
    p = out_dir(cfg) / 'fingerprints.json'
    f = fp(cfg, stage)
    with locked(p):
        old = load_json(p) if p.exists() else {}
        if stage in old and old[stage] != f:
            raise RuntimeError(f'config of stage {stage!r} changed since outputs were written in {out_dir(cfg)} '
                               f'({old[stage]} -> {f}); refusing to resume. Use a new "out" directory.')
        old[stage] = f
        dump_json(old, p)
    return f


# ---------------------------------------------------------------------- systems / manifest
def load_systems(cfg, active=True):
    sy = [System(**s) for s in load_json(out_dir(cfg) / 'systems.json')['systems']]
    if active:
        ex = excluded(cfg)
        sy = [s for s in sy if s.name not in ex]
    return sy


def excluded(cfg):
    p = out_dir(cfg) / 'excluded.json'
    return set(load_json(p)['systems']) if p.exists() else set()


def _append_manifest(cfg, entries):
    """Add block records (dedup by id). Called after each unit's simulation and BEFORE its output file is saved."""
    p = out_dir(cfg) / 'manifest.json'
    with locked(p):
        old = load_json(p) if p.exists() else []
        known = {tuple(m['id']) for m in old}
        old += [m for m in entries if tuple(m['id']) not in known]
        dump_json(old, p)


def stage_design(cfg):
    f = claim_fp(cfg, 'design')
    p = out_dir(cfg) / 'systems.json'
    if p.exists():
        return
    d = cfg['design']
    sy, meta = family_design(d['n_train'], d.get('interp'), d.get('extrap'), d.get('seed', 20261014), return_meta=True)
    dump_json(dict(systems=[s.as_dict() for s in sy], code_true={s.name: code_true(s).tolist() for s in sy},
                   box=dict(Jy=systems.JY_TRAIN, J2=systems.J2_TRAIN, min_sep=systems.MIN_SEP), design=meta,
                   fingerprint=f), p)
    print('design', {k: len(by_split(sy, k)) for k in ('train', 'interp', 'extrap')})


def stage_tref(cfg):
    f = claim_fp(cfg, 'tref')
    p = out_dir(cfg) / 'tref.json'
    res = load_json(p) if p.exists() else {}
    for s in load_systems(cfg, active=False):
        if s.name in res:
            continue
        man = []
        r = data.tref_small(s, data.onsager_guess(s), cfg['tref'], manifest=man, keep_scan=True)
        scan = r.pop('scan', None)
        _append_manifest(cfg, man)
        if scan is not None:  # stage-1 series for the gp_fss_tcscan arm; saved before tref.json names the system
            (out_dir(cfg) / 'tref').mkdir(exist_ok=True)
            atomic_savez(out_dir(cfg) / 'tref' / f'scan_{s.name}.npz', T=scan['T'],
                         **{f'm_L{L}': m for L, m in scan['m'].items()})
            r['scan_ids'] = {str(L): v for L, v in scan['ids'].items()}
        res[s.name] = dict(r, fingerprint=f)
        print('tref', s.name, s.split, r['status'], round(r['Tref'], 4), f"{r['seconds']:.1f}s", flush=True)
        dump_json(res, p)
    bad = sorted(n for n, r in res.items() if r['status'] != 'refined' or not math.isfinite(r['Tref']))
    if bad:
        if cfg['tref'].get('on_fail', 'abort') != 'exclude':
            raise RuntimeError(f'Tref not refined for {bad}; set tref.on_fail = "exclude" to drop them explicitly')
        dump_json(dict(systems=bad, reason='tref status not refined', statuses={n: res[n]['status'] for n in bad}),
                  out_dir(cfg) / 'excluded.json')
        print('EXCLUDED (tref not refined):', bad, flush=True)


def tref_of(cfg, name):
    r = load_json(out_dir(cfg) / 'tref.json')[name]
    if r['status'] != 'refined' or not math.isfinite(r['Tref']):
        raise RuntimeError(f'{name}: unusable Tref ({r["status"]})')
    return r['Tref']


def stage_data(cfg):
    f = claim_fp(cfg, 'data')
    od = out_dir(cfg) / 'data'
    od.mkdir(exist_ok=True)
    dc = cfg['data']
    for s in load_systems(cfg):
        fpath = od / f'{s.name}.pt'
        if fpath.exists():
            continue
        Tr = tref_of(cfg, s.name)
        t0 = time.time()
        man = []
        d = dict(split=s.split, code=code_true(s), Tref=Tr, fingerprint=f)
        K = dc['ctx_reps_train'] if s.split == 'train' else dc['ctx_reps']
        Tc = assert_finite_T(Tr * (1 + np.array(dc['ctx_offsets'])), 'ctx')
        d['ctx_reps'] = [[data.coarse_block(s, 'ctx', L, Tc, dc['ctx_chains'], dc['ctx_burn'], dc['ctx_frames'],
                                            tag=f'r{k}', manifest=man) for L in dc['ctx_sizes']] for k in range(K)]
        if s.split == 'train':
            Tf = assert_finite_T(Tr * (1 + np.array(dc['fit_offsets'])), 'fit')
            d['fit'] = data.coarse_block(s, 'fit', dc['fit_L'], Tf, dc['fit_chains'], dc['fit_burn'], dc['fit_frames'], manifest=man)
            d['fitval'] = data.coarse_block(s, 'fitval', dc['fit_L'], Tf, dc['val_chains'], dc['fit_burn'], dc['val_frames'], manifest=man)
            # held-out context realisation of a TRAINING system, never used in training: the ctxcurve probe is fitted
            # on these
            d['ctx_probe'] = [data.coarse_block(s, 'ctx', L, Tc, dc['ctx_chains'], dc['ctx_burn'], dc['ctx_frames'],
                                                tag='p0', manifest=man) for L in dc['ctx_sizes']]
        _append_manifest(cfg, man)
        atomic_torch_save(d, fpath)
        print('data', s.name, s.split, f'{time.time() - t0:.1f}s', flush=True)
    print('manifest check', check_manifest(load_json(out_dir(cfg) / 'manifest.json'), load_systems(cfg, active=False)))


def load_sets(cfg, split=None):
    od = out_dir(cfg) / 'data'
    f = fp(cfg, 'data')
    out = {}
    for s in load_systems(cfg):
        if split is not None and (s.split == 'train') != (split == 'train'):
            continue
        d = torch.load(od / f'{s.name}.pt', weights_only=False)
        if d.get('fingerprint') != f:
            raise RuntimeError(f'stale data file for {s.name}')
        out[s.name] = d
    return out


# ---------------------------------------------------------------------- training and checkpoint provenance
def model_fp(cfg, mode, seed):
    return fingerprint(dict(train=fp(cfg, 'train'), mode=mode, seed=seed))


def train_provenance(cfg):
    names = sorted(s.name for s in load_systems(cfg) if s.split == 'train')
    return dict(train_systems=names, data_sha256={n: sha_file(out_dir(cfg) / 'data' / f'{n}.pt') for n in names})


def stage_train(cfg):
    claim_fp(cfg, 'train')
    items = [(m, s) for m in cfg['modes'] for s in cfg['seeds']]
    own = assign(items, [1.] * len(items))
    for i, (mode, seed) in enumerate(items):
        if i not in own:
            continue
        if True:
            fnet = out_dir(cfg) / f'net_{mode}_s{seed}.pt'
            finfo = out_dir(cfg) / f'info_{mode}_s{seed}.json'
            if finfo.exists():
                continue
            tc = dict(cfg['train'], mode=mode)
            model, info = trainmod.train(load_sets(cfg, 'train'), tc, seed)
            atomic_torch_save(model.state_dict(), fnet)
            dump_json(dict(info, cfg=tc, fingerprint=model_fp(cfg, mode, seed), net_sha256=sha_file(fnet),
                           provenance=train_provenance(cfg)), finfo)  # info last: its presence implies a complete net
            print('train', mode, seed, f"{info['train_seconds']:.1f}s", flush=True)


def load_model(cfg, mode, seed):
    """Load a checkpoint only if it is bound to the current training manifest."""
    finfo = out_dir(cfg) / f'info_{mode}_s{seed}.json'
    fnet = out_dir(cfg) / f'net_{mode}_s{seed}.pt'
    info = load_json(finfo)
    if info.get('fingerprint') != model_fp(cfg, mode, seed):
        raise RuntimeError(f'checkpoint {fnet.name} was trained under a different configuration')
    if info['provenance'] != train_provenance(cfg):
        raise RuntimeError(f'checkpoint {fnet.name}: training data files differ from the current ones')
    if sha_file(fnet) != info['net_sha256']:
        raise RuntimeError(f'checkpoint {fnet.name}: file hash differs from its info record')
    if info['mode'] != mode or info['seed'] != seed:
        raise RuntimeError('checkpoint mode/seed mismatch')
    m = trainmod.build_model(dict(cfg['train'], mode=mode))
    m.load_state_dict(torch.load(fnet, map_location=DEV))
    return m.eval(), dict(path=fnet.name, sha256=info['net_sha256'], info_sha256=sha_file(finfo),
                          fingerprint=info['fingerprint'])


# ---------------------------------------------------------------------- evaluation
def eval_T(cfg, name):
    return assert_finite_T(tref_of(cfg, name) * (1 + np.array(cfg['eval']['offsets'])), f'eval {name}')


def units(cfg, mode):
    """Evaluation units of one mode: (seed, rep). Oracle modes do not use contexts -> rep 0 only."""
    K = cfg['data']['ctx_reps'] if MODES[mode]['code'] == 'encoder' else 1
    return [(seed, rep) for seed in cfg['seeds'] for rep in range(K)]


def sizes_for(cfg, method, unit, target):
    """Evaluation sizes of one prediction. eval.restrict = {L: {targets, seeds, reps, modes}} limits expensive sizes
    to a pre-registered subset of family units (truth and GP-FSS always cover every size)."""
    out = []
    for L in cfg['eval']['sizes']:
        rs = cfg['eval'].get('restrict', {}).get(str(L))
        if rs and method.startswith('family_') and not (
                target in rs.get('targets', [target]) and unit[0] in rs.get('seeds', [unit[0]])
                and unit[1] < rs.get('reps', 10 ** 9) and method[len('family_'):] in rs.get('modes', [method[7:]])):
            continue
        out.append(L)
    return out


def pred_stem(cfg, method, target, unit=None):
    u = '' if unit is None else f'_s{unit[0]}_r{unit[1]}'
    return out_dir(cfg) / 'pred' / f'{method}{u}_{target}'


def stage_eval(cfg):
    ftruth = claim_fp(cfg, 'truth')
    feval = claim_fp(cfg, 'eval')
    ec = cfg['eval']
    (out_dir(cfg) / 'pred').mkdir(exist_ok=True)
    hold = [s for s in load_systems(cfg) if s.split != 'train']
    sets = load_sets(cfg, 'holdout')
    own_t = assign([s.name for s in hold], [1.] * len(hold))
    for i, s in enumerate(hold):
        if i not in own_t:
            continue
        T = eval_T(cfg, s.name)
        stem = pred_stem(cfg, 'truth_micro', s.name)
        if Path(str(stem) + '.json').exists():
            continue
        man = []
        # burn/nrec are given in emulator steps; one step = TAU sweeps, so the micro burn is steps * TAU sweeps
        per = {L: data.micro_moments(s, 'truth', L, T, ec['chains'], ec['burn'][str(L)] * TAU, ec['nrec'][str(L)],
                                     manifest=man) for L in ec['sizes']}
        _append_manifest(cfg, man)
        evaluate.write_prediction(stem, 'truth_micro', s, evaluate.records_from_moments(per), INFO['truth_micro'], per,
                                  extra=dict(fingerprint=ftruth, unit={}, blocks=[m['id'] for m in man],
                                             seconds={str(L): per[L]['seconds'] for L in per}))
        print('truth', s.name, {L: round(per[L]['seconds'], 1) for L in per}, flush=True)
    allu = [(f'family_{m}', s.name, u) for m in cfg['modes'] for s in hold for u in units(cfg, m)]
    # cost ~ sum over evaluated sizes of L^3 (measured 0.2 / 1.7 / 13.9 GPU-h at L32 / 64 / 128)
    own_u = {allu[i] for i in assign(allu, [sum(L ** 3 for L in sizes_for(cfg, m, u, t)) for m, t, u in allu])}
    for mode in cfg['modes']:
        method = f'family_{mode}'
        for seed in cfg['seeds']:
            todo = [(s, u) for s in hold for u in units(cfg, mode) if u[0] == seed and (method, s.name, u) in own_u
                    and not Path(str(pred_stem(cfg, method, s.name, u)) + '.json').exists()]
            if not todo:
                continue
            model, ck = load_model(cfg, mode, seed)
            for s, u in todo:
                T = eval_T(cfg, s.name)
                with torch.no_grad():
                    if model.is_oracle:
                        z = model.system_code(oracle_code=oracle_code(mode, sets[s.name]['code'], sets[s.name]['Tref']).to(DEV))
                        used = []
                    else:
                        z = model.system_code(context=trainmod.eval_context(sets[s.name], cfg['train']['ctx_eval'], mode,
                                                                            (s.name, seed, u[1])))
                        used = [list(b['id']) for b in sets[s.name]['ctx_reps'][u[1]]]
                per, man = {}, []
                for L in sizes_for(cfg, method, u, s.name):
                    bid = systems.block_id(s.name, 'roll', L, f'{method}_s{seed}_r{u[1]}')
                    per[L] = evaluate.emu_moments(model, z, L, T, ec['chains'], ec['burn'][str(L)], ec['nrec'][str(L)], bid)
                    man.append(dict(system=s.name, role='roll', L=L, id=list(bid), T=T.tolist(), chains=ec['chains'],
                                    burn=ec['burn'][str(L)], nrec=ec['nrec'][str(L)], kind='emulator'))
                _append_manifest(cfg, man)
                evaluate.write_prediction(pred_stem(cfg, method, s.name, u), method, s, evaluate.records_from_moments(per),
                                          INFO[method], per,
                                          extra=dict(fingerprint=feval, unit=dict(seed=seed, rep=u[1]), checkpoint=ck,
                                                     z=z.detach().cpu().tolist(), blocks=[m['id'] for m in man] + used,
                                                     seconds={str(L): per[L]['seconds'] for L in per}))
                print('eval', method, s.name, u, {L: round(per[L]['seconds'], 1) for L in per}, flush=True)


# ---------------------------------------------------------------------- GP-FSS arms
def ctx_budget(sets, name, rep=0):
    return sum(b['budget']['site_updates'] for b in sets[name]['ctx_reps'][rep])


def gp_arms(cfg):
    """GP-FSS prediction methods of a config: gp_fss (default budget), gp_fss_tcscan (Tref scan data only, if the tref
    scan has >= 3 sizes), gp_fss_x<k> for each multiple k of the context budget in fss.ladder."""
    out = ['gp_fss']
    if len(cfg['tref'].get('sizes', [8, 16])) >= 3:
        out.append('gp_fss_tcscan')
    out += [f'gp_fss_x{k}' for k in cfg['fss'].get('ladder', [])]
    return out


def stage_fss(cfg):
    f = claim_fp(cfg, 'fss')
    fc = cfg['fss']
    pd = out_dir(cfg) / 'pred'
    pd.mkdir(exist_ok=True)
    sets = load_sets(cfg, 'holdout')
    sizes = cfg['eval']['sizes']
    nf = len(fss_bridge.FINE_OFFSETS)
    lc, ln, lb = fc.get('ladder_chains', 12), fc.get('ladder_n_T', 5), fc.get('ladder_burn', 200)
    loff = np.linspace(fss_bridge.FINE_OFFSETS[0], fss_bridge.FINE_OFFSETS[-1], ln)
    trefs = load_json(out_dir(cfg) / 'tref.json')
    hold = [s for s in load_systems(cfg) if s.split != 'train']
    allj = [(s.name, m) for s in hold for m in gp_arms(cfg)]
    own_f = {allj[i] for i in assign(allj, [10. if m in ('gp_fss', 'gp_fss_x256', 'gp_fss_x64') else 1. for _, m in allj])}
    for s in hold:
        Tr, T = tref_of(cfg, s.name), eval_T(cfg, s.name)
        arms = []
        for method in gp_arms(cfg):
            if method == 'gp_fss':
                arms.append((method, 'fine', fc['nrec'], fc['burn'], fc['chains'], fss_bridge.FINE_OFFSETS))
            elif method == 'gp_fss_tcscan':
                arms.append((method, 'tcscan', None, None, None, None))
            else:
                k = float(method[len('gp_fss_x'):])
                arms.append((method, method[len('gp_fss_'):],
                             fss_bridge.matched_nrec(k * ctx_budget(sets, s.name), fc['sizes'], lc, ln, lb), lb, lc, loff))
        for method, arm, nrec, burn, chains, offsets in arms:
            if (s.name, method) not in own_f:
                continue
            stem = pd / f'{method}_{s.name}'
            if Path(str(stem) + '.json').exists():  # skip only when the final prediction exists
                continue
            od = out_dir(cfg) / 'fss' / arm
            od.mkdir(parents=True, exist_ok=True)
            tsm, out = od / f'tsm_{s.name}.npz', od / f'fss_{s.name}.json'
            t0 = time.time()
            if arm != 'tcscan' and nrec is None:
                recs, status, budget, blocks = ([dict(L=int(L), T=float(t), status='abstain',
                                                      reason='budget cannot pay burn-in') for L in sizes for t in T],
                                                'abstain: budget', None, [])
            else:
                if not tsm.exists():
                    if arm == 'tcscan':
                        z = np.load(out_dir(cfg) / 'tref' / f'scan_{s.name}.npz')
                        series = {int(k[3:]): z[k] for k in z.files if k.startswith('m_L')}
                        ids = {int(L): v for L, v in trefs[s.name]['scan_ids'].items()}
                        fss_bridge.tsm_from_series(s.name, z['T'], series, od, Tr, ids)
                    else:
                        man = []
                        fss_bridge.build_tsm(s, Tr, od, fc['sizes'], chains, burn, nrec, offsets=offsets, manifest=man,
                                             arm=arm, tref_info=dict(status='refined'),
                                             before_save=lambda: _append_manifest(cfg, man))
                    print('tsm', arm, s.name, f'{time.time() - t0:.1f}s', flush=True)
                meta = load_json(od / f'tsm_{s.name}.json')
                budget, blocks = meta['budget'], meta['blocks']
                if out.exists():  # fss.run finished earlier but the prediction file was not written: rebuild it
                    res = load_json(out)
                else:
                    try:
                        res = fss_bridge.run_fss(tsm, out, sizes, T.tolist(), fc.get('method', 'all'))
                    except ValueError as exc:  # e.g. mixing gates fail on a small budget; recorded, not hidden
                        res = dict(status=f'failed: {exc}', predictions=[])
                        dump_json(res, out)
                if res['predictions']:
                    recs = fss_bridge.fss_records(res)
                else:
                    recs = [dict(L=int(L), T=float(t), status='abstain', reason=res['status']) for L in sizes for t in T]
                status = res['status']
            info = INFO['gp_fss_x'] if method.startswith('gp_fss_x') else INFO[method]
            evaluate.write_prediction(stem, method, s, recs, info,
                                      extra=dict(fingerprint=f, unit={}, fss_status=status, budget=budget,
                                                 blocks=blocks, fit_seconds=time.time() - t0))
            print('fss', method, s.name, status[:60], f'{time.time() - t0:.1f}s', flush=True)


# ---------------------------------------------------------------------- context-size curve (planned primary output)
def stage_ctxcurve(cfg):
    """z error vs context size: a ridge probe z -> code_true is fitted on TRAINING systems using their held-out context
    realisation ctx_probe (tag p0, never seen in training), then
    applied to holdout contexts of each size and realisation; reports |dJy|, |dJ2| in coupling units. Optional
    rollouts (cfg ctxcurve.roll_sizes) give D_U4 vs context size. The probe uses true couplings of training systems
    only (training data); holdout couplings are used only for scoring."""
    f = claim_fp(cfg, 'ctxcurve')
    cc = cfg['ctxcurve']
    p = out_dir(cfg) / 'ctxcurve.json'
    rowdir = out_dir(cfg) / 'ctxcurve_rows'
    rowdir.mkdir(exist_ok=True)
    rkey = lambda mode, seed, name, n_ctx, rep: f'{mode}_s{seed}_{name}_n{n_ctx}_r{rep}'
    tr, ho = load_sets(cfg, 'train'), load_sets(cfg, 'holdout')
    emodes = [m for m in cc.get('modes', ['amortised']) if m in cfg['modes'] and MODES[m]['code'] == 'encoder']
    allr = [rkey(m, s, n, k, rep) for m in emodes for s in cc.get('seeds', cfg['seeds']) for n, d in sorted(ho.items())
            if not cc.get('targets') or n in cc['targets'] for k in cc['sizes'] for rep in range(len(d['ctx_reps']))]
    own_r = {allr[i] for i in assign(allr, [1.] * len(allr))}
    done = {q.stem for q in rowdir.glob('*.json')}
    half = np.array([.5 * (systems.JY_TRAIN[1] - systems.JY_TRAIN[0]), .5 * (systems.J2_TRAIN[1] - systems.J2_TRAIN[0])])
    # the context curve is about the amortised model; ctxcurve.modes (default ['amortised']) may add the
    # encoder controls (3x the L128 rollout cost)
    for mode in emodes:
        for seed in cc.get('seeds', cfg['seeds']):
            if not any(k.startswith(f'{mode}_s{seed}_') and k in own_r and k not in done for k in allr):
                continue
            model, ck = load_model(cfg, mode, seed)
            with torch.no_grad():
                Z = np.array([trainmod.system_z(model, dict(tr[n], ctx_reps=[tr[n]['ctx_probe']]),
                                                n_ctx=cfg['train']['ctx_eval'], label=('probe', n, 0)).cpu().numpy()
                              for n in sorted(tr)])
                Y = np.array([tr[n]['code'] for n in sorted(tr)])
                X = np.c_[Z, np.ones(len(Z))]
                W = np.linalg.solve(X.T @ X + cc.get('ridge', 1e-3) * np.eye(X.shape[1]), X.T @ Y)
                for name, d in ho.items():
                    if cc.get('targets') and name not in cc['targets']:
                        continue
                    for n_ctx in cc['sizes']:
                        for rep in range(len(d['ctx_reps'])):
                            key = rkey(mode, seed, name, n_ctx, rep)
                            if key in done or key not in own_r:
                                continue
                            z = trainmod.system_z(model, d, n_ctx=n_ctx, label=('curve', name, seed, n_ctx, rep))
                            pc = np.r_[z.cpu().numpy(), 1.] @ W
                            err = (pc - d['code']) * half  # coupling units (Jy, J2)
                            row = dict(mode=mode, seed=seed, target=name, split=d['split'], n_ctx=n_ctx, rep=rep,
                                       in_training_range=bool(cfg['train']['ctx_min'] <= n_ctx <= cfg['train']['ctx_max']),
                                       dJy=float(err[0]), dJ2=float(err[1]), z=z.cpu().tolist())
                            for L in cc.get('roll_sizes', []):
                                bid = systems.block_id(name, 'roll', L, f'ctxcurve_{mode}_s{seed}_n{n_ctx}_r{rep}')
                                T = assert_finite_T(tref_of(cfg, name) * (1 + np.array(cc['roll_offsets'])), 'ctxcurve')
                                mm = evaluate.emu_moments(model, z, L, T, cc['chains'], cc['burn'], cc['nrec'], bid)
                                _append_manifest(cfg, [dict(system=name, role='roll', L=L, id=list(bid), T=T.tolist(),
                                                            chains=cc['chains'], burn=cc['burn'], nrec=cc['nrec'],
                                                            kind='emulator')])
                                row[f'U4_L{L}'] = data.binder(mm['m2'], mm['m4']).tolist()
                                row[f'm2_L{L}'] = mm['m2'].mean(1).tolist()
                                row['roll_T'] = T.tolist()
                            dump_json(row, rowdir / f'{key}.json')
            print('ctxcurve', mode, seed, flush=True)
    rows = {q.stem: load_json(q) for q in rowdir.glob('*.json')}
    with locked(p):  # merged view; complete once every worker has finished
        dump_json(dict(fingerprint=f, rows=[rows[k] for k in allr if k in rows], n_expected=len(allr),
                       complete=all(k in rows for k in allr),
                       probe_note='ridge probe z -> code_true fitted on training systems; errors in coupling units'), p)


# ---------------------------------------------------------------------- summary
def expected_predictions(cfg):
    hold = [s.name for s in load_systems(cfg) if s.split != 'train']
    exp = []
    for t in hold:
        exp.append(('truth_micro', None, t, fp(cfg, 'truth')))
        for mode in cfg['modes']:
            exp += [(f'family_{mode}', u, t, fp(cfg, 'eval')) for u in units(cfg, mode)]
        exp += [(m, None, t, fp(cfg, 'fss')) for m in gp_arms(cfg)]
    return exp


def manifest_completeness(cfg):
    """Every block id referenced by a saved output (data files, predictions: truth / roll / ctx, tsm: fsssmall) is in
    the manifest, and every system in tref.json has its tcscan blocks."""
    man = load_json(out_dir(cfg) / 'manifest.json')
    ids = {tuple(m['id']) for m in man}
    missing = []
    for name, d in load_sets(cfg).items():
        for key in ('fit', 'fitval'):
            if key in d and tuple(d[key]['id']) not in ids:
                missing.append(d[key]['id'])
        missing += [b['id'] for r in d['ctx_reps'] + [d.get('ctx_probe', [])] for b in r if tuple(b['id']) not in ids]
    for f in (out_dir(cfg) / 'pred').glob('*.json'):
        missing += [b for b in load_json(f).get('blocks', []) if tuple(b) not in ids]
    scanned = {m['system'] for m in man if m['role'] == 'tcscan'}
    missing += [('tcscan', n) for n in load_json(out_dir(cfg) / 'tref.json') if n not in scanned]
    assert not missing, f'outputs without manifest records: {missing[:5]}'
    return dict(complete=True, n_blocks=len(man), roles=sorted({m['role'] for m in man}))


def fairness_table(cfg):
    """Target-specific microscopic budget per holdout and method, from the manifest."""
    man = load_json(out_dir(cfg) / 'manifest.json')
    out = {}
    for s in [s for s in load_systems(cfg) if s.split != 'train']:
        mine = [m for m in man if m['system'] == s.name]
        tot = lambda pred: dict(chain_sweeps=sum(m['chain_sweeps'] for m in mine if pred(m)),
                                site_updates=sum(m['site_updates'] for m in mine if pred(m)))
        tc = tot(lambda m: m['role'] == 'tcscan')
        ctx1 = tot(lambda m: m['role'] == 'ctx' and m['id'][-1] == 'r0')
        add = lambda a, b: {k: a[k] + b[k] for k in a}
        row = dict(tcscan=tc, ctx_one_realisation=ctx1, amortised_total=add(tc, ctx1), oracle_total=tc,
                   gp_fss_tcscan_total=tc)
        for arm in ['fine'] + [f'x{k}' for k in cfg['fss'].get('ladder', [])]:
            fs = tot(lambda m, a=arm: m['role'] == 'fsssmall' and m['id'][-1] == a)
            name = 'gp_fss' if arm == 'fine' else f'gp_fss_{arm}'
            row[f'fsssmall_{arm}'] = fs
            row[f'{name}_total'] = add(tc, fs)
        row['ratio_gp_fss_over_amortised_site_updates'] = row['gp_fss_total']['site_updates'] / max(row['amortised_total']['site_updates'], 1)
        out[s.name] = dict(row,
                           note='target-specific micro simulation only; truth (evaluation) excluded; training-system '
                                'data are shared, amortised over all targets')
    return out


def context_overlap(cfg):
    """Expected fraction of shared elements between the evaluation contexts of two seeds in one realisation
    (= ctx_eval / pool size for draws without replacement)."""
    dc = cfg['data']
    pool = sum(len(dc['ctx_offsets']) * dc['ctx_chains'] * (dc['ctx_frames'] - 1) for _ in dc['ctx_sizes'])
    return dict(pool_pairs=pool, ctx_eval=cfg['train']['ctx_eval'], expected_overlap=cfg['train']['ctx_eval'] / pool,
                note='independent context replicates = realisations; seeds within a realisation share elements')


def planned_budget(cfg):
    """Target-specific micro budget per holdout computed from the config alone (site updates), for planning tables."""
    t, d, f = cfg['tref'], cfg['data'], cfg['fss']
    tc = sum(n * t['chains'] * (t['burn'] + TAU * t['nrec']) * L * L for n in (t.get('n1', 25), t.get('n2', 13))
             for L in t.get('sizes', [8, 16]))
    ctx = sum(len(d['ctx_offsets']) * d['ctx_chains'] * (d['ctx_burn'] + TAU * d['ctx_frames']) * L * L for L in d['ctx_sizes'])
    fine = sum(len(fss_bridge.FINE_OFFSETS) * f['chains'] * (f['burn'] + TAU * f['nrec']) * L * L for L in f['sizes'])
    return dict(tcscan=tc, ctx_one_realisation=ctx, fsssmall_fine=fine, amortised_total=tc + ctx, gp_fss_total=tc + fine,
                gp_fss_tcscan_total=tc, ratio_gp_fss_over_amortised=(tc + fine) / (tc + ctx),
                ratio_fine_over_ctx=fine / ctx, ladder={str(k): k * ctx for k in f.get('ladder', [])})


def load_pred(cfg, method, unit, target):
    stem = pred_stem(cfg, method, target, unit)
    obj = load_json(str(stem) + '.json')
    evaluate.check_prediction(obj)
    npz = np.load(stem.parent / Path(obj['per_chain']).name) if obj.get('per_chain') else None
    return obj, score.table(obj, npz)


def stage_summary(cfg):
    rows = dict(manifest_check=check_manifest(load_json(out_dir(cfg) / 'manifest.json'), load_systems(cfg, active=False)),
                manifest_completeness=manifest_completeness(cfg), excluded=sorted(excluded(cfg)),
                scoring_rules=score.SCORING_RULES, fingerprints=load_json(out_dir(cfg) / 'fingerprints.json'),
                source_sha256={p: sha_file(HERE / p) for p in ('fam/score.py', 'run.py', 'fam/data.py')})
    # completeness of (method x unit x holdout) with current fingerprints and the exact requested grid
    preds, missing, stale = {}, [], []
    for method, unit, t, f in expected_predictions(cfg):
        stem = pred_stem(cfg, method, t, unit)
        if not Path(str(stem) + '.json').exists():
            missing.append(stem.name)
            continue
        obj, tab = load_pred(cfg, method, unit, t)
        if obj.get('fingerprint') != f:
            stale.append(stem.name)
            continue
        want = cfg['eval']['sizes'] if unit is None else sizes_for(cfg, method, unit, t)
        if sorted(tab) != sorted(want):
            raise AssertionError(f'{stem.name}: sizes {sorted(tab)} != requested {want}')
        for L in tab:
            score.assert_same_grid(tab[L]['T'], np.sort(eval_T(cfg, t)), f'{stem.name} L{L} vs requested grid')
        preds[(method, unit, t)] = (obj, tab)
    if missing or stale:
        raise AssertionError(f'incomplete summary: missing {missing[:6]} stale {stale[:6]}')
    rows['n_predictions'] = len(preds)
    unit_scores, pairs = [], []
    hold = sorted({t for _, _, t in preds})
    for t in hold:
        truth_tab = preds[('truth_micro', None, t)][1]
        for L in cfg['eval']['sizes']:
            S = score.Scorer(truth_tab[L])
            for (method, unit, tt), (obj, tab) in preds.items():
                if tt != t or method == 'truth_micro' or L not in tab:
                    continue
                key = f'{method}{"" if unit is None else f"_s{unit[0]}_r{unit[1]}"}'
                unit_scores.append(dict(method=method, seed=None if unit is None else unit[0],
                                        rep=None if unit is None else unit[1], target=t, L=L, fingerprint=obj['fingerprint'],
                                        path=obj.get('per_chain') or key + t, score=S.method(key, tab[L])))
            # pre-registered pairs: every family unit vs every GP-FSS arm; encoder units vs the oracle of
            # the same seed; encoder controls vs amortised of the same (seed, rep)
            for mode in cfg['modes']:
                for u in units(cfg, mode):
                    a = (f'family_{mode}', u, t)
                    opp = [(m, None, t) for m in gp_arms(cfg)]
                    if MODES[mode]['code'] == 'encoder' and 'oracle' in cfg['modes']:
                        opp.append(('family_oracle', (u[0], 0), t))
                    if mode in ('amortised_tonly', 'amortised_framesonly') and 'amortised' in cfg['modes']:
                        opp.append(('family_amortised', u, t))
                    if L not in preds[a][1]:
                        continue
                    for b in opp:
                        if L not in preds[b][1]:
                            continue
                        r = S.pair(f'{a[0]}_s{u[0]}_r{u[1]}', preds[a][1][L], f'{b[0]}' + ('' if b[1] is None else f'_s{b[1][0]}_r{b[1][1]}'),
                                   preds[b][1][L])
                        pairs.append(dict(target=t, L=L, **{k: v for k, v in r.items() if k not in ('A', 'B')},
                                          D2ex_U4_a=r.get('A', {}).get('D2ex_U4'), D2ex_U4_b=r.get('B', {}).get('D2ex_U4'),
                                          D_U4_a=r.get('A', {}).get('D_U4'), D_U4_b=r.get('B', {}).get('D_U4'),
                                          D2ex_U4_a_ci=r.get('A', {}).get('D2ex_U4_ci'),
                                          D2ex_U4_b_ci=r.get('B', {}).get('D2ex_U4_ci')))
    rows['method_scores'] = [{k: v for k, v in u.items() if k != 'path'} for u in unit_scores]
    rows['aggregate'] = score.aggregate(unit_scores)
    rows['pairs'] = pairs
    rows['fairness'] = fairness_table(cfg)
    split_of = {s.name: s.split for s in load_systems(cfg)}
    rows['m6_decision'] = score.m6_decision(pairs, split_of, cfg.get('m6'))
    rows['context_overlap'] = context_overlap(cfg)
    rows['planned_budget'] = planned_budget(cfg)
    dump_json(rows, out_dir(cfg) / 'summary.json')
    print('decision:', rows['m6_decision']['verdict'], rows['m6_decision']['per_L'])
    for k, v in rows['aggregate'].items():
        print(k, {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()
                  if kk in ('n_units', 'coverage_mean', 'D_U4_mean', 'D2ex_U4_mean', 'D_debiased_U4_mean', 'stationarity_ok_all')})


STAGES = dict(design=stage_design, tref=stage_tref, data=stage_data, train=stage_train, eval=stage_eval, fss=stage_fss,
              ctxcurve=stage_ctxcurve, summary=stage_summary)

if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--out' in argv:
        i = argv.index('--out'); OUT_OVERRIDE = argv[i + 1]; del argv[i:i + 2]
    cfg = load_json(argv[0])
    set_determinism()
    todo = argv[1:]
    if todo == ['all']:
        todo = list(STAGES)
    timing_p = out_dir(cfg) / 'timing.json'
    for st in todo:
        t1 = time.time()
        STAGES[st](cfg)
        with locked(timing_p):
            old = load_json(timing_p) if timing_p.exists() else {}
            old.setdefault(st, []).append(dict(seconds=round(time.time() - t1, 1), shard=os.environ.get('FAMILY_SHARD', '0/1')))
            dump_json(old, timing_p)
        print(f'== stage {st} done {time.time() - t1:.1f}s', flush=True)
