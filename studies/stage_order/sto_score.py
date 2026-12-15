"""stage_order scoring (PLAN.md section 5). CPU only. Reads the locked predictions of this study and, read-only, the N13
reference run (drive_structure/OUT: its LOCK.json, truth + TRUTH_MANIFEST, the A and AR1 units and nets). Writes only
into this study's OUT.

  python -B sto_score.py score  --cfg cfg.json --out OUT   -> OUT/sto_score.json   (driven metrics vs the N13 truth)
  python -B sto_score.py nll    --cfg cfg.json --out OUT   -> OUT/nll_rank.json    (rank-resolved held-out NLL)
  python -B sto_score.py report --out OUT                  -> OUT/sto_score.md
(The driver of sto.py runs the three in this order after the lock.) Audit r1 S8: both JSON files carry this study's
lock digest and the cfg's NLL stride (another --stride writes nll_rank_stride<n>.json, never nll_rank.json); report
requires both files, bound to the CURRENT lock and stride, and writes their digests into sto_score.md (verify_outputs
checks that line for DONE); final files are written atomically (temporary file + os.replace).

score   Per unit (arm X in the study, A = N13 AR4-RF5-retrain, AR1 = N13 AR1-RF5; seeds of the study) and period: exactly
        dstr.score_P's unit block (dxi Run / quant / errs / err_ci, the |r| interval, noise floor and multiples, dxi
        periodic stationarity, both-sides eligibility of driven_addons/eligibility.py) with the REFERENCE run's
        cfg_effective (bootstrap label and replicates identical to N13). The rescored A and AR1 units must equal N13's
        score.json in every common field (points and 95% endpoints of every metric, noise floor, stationarity,
        eligibility, failed sides and checks, class; Audit r1 S4), and that score.json must be bound to N13's lock,
        truth manifest and scorer (Reference.check_binding). Seed-paired contrasts X - A: dstr.contrast (per-seed point + 'pc' interval on the shared
        truth replicates; seed mean with bootstrap interval and seed-level t interval; steady-state aggregate on the
        both-sides-eligible seeds). Gap ratio (X - A) / (AR1 - A): crs_post.gap_fraction (E3 definition: interval
        conditional on the trained nets and the seed-level paired-moment-covariance + bounded Fieller interval).
        Sk anisotropy (descriptive; same definitions as s0_aniso.py): window-mean S(k,0)/S(0,k) and S(k,k)/S(-k,k) of the
        saved chain-mean spectra, log(model / reference) per unit (+ the model's chain-half A - B difference as a
        sampling-noise scale); seed mean with the seed-level t interval and the paired X - A difference.
nll     Rank-resolved held-out teacher-forced NLL on the contract validation chains (the chain split of the selection;
        every 3rd frame from index 2, all validation chains, mean over entries: h2hlib.kernels.validation_nll split into
        the stage-rank terms, which sum to it). For the A nets and the study nets; paired X - A per rank, seed t interval.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sto  # noqa: E402  (installs the dstr patch)
dstr = sto.dstr; dxi = dstr.dxi; lock = sto.lock
from proto import phase_curves  # noqa: E402
from h2hlib.kernels import chain_split, to_inputs  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402
_sp = importlib.util.spec_from_file_location('sto_crs_post', sto.NEXT / 'colour_resample' / 'crs_post.py')
crs_post = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(crs_post)   # E3 interval code, imported unchanged
EM = dstr.EM
METRICS = (EM, 'abs_r', 'r', 'm2_ratio')


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _same(a, b):
    """Equal points (both undefined counts as equal)."""
    return (a is None and b is None) or (a is not None and b is not None and bool(np.isclose(a, b, rtol=1e-9, atol=1e-12)))


def _sub(a, b):
    return None if a is None or b is None else a - b


def _j(x):
    return x.tolist() if hasattr(x, 'tolist') else _f(x) if isinstance(x, (float, np.floating)) else str(x)


def _norm(x):
    """JSON-normal form (numpy scalars / arrays -> Python), as written to and read back from a JSON file."""
    return json.loads(json.dumps(x, default=_j))


def _diff(a, b, path=''):
    """Paths where a and b differ: numbers (not bools) with _same's tolerance, None == None, everything else exactly;
    dicts by key set, lists elementwise."""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f'{path}: keys {sorted(set(a) ^ set(b))}']
        return [d for k in a for d in _diff(a[k], b[k], f'{path}.{k}')]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path}: length {len(a)} != {len(b)}']
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff(x, y, f'{path}[{i}]')]
    if (a is None or num(a)) and (b is None or num(b)):
        return [] if _same(_f(a) if a is not None else None, _f(b) if b is not None else None) else [f'{path}: {a} != {b}']
    return [] if a == b and type(a) is type(b) else [f'{path}: {a!r} != {b!r}']


def write_atomic(path, text):
    """Audit r1 S8: final files are written to a temporary file in the same directory and moved into place."""
    path = Path(path); tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}'); tmp.write_text(text); os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ reference

class Reference:
    """The N13 run: cfg_effective, LOCK.json digest, verified truth manifest (bound to that lock), locked unit access.
    Audit r1 S4, checked on construction: (i) N13 score.json's binding = this LOCK.json digest, this truth manifest's
    digest, the current dstr.py (scorer) and drive_structure/PLAN.md hashes; (ii) N13 LOCK.json's locked config
    (cfg_effective) and code files still have their locked hashes, and each of its ledgers holds exactly one entry,
    this lock's digest. (The A / AR1 units and the A nets are read through the lock: Locked / bind_model.)"""

    def __init__(s, cfg):
        s.dir = sto.ref_dir(cfg); s.cfg = sto.check_cfg(cfg); s.lock_sha = lock.current_sha(s.dir / 'LOCK.json')
        s.tm = lock.verify_truth_manifest(s.dir, s.lock_sha)
        if not s.tm['ok']:
            raise RuntimeError(f'reference truth manifest not verified: {s.tm}')
        s.man = json.loads((s.dir / 'truth' / 'TRUTH_MANIFEST.json').read_text()); s.Lk = lock.Locked(s.dir / 'LOCK.json', s.dir)
        s.score = json.loads((s.dir / 'score.json').read_text())   # required: the rescored A / AR1 units must equal it (audit r1 m1)
        r = cfg['stage_order']['reference']; s.A, s.AR1 = r['A'], r['AR1']
        s.binding = s.check_binding()

    def check_binding(s):
        b = s.score.get('binding') or {}; plan = sto.DSTR_PY.parent / 'PLAN.md'
        want = dict(lock_sha256=s.lock_sha, truth_manifest_sha256=s.tm['manifest_sha256'], scorer_sha256=lock.sha256(sto.DSTR_PY),
                    plan_sha256=lock.sha256(plan) if plan.exists() else None)
        bad = [f'score.json binding.{k} {b.get(k)} != {x}' for k, x in want.items() if b.get(k) != x and k in ('lock_sha256', 'truth_manifest_sha256')]
        rec = s.Lk.rec; files = dict(rec['config'], **rec['code'])
        # code / config pinning (scorer and plan hashes, locked code and config files) is advisory in the released code
        adv = [f'score.json binding.{k} {b.get(k)} != {x}' for k, x in want.items() if b.get(k) != x and k in ('scorer_sha256', 'plan_sha256')]
        adv += [f'reference lock file changed or missing: {p}' for p, h in files.items() if not os.path.isfile(p) or lock.sha256(p) != h]
        if adv:
            warnings.warn(f'reference (N13) code / config differs from its lock: {adv[:6]}')
        if str((s.dir / 'cfg_effective.json').resolve()) not in rec['config']:
            bad.append('reference LOCK.json does not lock its cfg_effective.json')
        lp = (s.dir / 'LOCK.json').resolve()
        bad += [f'reference ledger {lg}: entries {e} != [{s.lock_sha}]' for lg in rec.get('ledgers', []) for e in [lock._ledger_entries(lg, lp)] if e != [s.lock_sha]]
        if bad:
            raise RuntimeError(f'reference (N13) binding check failed: {bad[:6]}')
        return dict(want, n_config=len(rec['config']), n_code=len(rec['code']), ledgers=len(rec.get('ledgers', [])), score_sha256=lock.sha256(s.dir / 'score.json'))

    def truth(s, P, L):
        rel = f'truth/truth_P{P}_L{L}.npz'; p = s.dir / rel
        if lock.sha256(p) != s.man['files'][rel]:
            raise RuntimeError(f'{p}: differs from the reference truth manifest')
        d = dict(np.load(p))
        if str(d['lock_sha']) != s.lock_sha:
            raise RuntimeError(f'{p}: lock_sha is not the reference LOCK.json digest')
        return d


# ------------------------------------------------------------------------------------------------ units

def window_sk(d, R, key='Sk'):
    """Window-mean chain-mean spectrum <P_k> [l, l//2+1] (mean over record phases of the cycle-window phase curves).
    key 'SkA': the fixed stratified chain half A ((b // 3) % 2 == 0); 'SkB': the complementary half B."""
    if key == 'SkB':
        B = d['m'].shape[1]; nA = int((np.arange(B) // 3 % 2 == 0).sum())
        return (B * window_sk(d, R) - nA * window_sk(d, R, 'SkA')) / (B - nA)
    return phase_curves(R.t, np.asarray(d[key], np.float64), R.p, R.W).mean(0)


def aniso(S, ks):
    """{f'k{k}': (log S(k,0)/S(0,k), log S(k,k)/S(-k,k))} of a window-mean spectrum S [l, l//2+1] (rfft along axis 1;
    axis 0 = first lattice index i). k <= l/2 - 1 (beyond: NaN)."""
    l = S.shape[0]; o = {}
    with np.errstate(all='ignore'):
        for k in ks:
            o[f'k{k}'] = (float(np.log(S[k, 0] / S[0, k])), float(np.log(S[k, k] / S[(l - k) % l, k]))) if k < l // 2 else (np.nan, np.nan)
    return o


def score_unit(name, d, p, L, P, ncfg, T):
    """dstr.score_P's unit block (same functions, same bootstrap key (name, P, L), reference run's cfg). T: truth tuple."""
    RT, qt, bt, h, tst, Sref, ks = T
    R = dxi.Run(d, p, L, (name, P, L), ncfg); q, b = dxi.quant(R, R.w0), dxi.quant(R, R.w)
    pt, bs = dxi.errs(q, qt), dxi.errs(b, bt); u0 = dxi.err_ci(pt, bs, 0.); nf = dxi.floor_of(h, R.B); fm = dxi.multiples(u0, nf['floor']); u = dstr._ren(u0)
    u['abs_r'] = dxi.ci(abs(pt['r'][0]), np.abs(bs['r']), 'pc')
    u['stationarity'] = dxi.stationarity(R, ncfg, (name, P, L)); u['noise_floor'] = dstr._ren(nf['floor']); u['floor_multiples'] = dstr._ren(fm)
    el = dstr.unit_eligibility(tst, u['stationarity']); u.update(scored=el['eligible'], **el)
    am, ar_, ha, hb = aniso(window_sk(d, R), ks), aniso(Sref, ks), aniso(window_sk(d, R, 'SkA'), ks), aniso(window_sk(d, R, 'SkB'), ks)
    u['aniso'] = {k: dict(axis_log_ratio=_f(am[k][0] - ar_[k][0]), diag_log_ratio=_f(am[k][1] - ar_[k][1]), axis_model=_f(am[k][0]), diag_model=_f(am[k][1]),
                          axis_half_A_minus_B=_f(ha[k][0] - hb[k][0]), diag_half_A_minus_B=_f(ha[k][1] - hb[k][1])) for k in am}
    rep = {X: (pt[k][0], bs[k]) for X, k in ((EM, 'E_m2'), ('r', 'r'), ('m2_ratio', 'm2_ratio'))}
    rep.update(abs_r=(abs(pt['r'][0]), np.abs(bs['r'])), eligible=el['eligible'], scored=el['eligible'])
    return u, rep


def t_iv(v):
    t = dstr.t_interval(v); return dict(mean=t['mean'], ci95=t['ci95'], sd=t['sd'], n=t['n'], df=t['df'])


def bind_model(Lk, base, name):
    """Audit r1 S4: every file of the model directory pred/models/<name>/ (net.pt, selection.json, manifest, bundle,
    candidate cache) is in the lock `Lk` with its locked hash, and the directory holds no other file. Returns the locked
    net.pt digest (model_kernel's sha must equal it)."""
    pre = f'pred/models/{name}/'; locked = Lk.names(pre)
    if f'{pre}net.pt' not in locked or f'{pre}selection.json' not in locked:
        raise RuntimeError(f'{name}: net.pt / selection.json not in the lock')
    for rel in locked:   # hash of the file model_kernel will open (under `base`) == its locked hash
        if lock.sha256(Path(base) / rel) != Lk.rec['predictions'][rel]:
            raise RuntimeError(f'{name}: {rel} changed after the lock')
    have = sorted(str(p.relative_to(base)) for p in (Path(base) / pre).rglob('*') if p.is_file())
    if have != locked:
        raise RuntimeError(f'{name}: model directory differs from the locked file set: {sorted(set(have) ^ set(locked))[:5]}')
    return Lk.rec['predictions'][f'{pre}net.pt']


def verify_own_lock(out):
    """This study's lock: every lock.verify check except the truth ones (lock.preflight: predictions, code, cfg, ledgers);
    and no truth under OUT. Called first by score, nll and report (audit r1 m2)."""
    v = lock.preflight(out / 'LOCK.json', out)
    if v['truth_files'] or (out / 'truth').exists():
        raise RuntimeError('this study generates no truth; OUT/truth must not exist')
    return v


def selection_summary(arms, ref, Lk, seeds):
    """Per model (study arms and A): the locked selection record's chosen candidate (lr, iters), initial / final edge
    flags and expansion; for A also N13's extension decision (audit r1 m7: the iteration-budget edge matters for the
    reading). Study arms have no extension arm (not part of this study)."""
    o = {}
    for key in arms + [ref.A]:
        ef = f'pred/ext/{key}.json'; ext = ref.Lk.json(ef) if key not in arms and ef in ref.Lk.rec['predictions'] else None
        for s in seeds:
            n = f'{key}_s{s}'; sel = (Lk if key in arms else ref.Lk).json(f'pred/models/{n}/selection.json')
            o[n] = dict(lr=sel['chosen']['lr'], iters=sel['chosen']['iters'], val_nll=sel['chosen']['val_nll'], edge_flags_initial=sel.get('edge_flags_initial'),
                        expansion=sel.get('expansion'), edge_flags_final=sel['edge_flags_final'],
                        extension=('none (not part of this study)' if key in arms else 'no extension decision in the reference') if ext is None else f"N13 -ext arm triggered={ext['triggered']} ({ext['n_flagged']}/{ext['n_seeds']} seeds on iters_max); A = the base model")
    return o


def stage_score(cfg, out):
    v = verify_own_lock(out)
    ref = Reference(cfg); ncfg = ref.cfg; Lk = lock.Locked(out / 'LOCK.json', out); L = cfg['L']; so = cfg['stage_order']
    seeds = list(so['reference']['seeds']); arms = list(cfg['arms']); ks = so['aniso_k']; rec = json.loads((out / 'LOCK.json').read_text())
    res = dict(plan=cfg['plan'], lock_sha256=v['lock_sha256'], lock_created_utc=rec['created_utc'], stride=so['nll']['stride'],
               stride_note='rank-NLL stride of this cfg; nll_rank.json must carry the same stride and lock (Audit r1 S8)',
               reference=dict(dir=str(ref.dir), lock_sha256=ref.lock_sha, truth_manifest_sha256=ref.tm['manifest_sha256'], truth_completed_utc=ref.man['completed_utc'],
                              binding=ref.binding, A=ref.A, AR1=ref.AR1, seeds=seeds,
                              disclosure='the reference (N13 data set 0 truth) was generated and published before these predictions were made and locked; '
                                         'it is reused unchanged (user decision 2026-12-13)'),
               orders={a: dict(order=cfg['arms'][a]['order'], name=sto.order_name(cfg['arms'][a]['order'])) for a in arms},
               metric_note=f'{EM} = mean over record phases of |log <m2>_pred - log <m2>_ref| on the window-mean phase curves (N13 definition)',
               aniso_note='log ratio model / reference of the window-mean anisotropy S(k,0)/S(0,k) (axis) and S(k,k)/S(-k,k) (diagonal), '
                          'from the saved chain-mean spectra Sk; k in coarse units; descriptive (no chain resampling); seed means are over the '
                          'record windows of ALL completed units (both-sides eligibility is not applied)', P={})
    keys = arms + [ref.A, ref.AR1]
    res['selection'] = selection_summary(arms, ref, Lk, seeds)
    for r in cfg['periods']:
        P = r['P']; p = dxi.proto_of(ncfg, P); dT = ref.truth(P, L); RT = dxi.Run(dT, p, L, ('truth', P, L), ncfg)
        qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w); h = dxi.noise_half(RT, dict(iR=None, im=None), ncfg, ('floor', P, L))
        tst = dxi.stationarity(RT, ncfg, ('truth', P, L)); Sref = window_sk(dT, RT); T = (RT, qt, bt, h, tst, Sref, ks)
        units, rep = {}, {}
        for key in keys:
            for s in seeds:
                name = f'{key}_s{s}'; rel = f'pred/{name}_P{P}_L{L}.npz'
                d = Lk.npz(rel) if key in arms else ref.Lk.npz(rel)
                u, rp = score_unit(name, d, p, L, P, ncfg, T); u.update(key=key, seed=s, source='this study' if key in arms else 'N13 (read-only)')
                if key not in arms:   # the reference units, rescored here, equal N13's own score (Audit r1 S4: every common field)
                    m = ref.score['P'][str(P)]['units'][name]; un = _norm(u); common = sorted(set(un) & set(m) - {'key', 'seed'})
                    need = {EM, 'abs_r', 'r', 'm2_ratio', 'stationarity', 'eligible', 'scored', 'failed_sides', 'reference_failed_checks', 'model_failed_checks', 'class'}
                    if need - set(common):
                        raise RuntimeError(f'{name} P{P}: N13 score.json unit lacks {sorted(need - set(common))}')
                    d = [x for k in common for x in _diff(un[k], m[k], k)]
                    if d:
                        raise RuntimeError(f'{name} P{P}: rescored unit != N13 score.json: {d[:6]}')
                    u['equals_n13_score'] = True; u['n13_compared'] = common
                units[name] = u; rep[name] = rp
        rep2 = {(k, s): rep[f'{k}_s{s}'] for k in keys for s in seeds}
        blk = dict(truth=dict(m2w=dxi.ci(qt['m2w'][0], bt['m2w']), A=dxi.ci(qt['A'][0], bt['A']), stationarity=tst, aniso=aniso(Sref, ks)),
                   noise_half_split=dstr._ren(h['half_split']), units=units, contrasts={}, gap_ratio={}, eligibility={}, aniso={})
        for X in arms:
            blk['contrasts'][f'{X}_minus_A'] = {M: dstr.contrast(rep, {X: 1, ref.A: -1}, seeds, M) for M in METRICS}
            blk['gap_ratio'][X] = {M: crs_post.gap_fraction(rep2, (X, ref.A), (ref.AR1, ref.A), M, dxi.ci) for M in so['gap_metrics']}
        for k in keys:
            blk['eligibility'][k] = dict(n_eligible=sum(units[f'{k}_s{s}']['eligible'] for s in seeds), n=len(seeds),
                                         failed_sides={str(s): units[f'{k}_s{s}']['failed_sides'] for s in seeds})
            a = {}
            for kk in (f'k{x}' for x in ks):
                for q in ('axis_log_ratio', 'diag_log_ratio'):
                    vals = [units[f'{k}_s{s}']['aniso'][kk][q] for s in seeds]
                    a[f'{kk}_{q}'] = dict(seed_mean=t_iv(vals), per_seed=vals)
                    if k in arms:
                        a[f'{kk}_{q}']['minus_A'] = t_iv([_sub(x, units[f'{ref.A}_s{s}']['aniso'][kk][q]) for x, s in zip(vals, seeds)])
            blk['aniso'][k] = a
        res['P'][str(P)] = blk; print(f'scored P={P}', flush=True)
    write_atomic(out / 'sto_score.json', json.dumps(res, indent=1, default=_j)); print('sto_score ok', flush=True)
    return res


# ------------------------------------------------------------------------------------------------ rank-resolved NLL

@torch.no_grad()
def rank_nll(k, va, stride=3, first_target=2):
    """Per entry: mean over (every `stride`-th target frame from first_target) x (validation chains) of each stage
    rank's term of the joint NLL (rank r term = mean over sites of CE * mask_r, exactly as Staged.nll_per_chain).
    Sum over ranks = heldout_nll's per-entry mean. Returns (rank means over entries [ar], per-entry list)."""
    ent = []
    for e, (fr, T, kind) in enumerate(va):
        if fr.shape[1] == 0:
            continue
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); acc = torch.zeros(k.ar, fr.shape[1], dtype=torch.float64); n = 0
        for t in range(first_target, fr.shape[0], stride):
            ys = to_inputs(fr, t, k.hist); tgt = fr[t].to(DEV).long(); yn = (tgt.float() - 2) / 2
            for r, (m, known, oh) in enumerate(k.stages(ys.shape[-1])):
                ce = torch.nn.functional.cross_entropy(k(ys, Tt, yn * known, known, oh), tgt, reduction='none')
                acc[r] += (ce * m).mean((1, 2)).double().cpu()
            n += 1
        v = (acc / n).mean(1).numpy(); ent.append(dict(entry=e, kind=kind, L=2 * int(fr.shape[-1]), rank=v.tolist(), total=float(v.sum())))
    return np.mean([x['rank'] for x in ent], 0), ent


def nll_file(cfg, stride):
    """The canonical nll_rank.json only for the cfg's stride; another stride (a CLI analysis) never overwrites it (S8)."""
    return 'nll_rank.json' if stride == cfg['stage_order']['nll']['stride'] else f'nll_rank_stride{stride}.json'


def stage_nll(cfg, out, stride=None):
    v = verify_own_lock(out); ref = Reference(cfg); ncfg = ref.cfg; so = cfg['stage_order']; seeds = so['reference']['seeds']; stride = stride or so['nll']['stride']
    C = dstr.contract_of(cfg); t = cfg['train']['selection']; data = C.training_data(cfg['train']['train_sizes'], quench=cfg['train']['train_on_quench'])
    _, va, man = chain_split(data, t.get('val_frac', .25), t.get('split_seed', 20261020)); del data
    Lk = lock.Locked(out / 'LOCK.json', out); ref_nets = json.loads(ref.Lk.rec['note'])['net_sha256']
    res = dict(definition=rank_nll.__doc__, lock_sha256=v['lock_sha256'], stride=stride, cfg_stride=so['nll']['stride'], device=DEV, models={}, contrasts={})
    for key, c, o, lk in [(a, cfg, out, Lk) for a in cfg['arms']] + [(ref.A, ncfg, ref.dir, ref.Lk)]:
        for s in seeds:
            name = f'{key}_s{s}'; want = bind_model(lk, o, name)   # Audit r1 S4: the files model_kernel opens are the locked ones
            if lk is ref.Lk and ref_nets.get(name) != want:
                raise RuntimeError(f'{name}: N13 lock note net digest {ref_nets.get(name)} != locked net.pt {want}')
            k, sha = dstr.model_kernel(c, o, name); sel = lk.json(f'pred/models/{name}/selection.json')
            if sha != want:
                raise RuntimeError(f'{name}: model_kernel net {sha} != locked net.pt {want}')
            if sel['split'] != man:
                raise RuntimeError(f'{name}: validation split differs from the selection record')
            rk, ent = rank_nll(k, va, stride); od = sto.model_order(k)
            res['models'][name] = dict(key=key, seed=s, net_sha256=sha, order=list(od), order_name=sto.order_name(od), rank=rk.tolist(), total=float(rk.sum()),
                                       colour_of_rank=list(od), selection_val_nll=sel['chosen']['val_nll'], total_minus_selection_val_nll=float(rk.sum() - sel['chosen']['val_nll']) if stride == 3 else None,
                                       per_entry=ent)
            print(f'nll {name}: rank {np.round(rk, 5).tolist()} total {rk.sum():.6f}', flush=True)
    M = res['models']
    for X in cfg['arms']:
        res['contrasts'][f'{X}_minus_A'] = dict(rank=[t_iv([M[f'{X}_s{s}']['rank'][r] - M[f'{ref.A}_s{s}']['rank'][r] for s in seeds]) for r in range(len(M[f'{X}_s{seeds[0]}']['rank']))],
                                                 total=t_iv([M[f'{X}_s{s}']['total'] - M[f'{ref.A}_s{s}']['total'] for s in seeds]), seeds=seeds)
    write_atomic(out / nll_file(cfg, stride), json.dumps(res, indent=1, default=_j)); print(nll_file(cfg, stride), 'ok', flush=True)
    return res


# ------------------------------------------------------------------------------------------------ report

def _c(c, d=3):
    if not c or c.get('point') is None:
        return '-'
    return f"{c['point']:+.{d}f}" + (f" [{c['ci95'][0]:+.{d}f}, {c['ci95'][1]:+.{d}f}]" if c.get('ci95') else '')


def _t(t, d=3):
    if not t or t.get('mean') is None:
        return '-'
    return f"{t['mean']:+.{d}f}" + (f" [{t['ci95'][0]:+.{d}f}, {t['ci95'][1]:+.{d}f}]" if t.get('ci95') else '')


def load_outputs(out, cfg, v=None):
    """Audit r1 S8: sto_score.json and nll_rank.json must both exist, carry this study's CURRENT lock digest and the
    cfg's NLL stride. Returns (lock verification, sto_score, nll_rank)."""
    v = v or verify_own_lock(out); stride = cfg['stage_order']['nll']['stride']; bad = []
    for f in ('sto_score.json', 'nll_rank.json'):
        if not (out / f).is_file():
            bad.append(f'{f} missing')
    if bad:
        raise RuntimeError(f'outputs incomplete: {bad}')
    res, nll = (json.loads((out / f).read_text()) for f in ('sto_score.json', 'nll_rank.json'))
    for f, x in (('sto_score.json', res), ('nll_rank.json', nll)):
        if x.get('lock_sha256') != v['lock_sha256']:
            bad.append(f"{f}: lock {x.get('lock_sha256')} != current lock {v['lock_sha256']}")
        if x.get('stride') != stride:
            bad.append(f"{f}: stride {x.get('stride')} != cfg stride {stride}")
    if bad:
        raise RuntimeError(f'outputs not bound to the current lock / stride: {bad}')
    return v, res, nll


def binding_line(out, v):
    return (f"Binding: this study's lock {v['lock_sha256']}; sto_score.json sha256 {lock.sha256(out / 'sto_score.json')}; "
            f"nll_rank.json sha256 {lock.sha256(out / 'nll_rank.json')}.")


def verify_outputs(cfg, out):
    """Audit r1 S8 (DONE and DONE re-entry): lock preflight; both JSON files bound to the current lock and stride; and
    sto_score.md carries the binding line of exactly these files. Returns a short summary; raises otherwise."""
    v, res, nll = load_outputs(out, cfg); md = out / 'sto_score.md'
    if not md.is_file() or binding_line(out, v) not in md.read_text():
        raise RuntimeError('sto_score.md missing or not built from the current sto_score.json / nll_rank.json / lock')
    return dict(lock_sha256=v['lock_sha256'][:16], stride=res['stride'], report_sha256=lock.sha256(md)[:16])


def _gap_status(e):
    """Why the seed-level (bounded Fieller) interval is or is not given."""
    st = e.get('seed_interval_status'); sl = e.get('seed_level') or {}
    if st != 'evaluated':
        return f'no seed-level interval: {st}'
    if sl.get('bounded'):
        return 'bounded'
    dc = sl.get('denominator_ci95')
    return ('no bounded Fieller interval: ' + (sl.get('reason') or 'unbounded/disjoint') +
            (f"; denominator seed-level 95% [{dc[0]:+.3f}, {dc[1]:+.3f}]" + (' includes 0' if dc[0] <= 0 <= dc[1] else '') if dc else ''))


def stage_report(out):
    v = verify_own_lock(out); cfg = json.loads((out / 'cfg_effective.json').read_text()); v, res, nll = load_outputs(out, cfg, v)
    rf = res['reference']; arms = list(res['orders'])
    o = ['# stage_order: AR4-RF5 stage order (L = 128, N13 data set 0 reference)', '', res['metric_note'] + '.', '',
         f"Reference: {rf['dir']} (LOCK {rf['lock_sha256'][:16]}, truth completed {rf['truth_completed_utc']}); this study's lock {res['lock_sha256'][:16]} created {res['lock_created_utc']}.",
         'Disclosure: ' + rf['disclosure'] + '.', '', 'Orders (plan notation, colour ID = label + 1): ' + ', '.join(f"{a} = {v_['name']}" for a, v_ in res['orders'].items())
         + f"; A = {rf['A']} (order 1234), AR1 = {rf['AR1']}; seeds {rf['seeds']}.", '', binding_line(out, v), '']
    o += ['## Selected checkpoints (contract-only selection; locked selection records)', '', '| model | lr | iters | expansion | final edge flags | extension |', '|---|---|---|---|---|---|']
    for n, x in res['selection'].items():
        o.append(f"| {n} | {x['lr']:g} | {x['iters']} | {x['expansion'] or '-'} | {', '.join(x['edge_flags_final']) or '-'} | {x['extension']} |")
    o.append('')
    for P, b in sorted(res['P'].items(), key=lambda x: int(x[0])):
        o += [f"## P = {P} (reference periodic-stationary: {b['truth']['stationarity']['passed']})", '',
              '| unit | E_m2_phase (95%) | r (95%) | window m2 ratio (95%) | eligible |', '|---|---|---|---|---|']
        for n, u in b['units'].items():
            o.append(f"| {n} | {_c(u[EM])} | {_c(u['r'])} | {_c(u['m2_ratio'])} | {'yes' if u['eligible'] else 'no (' + ', '.join(u['failed_sides']) + ')'} |")
        o += ['', '| contrast | metric | seed mean, bootstrap 95% | seed t 95% | same sign | steady-state seeds (mean) |', '|---|---|---|---|---|---|']
        for cn, c in b['contrasts'].items():
            for X, e in c.items():
                m, s_ = e['all_units'], e['steady_state']; st = m.get('seed_t') or {}
                o.append(f"| {cn} | {X} | {_c(m['boot'])} | {_c(dict(point=st.get('point'), ci95=st.get('ci95')))} | {'yes' if m['sign_consistent'] else 'no'} | "
                         f"{(str(s_['seeds']) + ' ' + _c(s_['boot'])) if s_ else '-'} |")
        o += ['', '| gap ratio (X - A) / (AR1 - A) | metric | units | seeds num / den | conditional on the nets (95%) | seed level (95%, bounded Fieller) | interval status | denominator (95%, nets) | gap resolved |',
              '|---|---|---|---|---|---|---|---|---|']
        for X, g in b['gap_ratio'].items():
            for M, e in g.items():
                for lab, f in (('all units', e), ('steady state (both-sides eligible)', e.get('steady_state'))):
                    if not f:
                        o.append(f"| {X} | {M} | {lab} | - | not computed: a side has no both-sides-eligible seed | - | - | - | - |"); continue
                    sl = f.get('seed_level') or {}
                    o.append(f"| {X} | {M} | {lab} | {f['seeds_num']} ({len(f['seeds_num'])}) / {f['seeds_den']} ({len(f['seeds_den'])}) | {crs_post._ratio(f, 2)} | "
                             f"{'-' if not sl.get('ci95') else '[%+.2f, %+.2f]' % tuple(sl['ci95'])} | {_gap_status(f)} | {_c(f['denominator'])} | {'yes' if f['gap_resolved'] else 'no'} |")
        o += ['', 'Seed-level interval: paired moment covariance + bounded Fieller (nominal 95%, crs_post). When the denominator seed-mean '
              'difference AR1 - A is not separated from 0 relative to its seed-level spread, the Fieller set is unbounded or disjoint and no '
              'interval is reported (status column). Steady-state rows use only the units whose run and reference are periodic-stationary; '
              'they are conditional on that selection.', '']
        o += ['Sk anisotropy rows are descriptive: seed means (t 95%) over the record windows of ALL completed units (both-sides eligibility not applied).', '',
              '| Sk anisotropy, log(model/ref) | ' + ' | '.join(b['aniso'][arms[0]].keys()) + ' |', '|---|' + '---|' * len(b['aniso'][arms[0]])]
        for k, a in b['aniso'].items():
            o.append(f'| {k} seed mean (all completed units) | ' + ' | '.join(_t(v_['seed_mean']) for v_ in a.values()) + ' |')
            if k in arms:
                o.append(f'| {k} minus A | ' + ' | '.join(_t(v_['minus_A']) for v_ in a.values()) + ' |')
        o.append('')
    o += [f"## Held-out teacher-forced NLL by stage rank (contract validation chains, stride {nll['stride']})", '', '| model | order | rank 1 | rank 2 | rank 3 | rank 4 | total |', '|---|---|---|---|---|---|---|']
    for n, m in nll['models'].items():
        o.append(f"| {n} | {m['order_name']} | " + ' | '.join(f'{x:.5f}' for x in m['rank']) + f" | {m['total']:.5f} |")
    o += ['', '| contrast | rank 1 | rank 2 | rank 3 | rank 4 | total (seed t 95%) |', '|---|---|---|---|---|---|']
    for cn, c in nll['contrasts'].items():
        o.append(f'| {cn} | ' + ' | '.join(_t(x, 5) for x in c['rank']) + f" | {_t(c['total'], 5)} |")
    write_atomic(out / 'sto_score.md', '\n'.join(o) + '\n'); print('report ok', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['score', 'nll', 'report']); ap.add_argument('--cfg'); ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int)
    a = ap.parse_args(argv); out = Path(a.out).resolve()
    if a.cmd == 'report':
        stage_report(out); return 0
    cfg = json.loads((out / 'cfg_effective.json').read_text())
    if a.cfg and json.loads(Path(a.cfg).read_text()) != cfg:
        raise SystemExit(f'{a.cfg} differs from {out}/cfg_effective.json')
    sto.recipe_check(cfg)
    if a.cmd == 'score':
        stage_score(cfg, out)
    else:
        stage_nll(cfg, out, a.stride)
    return 0


if __name__ == '__main__':
    sys.exit(main())
