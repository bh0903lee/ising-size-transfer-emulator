"""N17 sgle_baseline driver (PLAN.md). Stages:
  fit    --cand A1     likelihood (L0, L1, L2k, L2) -> static refinement -> kinetic refinement -> h-convergence
  gate   --cand A1     adequacy gate G1-G5 on the validation chains
  emu_gate             G3/G4 of the frozen emulator emu_s1 (contract data only; G1/G2 are its recorded rollout_val)
  select               PLAN section 6 selection rule over the gate records present
  cost                 L = 128, 1320-chain substep timing on the current GPU and the predicted GPU-h of section 7
  predict              (after audit + freeze only) frozen dxi.run_driven rollouts at L = 128; refuses without FROZEN
Usage: H2H_DEVICE=cuda python n17.py <stage> --cfg cfg_n17sgle_smoke.json --out smoke [--cand A1]
fit / gate / predict run under an audit hook that refuses to open truth / reference / score files (PLAN section 2).
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(NEXT / 'headtohead')); sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

BLOCK = ('/truth/', 'driven_xi/OUT', 'driven_short_long/OUT', 'protocol/MAIN_OUT', 'score.json', 'score.md', '/verification/')
_ACCESS = []


def allowed_data(cfg, out):
    """r3 (m5) whitelist of repo data paths the guarded stages may open (prefixes, absolute). Code (*.py, *.pyc) and
    paths outside the repo (site-packages, /proc, /tmp) are always allowed; everything else under the repo is refused."""
    net = rel(cfg, cfg['emu']['net'])
    return [str(rel(cfg, cfg['contract']).resolve()) + os.sep, str(rel(cfg, cfg['classical_info']).resolve()), str(rel(cfg, cfg['emu_selection']).resolve()),
            str(net.resolve()), str(net.with_name(net.stem + '.manifest.json').resolve()), str(Path(out).resolve()) + os.sep,
            str(Path(cfg['_path']).resolve()), str(HERE / 'FREEZE_MANIFEST.json'), str(HERE / 'n17_seq.sh')]   # n17_seq.sh: lineage code digest


def guard(out, stage, allow=None, block=BLOCK):
    """Refuse reference/truth/score paths (blacklist) and (r3) any repo file that is neither code nor on the whitelist;
    log every opened repo path to access_<stage>.log."""
    logf = Path(out) / f'access_{stage}.log'; root = str(NEXT.parent.resolve()) + os.sep; allow = list(allow or [])

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if any(b in p for b in block):
                raise PermissionError(f'N17 guard: access to {p} is not allowed in stage {stage}')
            rp = os.path.realpath(p)
            if rp.startswith(root) or p.startswith(str(NEXT.parent)):
                _ACCESS.append(p)
                if allow and not (rp.endswith(('.py', '.pyc')) or os.path.isdir(rp) or any(rp == a or (a.endswith(os.sep) and rp.startswith(a)) for a in allow)):
                    raise PermissionError(f'N17 guard: {p} is not on the whitelist of stage {stage}')
    sys.addaudithook(hook)
    return logf


def write_access(logf):
    logf.write_text('\n'.join(sorted(set(_ACCESS))) + '\n')


import sgle  # noqa: E402
import lik  # noqa: E402
import refine  # noqa: E402


def jdump(path, obj):
    def cv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if torch.is_tensor(o):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    tmp = Path(str(path) + '.tmp'); tmp.write_text(json.dumps(obj, indent=1, default=cv)); os.replace(tmp, path)


def load_cfg(p):
    cfg = json.loads(Path(p).read_text()); cfg['_dir'] = str(Path(p).resolve().parent); cfg['_path'] = str(Path(p).resolve()); return cfg


def rel(cfg, p):
    return Path(cfg['_dir']) / p


def contract_data(cfg, log):
    """Training / validation entries [eq16, eq24, q16, q24] with the emulator's chain split (sha-checked)."""
    from h2hlib.contract import Contract, contract_id
    from h2hlib.kernels import chain_split
    C = Contract(rel(cfg, cfg['contract'])); data = C.training_data(cfg['sizes'], quench=True)
    tr, va, man = chain_split(data, cfg['val_frac'], cfg['split_seed'])
    ref = json.loads(rel(cfg, cfg['emu_selection']).read_text())['split']
    same = [a['val_idx_sha256'] == b['val_idx_sha256'] for a, b in zip(man, ref)]
    if not all(same) or len(man) != len(ref):
        raise RuntimeError(f'chain split differs from the emulator split: {same}')
    Tc = float(json.loads(rel(cfg, cfg['classical_info']).read_text())['gpfss_parameters']['Tc'])
    log(f'contract {contract_id(rel(cfg, cfg["contract"]))[:16]}; split identical to the emulator ({len(man)} entries); Tc_est {Tc}')
    return C, tr, va, man, Tc


def subset(entries, cfg):
    """Smoke only: keep every k-th chain (cfg['subset_chain_stride']) to shrink the data; main uses all chains."""
    k = cfg.get('subset_chain_stride', 1)
    return [(fr[:, ::k], T[::k], kind) for fr, T, kind in entries] if k > 1 else entries


def logger(out):
    f = open(Path(out) / 'log.txt', 'a')

    def log(*a):
        s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); f.write(s + '\n'); f.flush()
    return log


def code_sha(*names):
    import score
    return {n: score.sha256((HERE / n).resolve()) if (HERE / n).exists() else None for n in names}   # None: file not released


CACHE_SCHEMA = 'n17_cache_v2'   # r2a (M01): v1 caches (no data identity) are never accepted
H2H_CODE = ('../headtohead/h2hlib/contract.py', '../headtohead/h2hlib/kernels.py', '../headtohead/h2hlib/stats.py', '../headtohead/h2hlib/lock.py',
            '../headtohead/h2hlib/sim.py')
CACHE_FILES = dict(lik=('lik.py', 'sgle.py', 'n17.py') + H2H_CODE, static=('refine.py', 'sgle.py', 'lik.py', 'n17.py') + H2H_CODE)


def data_identity(cfg, Tc, man):
    """r2a (M01): what the fitted numbers depend on besides cfg and code: the contract CONTENT (contract id = sha256 of
    contract.json, which itself hashes every data file; Contract verifies the files on open), the GP-FSS record that
    gives Tc (file sha256 and the value used), the chain split actually used (validation index sha256 per entry) and
    the smoke chain subset."""
    import score
    from h2hlib.contract import contract_id
    return dict(contract_id=contract_id(rel(cfg, cfg['contract'])), classical_info_sha256=score.sha256(rel(cfg, cfg['classical_info'])), Tc_est=float(Tc),
                split=[m['val_idx_sha256'] for m in man], subset_chain_stride=cfg.get('subset_chain_stride', 1))


def cache_key(cfg, stage, extra, files=None, data_id=None):
    """Stage-cache identity (r3 m3, r2a M01): schema + the cfg blocks the stage depends on + the code closure of the stage
    (local files and the h2hlib modules that build data, split and targets) + the data identity + extra, sha256."""
    import hashlib
    blk = dict(lik=cfg['lik'], sizes=cfg['sizes'], subset=cfg.get('subset_chain_stride', 1), split=[cfg['val_frac'], cfg['split_seed']],
               contract=cfg['contract'], classical_info=cfg['classical_info'], static=cfg['static'] if stage == 'static' else None)
    files = files or CACHE_FILES[stage]
    return hashlib.sha256(json.dumps(dict(schema=CACHE_SCHEMA, stage=stage, blk=blk, code=code_sha(*files), data=data_id, extra=extra),
                                     sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ lineage (r2a, B01)

LINEAGE_CODE = ('sgle.py', 'lik.py', 'refine.py', 'gate.py', 'score.py', 'n17.py', 'cardpolicy.py', 'n17_seq.sh')


def lineage_now(cfg):
    """Identity of the producing run: cfg file sha256, the combined sha256 of this study's code, the freeze manifest."""
    import hashlib
    import score
    code = hashlib.sha256(json.dumps(code_sha(*LINEAGE_CODE), sort_keys=True).encode()).hexdigest()
    fm = HERE / 'FREEZE_MANIFEST.json'
    return dict(schema='n17_lineage_v1', cfg_sha256=score.sha256(cfg['_path']), code_sha256=code, freeze_manifest_sha256=score.sha256(fm) if fm.exists() else None)


def _relkey(path):
    return os.path.relpath(Path(path).resolve(), NEXT.parent)


def stamp(cfg, parents=()):
    """Lineage record of a stage output: lineage_now + {parent path (relative to the repo root): sha256}."""
    import score
    return dict(lineage_now(cfg), parents={_relkey(p): score.sha256(p) for p in parents})


def check_lineage(cfg, rec, what):
    """Problems (list of str) of one stage record against the current run: lineage present and every recorded parent
    unchanged. A different cfg / code / freeze manifest hash gives a warning (not pinned in the released code)."""
    import score
    lin = rec.get('lineage') if isinstance(rec, dict) else None
    if not lin:
        return [f'{what}: no lineage record (produced by older code or another run)']
    now = lineage_now(cfg); code = [f'{what}: {k} differs ({str(lin.get(k))[:12]} vs current {str(now[k])[:12]})' for k in ('cfg_sha256', 'code_sha256', 'freeze_manifest_sha256')
                                    if lin.get(k) != now[k]]; bad = []
    if code:
        warnings.warn('; '.join(code) + ' (not enforced)')
    for rp, h in lin.get('parents', {}).items():
        f = NEXT.parent / rp
        if not f.exists():
            bad.append(f'{what}: parent {rp} missing')
        elif score.sha256(f) != h:
            bad.append(f'{what}: parent {rp} changed since this output was made')
    return bad


def pred_ident(cfg, out, cand, P):
    """What a completed prediction must have been produced from (B01): fit and selection digests, cfg / code lineage,
    protocol, size, chains, RNG label."""
    import score
    out = Path(out); ev = cfg['eval']; L = ev['L']; sel = out / 'selection.json'
    return dict(cand=cand, fit_sha256=score.sha256(out / f'fit_{cand}.json'), selection_sha256=score.sha256(sel) if sel.exists() else None,
                lineage={k: v for k, v in lineage_now(cfg).items()}, protocol=score.proto(cfg, P), L=L, chains=ev['chains'], burn=ev['burn'],
                rng_label=list(pred_label(cfg, cand, P, L)))


def pred_label(cfg, cand, P, L):
    """RNG label of a prediction (audit 12-05, N17-02): (eval.rng_root, candidate, 'P<P>', L)."""
    import score
    return (score.rng_root(cfg), cand, f'P{P}', L)


def validate_prediction(cfg, out, cand, P):
    import score
    f = score.pred_file(out, cand, P, cfg['eval']['L']); side = Path(str(f) + '.json')
    if not f.exists():
        return [f'{f.name}: missing']
    if not side.exists():
        return [f'{f.name}: completed npz without its sidecar (interrupted between the two writes)']
    sd = json.loads(side.read_text()); bad = []
    if sd.get('sha256') != score.sha256(f):
        bad.append(f'{f.name}: npz sha256 differs from its sidecar')
    want = json.loads(json.dumps(pred_ident(cfg, out, cand, P), default=str)); have = sd.get('ident')
    if isinstance(have, dict) and have.get('lineage') != want.get('lineage'):   # cfg / code hashes: a warning (not pinned)
        warnings.warn(f'{f.name}: produced with another cfg / code / freeze manifest (not enforced)'); have = dict(have, lineage=want['lineage'])
    if have != want:
        keys = sorted(k for k in set(want) | set(have or {}) if (have or {}).get(k) != want.get(k))
        bad.append(f'{f.name}: produced from another fit / selection / cfg / code / protocol (differs in {keys})')
    return bad


STAGE_FILES = ('fit_A1.json', 'fit_A2.json', 'fit_A3.json', 'fit_A4.json', 'fit_A5.json', 'gate_A1.json', 'gate_A2.json', 'gate_A3.json', 'gate_A4.json',
               'gate_A5.json', 'gate_emu_s1.json', 'selection_order.json', 'selection_pre.json', 'selection.json', 'cost.json')


def validate_lineage(cfg, out, cand, need_predictions=True):
    """Every existing stage output of OUT must carry a lineage matching the current run and unchanged parents; the
    selection must name cand; every prediction must match pred_ident. Returns the list of problems (empty = ok)."""
    out = Path(out); bad = []
    for n in STAGE_FILES:
        if (out / n).exists():
            bad += check_lineage(cfg, json.loads((out / n).read_text()), n)
    if (out / 'selection.json').exists() and json.loads((out / 'selection.json').read_text()).get('chosen') != cand:
        bad.append(f'selection.json does not choose {cand}')
    if need_predictions:
        for P, _ in cfg['eval']['periods']:
            bad += validate_prediction(cfg, out, cand, P)
    return bad


def load_cache(path, key):
    if not Path(path).exists():
        return None
    S = torch.load(path, weights_only=False)
    if not isinstance(S, dict) or S.get('_key') != key:
        raise RuntimeError(f'stage cache {Path(path).name} does not match the current cfg / code (key); move it aside to recompute')
    return S['value']


def save_cache(path, key, value):
    tmp = Path(str(path) + f'.{os.getpid()}.tmp'); torch.save(dict(_key=key, value=value), tmp); os.replace(tmp, path)


class LikelihoodFailure(FloatingPointError):
    """M06: no finite likelihood base (the L1 fit itself failed numerically): a recorded candidate failure (G5)."""


def numerical_fit_failure(out, cand_id, rec, where, err, log):
    """r3 (M4): a deterministic non-finite result is a candidate failure (G5), recorded in fit_<cand>.json; exit 0."""
    rec.update(numerical_failure=f'{where}: {err}', top_positive=None, convergence=dict(numerical_failure=where))
    jdump(Path(out) / f'fit_{cand_id}.json', rec); log(f'[{cand_id}] NUMERICAL FAILURE in {where}: {err} (recorded; G5 fails)')
    return rec


def coef_change(ta, tb, Tc):
    T = torch.linspace(1.6, 3.6, 41, dtype=torch.float64); out = 0.
    ca = sgle.coeffs(ta, T, Tc, torch.float64, shape=(-1,)); cb = sgle.coeffs(tb, T, Tc, torch.float64, shape=(-1,))
    for k in ('a2', 'a4', 'K1', 'K2', 'G'):
        scale = ca[k].abs().max()
        if scale > 0:
            out = max(out, float((cb[k] - ca[k]).abs().max() / scale))
    return out


def likelihood_stage(pairs, vpairs, nnn, spec, Tc, lc, cand_id, log):
    rows = lik.ols_by_T(pairs, nnn)
    th0 = lik.poly_init(rows, Tc, nnn); L = {}

    def vnll(th, mode, K=lc['K']):
        return lik.objective(th, vpairs, Tc, mode, lc['w_q'], chunk=lc['chunk'], K=K, k_max=lc.get('K_max', lik.MC_K_MAX))
    g = lc.get('gtol', lik.GTOL)
    km = lc.get('K_max', lik.MC_K_MAX)   # M06: moment-closure substep budget (explicit failure above it, never truncation)
    t0 = time.time()
    try:   # M06: no likelihood base without a finite L1 -> recorded candidate numerical failure (LikelihoodFailure, G5)
        th1, h1 = lik.fit_lbfgs(th0, spec, pairs, Tc, 'em', lc['iters_em'], lc['w_q'], log, chunk=lc['chunk'], gtol=g)
    except FloatingPointError as e:
        raise LikelihoodFailure(f'L1 (em): {e}') from e
    L['L1_em'] = dict(th=lik.th_to_json(th1), opt=h1, val=vnll(th1, 'em'), s=time.time() - t0)
    if lc.get('fit_kessler', True):   # diagnostic only (not a base candidate): a numerical failure is recorded, not fatal (M06)
        t0 = time.time()
        try:
            thk, hk = lik.fit_lbfgs(th1, spec, pairs, Tc, 'kessler', lc['iters_mc'], lc['w_q'], log, chunk=lc['chunk'], gtol=g)
            L['L2k_kessler'] = dict(th=lik.th_to_json(thk), opt=hk, val=vnll(thk, 'kessler'), s=time.time() - t0)
        except FloatingPointError as e:
            log(f'[{cand_id}] L2k (kessler, diagnostic) failed ({e})'); L['L2k_error'] = dict(error=str(e), kind=getattr(e, 'kind', 'nonfinite'))
    t0 = time.time(); th2 = None
    try:
        th2, h2 = lik.fit_lbfgs(th1, spec, pairs, Tc, 'mc', lc['iters_mc'], lc['w_q'], log, K=lc['K'], chunk=lc['chunk'], gtol=g, k_max=km)
        L['L2_mc'] = dict(th=lik.th_to_json(th2), opt=h2, val=vnll(th2, 'mc'), s=time.time() - t0, K=lc['K'])
        th16, h16 = lik.fit_lbfgs(th2, spec, pairs, Tc, 'mc', lc['iters_kcheck'], lc['w_q'], log, K=lc['K_check'], chunk=lc['chunk'], gtol=g, k_max=km)
        relchg = coef_change(th2, th16, Tc)   # max relative change of a2(T), a4(T), K1(T), K2(T), G(T) on [1.6, 3.6] (r1)
        L['K_check'] = dict(K=lc['K_check'], max_rel_coef_change=relchg, th=lik.th_to_json(th16), opt=h16, val=vnll(th16, 'mc', lc['K_check']),
                            nll_K16_at_K8_solution=vnll(th2, 'mc', lc['K_check']), switched=bool(relchg > lc['K_rel_tol']))
        if relchg > lc['K_rel_tol']:
            th2 = th16; L['L2_final'] = dict(name='L2_mc_K16', opt=h16)
        else:
            L['L2_final'] = dict(name='L2_mc', opt=h2)
        if not all(torch.isfinite(torch.as_tensor(v)).all() for v in th2.values()):
            raise FloatingPointError('non-finite L2 solution')
    except FloatingPointError as e:   # incl. lik.NumericalTrialError at the L2 solution / validation (M06) -> recorded L1 fallback
        log(f'[{cand_id}] L2 failed ({e})'); L['L2_error'] = str(e); L['L2_error_kind'] = getattr(e, 'kind', 'nonfinite')
        L.pop('L2_final', None); th2 = None
    which, limited = lik.choose_base(L)   # r2a (M03): pre-specified, decidable rule
    if which == 'L2':
        base = L['L2_final']['name'] + (' (budget-limited)' if limited else '')
    else:
        th2 = th1; base = 'L1_em' + (' (budget-limited)' if limited else '')
    L['base_rule'] = dict(chosen=base, budget_limited=limited, gtol=g,
                          rule='L2 if finite and converged (max |grad| <= gtol); else L1 if converged; else L2, labelled budget-limited')
    log(f'[{cand_id}] likelihood base {base}: ' + ', '.join(f"{k} conv {v['opt'].get('converged')} |g| {v['opt'].get('grad_max_abs', float('nan')):.2e}"
                                                         for k, v in L.items() if isinstance(v, dict) and 'opt' in v and k != 'L2_final'))
    return rows, L, base, th2


def stage_fit(cfg, out, cand_id, log):
    cand = dict(cfg['cands'][cand_id], id=cand_id); lc = cfg['lik']; t00 = time.time()
    if cand.get('from_selection') == 'pre':   # A5 (r3, m10): the A1-A4 choice of selection_pre.json + a quadratic a2 shift
        sel = json.loads((Path(out) / 'selection_pre.json').read_text())
        if set(sel['candidates']) != {'A1', 'A2', 'A3', 'A4'}:
            raise RuntimeError('A5 needs the selection over A1-A4 (selection_pre.json)')
        base = json.loads((Path(out) / f'fit_{sel["chosen"]}.json').read_text())['cand']
        cand.update(order=base['order'], nnn=base['nnn'], **{'from': sel['chosen']})
    elif cand['order'] is None:   # A4: the order chosen among A1-A3 by the PLAN section 6 rule (selection_order.json)
        sel = json.loads((Path(out) / 'selection_order.json').read_text())
        if set(sel['candidates']) != {'A1', 'A2', 'A3'}:
            raise RuntimeError('A4 needs the selection over A1-A3 (selection_order.json)')
        cand['order'] = cfg['cands'][sel['chosen']]['order']; cand['order_from'] = sel['chosen']
    rec = dict(cand=cand, device=sgle.DEV)
    C, tr, va, man, Tc = contract_data(cfg, log); rec['Tc_est'] = Tc; rec['split'] = man; did = data_identity(cfg, Tc, man); rec['data_identity'] = did
    par = [Path(out) / 'selection_order.json'] if cand.get('order_from') else []
    par += [Path(out) / 'selection_pre.json', Path(out) / f"fit_{cand['from']}.json"] if cand.get('from') else []
    rec['lineage'] = stamp(cfg, par)
    tr, va = subset(tr, cfg), subset(va, cfg)
    eq_tr = [e for e in tr if e[2] == 'eq']; q_tr = [e for e in tr if e[2] == 'quench']
    pairs = lik.build_pairs(eq_tr, lc['pair_stride_eq']) + lik.build_pairs(q_tr, lc['pair_stride_q'], lc['quench_max_t'])
    vpairs = lik.build_pairs([e for e in va if e[2] == 'eq'], lc['pair_stride_eq']) + \
        lik.build_pairs([e for e in va if e[2] == 'quench'], lc['pair_stride_q'], lc['quench_max_t'])
    rec['n_sites'] = dict(train=lik.n_sites(pairs), val=lik.n_sites(vpairs)); log(f'[{cand_id}] pairs {rec["n_sites"]}')
    nnn = cand['nnn']; spec = lik.pack_spec(nnn, lc['deg'])
    # ---- likelihood
    ck = Path(out) / f'stage_lik_{cand_id}.pt'; key_l = cache_key(cfg, 'lik', nnn, data_id=did)
    src = [ck] + ([Path(out) / f'stage_lik_{cand["from"]}.pt'] if cand.get('from') else [])   # A5 reuses its base's likelihood
    S = next((x for x in (load_cache(f, key_l) for f in src) if x is not None), None)
    if S is not None:
        rows, L, base, th_lik = S['rows'], S['L'], S['base'], S['th_lik']; log(f'[{cand_id}] likelihood stage loaded (key {key_l[:12]})')
    else:
        try:
            rows, L, base, th_lik = likelihood_stage(pairs, vpairs, nnn, spec, Tc, lc, cand_id, log)
        except LikelihoodFailure as e:   # M06: recorded, not disguised as a fit and not a job crash
            return numerical_fit_failure(out, cand_id, rec, 'likelihood', e, log)
        save_cache(ck, key_l, dict(rows=rows, L=L, base=base, th_lik=th_lik))
    rec['cache_keys'] = dict(lik=key_l)
    rec['L0_ols_by_T'] = rows
    rec['likelihood'] = L; rec['likelihood_base'] = base
    a4_ok = lik.a4_positive(th_lik, Tc); rec['a4_lik_positive'] = a4_ok
    log(f'[{cand_id}] likelihood base {base}; a4 positive on [1.6, 3.6]: {a4_ok}; val quasi-NLL ' +
        ', '.join(f'{k} {v["val"][0]:.5f}' for k, v in L.items() if 'val' in v))
    # ---- targets (training chains)
    et = {2 * e[0].shape[-1]: refine.eq_targets(e) for e in eq_tr}
    ks = refine.quench_ks(cfg['kinetic']['kmax'], cfg['kinetic']['n_k'])
    qt = {2 * e[0].shape[-1]: refine.quench_targets(e, ks) for e in q_tr}
    rec['targets'] = dict(eq={str(L): r for L, r in et.items()}, quench={str(L): dict(k=q['k'], lm2=q['lm2'], se=q['se'], Tq=q['Tq']) for L, q in qt.items()})
    # ---- static refinement
    ck2 = Path(out) / f'stage_static_{cand_id}.pt'; key_s = cache_key(cfg, 'static', [key_l, {k: v for k, v in cand.items() if k != 'id'}], data_id=did)
    S2 = load_cache(ck2, key_s); rec['cache_keys']['static'] = key_s
    if S2 is not None:
        th_s, srec = S2; log(f'[{cand_id}] static stage loaded (key {key_s[:12]})')
    else:
        t0 = time.time()
        try:
            th_s, srec = refine.fit_static(th_lik, cand, a4_ok, et, cfg['static'], Tc, log)
        except FloatingPointError as e:
            return numerical_fit_failure(out, cand_id, rec, 'static', e, log)
        srec['s'] = time.time() - t0; save_cache(ck2, key_s, (th_s, srec))
    rec['static'] = srec
    # ---- kinetic refinement + h-convergence (halve h at most max_halvings times)
    h = 1.; hcap = cfg['hconv']['h_cap']; halvings = []   # h = scale of the temperature-dependent step sgle.h_of
    for it in range(cfg['hconv']['max_halvings'] + 1):
        kc = dict(cfg, kinetic=dict(cfg['kinetic'], h_scale=h, h_cap=hcap)); sgle.ACC.update(n=0, acc=0.)
        try:
            g0, g1, krec = refine.kinetic_fit(th_s, th_lik['lG'], Tc, qt, et, kc, log)
            if krec['at_edge']['g0']:   # one widening of the g0 grid (PLAN 5.4)
                kc = dict(kc, kinetic=dict(kc['kinetic'], g0_range=cfg['kinetic']['g0_range_wide']))
                g0, g1, krec = refine.kinetic_fit(th_s, th_lik['lG'], Tc, qt, et, kc, log); krec['widened'] = True
            th_f = refine.with_kinetic(th_s, g0, g1)
            hc = refine.h_convergence(th_f, Tc, qt[min(qt)], min(et[max(et)], key=lambda r: abs(r['T'] / Tc - 1)), kc, h)
        except FloatingPointError as e:
            rec['static'] = srec; rec['th_static'] = lik.th_to_json(th_s)
            return numerical_fit_failure(out, cand_id, rec, 'kinetic', e, log)
        acc = float(sgle.ACC['acc']) / max(sgle.ACC['n'], 1); hc['mala_acceptance'] = acc; halvings.append(dict(kinetic=krec, hconv=hc))
        log(f'[{cand_id}] h scale {h:.4g}: hconv {hc}')
        if hc['ok']:
            break
        if it < cfg['hconv']['max_halvings']:
            h /= 2
    rec.update(kinetic=krec, halvings=[dict(h_scale=x['hconv']['h_scale'], hconv=x['hconv'], g0=x['kinetic']['g0'], g1=x['kinetic']['g1']) for x in halvings],
               hconv=hc, h_scale=h, h_cap=hcap, mala_acceptance=acc, integrator_unresolved=not hc['ok'], top_positive=refine.top_positive(th_f, cand['order'], Tc),
               th_lik=lik.th_to_json(th_lik), th_static=lik.th_to_json(th_s), th=lik.th_to_json(th_f), fit_s=time.time() - t00)
    sa = srec['attempts'][-1]
    rec['convergence'] = dict(likelihood=L.get('base_rule'), static=dict(nm_message=sa['nm_message'], n_evals=sa['n_evals'], maxfev=cfg['static']['nm_maxfev'],
                                                                           budget_exhausted=bool(sa['n_evals'] >= cfg['static']['nm_maxfev']), at_edge=sa['at_edge'],
                                                                           n_evals_strata_disagree=sa.get('n_evals_strata_disagree')),
                              kinetic=dict(at_edge=krec['at_edge'], widened=bool(krec.get('widened'))), hconv=dict(ok=hc['ok'], h_scale=h),
                              note='budget-limited or unresolved items limit the interpretation (PLAN 6, 10)')
    jdump(Path(out) / f'fit_{cand_id}.json', rec); log(f'[{cand_id}] fit done in {rec["fit_s"]:.0f} s')
    return rec


def kernel_from(rec, integrator='mala', split=True):
    return sgle.SGLEKernel(rec['th'], rec['Tc_est'], rec['h_scale'], integrator, rec['h_cap'], split=split)


def stage_gate(cfg, out, cand_id, log):
    import gate
    rec = json.loads((Path(out) / f'fit_{cand_id}.json').read_text())
    C, tr, va, man, Tc = contract_data(cfg, log); va = subset(va, cfg)
    kern = None if rec.get('numerical_failure') else kernel_from(rec)
    t0 = time.time(); res = gate.run_gate(kern, va, cfg, Tc, f'sgle|{cand_id}', rec, log=log); res['s'] = time.time() - t0
    res['lineage'] = stamp(cfg, [Path(out) / f'fit_{cand_id}.json']); res['fit_convergence'] = rec.get('convergence')
    jdump(Path(out) / f'gate_{cand_id}.json', res); log(f'[{cand_id}] gate passed: {res["passed"]} ({res["s"]:.0f} s)')
    return res


def stage_emu_gate(cfg, out, log):
    import gate
    import h2h
    C, tr, va, man, Tc = contract_data(cfg, log); va = subset(va, cfg)
    em = cfg['emu']; path = rel(cfg, em['net'])
    k, prov = h2h.load_trained(dict(type='p2', variant=em['variant']), path, C)
    t0 = time.time(); res = gate.run_gate(k, va, cfg, Tc, 'emu_s1', None, skip_g12=True, log=log); res['s'] = time.time() - t0
    sel = json.loads(rel(cfg, cfg['emu_selection']).read_text()); res['recorded_rollout_val'] = sel['rollout_val'][sel['chosen']['name']]
    res['lineage'] = stamp(cfg, [path])
    jdump(Path(out) / 'gate_emu_s1.json', res); log(f'emu_s1 G3 {[(k, v["E_q"]) for k, v in res["G3"].items()]} G4 {res["G4"]["E_tau"]}')


def stage_select(cfg, out, log, scope='final'):
    """PLAN section 6. scope 'order': over A1-A3 -> selection_order.json (fixes the potential order of A4);
    'pre': over A1-A4 -> selection_pre.json (the base of A5); 'final': over A1-A5 -> selection.json.
    All gate records of the scope are required."""
    need = dict(order=['A1', 'A2', 'A3'], pre=['A1', 'A2', 'A3', 'A4'], final=['A1', 'A2', 'A3', 'A4', 'A5'])[scope]
    miss = [k for k in need if not (Path(out) / f'gate_{k}.json').exists()]
    if miss:
        raise RuntimeError(f'select {scope}: gate records missing {miss}')
    G = {k: json.loads((Path(out) / f'gate_{k}.json').read_text()) for k in need}
    passed = {k: v for k, v in G.items() if v['passed']}
    pool = passed or G; best = min(pool, key=lambda k: G[k]['V_eq'])
    sel = dict(scope=scope, candidates={k: dict(V_eq=v['V_eq'], passed=v['passed']) for k, v in G.items()}, chosen=best,
               label='passed gate' if passed else 'failed gate (best attempted, minimum V_eq)')
    sel['lineage'] = stamp(cfg, [Path(out) / f'gate_{k}.json' for k in need])
    sel['convergence'] = {k: G[k].get('fit_convergence') for k in need}
    jdump(Path(out) / dict(order='selection_order.json', pre='selection_pre.json', final='selection.json')[scope], sel); log(f'selection ({scope}): {sel}')
    return sel


def stage_cost(cfg, out, log, cand_id=None):
    """Substep timing at L = 128 (l = 64), 1320 chains, and the predicted GPU-h of PLAN section 7."""
    L, B = 128, 1320; l = L // 2; g = torch.Generator(device=sgle.DEV); g.manual_seed(1)
    rec = json.loads((Path(out) / f'fit_{cand_id}.json').read_text()) if cand_id else None
    th = rec['th'] if rec else dict(a2=[-1., 0, 0, 0], a4=[1., 0, 0, 0], K1=[.5, 0, 0, 0], K2=[0., 0, 0, 0], lG=[0., 0, 0, 0], a6=0., a8=0.)
    Tc = rec['Tc_est'] if rec else 2.2697
    T = torch.full((B,), 2.27, dtype=torch.float64); c = {k: v.to(sgle.DEV) for k, v in sgle.coeffs(th, T, Tc).items()}
    p = sgle.init_thirds(B, l, g); res = {}
    if sgle.DEV != 'cuda':   # no idle GPU: N2's measured A6000 time (2-colour compiled MALA, 13.4 ms per L128 1320-chain
        # substep = 17,176 GPU-s / 1.284e6 substeps, protocol_baseline2/MAIN_OUT timing + predict_cost) x 2 for four colours
        res = dict(mala=2 * 17176. / 1.284416e6); src = 'proxy: N2 measured A6000 timing x 2 (four colours, no compile); re-measure on GPU'
    else:
        src = 'measured'
    for name in (('mala', 'em') if sgle.DEV == 'cuda' else ()):
        f = sgle.INTEGRATORS[name]; p = f(p, c, .01, 20, g)
        if sgle.DEV == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time(); n = 200; p = f(p, c, .01, n, g)
        if sgle.DEV == 'cuda':
            torch.cuda.synchronize()
        res[name] = (time.time() - t0) / n
    dev = torch.cuda.get_device_name() if sgle.DEV == 'cuda' else 'cpu'
    plan = []
    if rec:
        Ts = 2.27 + .25 * np.sin(np.linspace(0, 2 * np.pi, 400)); kern = kernel_from(rec)
        G = np.exp([float(sgle.poly(torch.tensor(rec['th']['lG'], dtype=torch.float64), sgle.ufeat(torch.tensor(t, dtype=torch.float64), Tc))) for t in Ts])
        nsub = np.ceil(G / sgle.h_of(rec['th'], Tc, Ts, rec['h_scale'], rec['h_cap'])); burn_n = float(nsub.max())
        for P, n in cfg['eval']['periods']:
            blocks = P // 2 * n; burn = cfg['eval']['burn']
            sub = burn * burn_n + blocks * nsub.mean()
            plan.append(dict(P=P, n=n, blocks=blocks, burn=burn, substeps=float(sub), gpu_h=float(sub * res['mala'] / 3600)))
        del kern
    o = dict(device=dev, source=src, L=L, chains=B, s_per_substep=res, plan=plan, total_gpu_h=float(sum(x['gpu_h'] for x in plan)) if plan else None,
             note='Prediction cost = substeps x s_per_substep(mala); burn at the first block temperature T(0) = 2.27 + 0.25 sin(0) -> bounded by G(2.52)')
    o['lineage'] = stamp(cfg, [Path(out) / f'fit_{cand_id}.json'] if cand_id else [])
    jdump(Path(out) / 'cost.json', o); log(f'cost: {o}')


def chosen(out):
    return json.loads((Path(out) / 'selection.json').read_text())['chosen']


def stage_predict(cfg, out, cand_id, log):
    """Frozen dxi.run_driven('emu', SGLEKernel, ...) at L = eval.L for every period; npz + sidecar (fit sha, cfg sha)."""
    if 'FROZEN' not in cfg.get('status', ''):
        raise SystemExit('predict refuses to run: cfg status is not FROZEN (PLAN section 7: audit + freeze first)')
    import score
    dxi = score.import_dxi(); out = Path(out); ev = cfg['eval']; L = ev['L']
    cand_id = cand_id or chosen(out)
    bud = ev['budget']
    if bud.get('precheck', True):   # r3 (M3); audit 12-05 (section 8): a PRE-check of the measured projection, not a kill switch
        cf = out / 'cost.json'
        if not cf.exists():
            raise SystemExit('predict refused: cost.json missing (run the cost stage on the GPU first)')
        co = json.loads(cf.read_text())
        if co.get('source') != 'measured' or co.get('total_gpu_h') is None:
            raise SystemExit(f'predict refused: cost.json is not a GPU measurement with a projected total ({co.get("source")})')
        cap = bud.get('est_predict_gpu_h')
        if cap is None or co['total_gpu_h'] > cap:
            raise SystemExit(f'predict refused: projected {co["total_gpu_h"]:.1f} GPU-h exceeds the estimated predict budget {cap} (eval.budget.est_predict_gpu_h)')
    ff = out / f'fit_{cand_id}.json'; rec = json.loads(ff.read_text()); kern = kernel_from(rec, split=ev.get('split', True)); (out / 'pred').mkdir(exist_ok=True)
    for P, n in ev['periods']:
        p = score.proto(cfg, P); f = score.pred_file(out, cand_id, P, L)
        if f.exists() or Path(str(f) + '.json').exists():   # r2a (B01): a completed prediction is reused only if it is this run's
            bad = validate_prediction(cfg, out, cand_id, P)
            if bad:
                raise SystemExit('predict refused: ' + '; '.join(bad) + ' - keep it aside and recompute in a new OUT (nothing is deleted automatically)')
            log(f'{f.name}: completed and verified (lineage), reused'); continue
        t0 = time.time(); lab = pred_label(cfg, cand_id, P, L)
        ident = json.loads(json.dumps(pred_ident(cfg, out, cand_id, P), default=str))
        cks = Path(str(f) + '.ckpt.json')   # r3 (m3): dxi's checkpoint signature has no kernel identity; ours does
        if Path(str(f) + '.ckpt').exists() and (not cks.exists() or json.loads(cks.read_text()) != ident):
            raise SystemExit(f'predict refused: checkpoint {f.name}.ckpt belongs to another fit / cfg / code (sidecar mismatch)')
        cks.write_text(json.dumps(ident, sort_keys=True)); kern.n_substeps = kern.n_chain_substeps = 0
        r = dxi.run_driven('emu', kern, L, p, ev['chains'], ev['burn'], lab, ckpt=str(f) + '.ckpt', ckpt_min_s=600, log=log)
        dxi.savez_det(f, **r)
        jdump(Path(str(f) + '.json'), dict(cand=cand_id, fit_sha256=score.sha256(ff), cfg_sha256=score.sha256(cfg['_path']), rng_label=list(lab), protocol=p,
                                            lineage=stamp(cfg, [ff] + ([out / 'selection.json'] if (out / 'selection.json').exists() else [])),
                                            chains=ev['chains'], L=L, sha256=score.sha256(f), seconds_this_process=time.time() - t0,
                                            substeps_this_process=kern.n_substeps, chain_substeps_this_process=kern.n_chain_substeps, ident=ident, device=sgle.DEV, host=os.uname().nodename))
        log(f'predicted {f.name} ({time.time() - t0:.0f} s, {kern.n_substeps} substeps)')


def freeze_list(cfg):
    """Every repo file the frozen study depends on (paths relative to the P3 root): this study's code, cfgs, PLAN and
    launcher, every module file under the repo that the stages import (collected from sys.modules after importing all
    of them: h2hlib, h2h, dxi and its libraries, eligibility), the contract manifest, the GP-FSS record, the emulator
    selection record, the emulator net and its manifest. The cfg itself and the scoring inputs of the references are added
    by freeze_required (Audit re-audit 12-05 R06), the one set used by both the generator and the checker."""
    import gate  # noqa: F401
    import score
    import h2h  # noqa: F401
    score.import_dxi(); score.import_eligibility()
    import h2hlib.lock  # noqa: F401
    files = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if f and str(Path(f).resolve()).startswith(str(NEXT.parent.resolve()) + os.sep) and f.endswith('.py'):
            files.add(Path(f).resolve())
    own = ['PLAN.md', 'run_n17.sh', 'sgle.py', 'lik.py', 'refine.py', 'gate.py', 'score.py', 'n17.py', 'cardpolicy.py', 'n17_seq.sh', 'tests/test_sgle.py', 'pipeline_tiny.py']
    files |= {HERE / f for f in own}
    files |= {rel(cfg, cfg['contract']) / 'contract.json', rel(cfg, cfg['classical_info']), rel(cfg, cfg['emu_selection'])}
    net = rel(cfg, cfg['emu']['net']); files |= {net, net.with_name(net.stem + '.manifest.json')}
    files |= {Path(f) for f in __import__('h2h').shared_code()}
    return sorted({os.path.relpath(Path(f).resolve(), NEXT.parent) for f in files if Path(f).exists()})


def secondary_inputs(cfg):
    """Audit re-audit 12-05 R06: the non-code inputs the scoring reads, resolved exactly as score.py resolves them (HERE /
    path): each existing reference's scoring cfg (dir / scoring_cfg, score.score_reference) and each emulator protocol cfg
    named in references[*].emu[*][*].cfg (score.ref_emu). Absolute paths, sorted."""
    s = set()
    for ref in cfg['eval']['references']:
        if ref['kind'] == 'existing':
            s.add((HERE / ref['dir'] / ref['scoring_cfg']).resolve())
        for by in ref.get('emu', {}).values():
            for d in by.values():
                s.add((HERE / d['cfg']).resolve())
    return sorted(s)


def freeze_required(cfg):
    """(required, pending): THE required set of a production freeze, used by stage_freezelist AND freeze_check (R06):
    freeze_list + the cfg itself (cfg['_path']) + the secondary inputs (secondary_inputs). A secondary input that does
    not exist is never dropped silently: it is returned in `pending` (the generator records it, the checker refuses)."""
    root = NEXT.parent
    req = set(freeze_list(cfg)) | {os.path.relpath(Path(cfg['_path']).resolve(), root)}
    pending = []
    for f in secondary_inputs(cfg):
        (req.add if f.is_file() else pending.append)(os.path.relpath(f, root))
    return sorted(req), sorted(pending)


def stage_freezelist(cfg, out, log):
    import score
    req, pending = freeze_required(cfg)
    files = {f: score.sha256(NEXT.parent / f) for f in req}
    jdump(Path(out) / 'FREEZE_MANIFEST.candidate.json', dict(study='N17 sgle_baseline', created_utc=time.strftime('%F %T', time.gmtime()), files=files,
                                                             pending=pending))
    log(f'freeze list: {len(files)} files -> FREEZE_MANIFEST.candidate.json' + (f'; PENDING (missing secondary inputs, freeze_check refuses): {pending}' if pending else ''))


def freeze_check(cfg, manifest):
    """Launcher gate: the manifest lists every file of freeze_required (the generator's set: freeze_list, the cfg itself,
    the references' scoring cfgs and the emulator protocol cfgs) and every listed file has the recorded sha256 (code /
    config hashes are not pinned in the released code: a warning if not); no secondary input is pending; the cfg is
    FROZEN (not smoke)."""
    import score
    need, pending = freeze_required(cfg)
    if pending:
        raise RuntimeError(f'secondary inputs pending (missing, not frozen): {pending}')
    m = json.loads(Path(manifest).read_text())['files']
    miss = sorted(set(need) - set(m))
    if miss:
        warnings.warn(f'freeze manifest does not list {len(miss)} files, e.g. {miss[:5]}')
    bad = [f for f, h in m.items() if not (NEXT.parent / f).is_file() or score.sha256(NEXT.parent / f) != h]
    if bad:
        warnings.warn(f'files differ from the freeze manifest: {bad[:8]}')
    if 'FROZEN' not in cfg.get('status', '') or 'TINY' in cfg.get('status', '') or cfg.get('subset_chain_stride', 1) != 1:
        raise RuntimeError('cfg is not a frozen production cfg')
    b = cfg['eval'].get('budget') or {}
    if b.get('est_budget_gpu_h') is None or b.get('est_predict_gpu_h') is None or b.get('precheck', True) is not True:
        raise RuntimeError('cfg eval.budget.est_budget_gpu_h and est_predict_gpu_h must be set (from the measured cost) and the precheck enabled')
    score.rng_root(cfg)
    return len(m)


LOCKED_REFUSE = ('fit', 'gate', 'select', 'predict', 'emu_gate', 'cost')
CUDA_MARKERS = ('CUDA error', 'cudaError', 'device-side assert', 'illegal memory access', 'ECC', 'Xid', 'CUBLAS_STATUS', 'CUDNN_STATUS',
                'NCCL', 'unspecified launch failure', 'misaligned address')
RC_JOB, RC_CARD, RC_WAIT = 1, 2, 5   # r3 (M4): 1 = job / code problem (stop), 2 = card fault (retry on another card), 5 = wait


def classify(e, stage):
    """Exit code of an exception. CUDA / driver errors -> card fault; a non-finite field in predict or truth -> card
    fault (the policy treats NaN/inf as a possible hardware symptom; a deterministic one fails on 3 cards -> job
    problem); out-of-memory -> job problem; everything else -> job problem. Numerical failures of fit and gate never
    reach here (recorded as G5)."""
    msg = f'{type(e).__name__}: {e}'
    if type(e).__name__ == 'WaitForReferences':
        return RC_WAIT
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return RC_JOB
    if any(m in msg for m in CUDA_MARKERS) or 'AcceleratorError' in type(e).__name__:
        return RC_CARD
    if isinstance(e, FloatingPointError) and stage in ('predict', 'truth'):
        return RC_CARD
    return RC_JOB


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cand'); ap.add_argument('--scope', default='final'); ap.add_argument('--manifest'); ap.add_argument('--target'); a = ap.parse_args(argv)
    cfg = load_cfg(a.cfg); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = logger(out)
    if a.stage in LOCKED_REFUSE and (out / 'LOCK.json').exists():
        print(f'REFUSED: {a.stage}: {out}/LOCK.json exists (only truth and score run after the lock)', flush=True); sys.exit(RC_JOB)
    if 'FROZEN' in cfg.get('status', '') and 'TINY' not in cfg.get('status', '') and a.stage not in ('freezelist', 'freezecheck'):
        freeze_check(cfg, HERE / 'FREEZE_MANIFEST.json')   # r3 (m2): at the start of every stage of a production run
    tag = a.stage + (f'_{a.cand}' if a.cand else '')
    if a.stage in ('fit', 'gate', 'predict', 'emu_gate', 'select', 'cost'):
        logf = guard(out, tag, allowed_data(cfg, out))
    elif a.stage == 'lock':   # the lock hashes the emulator files of the existing studies (M6) but never opens a truth
        logf = guard(out, tag, None, ('/truth/', 'score.json', 'score.md', '/verification/'))
    else:
        logf = None
    log(f'stage {a.stage} cand {a.cand} cfg {a.cfg} device {sgle.DEV}')
    import score
    try:
        if a.stage == 'fit':
            stage_fit(cfg, out, a.cand, log)
        elif a.stage == 'gate':
            stage_gate(cfg, out, a.cand, log)
        elif a.stage == 'emu_gate':
            stage_emu_gate(cfg, out, log)
        elif a.stage == 'select':
            stage_select(cfg, out, log, a.scope)
        elif a.stage == 'cost':
            stage_cost(cfg, out, log, a.cand or (chosen(out) if (out / 'selection.json').exists() else None))
        elif a.stage == 'predict':
            stage_predict(cfg, out, a.cand, log)
        elif a.stage == 'lock':
            score.stage_lock(cfg, cfg['_path'], out, a.cand or chosen(out), log)
        elif a.stage == 'truth':
            score.stage_truth(cfg, out, log)
        elif a.stage == 'score':
            score.stage_score(cfg, out, a.cand or chosen(out), log)
        elif a.stage == 'validate':   # r2a (B01): the launcher calls this before it skips a stage whose output exists
            t = a.target
            if t == 'LOCK.json':
                ok, lsha, bad = score.verify_lock(out)
            elif t == 'predict':
                bad = validate_lineage(cfg, out, a.cand or chosen(out), need_predictions=True)
            else:
                bad = check_lineage(cfg, json.loads((out / t).read_text()), t) if (out / t).exists() else [f'{t}: missing']
            if bad:
                raise SystemExit('REFUSED: validate ' + t + ': ' + '; '.join(bad))
            log(f'validate {t}: ok')
        elif a.stage == 'freezelist':
            stage_freezelist(cfg, out, log)
        elif a.stage == 'freezecheck':
            log(f'freeze manifest ok: {freeze_check(cfg, a.manifest or HERE / "FREEZE_MANIFEST.json")} files')
        else:
            raise SystemExit(f'unknown stage {a.stage}')
    except SystemExit as e:
        if e.code in (None, 0):
            raise
        code = e.code if isinstance(e.code, int) else RC_JOB
        log(f'REFUSED: {a.stage}: {e.code if isinstance(e.code, str) else "exit " + str(code)}'); sys.exit(code)
    except Exception as e:
        rc = classify(e, a.stage); import traceback; log(f'FAILED ({ {RC_JOB: "job", RC_CARD: "card", RC_WAIT: "wait"}[rc] }) {a.stage}: {type(e).__name__}: {e}')
        traceback.print_exc(); sys.exit(rc)
    finally:
        if logf is not None:
            write_access(logf)


if __name__ == '__main__':
    main()
