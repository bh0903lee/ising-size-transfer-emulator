"""N16 local_kernel driver (PLAN.md r3b). Contract data only; nothing here opens a truth file.

Usage:  python -B lk.py <cmd> --cfg cfg_lk.json [--out OUT] [...]
  jobs                          every job of the selection stage, in run order: 'ref <name> - <status>' (reference gates of
                                the frozen C4r5 checkpoints, run FIRST), 'cand <F> <lam> <status>', last line 'end <n>'
                                (status: todo | corrupt | unconverged | fitted | done | excluded; corrupt = damaged or
                                mismatching record, redone; unconverged = iteration budget left, continued; excluded =
                                unconverged after optimizer.max_total_iter iterations, final; the list is printed only if
                                it is complete, else exit 1)
  ref_gate --name N             the gate + validation NLL of a frozen C4r5 checkpoint (cfg refs)  -> OUT/ref/<N>.gate.json
  fit   --family F --lam X      fit one candidate on the TRAIN chains -> OUT/sel/<F>_lam<X>.{pt,json} (+ validation NLL);
                                an unconverged cached fit is continued from its coefficients
  gate  --family F --lam X      adequacy gate of a fitted candidate   -> OUT/sel/<F>_lam<X>.gate.json
  cand  --family F --lam X      fit then gate (one job); refuses before every reference gate exists; exit 5 if the fit
                                is still unconverged (no gate; the next attempt continues it until max_total_iter), 6 if
                                the worker's claim (--claim/--token) was lost, 7 if ownership could not be read (I/O):
                                nothing is published then. Records are written atomically (temporary file, then rename).
                                Fits run in float64; gates and rollouts load the coefficients in float32
  select                        selection rule (PLAN section 6) -> OUT/SELECTION.json, OUT/GATE_TABLE.md, nets of the chosen
                                candidates in OUT/nets/net_<F>.pt + net_<F>.manifest.json. Exit 2 missing records,
                                3 edge expansion requested (run the new candidates, select again), 4 a family has no
                                converged candidate. An excluded (finally unconverged) candidate is a reported row, not a
                                missing one; an unconverged candidate with budget left counts as missing
  bench [--sizes 128x1320,...] [--fit_eval]   timing only (random weights): s per kernel step; s per objective evaluation
  dxicfg [--template T --dest D] fill the dxi cfg template with the selected nets (paths, sha256)
Environment: H2H_DEVICE=cpu|cuda (default cuda if available), as h2hlib.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lklib import frozen  # noqa: E402,F401
from lklib import aio, claims  # noqa: E402
from lklib.fit import fit, fit_data, get_vec, objective  # noqa: E402
from lklib.gate import run_gate  # noqa: E402
from lklib.kernel import LocalKernel  # noqa: E402
from lklib.specs import LADDER  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.kernels import ParamKernel, chain_split, validation_nll  # noqa: E402
from h2hlib.sim import DEV, gen  # noqa: E402

COMPONENTS = ('E_U4', 'E_m2', 'E_q', 'E_tau')
FIT_KEYS = ('name', 'family', 'type', 'ar', 'lam', 'n_params', 'train_nll', 'val_nll', 'nit', 'nfev', 'converged', 'net_sha256', 'contract_id')
GATE_KEYS = ('V_eq', 'checks', 'passed', 'net_sha256')
GUARD = [None]          # (claim directory, token) of the worker that started this process, or None (manual run)


def guard():
    """Called immediately before every publish: a job whose claim was taken over must not write (Audit r1 F04)."""
    if GUARD[0] is not None:
        claims.verify(*GUARD[0])


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def resolve(p):
    p = Path(p); return p if p.is_absolute() else HERE / p


def cand_name(fam, lam):
    return f'{fam}_lam{lam:g}'


FIT_DTYPE = torch.float64       # internal audit r3 M3: float32 gradients stall L-BFGS (line-search stops) -> fit in float64
RUN_DTYPE = torch.float32       # gates, validation NLL of the selection, rollouts: float32 copies of the float64 fit


def make_model(fam, cfg, dtype=FIT_DTYPE):
    fc = cfg['families'][fam]
    if fc['type'] == 'param':
        return ParamKernel(fc.get('ar', 4)).to(DEV, dtype)
    L = LADDER[fc.get('ladder', fam)]
    return LocalKernel(L['spec'], L['ar'], name=fam, dtype=dtype).to(DEV)


def load_model(pt, rec=None, dtype=RUN_DTYPE):
    """Rebuild a fitted model from <name>.pt and its record <name>.json (or a manifest with the same keys), in `dtype`
    (default float32: the stored float64 coefficients are rounded once; Z2 equivariance is exact in either dtype)."""
    pt = Path(pt); rec = rec or json.loads(pt.with_suffix('.json').read_text())
    if rec['type'] == 'param':
        m = ParamKernel(rec['ar']).to(DEV, dtype)
    else:
        m = LocalKernel([tuple(x) for x in rec['spec']], rec['ar'], name=rec['family'], dtype=dtype).to(DEV)
    m.load_state_dict(torch.load(pt, map_location=DEV)); m.eval()
    return m


def card():
    """Card that computed a record (GPU fault policy): host, GPU index, UUID (env LK_CARD_UUID from the worker)."""
    from lklib import cards
    return cards.card_info()


def finite_or_fail(what, *vals):
    """GPU fault policy: non-finite numbers are a failure of the card that produced them, never a record."""
    bad = [i for i, v in enumerate(vals) if v is None or not np.all(np.isfinite(np.asarray(v, float)))]
    if bad:
        raise RuntimeError(f'{what}: non-finite values (positions {bad}) - refused to publish (GPU fault policy)')


def max_total(cfg):
    return int((cfg.get('optimizer') or {}).get('max_total_iter', 60000))


class Ctx:
    """Contract, frozen chain split and fit data (loaded once per process)."""

    def __init__(s, cfg):
        s.cfg = cfg; s.C = Contract(resolve(cfg['contract']), verify=cfg.get('verify_contract', True))
        cid = contract_id(s.C.dir)
        if cid != cfg['contract_id']:
            raise RuntimeError(f'contract id {cid} != cfg {cfg["contract_id"]}')
        s.cid = cid; t = cfg['train']
        data = s.C.training_data(t['sizes'], quench=t['on_quench'])
        s.tr, s.va, s.split = chain_split(data, t['val_frac'], t['split_seed'])
        del data; s.C._cache.clear()          # keep only the split copies (about 4.5 GB of int8 frames per process)
        s.T_fine = list(s.C.meta['T_fine']); s.Tq = float(s.C.cfg['quench']['Tq'])
        s._fd = None

    def fit_data(s):
        if s._fd is None:
            t = s.cfg['train']; s._fd = fit_data(s.tr, t['n_frames'], s.cfg['seed'], DEV)
        return s._fd


def out_dir(a, cfg):
    return resolve(a.out or cfg.get('out', 'OUT'))


def val_nll_of(model, ctx, cfg):
    """Frozen h2hlib validation_nll (every 3rd frame of every validation chain): (equal-weight mean of the entry means,
    per entry, per chain list, chains per entry)."""
    counts = [int(fr.shape[1]) for fr, _, _ in ctx.va if fr.shape[1] > 0]     # chains per entry, in the order of the per-chain vector
    if not cfg.get('val_nll', True):           # smoke tests only
        return float('nan'), [], [], counts
    v, per, chains = validation_nll(model, ctx.va, per_chain=True)
    return v, per, [float(x) for x in chains], counts


def ref_status(cfg, out, name):
    """todo | done | corrupt (unreadable / incomplete record, or computed for another net file -> recomputed)."""
    f = out / 'ref' / f'{name}.gate.json'; g, err = aio.read_json(f, GATE_KEYS)
    if err == 'missing':
        return 'todo'
    if g is None or g['net_sha256'] != lock.sha256(resolve(cfg['refs'][name])):
        return 'corrupt'
    return 'done'


def refs_missing(cfg, out):
    return [n for n in cfg.get('refs', {}) if ref_status(cfg, out, n) != 'done']


def cmd_fit(ctx, cfg, out, fam, lam):
    d = out / 'sel'; d.mkdir(parents=True, exist_ok=True); n = cand_name(fam, lam); warm = None
    torch.manual_seed(cfg['seed']); m = make_model(fam, cfg); fc = cfg['families'][fam]
    st = fit_status(out, fam, lam, max_total(cfg)); opt = dict(cfg.get('optimizer') or {})
    if st == 'excluded':
        old, _ = aio.read_json(d / f'{n}.json', FIT_KEYS); say(f'{n}: excluded (unconverged after {old["nit"]} iterations; final)'); return None, old
    if st == 'corrupt':
        say(f'{n}: fit record unreadable, incomplete or not matching its net file -> fitted again from zero')
    elif st in ('converged', 'unconverged'):
        old, _ = aio.read_json(d / f'{n}.json', FIT_KEYS)
        if st == 'converged':
            say('cached', n); return load_model(d / f'{n}.pt', old), old
        m = load_model(d / f'{n}.pt', old, FIT_DTYPE); warm = dict(x=get_vec(m), nit=old['nit'], nfev=old['nfev'])
        opt['maxiter'] = min(int(opt.get('maxiter', 20000)), max_total(cfg) - int(old['nit']))
        say(f'{n}: continuing an unconverged fit from iteration {old["nit"]} (at most {opt["maxiter"]} more)')
    say(f'fit {n}: {m.n_params} parameters, {sum(x["prev"].numel() for x in ctx.fit_data())} target sites per evaluation')
    opt['maxiter'] = min(int(opt.get('maxiter', 20000)), max_total(cfg))
    rec = fit(m, ctx.fit_data(), lam, cfg['train']['quench_fraction'], opt, cfg.get('chunk_sites', 4e6), log=say, warm=warm)
    import copy
    v, per, chains, counts = val_nll_of(copy.deepcopy(m).to(RUN_DTYPE).eval(), ctx, cfg)     # the model as gates / rollouts use it
    finite_or_fail(f'fit {n}', rec['J'], rec['train_nll'], rec['grad_max_scaled'], get_vec(m))
    if cfg.get('val_nll', True):
        finite_or_fail(f'validation NLL {n}', v)
    rec.update(card=card(), fit_dtype=str(FIT_DTYPE), max_total_iter=max_total(cfg), name=n, family=fam, type=fc['type'], ar=m.ar, n_params=m.n_params, val_nll=v, val_nll_per_entry=per, val_nll_per_chain=chains, val_nll_chain_counts=counts,
               spec=getattr(m, 'spec', None), describe=m.describe() if hasattr(m, 'describe') else None,
               contract_id=ctx.cid, train_sizes=cfg['train']['sizes'], train_on_quench=cfg['train']['on_quench'],
               split=ctx.split, seed=cfg['seed'], device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu')
    # publish: net first, then the record that names its hash (both atomic). A crash in between leaves a record that
    # does not match the net -> status 'corrupt' -> fitted again.
    guard(); aio.save_torch(d / f'{n}.pt', m.state_dict()); rec['net_sha256'] = lock.sha256(d / f'{n}.pt')
    guard(); aio.put_json(d / f'{n}.json', rec, indent=1)
    say(f'{n}: J {rec["J"]:.6f} train NLL {rec["train_nll"]:.6f} val NLL {v:.6f} nit {rec["nit"]} converged {rec["converged"]} ({rec["stop"]}) {rec["fit_s"]:.0f} s')
    return m, rec


def gate_args(ctx, cfg):
    return dict(T_fine=ctx.T_fine, Tq=ctx.Tq, t_quench=cfg['gate_quench_t'], rcfg=cfg['rollout'], seed=cfg['seed'], gcfg=cfg.get('gate'))


def _gate_line(g):
    return json.dumps({k: {q: round(x, 4) if x is not None else None for q, x in v['values'].items()} for k, v in g['checks'].items()})


def cmd_gate(ctx, cfg, out, fam, lam):
    d = out / 'sel'; n = cand_name(fam, lam); f = d / f'{n}.gate.json'; sha = lock.sha256(d / f'{n}.pt')
    if fit_status(out, fam, lam) != 'converged':
        raise RuntimeError(f'{n}: gates are computed for converged fits only (status {fit_status(out, fam, lam, max_total(cfg))})')
    g, _ = aio.read_json(f, GATE_KEYS)
    if g is not None and g['net_sha256'] == sha:
        say('cached', f.name); return g
    m = load_model(d / f'{n}.pt'); t0 = time.time()
    g = run_gate(m, ctx.va, **gate_args(ctx, cfg)); g.update(name=n, family=fam, lam=lam, net_sha256=sha, gate_s=time.time() - t0, card=card())
    finite_or_fail(f'gate {n}', g['V_eq'], *[d['eq'][q] for d in g['per_size'].values() for q in ('E_U4', 'E_m2')], *[d['quench']['E_q'] for d in g['per_size'].values() if 'quench' in d])
    guard(); aio.put_json(f, g, indent=1, default=float)
    say(f'{n}: V_eq {g["V_eq"]:.4f} passed(all components) {g["passed"]} {_gate_line(g)} ({g["gate_s"]:.0f} s)')
    return g


def cmd_ref_gate(ctx, cfg, out, name):
    import h2h  # noqa: E402  (frozen I5 harness, import only)
    net = resolve(cfg['refs'][name]); d = out / 'ref'; d.mkdir(parents=True, exist_ok=True)
    if ref_status(cfg, out, name) == 'done':
        say('cached', name); return
    k, prov = h2h.load_trained(dict(type='p2', variant='C4r5'), net, ctx.C)
    if not prov.get('headline'):
        raise RuntimeError(f'provenance not verified: {prov}')
    t0 = time.time(); g = run_gate(k, ctx.va, **gate_args(ctx, cfg)); v, per, chains, counts = val_nll_of(k, ctx, cfg)
    g.update(name=name, net=str(cfg['refs'][name]), net_sha256=lock.sha256(net), val_nll=v, val_nll_per_entry=per, val_nll_per_chain=chains,
             val_nll_chain_counts=counts, n_params=int(sum(p.numel() for p in k.parameters())), gate_s=time.time() - t0, card=card())
    finite_or_fail(f'reference gate {name}', g['V_eq'], *[d['eq'][q] for d in g['per_size'].values() for q in ('E_U4', 'E_m2')], *[d['quench']['E_q'] for d in g['per_size'].values() if 'quench' in d])
    guard(); aio.put_json(d / f'{name}.gate.json', g, indent=1, default=float)
    say(f'{name}: V_eq {g["V_eq"]:.4f} val NLL {v:.6f} passed {g["passed"]} {_gate_line(g)}')


# ------------------------------------------------------------------------------------------------ selection (PLAN s6)

def grid(cfg, fam, out=None):
    lams = list(cfg['lam'])
    if out is not None and (out / 'EXPANSION.json').exists():
        e, err = aio.read_json(out / 'EXPANSION.json')
        if e is None:
            raise RuntimeError(f"{out / 'EXPANSION.json'} is unreadable ({err}): the job list is unknown")
        lams += e.get(fam, [])
    return lams


def active_components(refs):
    """refs: {name: gate record}. {size: {component: bool}}: a component is a pass criterion only if EVERY reference
    checkpoint passes it (audit r1 S3); the others are reported, not used."""
    sizes = sorted({k for g in refs.values() for k in g['checks']})
    return {L: {c: all(g['checks'][L]['passed'].get(c, False) for g in refs.values()) for c in COMPONENTS} for L in sizes}


def passed_active(g, active):
    """Gate verdict of one gate record under the reference rule (no references -> every component is active)."""
    ok = bool(np.isfinite(g['V_eq']))
    for L, ch in g['checks'].items():
        for c, p in ch['passed'].items():
            if active is None or active.get(L, {}).get(c, True):
                ok = ok and bool(p)
    return ok


def choose(rows):
    """rows: [dict(name, lam, V_eq, passed, converged)]. Unconverged fits are never chosen. Among the converged rows:
    gate-passing candidates first; min V_eq; ties -> larger lam, then name. Returns (row or None, any passed)."""
    rows = [r for r in rows if r.get('converged', True)]
    if not rows:
        return None, False
    pool = [r for r in rows if r['passed']] or rows
    best = sorted(pool, key=lambda r: (r['V_eq'] if np.isfinite(r['V_eq']) else np.inf, -r['lam'], r['name']))[0]
    return best, bool(any(r['passed'] for r in rows))


def expansion_of(cfg, base_rows):
    """Edge rule: if the initial winner of a family sits at the largest grid lam, ONE more candidate at lam x factor."""
    b0, _ = choose(base_rows)
    if b0 is not None and cfg.get('expand_on_edge', True) and b0['lam'] == max(cfg['lam']) and b0['lam'] > 0:
        return [b0['lam'] * cfg.get('expand_factor', 10)]
    return []


def nll_gap(chains, counts, ref_chains):
    """Validation-NLL gap candidate - reference and its SE, for the estimator the tables report (Audit r1 F05).
    chains: per-chain NLL of the candidate, entries concatenated; counts: chains per entry; ref_chains: list of the
    reference checkpoints' per-chain vectors on the SAME validation chains (their per-chain mean is the reference).
    Point estimate = equal-weight mean over entries of the entry-mean paired difference (= validation_nll(candidate)
    - mean_r validation_nll(reference r), the frozen equal-weight entry mean). SE = sqrt(sum_e var_e / n_e) / E with the
    paired differences' variance WITHIN each entry (chains are the independent units; entries are strata, so differences
    between entry means do not enter). Returns (None, None) when per-chain values are missing or do not line up."""
    a = np.asarray(chains, float); refs = [np.asarray(r, float) for r in ref_chains]
    if len(a) == 0 or not refs or sum(counts) != len(a) or any(len(r) != len(a) for r in refs) or not np.all(np.isfinite(a)):
        return None, None
    d = a - np.mean(refs, 0); parts = np.split(d, np.cumsum(counts)[:-1])
    gap = float(np.mean([p.mean() for p in parts]))
    se = float(np.sqrt(sum(p.var(ddof=1) / len(p) for p in parts)) / len(parts)) if all(len(p) > 1 for p in parts) else None
    return gap, se


def gate_table(sel, refs):
    f4 = lambda x: '—' if x is None or not np.isfinite(x) else f'{x:.4f}'
    cols = '| name | params | lam | converged | train NLL | val NLL | gap to emulator (SE) | V_eq | ' + ' | '.join(f'{c} {L}' for L in sorted(sel['active_components']) for c in COMPONENTS) + ' | gate |'
    o = ['# N16 gate table (contract validation chains only)', '', f"Active pass criteria (every reference checkpoint passes them): {json.dumps(sel['active_components'])}", '',
         'gap to emulator = validation NLL minus the mean validation NLL of the reference checkpoints (equal-weight mean over validation entries; expressivity measure). '
         'SE: paired on the same validation chains against the per-chain mean of the references, stratified by entry.', '',
         cols, '|' + '---|' * (cols.count('|') - 1)]

    sizes = sorted(sel['active_components'] or {})

    def row(name, n_params, lam, conv, tr, va, gap, se, veq, checks, verdict):
        cells = [(f"{f4(checks[L]['values'].get(c))}{'' if checks[L]['passed'].get(c) else ' ✗'}" if L in checks else '—') for L in (sorted(checks) or sizes) for c in COMPONENTS]
        return f"| {name} | {n_params} | {lam} | {conv} | {f4(tr)} | {f4(va)} | {f4(gap)}{'' if se is None else f' ({se:.4f})'} | {f4(veq)} | " + ' | '.join(cells) + f' | {verdict} |'
    for n, g in refs.items():
        o.append(row(n + ' (C4r5)', g.get('n_params', ''), '', '', None, g.get('val_nll'), None, None, g['V_eq'], g['checks'], 'reference'))
    for fam, v in sel['families'].items():
        for r in v['table']:
            o.append(row(r['name'] + (' **chosen**' if v['chosen'] and r['name'] == v['chosen']['name'] else ''), r['n_params'], f"{r['lam']:g}", r['converged'], r['train_nll'], r['val_nll'],
                         r['val_nll_gap'], r['val_nll_gap_se'], r['V_eq'], r['checks_full'], 'excluded (unconverged)' if not r['converged'] else 'pass' if r['passed'] else 'fail'))
    return '\n'.join(o) + '\n'


def cmd_select(cfg, out):
    miss = refs_missing(cfg, out)
    if miss:
        say('missing reference gates (run them first):', miss); return 2
    refs = {n: aio.read_json(out / 'ref' / f'{n}.gate.json', GATE_KEYS)[0] for n in cfg.get('refs', {})}
    active = active_components(refs) if refs else None
    ref_nll = [g['val_nll'] for g in refs.values() if g.get('val_nll') is not None and np.isfinite(g['val_nll'])]
    ref_mean = float(np.mean(ref_nll)) if ref_nll else None; ref_chains = [g.get('val_nll_per_chain', []) for g in refs.values()]
    rows = {}; missing = []
    for fam in cfg['families']:
        for lam in grid(cfg, fam, out):
            n = cand_name(fam, lam); fj, gj = out / 'sel' / f'{n}.json', out / 'sel' / f'{n}.gate.json'
            st = fit_status(out, fam, lam, max_total(cfg)); (f, ef) = aio.read_json(fj, FIT_KEYS)
            if st in ('todo', 'corrupt'):
                missing.append(f'{n} (fit record {ef or st})'); continue
            if st == 'unconverged':
                missing.append(f'{n} (unconverged, iteration budget left: run the candidate again)'); continue
            if st == 'excluded':                                     # internal audit r3 M1: a reported row, not a missing one
                g = dict(V_eq=float('nan'), passed=False, checks={}); gj = None
            else:
                g, eg = aio.read_json(gj, GATE_KEYS)
                if g is None:
                    missing.append(f'{n} (gate record {eg})'); continue
                if g.get('net_sha256') != f.get('net_sha256'):
                    missing.append(n + ' (gate/fit/net hashes disagree)'); continue
            gap = None if ref_mean is None or not np.isfinite(f['val_nll']) else float(f['val_nll'] - ref_mean)
            gap2, se = nll_gap(f.get('val_nll_per_chain', []), f.get('val_nll_chain_counts', []), ref_chains)
            if gap is not None and gap2 is not None and abs(gap - gap2) > 1e-6:
                raise RuntimeError(f'{n}: gap from the recorded means {gap} != gap from the per-chain values {gap2} (records inconsistent)')
            rows.setdefault(fam, []).append(dict(name=n, family=fam, lam=lam, V_eq=g['V_eq'], passed=passed_active(g, active), passed_all_components=g['passed'],
                                                 converged=bool(f.get('converged')), stop=f.get('stop'), n_params=f['n_params'], train_nll=f['train_nll'], val_nll=f['val_nll'],
                                                 val_nll_gap=gap, val_nll_gap_se=se, nit=f['nit'], dJ_window=f.get('dJ_window'),
                                                 checks={k: v['values'] for k, v in g['checks'].items()}, checks_full={k: dict(values=v['values'], passed=v['passed'], thresholds=v['thresholds']) for k, v in g['checks'].items()},
                                                 fit_sha256=lock.sha256(fj), gate_sha256=None if gj is None else lock.sha256(gj), net_sha256=f['net_sha256'],
                                                 status='excluded (unconverged)' if st == 'excluded' else 'converged'))
    if missing:
        say('missing candidates:', missing); return 2
    sel = dict(rule='per family: unconverged fits are never chosen; among converged gate-passing candidates min V_eq (else min V_eq, flagged best_attempted); '
                    'ties -> larger lam, then name; gate = the components every reference checkpoint passes; one edge expansion '
                    f"(lam x {cfg.get('expand_factor', 10)}) if the initial winner has the largest grid lam",
               active_components=active, reference=dict(names=list(refs), val_nll={n: g.get('val_nll') for n, g in refs.items()}, val_nll_mean=ref_mean,
                                                        V_eq={n: g['V_eq'] for n, g in refs.items()}, passed_all={n: g['passed'] for n, g in refs.items()},
                                                        gate_sha256={n: lock.sha256(out / 'ref' / f'{n}.gate.json') for n in refs}),
               families={}, expansion_needed={}, unconverged=[r['name'] for rs in rows.values() for r in rs if not r['converged']],
               note_selection='kernels are selected by the gate and then V_eq; the emulator checkpoints were selected by V_eq (rollout_val) alone (PLAN section 6)')
    exp = aio.read_json(out / 'EXPANSION.json')[0] if (out / 'EXPANSION.json').exists() else None   # grid() above already refused an unreadable file
    for fam, rs in rows.items():
        base = [r for r in rs if r['lam'] in cfg['lam']]; b0, _ = choose(base)
        if exp is None and expansion_of(cfg, base):
            sel['expansion_needed'][fam] = expansion_of(cfg, base)
        best, anyp = choose(rs)
        sel['families'][fam] = dict(chosen=best, best_attempted=not anyp, initial_winner=None if b0 is None else b0['name'], table=rs)
    nocv = [f for f, v in sel['families'].items() if v['chosen'] is None]
    if nocv:
        say('refusing: no converged candidate in', nocv, '(every candidate of these families stayed unconverged within max_total_iter)'); return 4
    if sel['expansion_needed']:
        aio.put_json(out / 'EXPANSION.json', sel['expansion_needed'], indent=1)
        say('edge expansion required (run these candidates, then select again):', sel['expansion_needed']); return 3
    if exp is None:
        aio.put_json(out / 'EXPANSION.json', {})
    for grp, fams in cfg['primary'].items():
        pool = [r for f in fams for r in rows.get(f, [])]; b, anyp = choose(pool) if pool else (None, False)
        if b is not None:
            sel.setdefault('primary', {})[grp] = dict(chosen=b['name'], family=b['family'], lam=b['lam'], best_attempted=not anyp)
    nd = out / 'nets'; nd.mkdir(parents=True, exist_ok=True); sel['nets'] = {}
    for fam, v in sel['families'].items():
        n = v['chosen']['name']; src = out / 'sel' / f'{n}.pt'; rec = aio.read_json(out / 'sel' / f'{n}.json', FIT_KEYS)[0]
        dst = nd / f'net_{fam}.pt'; aio.write_bytes(dst, src.read_bytes())
        man = dict(type='lk' if rec['type'] == 'lk' else 'param', family=fam, ar=rec['ar'], spec=rec['spec'], lam=rec['lam'], candidate=n,
                   n_params=rec['n_params'], net_sha256=lock.sha256(dst), contract_id=rec['contract_id'], contract_J2=0.0,
                   train_sizes=rec['train_sizes'], train_on_quench=rec['train_on_quench'], quench_fraction=rec['quench_fraction'],
                   info_tier='contract equilibrium + quench frames (train chains of the frozen split)',
                   fit_record=f'sel/{n}.json', fit_sha256=v['chosen']['fit_sha256'], gate_record=f'sel/{n}.gate.json', gate_sha256=v['chosen']['gate_sha256'])
        aio.put_json(nd / f'net_{fam}.manifest.json', man, indent=1); sel['nets'][fam] = dict(net=str(dst), sha256=man['net_sha256'])
    aio.put_json(out / 'SELECTION.json', sel, indent=1, default=float)
    aio.write_text(out / 'GATE_TABLE.md', gate_table(sel, refs))
    for fam, v in sel['families'].items():
        c = v['chosen']; say(f"{fam}: {c['name']} V_eq {c['V_eq']:.4f} passed {c['passed']} best_attempted {v['best_attempted']} val-NLL gap {c['val_nll_gap']} sha {sel['nets'][fam]['sha256'][:16]}")
    say('primary:', json.dumps(sel.get('primary')), '| unconverged (excluded):', sel['unconverged'])
    return 0


def fit_status(out, fam, lam, cap=None):
    """todo | corrupt | unconverged | excluded | converged. corrupt = the record is unreadable or incomplete, or the net
    file is missing or is not the one the record names (interrupted publish): the candidate is fitted again.
    excluded = unconverged after at least `cap` iterations in total (final; reported by select, never chosen)."""
    n = cand_name(fam, lam); fj, pt = out / 'sel' / f'{n}.json', out / 'sel' / f'{n}.pt'
    f, err = aio.read_json(fj, FIT_KEYS)
    if err == 'missing':
        return 'todo'
    if f is None or not pt.exists() or lock.sha256(pt) != f['net_sha256']:
        return 'corrupt'
    if f['converged']:
        return 'converged'
    return 'excluded' if cap is not None and int(f['nit']) >= int(cap) else 'unconverged'


def cand_status(out, fam, lam, cap=None):
    """todo | corrupt | unconverged | excluded | fitted | done. Never raises on a damaged record (Audit r1 F03):
    'corrupt' is an explicit retry state (fit record: fit again; gate record: gate again)."""
    st = fit_status(out, fam, lam, cap)
    if st != 'converged':
        return st
    n = cand_name(fam, lam); f, _ = aio.read_json(out / 'sel' / f'{n}.json', FIT_KEYS); g, err = aio.read_json(out / 'sel' / f'{n}.gate.json', GATE_KEYS)
    if err == 'missing':
        return 'fitted'
    if g is None:
        return 'corrupt'
    return 'done' if g['net_sha256'] == f['net_sha256'] else 'fitted'


FINAL = ('done', 'excluded')    # job states that need no further run


def expected_ids(cfg, out):
    """The complete job list of the selection stage, from the cfg and EXPANSION.json alone (raises if that file is
    unreadable): [(id, kind, a, b)] in run order - reference gates first."""
    J = [(f'ref_{n}', 'ref', n, '-') for n in cfg.get('refs', {})]
    for fam in cfg['families']:
        J += [(f'cand_{cand_name(fam, lam)}', 'cand', fam, f'{lam:g}') for lam in grid(cfg, fam, out)]
    if len({j[0] for j in J}) != len(J):
        raise RuntimeError('duplicate job ids')
    return J


def job_list(cfg, out):
    """[dict(id, kind, a, b, lam, status)] for every expected job. Raises (never returns a partial list) on error."""
    J = []
    for n in cfg.get('refs', {}):
        J.append(dict(id=f'ref_{n}', kind='ref', a=n, b='-', lam=None, status=ref_status(cfg, out, n)))
    for fam in cfg['families']:
        for lam in grid(cfg, fam, out):
            f, _ = aio.read_json(out / 'sel' / f'{cand_name(fam, lam)}.json', FIT_KEYS)
            J.append(dict(id=f'cand_{cand_name(fam, lam)}', kind='cand', a=fam, b=f'{lam:g}', lam=lam, status=cand_status(out, fam, lam, max_total(cfg)),
                          nit=None if f is None else int(f['nit'])))
    if [j['id'] for j in J] != [e[0] for e in expected_ids(cfg, out)]:
        raise RuntimeError('job list differs from the expected job list')
    return J


def cmd_jobs(cfg, out):
    """Prints nothing unless the WHOLE list could be built; the last line 'end <n>' lets a reader check completeness."""
    J = job_list(cfg, out)
    print('\n'.join([f"{j['kind']} {j['a']} {j['b']} {j['status']}" for j in J] + [f'end {len(J)}']))
    return 0


def cmd_bench(cfg, sizes, reps, fit_eval=False):
    """Timing only (random weights; no fit, no gate result): seconds per kernel step at each (L, B) for every family and,
    with fit_eval, seconds per objective + gradient evaluation on the full fit subsample of the contract."""
    res = dict(s_per_step={}, s_per_eval={}, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu')
    for fam in cfg['families']:
        m = make_model(fam, cfg, RUN_DTYPE)                 # rollout speed: float32, as the gates and the driven runs
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, .1)
        for L, B in sizes:
            with torch.no_grad():
                g = gen('lk_bench', fam, L); T = torch.full((B,), 2.27, device=DEV)
                y = (torch.randint(0, 5, (B, L // 2, L // 2), device=DEV, generator=g).float() - 2) / 2
                y = m.step(y[:, None], T, g)
                if DEV == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(reps):
                    y = m.step(y[:, None], T, g)
                if DEV == 'cuda':
                    torch.cuda.synchronize()
            res['s_per_step'][f'{fam}_L{L}_B{B}'] = (time.time() - t0) / reps
            say(f'{fam}: {res["s_per_step"][f"{fam}_L{L}_B{B}"]:.5f} s per step at L={L} B={B} ({m.n_params} params)')
    if fit_eval:
        ctx = Ctx(cfg); fd = ctx.fit_data(); res['fit_sites_per_eval'] = int(sum(x['prev'].numel() for x in fd))
        for fam in cfg['families']:
            m = make_model(fam, cfg, FIT_DTYPE); objective(m, fd, 1e-5, cfg['train']['quench_fraction'], cfg.get('chunk_sites', 4e6))
            if DEV == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time(); objective(m, fd, 1e-5, cfg['train']['quench_fraction'], cfg.get('chunk_sites', 4e6))
            if DEV == 'cuda':
                torch.cuda.synchronize()
            res['s_per_eval'][fam] = time.time() - t0; say(f'{fam}: {res["s_per_eval"][fam]:.2f} s per objective+gradient ({res["fit_sites_per_eval"]} sites)')
    return res


def cmd_dxicfg(cfg, out, template, dest):
    """Fill the dxi cfg template with the nets chosen by select (path relative to studies/driven_xi, sha256)."""
    sel = json.loads((out / 'SELECTION.json').read_text()); t = json.loads(Path(template).read_text())
    rel = lambda p: str(Path('..') / Path(p).resolve().relative_to(frozen.NEXT)) if frozen.NEXT in Path(p).resolve().parents else str(Path(p).resolve())
    for role, fam in t['role_map'].items():
        if fam not in sel['nets']:
            raise SystemExit(f'{fam} not selected')
        t['kernels'][role] = dict(type='lk_b0' if cfg['families'][fam]['type'] == 'param' else 'lk', family=fam, net=rel(sel['nets'][fam]['net']),
                                  sha256=sel['nets'][fam]['sha256'], candidate=sel['families'][fam]['chosen']['name'],
                                  gate_passed=sel['families'][fam]['chosen']['passed'], best_attempted=sel['families'][fam]['best_attempted'])
    em = t.get('emulator')                     # the emulator as one more role of the same driven run (internal audit r3 M2)
    if em:
        if em['role'] in t['role_map'] and t['role_map'][em['role']] != em['family']:
            raise SystemExit(f"emulator role {em['role']} already used by {t['role_map'][em['role']]}")
        net = resolve(Path('..') / 'driven_xi' / em['net']) if not Path(em['net']).is_absolute() else Path(em['net'])
        if lock.sha256(net) != em['sha256']:
            raise SystemExit(f'emulator net {net}: sha256 differs from the template')
        t['role_map'][em['role']] = em['family']
        t['kernels'][em['role']] = dict(type=em['type'], variant=em['variant'], family=em['family'], net=em['net'], sha256=em['sha256'])
        seed = int(em['role'].split('_s')[1])
        if seed not in t['emu']['seeds']:
            t['emu']['seeds'] = sorted(t['emu']['seeds'] + [seed])
    if sorted(int(r.split('_s')[1]) for r in t['role_map']) != sorted(t['emu']['seeds']):
        raise SystemExit('role_map and emu.seeds disagree')
    t['selection_dir'] = rel(out); t['selection_sha256'] = lock.sha256(out / 'SELECTION.json')
    aio.put_json(dest, t, indent=1); say('wrote', dest)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['jobs', 'fit', 'gate', 'cand', 'ref_gate', 'select', 'bench', 'dxicfg'])
    ap.add_argument('--cfg', default=str(HERE / 'cfg_lk.json')); ap.add_argument('--out'); ap.add_argument('--family'); ap.add_argument('--lam', type=float)
    ap.add_argument('--name'); ap.add_argument('--sizes', default='128x1320', help='bench: comma list of LxB')
    ap.add_argument('--reps', type=int, default=20); ap.add_argument('--fit_eval', action='store_true')
    ap.add_argument('--template', default=str(HERE / 'cfg_dxi_template.json')); ap.add_argument('--dest', default=str(HERE / 'cfg_dxi.json'))
    ap.add_argument('--claim', help='worker use: claim directory of this job'); ap.add_argument('--token', help='worker use: owner token of the claim')
    a = ap.parse_args(argv); cfg = json.loads(Path(a.cfg).read_text()); out = out_dir(a, cfg); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'jobs':
        return cmd_jobs(cfg, out)
    if a.claim or a.token:
        if not (a.claim and a.token):
            raise SystemExit('--claim and --token go together')
        GUARD[0] = (a.claim, a.token); guard()
    say(f'device {DEV} {torch.cuda.get_device_name() if DEV == "cuda" else ""}; cmd {a.cmd}; out {out}')
    if a.cmd == 'select':
        return cmd_select(cfg, out)
    if a.cmd == 'bench':
        sz = [tuple(int(v) for v in x.split('x')) for x in a.sizes.split(',')]
        r = cmd_bench(cfg, sz, a.reps, a.fit_eval); aio.put_json(out / 'bench.json', r, indent=1); return 0
    if a.cmd == 'dxicfg':
        return cmd_dxicfg(cfg, out, a.template, a.dest)
    if a.cmd == 'ref_gate':
        if a.name not in cfg.get('refs', {}):
            raise SystemExit(f'--name must be one of {list(cfg.get("refs", {}))}')
        return cmd_ref_gate(Ctx(cfg), cfg, out, a.name)
    if a.family not in cfg['families'] or a.lam is None or a.lam not in grid(cfg, a.family, out):
        raise SystemExit(f'--family must be one of {list(cfg["families"])} and --lam on its grid {grid(cfg, a.family, out) if a.family in cfg["families"] else ""}')
    if refs_missing(cfg, out):
        raise SystemExit(f'reference gates first (PLAN section 7): missing {refs_missing(cfg, out)}')
    ctx = Ctx(cfg); rec = None
    if a.cmd in ('fit', 'cand'):
        _, rec = cmd_fit(ctx, cfg, out, a.family, a.lam)
    if rec is not None and not rec.get('converged'):
        if fit_status(out, a.family, a.lam, max_total(cfg)) == 'excluded':
            return 0                                # final: excluded, reported by select
        return 5                                    # no gate for an unconverged fit: the next attempt continues the fit
    if a.cmd in ('gate', 'cand'):
        cmd_gate(ctx, cfg, out, a.family, a.lam)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main() or 0)
    except claims.ClaimLost as e:
        say('CLAIM LOST, nothing published:', e); sys.exit(6)
    except claims.ClaimIOError as e:
        say('CLAIM OWNERSHIP UNREADABLE (I/O), nothing published:', e); sys.exit(7)
