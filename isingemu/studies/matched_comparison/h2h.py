"""Matched-comparison harness: same-system contract, emulator vs classical, hash-locked predictions, bootstrap scorer.
h2h = head-to-head (matched comparison). Method names: emu = the emulator, m3 = 18-parameter local-logistic kernel,
m3c4 = 22-parameter four-stage kernel, gpfss = small-system GP-FSS, m4 / M4 = dynamic-scaling baseline; kernel type
'p2' = the coarse emulator (lib/coarse_emulator.py).

Usage:  python h2h.py <stage> --cfg cfg.json --out OUTDIR [--contract-seed K]
stages: contract | classical | select | kernels | lock | truth | score | all   (all = every stage except select, in order)
        truth --lock-digest HEX   (reproduce a truth stream for a given lock digest without the lock preflight)
        score --no-code-hash      (verify the lock without the code-file hashes)
        aggregate --outs OUT1 OUT2 ... --out AGG     (contract replication: mean / SD of every score across contracts)

EFFECTIVE CONFIG. The first invocation writes OUTDIR/cfg_effective.json (cfg + --contract-seed override); every later
stage must be called with an identical effective config (refused otherwise), and the lock hashes cfg_effective.json.

INFORMATION CONTRACT (what each method sees)
  contract   small-system (cfg contract.sizes, default L in {8, 16, 24}) microscopic trajectories of the TARGET system,
             coarse-grained 2x2; the only stored data (OUTDIR/contract). The fine-grid centre is a truth-free pilot.
  gpfss      equilibrium per-chain moments + R-hat/ESS computed from the contract frames; requested (L, T) list.
  eval grid  fixed in the classical stage BEFORE the lock, from the contract only: per target size the broad grid
             targets.Ts, plus n_dense temperatures inside the GP-FSS support of that size, plus n_cross temperatures in
             the joint support of each crossing pair. Written to pred/eval_grid.json (locked); every method
             and the truth use it.
  m4         quench log <m2>(t) curves computed from the contract quench frames; requested (L, t) list.
  kernels    (emulator 'p2' type, parametric 'param' type, or 'external') train on contract frames only (with
             train_on_quench also on the contract quench frames, which M4 sees too); then roll out at the
             target sizes on the eval grid. They also see the feature constant TC_NN (absorbed exactly by the first-layer
             bias; see h2hlib/kernels.py) and the target (L, T, t) lists.
             'p2_pretrained' (optional) loads an output-structure pilot checkpoint trained on pilot data (NN, L16), NOT on
             the contract;
             it is flagged contract_pure=false and must not be used as the headline.
  truth      microscopic reference at the target sizes; generated only AFTER the lock, with the LOCK.json digest mixed
             into its RNG label and stored in every truth file.
Prediction stages read only OUTDIR/contract and the config; nothing under OUTDIR/truth. Scoring reads predictions only
through lock.Locked (the locked file set, hash-checked at read time).
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
import isingemu  # noqa: E402
isingemu.use('matched_comparison')
from h2hlib import dynscale, fssw, lock, score  # noqa: E402
from h2hlib.contract import CoarseView, Contract, contract_id, generate  # noqa: E402
from h2hlib.kernels import (FieldEmu, ParamKernel, load_p2_emu, new_p2_emu, select_and_train, temperature_variant,  # noqa: E402
                            train_kernel, P2_DIR)
from h2hlib.rollout import eq_curve, quench_curve  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

FSS_PY = isingemu.path('lib/fsslib/fss.py')
FITS_PY = isingemu.path('reference/diag_quench/quench_study/fits.py')
P2_PY = isingemu.path('lib/coarse_emulator.py')


def _timing(out, key, sec):
    """Stage times ('stage_*') ACCUMULATE over processes (a stage may be run as several per-method / per-candidate
    jobs); other keys are overwritten."""
    p = out / 'timing.json'; d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = d.get(key, 0.) + sec if key.startswith('stage_') else sec; p.write_text(json.dumps(d, indent=1))


def effective_cfg(cfg_path, out, overrides=None):
    """cfg + overrides, persisted as OUTDIR/cfg_effective.json on first use; later calls must match it exactly."""
    cfg = json.loads(Path(cfg_path).read_text())
    for k, v in (overrides or {}).items():
        d = cfg
        for part in k.split('.')[:-1]:
            d = d[part]
        d[k.split('.')[-1]] = v
    if cfg.get('placeholder'):   # drafts with unreplaced placeholder values must not run
        raise RuntimeError(f"{cfg_path} is marked placeholder: {cfg.get('placeholder')}")
    p = Path(out) / 'cfg_effective.json'
    if p.exists():
        if json.loads(p.read_text()) != cfg:
            raise RuntimeError(f'{p} differs from the requested config/overrides; refusing (one output directory = one config)')
    else:
        p.write_text(json.dumps(cfg, indent=1))
    return cfg, p


def stage_contract(cfg, out):
    t0 = time.time(); meta = generate(cfg['contract'], out / 'contract')
    _timing(out, 'contract', time.time() - t0)
    print('contract ok, seed', cfg['contract'].get('seed', 0), 'pilot centre', meta['pilot']['centre'], 'T_fine', meta['T_fine'], flush=True)


def gpfss_input(C, path, window):
    """Contract -> fss.py input, with fss's own cell gate mirrored so no group can make fss.load_small reject the input."""
    cells = {(tag, L): C.eq_cells(tag, L) for tag in ('fine', 'wide') for L in C.sizes}
    kept, dropped = fssw.prefilter(cells, C.meta['T_fine'], window)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mix = {f'{tag}_L{L}': dict(rhat_max=float(np.max(c['rhat_m2'])), ess_min=float(np.min(c['ess_m2'])),
                               n_pass=int(np.sum((c['rhat_m2'] < 1.1) & (c['ess_m2'] >= 100))), n=len(c['T'])) for (tag, L), c in cells.items()}
    return fssw.write_tsm(path, kept, C.meta['T_fine'], C.cfg['T_wide']), dict(dropped_groups=dropped, mixing_gates=mix)


def _r7(x):
    return round(float(x), 7)


def stage_classical(cfg, out):
    C = Contract(out / 'contract'); tg = cfg['targets']; pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); win = cfg.get('gpfss_relative_window', .08)
    tsm, gate = gpfss_input(C, pred / 'gpfss_input' / f"tsm_{cfg['target_name']}.npz", win)
    sc = tg.get('support_scan', dict(n=121, pad=.02))
    Ls_s, Ts_s, grid = fssw.scan_pairs(tg['sizes'], min(tg['Ts']) - sc['pad'], max(tg['Ts']) + sc['pad'], sc['n'])
    Ls_r = Ls_s + [L for L in tg['sizes'] for _ in tg['Ts']]; Ts_r = Ts_s + [float(T) for _ in tg['sizes'] for T in tg['Ts']]
    res = fssw.run_gpfss(tsm, Ls_r, Ts_r, pred / 'gpfss.json', method=cfg.get('gpfss_method', 'all'), max_size=max(tg['sizes']),
                         relative_window=win)
    tab = fssw.table(res)
    # evaluation grid fixed here, from the contract-only GP-FSS support (before any kernel rollout or truth)
    okT = {L: set(_r7(t) for t in fssw.ok_temperatures(tab, L)) & set(_r7(t) for t in grid) for L in tg['sizes']}
    nd, nc = tg.get('n_dense', 9), tg.get('n_cross', 9)
    dense = {L: fssw.pick_inside(sorted(okT[L]), nd) for L in tg['sizes']}
    cross = {}
    for a, b in tg.get('crossing_pairs', []):
        cross[f'{a}_{b}'] = fssw.pick_inside(sorted(okT[a] & okT[b]), nc)
    egrid = {}
    for L in tg['sizes']:
        s = set(_r7(t) for t in tg['Ts']) | set(_r7(t) for t in dense[L])
        for key, T in cross.items():
            if str(L) in key.split('_'):
                s |= set(_r7(t) for t in T)
        egrid[str(L)] = sorted(s)
    ev = dict(grid=egrid, cross=cross, dense={str(L): v for L, v in dense.items()}, broad=list(map(float, tg['Ts'])),
              support={str(L): [min(okT[L]), max(okT[L])] if okT[L] else None for L in tg['sizes']},
              rule='broad Ts + n_dense among GP-FSS ok scan points per size + n_cross among the joint ok points of each pair')
    (pred / 'eval_grid.json').write_text(json.dumps(ev, indent=1))
    pts = {}
    for L in tg['sizes']:
        G = egrid[str(L)]; pts[f'T_L{L}'] = np.asarray(G)
        pts[f'U4_L{L}'] = fssw.lookup(tab, L, G, 'U4'); pts[f'm2_L{L}'] = fssw.lookup(tab, L, G, 'm2')
        sd = [tab.get((int(L), _r7(T)), {}).get('sd') or [np.nan, np.nan] for T in G]
        pts[f'sdU4_L{L}'] = np.array([x[0] for x in sd], float); pts[f'sdlogm2_L{L}'] = np.array([x[1] for x in sd], float)
    st = fssw.status_table(res); codes = {'ok': 0, 'outside_support': 1, 'failed': 2}
    for L in tg['sizes']:   # promised region of GP-FSS = not 'outside_support' (prespecified); 'failed' = numerical failure
        c = np.array([codes[st.get((int(L), _r7(T)), 'failed')] for T in egrid[str(L)]])
        pts[f'status_L{L}'] = c; pts[f'promised_L{L}'] = c != 1
    np.savez(pred / 'gpfss_points.npz', **pts)
    t_gp = time.time() - t0
    if 'quench' in tg:
        t1 = time.time(); t, cur = C.quench_curves(); qt = np.asarray(tg['quench']['t'])
        keep = np.isin(t, qt)
        fits = {str(om): dynscale.fit(t[keep], {L: c[keep] for L, c in cur.items()}, om) for om in cfg.get('m4_omegas', [1.0, .5, 2.])}
        prim = fits[str(cfg.get('m4_omegas', [1.0])[0])]
        m4 = dict(fits=fits, primary_omega=cfg.get('m4_omegas', [1.0])[0], t=qt.tolist(),
                  logm2={f'L{L}': dynscale.predict(prim, L, qt).tolist() for L in tg['quench']['sizes']},
                  fit_times=t[keep].tolist(), sees='contract quench frames -> log<m2>(t) at L in contract sizes')
        (pred / 'm4.json').write_text(json.dumps(m4, indent=1)); _timing(out, 'm4', time.time() - t1)
    cov = {str(L): float(np.mean(np.isfinite(pts[f'm2_L{L}']))) for L in tg['sizes']}
    info = dict(gpfss_selected=res.get('selected_candidate'), gpfss_status=res.get('status'), relative_window=win, **gate,
                gpfss_parameters=res.get('model', {}).get('parameters'), gpfss_coverage_of_eval_grid=cov,
                eval_grid_sizes={L: len(v) for L, v in egrid.items()},
                rollout_cost_factor_vs_broad_grid={L: len(v) / len(tg['Ts']) for L, v in egrid.items()},
                crossing_set_sizes={k: len(v) for k, v in cross.items()},
                sees='per-chain equilibrium moments + R-hat/ESS from contract frames (L<=24)')
    (pred / 'classical_info.json').write_text(json.dumps(info, indent=1)); _timing(out, 'gpfss', t_gp)
    print('classical ok:', json.dumps({k: info[k] for k in ('gpfss_status', 'gpfss_parameters', 'gpfss_coverage_of_eval_grid', 'eval_grid_sizes')}), flush=True)


def _sha_text(obj):
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def provenance_manifest(name, mc, C, info, net_path):
    """Training provenance bound to the saved net; written next to it as net_<name>.manifest.json."""
    return dict(schema='h2h_net_manifest_v1', method=name, type=mc['type'], variant=mc.get('variant'), ar=mc.get('ar'),
                contract_id=contract_id(C.dir), contract_J2=float(C.cfg['J2']), contract_sizes=list(C.sizes),
                contract_seed=int(C.cfg.get('seed', 0)), train_sizes=info.get('train_sizes'), train_on_quench=info.get('train_on_quench'),
                quench_fraction=info.get('quench_fraction'), seed=mc.get('seed'), lr=info.get('lr'), iters=info.get('iters'),
                selection=info.get('selection_chosen'), info_tier='A (contract coarse frames' + (' + contract quench frames)' if info.get('train_on_quench') else ')'),
                net_sha256=lock.sha256(net_path), kernels_sha256=lock.sha256(isingemu.path('lib/h2hlib/kernels.py')))


class ProvenanceError(RuntimeError):
    pass


def build_kernel(name, mc, C, out):
    """Returns (kernel, info). Trained kernels: optional prespecified held-out selection (mc['selection']),
    net + provenance manifest saved in out. info['headline'] is True only with verified contract provenance."""
    lock.check_method_names([name])
    ty = mc['type']; info = dict(type=ty)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
    if ty == 'p2_pretrained':
        k = load_p2_emu(isingemu.data_path(mc['path']), mc.get('variant', 'C4r5'))
        info.update(contract_pure=False, headline=False, path=mc['path'], sees='pilot training data (NN, L16), not this contract',
                    provenance='not bound to this contract')
        return k, info
    if ty == 'external':
        mod, fn = mc['entry'].split(':'); k = getattr(importlib.import_module(mod), fn)(CoarseView(C), mc)
        pure = bool(mc.get('contract_pure', False)) and 'manifest' in mc
        info.update(entry=mc['entry'], contract_pure=pure, headline=pure, sees=mc.get('sees', 'declared by provider (CoarseView only)'),
                    provenance=mc.get('manifest', 'none supplied'))
        return k, info
    tq = mc.get('train_on_quench', False); qf = mc.get('quench_fraction', .25)
    data = C.training_data(mc.get('train_sizes'), quench=tq)
    if ty == 'p2':
        factory = lambda: FieldEmu(new_p2_emu(mc.get('variant', 'C4r5'))); info['variant'] = mc.get('variant', 'C4r5')
    elif ty == 'param':
        factory = lambda: ParamKernel(mc.get('ar', 1)).to(DEV)
    else:
        raise ValueError(ty)
    t0 = time.time()
    if 'selection' in mc:
        k, sel = select_and_train(factory, data, mc['selection'], mc['seed'], quench_fraction=qf, cache=out / f'sel_{name}')
        (out / f'{name}_selection.json').write_text(json.dumps(sel, indent=1))
        info.update(selection_chosen=sel['chosen'], selection_edge_flags=dict(initial=sel['edge_flags_initial'], expansion=sel['expansion'],
                                                                          final=sel['edge_flags_final']),
                    lr=sel['chosen']['lr'], iters=sel['chosen']['iters'],
                    trained_on='train chains of the contract (validation chains held out)')
    else:
        torch.manual_seed(mc['seed']); k = factory()
        hist = train_kernel(k, data, mc['iters'], mc['seed'], lr=mc.get('lr', 2e-3), quench_fraction=qf)
        info.update(lr=mc.get('lr', 2e-3), iters=mc['iters'], train_loss_last100=float(np.mean(hist[-100:])), trained_on='all contract chains',
                    selection_chosen=None)
    if ty == 'param':
        info['n_params'] = k.n_params
    info.update(train_s=time.time() - t0, seed=mc['seed'], train_sizes=mc.get('train_sizes') or C.sizes,
                train_on_quench=tq, quench_fraction=qf if tq else 0., contract_pure=True, headline=True,
                sees='contract equilibrium frames' + (' + contract quench frames' if tq else ' only'))
    net = out / f'net_{name}.pt'
    torch.save((k.emu if ty == 'p2' else k).state_dict(), net)
    man = provenance_manifest(name, mc, C, info, net)
    (out / f'net_{name}.manifest.json').write_text(json.dumps(man, indent=1)); info['provenance'] = man
    return k, info


def load_trained(mc, path, C=None):
    """Rebuild a kernel ('p2' or 'param') from a saved state dict and VERIFY its provenance manifest against the
    contract C in use: same contract_id and J2, train sizes within the contract, matching net hash, type/variant/ar.
    Returns (kernel, provenance info). Missing manifest -> loaded but headline=False; mismatch -> ProvenanceError."""
    path = Path(path); mpath = path.with_name(path.stem + '.manifest.json')
    man = json.loads(mpath.read_text()) if mpath.exists() else None; bad = []
    if man is not None:   # provenance checks BEFORE loading the weights
        if man['net_sha256'] != lock.sha256(path):
            bad.append('net hash differs from manifest')
        if man['type'] != mc['type'] or (mc['type'] == 'p2' and man.get('variant') != mc.get('variant', 'C4r5')) or (mc['type'] == 'param' and man.get('ar') != mc.get('ar', 1)):
            bad.append('model type/variant/ar differs')
        if C is not None:
            if man['contract_id'] != contract_id(C.dir):
                bad.append(f"trained on contract {man['contract_id'][:12]}, not {contract_id(C.dir)[:12]}")
            if float(man['contract_J2']) != float(C.cfg['J2']):
                bad.append('different J2')
            if not set(man['train_sizes'] or []) <= set(C.sizes):
                bad.append('train sizes not in this contract')
        if bad:
            raise ProvenanceError(f'{path}: ' + '; '.join(bad))
    if mc['type'] == 'p2':
        emu = new_p2_emu(mc.get('variant', 'C4r5')); emu.load_state_dict(torch.load(path, map_location=DEV)); emu.eval(); k = FieldEmu(emu)
    elif mc['type'] == 'param':
        k = ParamKernel(mc.get('ar', 1)).to(DEV); k.load_state_dict(torch.load(path, map_location=DEV)); k.eval()
    else:
        raise ValueError(mc['type'])
    if man is None:
        return k, dict(source=str(path), headline=False, contract_pure=False, provenance='missing manifest: information contract unverified')
    if C is None:   # without a contract to check against, the manifest cannot vouch for the information contract
        return k, dict(source=str(path), manifest=str(mpath), headline=False, contract_pure=False, provenance=man,
                       note='contract not checked (C=None)')
    return k, dict(source=str(path), manifest=str(mpath), headline=True, contract_pure=True, provenance=man,
                   sees=man['info_tier'], train_on_quench=man['train_on_quench'], quench_fraction=man['quench_fraction'])


def stage_select(cfg, out, name, candidate):
    """Per-candidate selection job: train ONE (lr, iters) candidate of method `name` into
    pred/sel_<name>/ (re-used by the kernels stage). candidate = 'lr,iters'."""
    C = Contract(out / 'contract'); mc = cfg['methods'][name]; pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    factory = (lambda: FieldEmu(new_p2_emu(mc.get('variant', 'C4r5')))) if mc['type'] == 'p2' else (lambda: ParamKernel(mc.get('ar', 1)).to(DEV))
    data = C.training_data(mc.get('train_sizes'), quench=mc.get('train_on_quench', False)); qf = mc.get('quench_fraction', .25)
    if candidate == 'expand':   # all base candidates must be cached already; trains only the edge-expansion candidates
        _, rec = select_and_train(factory, data, mc['selection'], mc['seed'], quench_fraction=qf, cache=pred / f'sel_{name}')
        (pred / f'sel_{name}' / 'paired_report.json').write_text(json.dumps({k: rec[k] for k in ('paired_val_nll_vs_min', 'tied_within_k_se', 'criterion', 'chosen', 'min_val_nll_candidate')}, indent=1))
        print('expansion', name, rec['edge_flags_initial'], rec['expansion'], 'chosen', rec['chosen'], 'criterion', rec['criterion'], flush=True); return
    lr, iters = float(candidate.split(',')[0]), int(candidate.split(',')[1])
    _, rec = select_and_train(factory, data, mc['selection'], mc['seed'], quench_fraction=qf, cache=pred / f'sel_{name}', only=(lr, iters))
    print('candidate', name, lr, iters, 'val_nll', rec['val_nll'], 'train_s', round(rec.get('train_s', 0), 1), flush=True)


def eval_grid(out):
    return {int(L): v for L, v in json.loads((out / 'pred' / 'eval_grid.json').read_text())['grid'].items()}


def stage_kernels(cfg, out, only=None, part=None):
    """part: None = everything; 'eq<L>' = equilibrium rollout at one size; 'quench' = quench rollouts (main-run job
    splitting). Each part writes pred/<name>_info_<part>.json; stage_lock merges them into <name>_info.json."""
    C = Contract(out / 'contract'); tg = cfg['targets']; pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    lock.check_method_names(cfg['methods']); G = eval_grid(out)
    for name, mc in cfg['methods'].items():
        if only and name not in only:
            continue
        k, info = build_kernel(name, mc, C, pred)   # selection is cached (candidates + rollout scores): no retraining here
        sizes = tg['sizes'] if part is None else [int(part[2:])] if part.startswith('eq') else []
        for L in sizes:
            t0 = time.time()
            c = eq_curve('emu', k, L, G[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], name)
            np.savez(pred / f'{name}_eq_L{L}.npz', Ts=np.asarray(G[L]), **c); info[f'roll_eq_s_L{L}'] = time.time() - t0
        if 'quench' in tg and (part is None or part == 'quench'):
            q = tg['quench']
            for L in q['sizes']:
                t0 = time.time(); c = quench_curve('emu', k, L, q['Tq'], q['chains'], q['t'], name)
                np.savez(pred / f'{name}_quench_L{L}.npz', **c); info[f'roll_q_s_L{L}'] = time.time() - t0
        (pred / (f'{name}_info.json' if part is None else f'{name}_info_{part}.json')).write_text(json.dumps(info, indent=1))
        print(name, part, json.dumps(info)[:600], flush=True)


def merge_part_infos(cfg, pred):
    """Merge pred/<name>_info_<part>.json files (parallel kernel jobs) into <name>_info.json (deterministic order)."""
    for name in cfg['methods']:
        parts = sorted(pred.glob(f'{name}_info_*.json'))
        if not parts:
            continue
        info = {}
        for p in parts:
            d = json.loads(p.read_text()); info.update({k: v for k, v in d.items() if k.startswith(('roll_eq_s', 'roll_q_s'))} if info else d)
        info['parts'] = [p.name for p in parts]
        (pred / f'{name}_info.json').write_text(json.dumps(info, indent=1))


def shared_code():
    """Code every task must lock: this library, the unchanged imported code from other folders."""
    return sorted([str(p) for p in isingemu.path('lib/h2hlib').glob('*.py')] + [str(Path(__file__).resolve()), str(FSS_PY), str(FITS_PY), str(P2_PY)])


def method_artifacts(methods, base):
    """External files a method depends on (pretrained / loaded nets and their manifests): locked as code. Relative
    'path' values are below the data root, other relative values below `base`."""
    out = []
    for mc in methods.values():
        for key in ('path', 'net', 'manifest'):
            if key in mc:
                p = Path(mc[key]); p = p if p.is_absolute() else (isingemu.data_path(str(p)) if key == 'path' else Path(base) / p); out.append(str(p))
                m = p.with_name(p.stem + '.manifest.json')
                if key == 'net' and m.exists():
                    out.append(str(m))
    return out


def expected_predictions(cfg):
    """The full prediction set the config promises (the lock refuses if any is missing)."""
    tg = cfg['targets']; r = ['pred/eval_grid.json', 'pred/gpfss_points.npz', 'pred/gpfss.json', 'pred/classical_info.json']
    if 'quench' in tg:
        r.append('pred/m4.json')
    for n, mc in cfg['methods'].items():
        r.append(f'pred/{n}_info.json'); r += [f'pred/{n}_eq_L{L}.npz' for L in tg['sizes']]
        if 'quench' in tg:
            r += [f'pred/{n}_quench_L{L}.npz' for L in tg['quench']['sizes']]
        if mc['type'] in ('p2', 'param'):
            r += [f'pred/net_{n}.pt', f'pred/net_{n}.manifest.json'] + ([f'pred/{n}_selection.json'] if 'selection' in mc else [])
    return r


def expected_truth(cfg):
    tg = cfg['targets']; r = [f'truth/eq_L{L}.npz' for L in tg['sizes']]
    if 'quench' in tg:
        r += [f'truth/quench_L{L}.npz' for L in tg['quench']['sizes']]
    return r


def stage_lock(cfg, out, cfg_path):
    merge_part_infos(cfg, out / 'pred')
    code = shared_code() + [str(out / 'contract' / 'contract.json')] + method_artifacts(cfg['methods'], HERE)
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], code, cfg_path, ['truth/**'], note=cfg.get('lock_note', ''),
                         task_ledger=None, artifact_dirs=[out / 'contract'], required=expected_predictions(cfg))
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


def truth_tag(out):
    """Truth RNG tag = 'truth|' + first 16 hex digits of the LOCK.json digest (provenance; see h2hlib/lock.py on what this does
    and does not guarantee)."""
    if not (out / 'LOCK.json').exists():
        raise RuntimeError('truth requires LOCK.json (run the lock stage after all predictions)')
    d = lock.current_sha(out / 'LOCK.json'); return f'truth|{d[:16]}', d


def stage_truth(cfg, out, lock_digest=None):
    """lock_digest: reproduce the truth stream of a given lock digest (no LOCK.json needed, no preflight)."""
    if lock_digest:
        d = lock_digest.lower(); tag = f'truth|{d[:16]}'
    else:
        tag, d = truth_tag(out); lock.preflight(out / 'LOCK.json', out)   # includes artifact (contract) changes
    tg = cfg['targets']; tr = out / 'truth'; tr.mkdir(exist_ok=True); J2 = cfg['contract']['J2']; G = eval_grid(out)
    for L in tg['sizes']:
        t0 = time.time(); c = eq_curve('truth', None, L, G[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], tag, J2=J2)
        np.savez(tr / f'eq_L{L}.npz', Ts=np.asarray(G[L]), lock_sha=d, **c); _timing(out, f'truth_eq_L{L}', time.time() - t0)
    if 'quench' in tg:
        q = tg['quench']
        for L in q['sizes']:
            t0 = time.time(); c = quench_curve('truth', None, L, q['Tq'], q['chains'], q['t'], tag, J2=J2)
            np.savez(tr / f'quench_L{L}.npz', lock_sha=d, **c); _timing(out, f'truth_q_L{L}', time.time() - t0)
    ms = lock.write_truth_manifest(out, expected_truth(cfg), d, digest_source='override' if lock_digest else 'lock')
    print('truth ok', tag, 'manifest', ms[:16], flush=True)


SCORER_FILES = ('h2hlib/score.py', 'h2hlib/stationarity.py', 'h2hlib/stats.py', 'h2h.py')


def _scorer_file(f):
    return Path(__file__).resolve() if f == 'h2h.py' else isingemu.path('lib/' + f)


def scorer_sha():
    return _sha_text({f: lock.sha256(_scorer_file(f)) for f in SCORER_FILES})


def integrity(out, check_code=True):
    """Current integrity of a run: lock verify + truth manifest (used by score and, again, by aggregate)."""
    v = lock.verify(out / 'LOCK.json', out, check_code); t = lock.verify_truth_manifest(out, v['lock_sha256'])
    return v, t


def stage_score(cfg, out, check_code=True):
    v, tm = integrity(out, check_code)
    if not v['ok'] or not tm['ok']:
        raise RuntimeError(f'integrity check failed: lock {json.dumps(v)[:800]} truth manifest {tm}')
    tg = cfg['targets']; tr = out / 'truth'; P = lock.Locked(out / 'LOCK.json', out)
    ev = P.json('pred/eval_grid.json'); G = {L: ev['grid'][str(L)] for L in tg['sizes']}
    truth = {L: dict(np.load(tr / f'eq_L{L}.npz')) for L in tg['sizes']}
    methods = {n: {L: P.npz(f'pred/{n}_eq_L{L}.npz') for L in tg['sizes']} for n in cfg['methods']}
    g = P.npz('pred/gpfss_points.npz')
    methods['gpfss'] = {L: dict(U4=g[f'U4_L{L}'], m2=g[f'm2_L{L}']) for L in tg['sizes']}
    promised = {'gpfss': {L: g[f'promised_L{L}'] for L in tg['sizes']}}
    ref = cfg.get('score_ref', next(iter(cfg['methods'])))
    cross = {tuple(map(int, k.split('_'))): T for k, T in ev['cross'].items() if T}
    rc = cfg.get('replication_contrast') or {}
    xpairs = [(m, rc['vs']) for m in rc.get('methods', [])] if rc else []
    eq = score.score_eq(G, truth, methods, cross, tg.get('focus_T'), nb=cfg.get('nboot', 1000), ref=ref, promised=promised,
                        broad=tg['Ts'], penalty=cfg.get('penalty'), stationarity=cfg.get('stationarity'), extra_pairs=xpairs)
    nmin = tg.get('min_support_points', 5)
    eq['support_points'] = {f'L{L}': int(np.sum(np.asarray(g[f'promised_L{L}']) & np.isfinite(g[f'm2_L{L}']))) for L in tg['sizes']}
    eq['gpfss_failures_in_promised'] = {f'L{L}': int(np.sum(np.asarray(g[f'status_L{L}']) == 2)) for L in tg['sizes']}
    eq['insufficient_support'] = {k: v_ < nmin for k, v_ in eq['support_points'].items()}
    eq['gpfss_conditional_sd'] = {f'L{L}': dict(mean_sd_U4=score._f(np.nanmean(g[f'sdU4_L{L}'])), mean_sd_logm2=score._f(np.nanmean(g[f'sdlogm2_L{L}'])),
                                                 scope='GP function SD conditional on fitted Tc/exponents and on the contract; '
                                                       'NOT the rollout noise floor; contract-to-contract spread is in aggregate')
                                  for L in tg['sizes']}
    infos = {n: P.json(f'pred/{n}_info.json') for n in cfg['methods']}
    prov = {n: dict(headline=i.get('headline'), contract_pure=i.get('contract_pure'), sees=i.get('sees'), train_on_quench=i.get('train_on_quench'),
                    quench_fraction=i.get('quench_fraction'), selection=i.get('selection_chosen'), lr=i.get('lr'), iters=i.get('iters')) for n, i in infos.items()}
    timing = dict(stages=json.loads((out / 'timing.json').read_text()) if (out / 'timing.json').exists() else {},
                  per_method={n: {k: round(v_, 1) for k, v_ in i.items() if k.endswith('_s') or k.startswith('roll_')} for n, i in infos.items()})
    res = dict(lock=v, truth_manifest=tm, equilibrium=eq, eval_grid=ev, provenance=prov, timing=timing,
               binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tm['manifest_sha256'], scorer_sha256=scorer_sha(),
                            cfg_sha256=lock.sha256(out / 'cfg_effective.json'), scored_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())))
    if 'quench' in tg:
        q = tg['quench']; m4 = P.json('pred/m4.json')
        qt = {L: np.load(tr / f'quench_L{L}.npz')['m'] for L in q['sizes']}
        qm = {n: {L: P.npz(f'pred/{n}_quench_L{L}.npz')['m'] for L in q['sizes']} for n in cfg['methods']}
        qm['m4'] = {L: np.asarray(m4['logm2'][f'L{L}']) for L in q['sizes']}
        res['quench'] = score.score_quench(qt, qm, nb=cfg.get('nboot', 1000), ref=ref)
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=score._f))
    (out / 'score.md').write_text(report(res, cfg))
    print(report(res, cfg), flush=True)


def _cell(r):
    if r is None or not isinstance(r, dict) or r.get('point') is None:
        return '—'
    if isinstance(r['point'], str):
        return r['point']
    s = f"{r['point']:.4g}" + (f" ± {r['se']:.2g}" if r.get('se') else '')
    return s + (f" (nan {r['nan_rate']:.0%})" if r.get('nan_rate') else '')


def report(res, cfg):
    eq = res['equilibrium']; summ = eq['summary']
    keys = sorted({k for r in summ.values() for k, v in r.items() if isinstance(v, dict) and 'point' in v})
    s = [f"# Matched-comparison score ({cfg.get('target_name')}, contract seed {cfg['contract'].get('seed', 0)})", '',
         f"lock ok: {res['lock']['ok']} ({res['lock']['created_utc']}, sha {res['lock']['lock_sha256'][:16]}); truth manifest ok: {res['truth_manifest']['ok']}; "
         f"scorer sha {res['binding']['scorer_sha256'][:12]}", '',
         '## equilibrium (own promised region & truth-stationary cells; failures inside the promised region penalised; '
         '`_broad` = fixed broad grid; ± = bootstrap SE, GP-FSS conditional)', '',
         '| method | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 1)]
    for n, r in summ.items():
        s.append(f"| {n} | " + ' | '.join(_cell(r.get(k)) for k in keys) + ' |')
    s += ['', '## paired deltas vs ref on pair masks (method - ref)', '']
    for n, d in eq['deltas_vs_ref'].items():
        s.append(f"- {n}: " + '; '.join(f"{k}: {x['method']:.4g} vs {x['ref']:.4g}, Δ {x['delta']:.4g} [{x['ci95'][0]:.3g}, {x['ci95'][1]:.3g}] (n {x['n_cells']})"
                                       for k, x in d.items() if x['delta'] is not None and x['ci95']))
    s += ['', f"coverage: {json.dumps({n: r['coverage'] for n, r in summ.items()})}",
          f"stationarity (truth): {json.dumps(eq['truth_stationarity'])}; excluded truth cells: {eq['truth_excluded_nonstationary']}; extension required: {eq['extension_required']}",
          f"stationarity (rollout methods): {json.dumps({n: r.get('stationarity') for n, r in summ.items() if 'stationarity' in r})}",
          f"common-support points (GP promised & finite): {eq['support_points']} (insufficient: {eq['insufficient_support']}); GP failures inside promised: {eq['gpfss_failures_in_promised']}",
          f"GP-FSS conditional SD: {json.dumps(eq['gpfss_conditional_sd'])}",
          f"crossing sets: {eq['crossing_sets']}", f"truth crossings: {json.dumps(eq['truth_crossings'])}",
          f"noise floors per method mask: {json.dumps(eq['noise_floor'])}", '',
          '## training provenance (generated from the locked info/manifest files)', '',
          '| method | headline | sees | train_on_quench | quench_fraction | lr | iters | selection |', '|---|---|---|---|---|---|---|---|']
    for n, p in res['provenance'].items():
        s.append(f"| {n} | {p['headline']} | {p['sees']} | {p['train_on_quench']} | {p['quench_fraction']} | {p['lr']} | {p['iters']} | {p['selection']} |")
    s += ['', '## timing (generated from timing.json and info files of this run)', '', f"stages (s): {json.dumps({k: round(v, 1) for k, v in res['timing']['stages'].items()})}",
          f"per method (s): {json.dumps(res['timing']['per_method'])}"]
    if 'quench' in res:
        q = res['quench']; ks = list(next(iter(q['summary'].values())))
        s += ['', '## quench E_q = mean_t |log m2 error|', '', '| method | ' + ' | '.join(ks) + ' |', '|' + '---|' * (len(ks) + 1)]
        for n, r in q['summary'].items():
            s.append(f'| {n} | ' + ' | '.join(_cell(r[k]) for k in ks) + ' |')
        s += ['', f"noise floors: {json.dumps(q['noise_floor'])}"]
    return '\n'.join(s) + '\n'


def _cfg_key(cfg):
    """Everything that must be identical across contract replicates (all but the contract seed and the lock note)."""
    c = json.loads(json.dumps(cfg)); c['contract'].pop('seed', None); c.pop('lock_note', None)
    return _sha_text(c)


def aggregate(outs, dest, min_ok=2, rc=None):
    """Contract replication with these checks:
      * duplicate resolved run paths, duplicate contract IDs or contract seeds -> refused (not independent replicates);
      * every run is RE-VERIFIED now: lock verify + truth manifest + score binding (lock sha, truth-manifest sha, scorer
        code sha must equal the current ones; a stale or score-only folder fails);
      * all runs must share the same effective config except the contract seed (system/J2/methods/targets) -> else refused;
      * failed runs stay in the denominator: n_planned, n_ok, failures with reasons; statistics use ok runs only and are
        flagged incomplete if any run failed; a size with insufficient GP support in a run is excluded for that size
        and counted; SD needs >= min_ok ok values;
      * contract seeds and model seeds are distinct levels: cfg 'model_seed_groups' {group: [method names]} gives, per
        statistic, the within-contract model-seed SD (averaged over contracts) and the between-contract SD of the
        group means.
    The between-contract SD is that of the CONTRACT-ADAPTIVE evaluation procedure (eval grids follow each contract's GP
    support, truth MC noise included); the `_broad` statistics are the fixed-grid secondary estimand."""
    dest = Path(dest); res = [Path(o).resolve() for o in outs]
    if len(set(res)) != len(res):
        raise ValueError(f'duplicate run directories: {[str(r) for r in res if res.count(r) > 1]}')
    runs, fails, keys, cids, seeds = [], [], set(), {}, {}
    for o in res:
        try:
            cfg = json.loads((o / 'cfg_effective.json').read_text())
            v, tm = integrity(o)
            sc = json.loads((o / 'score.json').read_text())
            b = sc.get('binding', {})
            problems = [k for k, ok in (('lock', v['ok']), ('truth_manifest', tm['ok']), ('binding_lock', b.get('lock_sha256') == v['lock_sha256']),
                                        ('binding_truth', b.get('truth_manifest_sha256') == tm.get('manifest_sha256')),
                                        ('binding_scorer', b.get('scorer_sha256') == scorer_sha()),
                                        ('binding_cfg', b.get('cfg_sha256') == lock.sha256(o / 'cfg_effective.json'))) if not ok]
            if problems:
                fails.append(dict(run=str(o), reasons=problems)); continue
            cid = contract_id(o / 'contract'); sd = int(cfg['contract'].get('seed', 0))
            if cid in cids:
                raise ValueError(f'{o}: same contract as {cids[cid]} (contract id {cid[:12]})')
            if sd in seeds:
                raise ValueError(f'{o}: contract seed {sd} already used by {seeds[sd]}')
            cids[cid] = str(o); seeds[sd] = str(o); keys.add(_cfg_key(cfg))
            runs.append(dict(dir=o, cfg=cfg, score=sc, seed=sd, cid=cid))
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            fails.append(dict(run=str(o), reasons=[f'{type(e).__name__}: {e}']))
    if len(keys) > 1:
        raise ValueError('runs differ in system/methods/targets (effective configs differ beyond the contract seed)')
    # Stationarity outcomes travel with every replicate. A replicate whose truth gate excluded cells
    # (extension_required) makes the aggregate PARTIAL: contracts then average over different cell sets, which is shown.
    stat = []
    for r in runs:
        eq = r['score'].get('equilibrium', {})
        stat.append(dict(seed=r['seed'], extension_required=bool(eq.get('extension_required')),
                         excluded_truth_cells=eq.get('truth_excluded_nonstationary'), truth_stationarity=eq.get('truth_stationarity'),
                         method_stationarity={n: v.get('stationarity') for n, v in eq.get('summary', {}).items() if 'stationarity' in v},
                         n_cells={n: {k: v[k]['point'] for k in v if k.startswith('n_cells')} for n, v in eq.get('summary', {}).items()}))
    partial = any(x['extension_required'] for x in stat)
    status = 'incomplete' if fails or len(runs) < min_ok else 'partial' if partial else 'complete'
    agg = dict(n_planned=len(res), n_ok=len(runs), failed=fails, status=status, complete=status == 'complete',
               stationarity_per_contract=stat,
               runs=[dict(dir=str(r['dir']), seed=r['seed'], contract_id=r['cid'][:16], lock=r['score']['binding']['lock_sha256'][:16]) for r in runs])
    groups = (runs[0]['cfg'].get('model_seed_groups') if runs else None) or {}
    for part in ('equilibrium', 'quench'):
        if not runs or part not in runs[0]['score']:
            continue
        agg[part] = {}
        for n in runs[0]['score'][part]['summary']:
            agg[part][n] = {}
            for k, v in runs[0]['score'][part]['summary'][n].items():
                if not isinstance(v, dict) or 'point' not in v or isinstance(v['point'], str):
                    continue
                vals, ses, excl = [], [], 0
                for r in runs:
                    size = k.rsplit('_L', 1)[-1] if '_L' in k else None
                    if part == 'equilibrium' and size and r['score'][part].get('insufficient_support', {}).get(f'L{size}') and n == 'gpfss':
                        excl += 1; continue
                    x = r['score'][part]['summary'][n].get(k, {})
                    if x.get('point') is not None:
                        vals.append(x['point'])
                    if x.get('se') is not None:
                        ses.append(x['se'])
                xs = np.array(vals, float)
                agg[part][n][k] = dict(mean=score._f(xs.mean()) if len(xs) else None, sd=score._f(xs.std(ddof=1)) if len(xs) >= min_ok else None,
                                       mean_within_contract_se=score._f(np.mean(ses)) if ses else None, n=int(len(xs)),
                                       n_excluded_insufficient_support=excl, per_contract=xs.tolist())
        for gname, members in groups.items():
            agg[part].setdefault('_model_seed_groups', {})[gname] = {}
            stats = runs[0]['score'][part]['summary'].get(members[0], {})
            for k, v in stats.items():
                if not isinstance(v, dict) or 'point' not in v or isinstance(v['point'], str):
                    continue
                per_c, within = [], []
                for r in runs:
                    xs = [r['score'][part]['summary'][m][k]['point'] for m in members if r['score'][part]['summary'].get(m, {}).get(k, {}).get('point') is not None]
                    if xs:
                        per_c.append(np.mean(xs)); within.append(np.std(xs, ddof=1) if len(xs) > 1 else np.nan)
                agg[part]['_model_seed_groups'][gname][k] = dict(mean=score._f(np.mean(per_c)) if per_c else None,
                                                                 between_contract_sd=score._f(np.std(per_c, ddof=1)) if len(per_c) >= min_ok else None,
                                                                 within_contract_model_seed_sd=score._f(np.nanmean(within)) if within else None, n_contracts=len(per_c))
    # Checkpoint x model-seed variants as replication units of the main contrast. cfg 'replication_contrast'
    # = {methods: [variant method names], vs: 'gpfss', stats: [...]} -> for every (contract, variant) the difference
    # E_variant - E_vs (summary points, UNPAIRED, same truth) and its distribution; the headline is this distribution,
    # not the number of one checkpoint.
    rc = rc or (runs[0]['cfg'].get('replication_contrast') if runs else None)
    if rc and 'equilibrium' in agg:
        # Every (contract, variant) contrast is the PAIRED delta on the prespecified common mask of
        # variant and comparator (score.pair_contrasts, same path as deltas_vs_ref) - never a difference of the methods'
        # separate summaries, which live on different temperature sets. Broad-grid stats are not admissible here because
        # GP-FSS has no promised region on the broad grid (policy: dropped, listed under 'rejected_stats'). A unit is
        # excluded for a size with insufficient GP support in that run (same rule as the summary aggregation).
        dist, rejected = {}, [k for k in rc['stats'] if '_broad_' in k or not any(k.startswith(x) for x in ('E_m2_L', 'E_U4_L'))]
        for k in [k for k in rc['stats'] if k not in rejected]:
            vals, failed = [], []; L = k.rsplit('_L', 1)[-1]
            for r in runs:
                pc = r['score']['equilibrium'].get('pair_contrasts', {}); ins = r['score']['equilibrium'].get('insufficient_support', {}).get(f'L{L}')
                for m in rc['methods']:
                    e = pc.get(f"{m}__vs__{rc['vs']}", {}).get(k)
                    if ins:
                        failed.append(dict(contract_seed=r['seed'], method=m, reason='insufficient GP support for this size')); continue
                    if e is None or e.get('delta') is None:
                        failed.append(dict(contract_seed=r['seed'], method=m, reason='no pair contrast in score (missing method or no common cells)')); continue
                    vals.append(dict(contract_seed=r['seed'], method=m, delta=e['delta'], n_common=e['n_common'], se_within=e.get('se')))
            d = np.array([v['delta'] for v in vals], float)
            dist[k] = dict(n_planned=len(res) * len(rc['methods']), n_ok=int(len(d)), n_failed=len(failed), failed=failed,
                           mean=score._f(d.mean()) if len(d) else None, sd=score._f(d.std(ddof=1)) if len(d) > 1 else None,
                           min=score._f(d.min()) if len(d) else None, max=score._f(d.max()) if len(d) else None,
                           frac_variant_better=score._f(np.mean(d < 0)) if len(d) else None, units=vals)
        agg['replication_contrast'] = dict(spec=rc, rejected_stats=rejected, distribution=dist,
                                           note='unit = (contract seed, per-seed SELECTED checkpoint); delta = E_variant - E_comparator, PAIRED on the '
                                                'common promised mask (n_common cells) via score.pair_contrasts; broad-grid stats dropped (no GP support)')
    agg['integrity'] = 'all runs re-verified now (lock, truth manifest, score binding)' if not fails else f'{len(fails)} run(s) failed integrity'
    agg['note'] = ('Uncertainty levels reported separately: mean_within_contract_se = chain-bootstrap SE CONDITIONAL on one contract '
                   '(GP-FSS/M4 fixed); sd = spread over contracts (each with its own data and its own GP-FSS/M4 refit) of a '
                   'CONTRACT-ADAPTIVE evaluation procedure (eval grid follows each contract) including truth MC noise; `_broad` keys are '
                   'the fixed-grid estimand; model-seed variation is a separate level (_model_seed_groups).')
    dest.mkdir(parents=True, exist_ok=True); (dest / 'aggregate.json').write_text(json.dumps(agg, indent=1, default=str))
    lines = ['# Contract replication', '', agg['note'], '', f"planned {agg['n_planned']}, ok {agg['n_ok']}, status {agg['status']}; failures: {fails}", '',
             'stationarity per contract (truth gate; cells excluded as nonstationary make the aggregate PARTIAL):', '']
    lines += [f"- seed {x['seed']}: extension_required {x['extension_required']}, excluded truth cells {x['excluded_truth_cells']}, "
              f"truth status counts {x['truth_stationarity']}" for x in stat]
    lines.append('')
    for part in ('equilibrium', 'quench'):
        if part in agg:
            lines += [f'## {part}', '', '| method | stat | mean | SD across contracts | mean SE within contract | n | excl. (insufficient support) |', '|---|---|---|---|---|---|---|']
            for n, r in agg[part].items():
                if n.startswith('_'):
                    continue
                for k, v in r.items():
                    if v['mean'] is not None:
                        r4 = lambda x: None if x is None else round(x, 4)
                        lines.append(f"| {n} | {k} | {v['mean']:.4g} | {r4(v['sd'])} | {r4(v['mean_within_contract_se'])} | {v['n']} | {v['n_excluded_insufficient_support']} |")
            lines.append('')
    if 'replication_contrast' in agg:
        lines += ['## main contrast as a distribution over (contract, checkpoint/model-seed variant) units', '',
                  '| stat | planned / ok / failed | mean | sd | min | max | frac variant better | n_common per unit |', '|---|---|---|---|---|---|---|---|']
        for k, v in agg['replication_contrast']['distribution'].items():
            lines.append(f"| {k} | {v['n_planned']} / {v['n_ok']} / {v['n_failed']} | {v['mean']} | {v['sd']} | {v['min']} | {v['max']} | {v['frac_variant_better']} | {[u['n_common'] for u in v['units']]} |")
        lines.append(f"rejected stats (no common support policy): {agg['replication_contrast']['rejected_stats']}")
        lines.append('')
    (dest / 'aggregate.md').write_text('\n'.join(lines)); print('\n'.join(lines))
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['contract', 'classical', 'select', 'kernels', 'lock', 'truth', 'score', 'all', 'aggregate'])
    ap.add_argument('--candidate', help="select stage: 'lr,iters' of one candidate of the method given by --only, or 'expand'")
    ap.add_argument('--cfg'); ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', help='kernels stage: subset of method names')
    ap.add_argument('--part', help="kernels stage: 'eq<L>' or 'quench' (one job per part)")
    ap.add_argument('--contract-seed', type=int, default=None, help='contract replication seed (overrides contract.seed)')
    ap.add_argument('--outs', nargs='*', help='aggregate: run directories')
    ap.add_argument('--lock-digest', default=None, help='truth stage: use this LOCK.json digest (hex) instead of the lock file')
    ap.add_argument('--no-code-hash', action='store_true', help='score stage: skip the code-file hashes of the lock')
    a = ap.parse_args(argv)
    if a.stage == 'aggregate':
        return aggregate(a.outs, a.out)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = effective_cfg(a.cfg, out, {} if a.contract_seed is None else {'contract.seed': a.contract_seed})
    lock.check_method_names(cfg['methods'])
    stages = ['contract', 'classical', 'kernels', 'lock', 'truth', 'score'] if a.stage == 'all' else [a.stage]
    for st in stages:
        t0 = time.time()
        if st == 'contract': stage_contract(cfg, out)
        elif st == 'classical': stage_classical(cfg, out)
        elif st == 'select': stage_select(cfg, out, a.only[0], a.candidate)
        elif st == 'kernels': stage_kernels(cfg, out, a.only, a.part)
        elif st == 'lock': stage_lock(cfg, out, cfg_path)
        elif st == 'truth': stage_truth(cfg, out, a.lock_digest)
        elif st == 'score': stage_score(cfg, out, not a.no_code_hash)
        _timing(out, f'stage_{st}', time.time() - t0)


if __name__ == '__main__':
    main()
