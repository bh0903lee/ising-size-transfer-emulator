"""G1, J2 tasks: guarded entry to the FROZEN studies/ml_baselines/mlb.py (imported, not modified).

Usage:  python j2_mlb.py <stage> --cfg cfg_j2_s<K>.json --out OUT_j2_s<K> [mlb.py arguments]
  stages passed through unchanged: select | build | i9roll | lock --task i9 | score --task i9 | invalidate --task i9
  refused: i5roll, decide, plan and --task i5 (the J2 contracts have no I5 target run; N7 ran the protocol task only).

What this wrapper adds (mlb.py does everything else; see its module docstring):
  1. config checks: exactly one contract seed K, its 'i5 run' = the J2 contract run (contract + the emulator's training
     and selection settings, read by mlb from cfg_effective.json), 'i9 run' = the J2 protocol run of the same contract,
     the contract's J2 equals cfg g1.expect_J2;
  2. bjplib.truthguard for every stage except `score`: the process cannot open any reference file, any result file of
     the external runs, or anything under pred/ of the external runs (PLAN.md, lock statement).
  3. GPU fault policy (docs/GPU_FAULT_POLICY.md; PLAN.md section 14): after select / build / i9roll the outputs of
     THIS job are checked for non-finite values (candidate val_nll and training loss; rollout_val scores and the chosen
     candidate; every array of the rollout npz files). Non-finite outputs are moved to OUT/nonfinite/<stamp>/ with a
     reason (never deleted) and the process exits 77, so the queue counts a failure on this card and the job reruns on
     another card. Before i9roll, a rollout checkpoint written on another card (BJP_CARD, set by the queue) is moved to
     OUT/nonfinite/... as well, so a run never resumes from a state a different (possibly faulty) card produced.
mlb.py resolves relative paths of the config from studies/ml_baselines (a sibling of this folder, so '../x' means
studies/x in both).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bjplib  # noqa: E402
from bjplib import truthguard  # noqa: E402

ALLOWED = ('select', 'build', 'i9roll', 'lock', 'score', 'invalidate')
EXIT_NONFINITE = 77
from bjplib import divergence as DV  # noqa: E402


def _finite(x):
    import math
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def set_aside(out, files, why):
    import shutil, time
    d = Path(out) / 'nonfinite' / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{os.getpid()}"; d.mkdir(parents=True, exist_ok=True); moved = []
    for f in files:
        f = Path(f)
        if f.exists():
            shutil.move(str(f), str(d / f.name)); moved.append(f.name)
    (d / 'REASON.json').write_text(json.dumps(dict(reason=why, moved=moved, card=os.environ.get('BJP_CARD')), indent=1))
    return moved


def nonfinite_outputs(cfg, out, argv):
    """Files of this job with non-finite values -> (files to set aside, reason) or None."""
    import numpy as np
    k = cfg['i9_contract_seed']; m = _arg(argv, '--method'); pred = out / f's{k}' / 'pred'
    if argv[0] == 'select':
        lr, it, p = _arg(argv, '--cand').split(','); n = f'cand_lr{float(lr):g}_it{int(it)}'; nd = pred / f'sel_{m}' / f'noise{float(p):g}'
        js = nd / f'{n}.json'
        if js.exists():
            rec = json.loads(js.read_text())
            if not (_finite(rec.get('val_nll')) and _finite(rec.get('train_loss_last100'))):
                return [nd / f'{n}.pt', js, nd / f'{n}.identity.json'] + sorted(nd.glob(f'{n}.roll_*.json')), f'candidate {n}: non-finite val_nll / training loss'
    elif argv[0] == 'build':
        sj = pred / f'{m}_selection.json'
        if sj.exists():
            sel = json.loads(sj.read_text()); bad = []
            for pn, v in sel['per_noise'].items():
                bad += [f'noise {pn} {c["name"]} val_nll' for c in v['candidates'] if not _finite(c.get('val_nll'))]
                bad += [f'noise {pn} {n} rollout_val' for n, r in v['rollout_val'].items() if not _finite(r.get('score'))]
            if bad:
                return [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', sj], 'non-finite: ' + '; '.join(bad[:6])
    elif argv[0] == 'i9roll':
        base = out / 'i9' / 'pred'; prot = _arg(argv, '--protocol') or '*'
        for f in sorted(base.glob(f'{m}_{prot}_L*.npz')):
            with np.load(f) as z:
                bad = [a for a in z.files if np.issubdtype(z[a].dtype, np.floating) and not np.isfinite(z[a]).all()]
            if bad:
                pn = f.name[len(m) + 1:].rsplit('_L', 1)[0]
                return [f, f.with_name(f.name + '.sidecar.json'), base / f'{m}_i9info_{pn}.json'], f'{f.name}: non-finite arrays {bad}'
    return None


def _ckpt_stems(out, m, prot):
    """{stem: [every file of that rollout checkpoint]}: main and previous generation, their meta files, our card record."""
    w = out / 'i9' / 'work'; st = {}
    for f in sorted(w.glob(f'{m}_{prot}_L*.ckpt*')) if w.exists() else []:
        st.setdefault(f.name.split('.ckpt')[0], []).append(f)
    return st


def foreign_checkpoints(cfg, out, argv):
    """Every file of a rollout checkpoint of this job (all generations and meta files) whose card record is not BJP_CARD
    (or missing): mlb's checkpoint falls back to the previous generation, so all of them must go (internal audit M2)."""
    card = os.environ.get('BJP_CARD'); m = _arg(argv, '--method'); prot = _arg(argv, '--protocol') or '*'; bad = []
    if not card:
        return bad
    for stem, files in _ckpt_stems(out, m, prot).items():
        rec = out / 'i9' / 'work' / f'{stem}.ckpt.card.json'
        try:
            ok = json.loads(rec.read_text()).get('card') == card
        except (OSError, ValueError):
            ok = False
        if not ok and any(not f.name.endswith('.card.json') for f in files):
            bad += files
    return bad


def mark_checkpoints(out, argv):
    """Record the card that will write this job's rollout checkpoints (read by foreign_checkpoints on a later attempt)."""
    card = os.environ.get('BJP_CARD'); m = _arg(argv, '--method'); prot = _arg(argv, '--protocol')
    if not card or not prot:
        return
    w = out / 'i9' / 'work'; w.mkdir(parents=True, exist_ok=True)
    for L in (128, 64, 32, 256):   # the possible rollout sizes; a record without a checkpoint is harmless
        (w / f'{m}_{prot}_L{L}.ckpt.card.json').write_text(json.dumps(dict(card=card)))


# ------------------------------------------------------------------------------------------------ divergence / failed units
EXIT_DIVERGED = 78


def failed_path(out, k, m):
    return out / f's{k}' / 'pred' / f'{m}_TRAINING_FAILED.json'


def training_failed(mlb, cfg, out, k, m):
    f = failed_path(out, k, m)
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text()).get('build_identity_sha') == mlb.sha_obj(mlb.build_identity(cfg, k, m))
    except (ValueError, KeyError):
        return False


def failed_units(mlb, cfg, out):
    k = cfg['i9_contract_seed']
    return sorted(m for m in mlb.methods(cfg) if training_failed(mlb, cfg, out, k, m))


def mark_diverged(mlb, cfg, out, k, m, p, name, cards):
    """Divergence rule (bjplib/divergence.py) on an mlb candidate: +inf in its cached record and rollout_val score, then
    mlb's own identity marker is refreshed (mlb.finalize_cand) so the frozen cache accepts the marked files."""
    sel = mlb.train_settings(cfg, k)['selection']; nd = mlb.noise_dir(out / f's{k}' / 'pred', m, p)
    rec = json.loads((nd / f'{name}.json').read_text()); lr, it = float(rec['lr']), int(rec['iters'])
    DV.mark(nd, name, sel, cards)
    mlb.finalize_cand(cfg, out, k, m, p, lr, it, mlb.cand_identity(cfg, k, m, p, lr, it))


def cand_paths(mlb, out, k, m, p, name):
    nd = mlb.noise_dir(out / f's{k}' / 'pred', m, p)
    return [nd / f'{name}.pt', nd / f'{name}.json', nd / f'{name}.identity.json'] + sorted(nd.glob(f'{name}.roll_*.json'))


def subsets(mlb, cfg, out):
    """Lock / score by family subsets when units failed (PLAN.md 7.2): one subset per family alias with its non-failed
    seeds; each is a complete mlb configuration (same families entry, exec, settings), so the frozen lock and score run
    unchanged on a subset output folder that holds exactly that subset's predictions."""
    fail = set(failed_units(mlb, cfg, out)); r = []
    for f in sorted(cfg['families']):
        seeds = [int(j) for j in cfg['model_seeds'] if f'{f}_s{j}' not in fail]
        if seeds:
            r.append((f, seeds, out / 'subsets' / f))
    return r


def build_subset(mlb, cfg, out, f, seeds, sub):
    import shutil
    k = cfg['i9_contract_seed']; c = dict(cfg, families={f: cfg['families'][f]}, model_seeds=seeds, lock_note=f"{cfg.get('lock_note', '')} | subset {f} seeds {seeds}")
    c['exec'] = dict(cfg['exec']); M = bjplib.MLB
    sub.mkdir(parents=True, exist_ok=True); (sub / 'cfg.json').write_text(json.dumps(c, indent=1))
    units = [f'{f}_s{j}' for j in seeds]
    for src, dst in ((out / f's{k}' / 'pred', sub / f's{k}' / 'pred'), (out / 'i9' / 'pred', sub / 'i9' / 'pred')):
        for q in sorted(src.rglob('*')):
            rel = q.relative_to(src)
            if q.is_file() and any(rel.parts[0] == f'sel_{u}' or rel.name.startswith(f'net_{u}.') or rel.name.startswith(f'{u}_') for u in units):
                d = dst / rel; d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists():
                    shutil.copy2(q, d)
    return sub / 'cfg.json'


def _arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def ext_dirs(cfg):
    k = str(cfg['i9_contract_seed']); r = lambda p: (Path(p) if Path(p).is_absolute() else (bjplib.MLB / p)).resolve()
    return r(cfg['i5_runs'][k]), r(cfg['i9_run'])


def check_cfg(cfg):
    k = cfg['i9_contract_seed']
    if list(cfg['contract_seeds']) != [k] or set(cfg['i5_runs']) != {str(k)}:
        raise ValueError('a J2 config holds exactly one contract seed: contract_seeds = [i9_contract_seed], i5_runs = {that seed}')
    c5, c9 = ext_dirs(cfg); g = cfg.get('g1') or {}
    meta = json.loads((c5 / 'contract' / 'contract.json').read_text())
    if float(meta['cfg']['J2']) != float(g.get('expect_J2', 0.5)):
        raise ValueError(f"contract J2 = {meta['cfg']['J2']} != g1.expect_J2 = {g.get('expect_J2', 0.5)}")
    ic = json.loads((c9 / 'cfg_effective.json').read_text())
    if (bjplib.PROTO / ic['contract']).resolve() != (c5 / 'contract').resolve():
        raise ValueError('the protocol run was not made on the contract of i5_runs')
    for key in ('selection_override', 'i9_eval_override', 'smoke_allow_external_integrity_failure'):
        if cfg.get(key) and not g.get('smoke'):
            raise ValueError(f'{key} is allowed only with g1.smoke = true (plumbing tests)')
    return c5, c9


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ALLOWED:
        raise SystemExit(f'stage must be one of {ALLOWED}')
    if _arg(argv, '--task') == 'i5' or (argv[0] in ('lock', 'score', 'invalidate') and _arg(argv, '--task') != 'i9'):
        raise SystemExit('the J2 tasks have the protocol task only: use --task i9')
    cfg = json.loads(Path(_arg(argv, '--cfg')).read_text()); out = Path(_arg(argv, '--out')).resolve(); out.mkdir(parents=True, exist_ok=True)
    c5, c9 = ext_dirs(cfg)
    if argv[0] != 'score' and not truthguard.state()['installed']:   # installed BEFORE any task file is read and before mlb is imported
        truthguard.install(bjplib.NEXT, ext_runs=[c5, c9], pred_closed=[c5, c9], log_dir=out, stage=f'j2:{argv[0]}' + (':check' if '--check' in argv else ''))
    check_cfg(cfg)
    if argv[0] in ('select', 'build', 'i9roll') and _arg(argv, '--k') not in (None, str(cfg['i9_contract_seed'])):
        raise SystemExit('--k must be the contract seed of the config')
    bjplib.use_mlb()
    import mlb  # noqa: E402  (frozen)
    check = '--check' in argv; k = cfg['i9_contract_seed']; m = _arg(argv, '--method')
    eff = out / 'cfg_effective.json'
    if not eff.exists():
        return _call(mlb, argv)
    ecfg = json.loads(eff.read_text())
    if argv[0] in ('build', 'i9roll') and m and training_failed(mlb, ecfg, out, k, m):
        print(f'{m}: training failed (recorded, PLAN.md 7.2): nothing to do', flush=True); return 0
    if argv[0] in ('lock', 'score') and failed_units(mlb, ecfg, out):
        rc = 0   # failed units: lock and score by family subsets (each a complete frozen mlb run on its own folder)
        for f, seeds, sub in subsets(mlb, ecfg, out):
            cp = build_subset(mlb, ecfg, out, f, seeds, sub) if not check else sub / 'cfg.json'
            if check and not cp.exists():
                return 3
            r = _call(mlb, [argv[0], '--cfg', str(cp), '--out', str(sub), '--task', 'i9'] + (['--check'] if check else []))
            rc = rc or r
        return rc
    if argv[0] == 'i9roll' and not check:
        fc = foreign_checkpoints(ecfg, out, argv)
        if fc:
            print('checkpoints of another card set aside:', set_aside(out, fc, 'rollout checkpoint written on another card (GPU fault policy)'), flush=True)
        mark_checkpoints(out, argv)
    if argv[0] == 'build' and not check:
        while True:
            try:
                r = _call(mlb, argv)
            except RuntimeError as e:
                if 'no finite rollout_val score' not in str(e):
                    raise
                # Audit r2-A G1-M02: never conclude a unit failure from the exception alone. Every non-finite, not yet
                # marked candidate goes through the two-card rule; the unit fails only when EVERY candidate is marked.
                bad = unit_nonfinite(mlb, ecfg, out, k, m)
                if not bad and all_marked(mlb, ecfg, out, k, m):
                    G = failed_path(out, k, m); G.write_text(json.dumps(dict(method=m, build_identity_sha=mlb.sha_obj(mlb.build_identity(ecfg, k, m)),
                                                                              rule='every candidate of every noise level diverged on 2 distinct cards (PLAN.md 7.2)',
                                                                              error=str(e)), indent=1))
                    print('TRAINING FAILED', m, flush=True); return 0
                if not bad:
                    raise RuntimeError(f'{m}: no finite rollout_val score but no non-finite unmarked candidate found: refusing to conclude') from e
                rc = _two_card_rule(mlb, ecfg, out, k, m, bad, [])
                if rc:
                    return rc
                continue                                          # all reproduced and marked: re-run the selection
            bad = build_nonfinite(mlb, ecfg, out, k, m)
            if not bad:
                return r
            pred = out / f's{k}' / 'pred'; netf = [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json']
            rc = _two_card_rule(mlb, ecfg, out, k, m, bad, netf)
            if rc:
                return rc
            set_aside(out, netf, f'build {m}: re-selection after marking diverged candidates')
    r = _call(mlb, argv)
    if argv[0] == 'select' and not check:
        nf = nonfinite_outputs(ecfg, out, argv)
        if nf:
            lr, it, p = _arg(argv, '--cand').split(','); name = f'cand_lr{float(lr):g}_it{int(it)}'
            rec = json.loads((mlb.noise_dir(out / f's{k}' / 'pred', m, float(p)) / f'{name}.json').read_text())
            cards = DV.register(out, m, float(p), name, dict(val_nll=str(rec.get('val_nll')), train_loss_last100=str(rec.get('train_loss_last100'))))
            if DV.reproduced(cards):
                mark_diverged(mlb, ecfg, out, k, m, float(p), name, cards)
                print(f'DIVERGED candidate {m} {p} {name} on cards {cards}: scored +inf', file=sys.stderr, flush=True); return EXIT_DIVERGED
            moved = set_aside(out, nf[0], nf[1]); print(f'NONFINITE {nf[1]}; set aside {moved}', file=sys.stderr, flush=True); return EXIT_NONFINITE
    if argv[0] == 'i9roll' and not check:
        nf = nonfinite_outputs(ecfg, out, argv)
        if nf:
            moved = set_aside(out, nf[0], nf[1]); print(f'NONFINITE {nf[1]}; set aside {moved}', file=sys.stderr, flush=True); return EXIT_NONFINITE
    return r


def _call(mlb, argv):
    """mlb.main returns None on success and calls sys.exit for --check / OOM: return its exit code instead."""
    try:
        r = mlb.main(argv)
    except SystemExit as e:
        return int(e.code or 0)
    return 0 if r is None else r


def _two_card_rule(mlb, cfg, out, k, m, bad, extra):
    """Register every non-finite candidate on this card. If any is not yet reproduced on a second card: set aside those
    candidates (and `extra`, e.g. the net built from them) and return 77 (retry elsewhere). Else mark all +inf, return 0."""
    cards_of = {(p, name): DV.register(out, m, p, name, vals) for p, name, vals in bad}
    fresh = [(p, name) for (p, name), cards in cards_of.items() if not DV.reproduced(cards)]
    if fresh:
        moved = set_aside(out, list(extra) + [q for p2, n2 in fresh for q in cand_paths(mlb, out, k, m, p2, n2)], f'build {m}: non-finite {fresh} (first card)')
        print(f'NONFINITE build {m}; set aside {moved}', file=sys.stderr, flush=True); return EXIT_NONFINITE
    for (p, name), cards in cards_of.items():   # all reproduced: genuine divergences, marked +inf
        mark_diverged(mlb, cfg, out, k, m, p, name, cards)
    return 0


def _unit_candidates(mlb, cfg, out, k, m):
    """[(noise, name, record, rollout_val score or None)] of every cached candidate of the unit (all noise levels)."""
    pred = out / f's{k}' / 'pred'; r = []
    for p in [float(x) for x in cfg['noise_grid']]:
        nd = mlb.noise_dir(pred, m, p)
        for js in sorted(nd.glob('cand_*.json')) if nd.exists() else []:
            if '.roll_' in js.name or js.name.endswith('.identity.json'):
                continue
            rec = json.loads(js.read_text()); rf = sorted(nd.glob(f'{js.stem}.roll_*.json'))
            score = json.loads(rf[0].read_text()).get('score') if rf else None
            r.append((p, js.stem, rec, score))
    return r


def unit_nonfinite(mlb, cfg, out, k, m):
    """Non-finite, not yet marked candidates of the unit, read from the candidate cache (records and rollout_val scores)."""
    return [(p, n, dict(val_nll=str(rec.get('val_nll')), rollout_val=str(sc))) for p, n, rec, sc in _unit_candidates(mlb, cfg, out, k, m)
            if not DV.is_marked(rec) and not (_finite(rec.get('val_nll')) and (sc is None or _finite(sc)))]


def all_marked(mlb, cfg, out, k, m):
    c = _unit_candidates(mlb, cfg, out, k, m)
    return bool(c) and all(DV.is_marked(rec) for _, _, rec, _ in c)


def build_nonfinite(mlb, cfg, out, k, m):
    """Non-finite, not yet marked candidates in the selection record of a finished build: [(noise, name, values)]."""
    sj = out / f's{k}' / 'pred' / f'{m}_selection.json'
    if not sj.exists():
        return []
    sel = json.loads(sj.read_text()); bad = []
    for pn, v in sel['per_noise'].items():
        nd = mlb.noise_dir(out / f's{k}' / 'pred', m, float(pn))
        for c in v['candidates']:
            rec = json.loads((nd / f"{c['name']}.json").read_text()) if (nd / f"{c['name']}.json").exists() else {}
            rv = (v.get('rollout_val') or {}).get(c['name'], {})
            if not DV.is_marked(rec) and not (_finite(c.get('val_nll')) and _finite(rv.get('score', 0.))):
                bad.append((float(pn), c['name'], dict(val_nll=str(c.get('val_nll')), rollout_val=str(rv.get('score')))))
    return bad


if __name__ == '__main__':
    sys.exit(main())
