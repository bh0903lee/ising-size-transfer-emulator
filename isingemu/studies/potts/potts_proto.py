"""Potts replication of the driven-protocol study (periodic temperature drive, loop area at L = 128) - mirror of proto.py.

Usage:  python potts_proto.py <stage> --cfg CFG --out OUT [--only NAME ...]
  stages: precal | classical | kernels | lock | truth | score | all  (precal is a separate, pre-freeze step)
          python potts_proto.py finalize_cfg --cfg DRAFT --out PRECAL_OUT --eq-out EQ_OUT --write CFG_MAIN

  precal     PRE-FREEZE window calibration on MICROSCOPIC runs only, as a FINITE pre-registered schedule:
             candidates cfg precal.schedule (n_periods 24 -> 36 -> 48, window [n // 3, n)), tried in that order, at most
             len(schedule) tries; try i uses n_rep independent runs per chain count with RNG 'precal|t<i>|n<n>|r<r>|ch<c>'
             (no reuse across tries). A try is ACCEPTED iff every run at accept_chains passes the unchanged
             proto.periodic_test on the fixed window. After acceptance, verify_reps NEW runs (RNG 'precal_verify|...')
             give the reported pass rate - the acceptance sample is a selection statistic and never reported as an
             independent pass rate. If no candidate is accepted: final failure -> the periodic primary is NOT_AVAILABLE
             (precal_failed), no protocol production runs, no further tries. Every raw run is stored with a sidecar;
             precal_decision.json (exclusive create) binds schedule, precal cfg, code, raw hashes and the list of files
             opened during the procedure (audit hook; must contain no method output).
  finalize_cfg  writes the main protocol config from the draft + a VERIFIED precal decision (n_periods / window_start,
             decision sha) + the EQ task's VERIFIED selected-net hashes (net_sha256, mandatory). derived_from binds the
             draft (hash), the generation code (hash), the precal decision (hash), the net hashes and the EQ selection
             manifests (hashes); verify_precal_binding re-derives the config from them and compares it field by field
  classical  relax (tier A): EqCurve(GP-FSS on the contract, window 0.25) + tau collapse (proto.fit_tau) + quasi-static
             coarse energy; fss_t (tier B, MORE information): microscopic runs of the same protocol at the contract sizes,
             per-time power-law FSS (proto.fss_t_predict). Both unchanged driven-protocol code on Potts series.
  kernels    the eq-task's rollout_val-selected checkpoints, verified against their selection manifest AND the registered
             net_sha256; one resumable job per (method, protocol, L) with a sidecar of the values actually used
             (stage_kernels takes explicit protocol / size selections; the job writes only its output).
             May start as soon as the EQ selection is final (it does not wait for the EQ L128 rollouts).
  lock       requires the PARENT EQ lock (preflight-verified, nets in its locked set with the registered hashes), verifies
             every sidecar, locks pred/** + code + config + EQ LOCK.json + nets + the EQ contract artifact file set
  truth      after the lock; truth + independent pilot run ('pilot|<lock>') per periodic protocol, resumable jobs
             (--lock-digest HEX: HEX instead of the LOCK.json digest, no preflight)
  score      proto.errors and proto.cycles_report unchanged (pilot / prespecified window, equivalence tests for truth and
             every method, signed paired primary statistic |rel_emu| - |rel_fss_t|, distribution over model seeds);
             SCORE_BINDING.json
Relative paths in a config (eq_run, precal_decision.path, derived_from.draft) are below potts_eq.BASE ($POTTS_BASE or
--base; default <data root>/potts).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('potts')
HERE = Path(__file__).resolve().parent
from pottslib import H2H, H2HLIB  # noqa: E402,F401
from pottslib import guard as G_  # noqa: E402
from pottslib import protoreuse as PR  # noqa: E402
from pottslib.contract import Contract, contract_id  # noqa: E402
from pottslib.guard import ProvenanceError  # noqa: E402
from pottslib.rollout import run_protocol  # noqa: E402
from pottslib.sim import DEV  # noqa: E402
from h2hlib import fssw, lock  # noqa: E402
from h2hlib.eqcurve import EqCurve  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402
import h2h  # noqa: E402
import potts_eq as EQ  # noqa: E402

PROTO_PY = isingemu.path('studies/driven_protocols/proto.py')
CODE = [Path(__file__).resolve()] + EQ.CODE
PRECAL_CODE = [Path(__file__).resolve(), HERE / 'pottslib' / 'rollout.py', HERE / 'pottslib' / 'sim.py', HERE / 'pottslib' / 'protoreuse.py',
               HERE / 'pottslib' / 'guard.py', PROTO_PY]
SCORER_CODE = [Path(__file__).resolve(), HERE / 'decide.py', HERE / 'pottslib' / 'protoreuse.py', PROTO_PY,
               H2HLIB / 'score.py', H2HLIB / 'lock.py']
EQ_TASK_LEDGER = EQ.TASK_LEDGER
NOT_AVAILABLE_PRECAL = 'NOT_AVAILABLE_precal_failed'
_HEX = re.compile(r'^[0-9a-f]{64}$')


def _f(x):
    try:
        x = float(x); return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def eq_out(cfg):
    return (EQ.BASE / cfg['eq_run']).resolve()


def contract_of(cfg):
    return Contract(eq_out(cfg) / 'contract')


def sizes_of(p, ev):
    return list(p.get('sizes', ev['sizes']))


def burn_of(p, ev):
    return int(p.get('burn', ev['burn']))


# ------------------------------------------------------------------------------------------------ config checks
def check_cfg(cfg, stage):
    """Mandatory provenance for every production stage."""
    if stage == 'precal':
        precal_schedule(cfg); return
    if cfg.get('periodic_primary_status') == NOT_AVAILABLE_PRECAL:
        raise RuntimeError(f'{stage}: the periodic window calibration failed (final failure rule): no protocol production runs')
    ns = cfg.get('net_sha256')
    if not isinstance(ns, dict) or any(not isinstance(ns.get(s), str) or not _HEX.match(ns.get(s, '')) for s in cfg['kernels'].values()):
        raise ProvenanceError('net_sha256 must register the 64-hex hash of every kernel source (from the EQ selection manifests)')
    if not cfg.get('smoke'):
        verify_precal_binding(cfg)


# ------------------------------------------------------------------------------------------------ precal
def precal_schedule(cfg):
    pc = cfg['precal']; sch = pc.get('schedule')
    if not sch or any(int(n) != n for n in sch) or list(sch) != sorted(set(sch)):
        raise ValueError('precal.schedule must be a strictly increasing list of n_periods (fixed before any result)')
    if int(pc.get('max_tries', len(sch))) != len(sch):
        raise ValueError('precal.max_tries must equal len(precal.schedule)')
    if pc.get('accept_chains') not in pc['chains']:
        raise ValueError('precal.accept_chains must be one of precal.chains')
    if pc.get('window_rule', 'n//3') != 'n//3':
        raise ValueError('only the fixed window rule n//3 is registered')
    return [int(n) for n in sch]


def precal_protocol(p, n):
    return dict(p, n_periods=int(n), window_start=int(n) // 3)


def _precal_ident(cfg, p, L, ch, label):
    return dict(schema='potts_precal_run_v1', protocol=p, L=int(L), chains=int(ch), burn=burn_of(p, cfg['eval']), rng=['protocol', label, p['name'], int(L)],
                code=G_.code_sha([HERE / 'pottslib' / f for f in ('rollout.py', 'sim.py', 'guard.py')]), device=DEV, torch=torch.__version__)


def _precal_run(cfg, out, p, L, ch, label, run):
    """One microscopic precal run (resumable, sidecar). Returns the series dict."""
    raw = out / 'precal_raw' / f"{p['name']}_{label.replace('|', '_')}_L{L}.npz"; ident = _precal_ident(cfg, p, L, ch, label); wk = out / 'work'
    if G_.ensure_or_invalidate(raw, ident, wk):
        return dict(np.load(raw)), raw
    ck = G_.Ckpt(wk / 'ckpt' / (raw.name + '.ckpt'), ident, wk, 900., None, f'precal:{label}')
    q = run('truth', None, L, p, ch, burn_of(p, cfg['eval']), label, ckpt=ck, job=f'precal:{label}')
    G_.write_output(raw, {k: np.asarray(v) for k, v in q.items()}, ident, job=f'precal:{label}'); ck.done()
    return q, raw


def _precal_eval(q, p, pcfg, r, test):
    n = p['n_periods']; W = list(range(p['window_start'], n))
    fixed = test(q['t'], q['T'], q['m'], q['ec'], p, W, pcfg, np.random.RandomState(r))
    suf = None
    for s0 in range(0, n - pcfg.get('min_cycles', 3) + 1):
        if test(q['t'], q['T'], q['m'], q['ec'], p, list(range(s0, n)), pcfg, np.random.RandomState(r))['passed']:
            suf = s0; break
    A = PR.cycle_areas(q['t'], q['T'], (q['m'] ** 2).mean(1), p)
    cm = [float((q['m'][PR.proto.cycle_of(q['t'], p) == c] ** 2).mean()) for c in range(n)]
    return dict(fixed_window_start=p['window_start'], fixed_passed=bool(fixed['passed']),
                failing_checks=[k for k, v in fixed.get('checks', {}).items() if not v], earliest_suffix_start=suf,
                cycle_mean_m2=cm, cycle_area_m=np.asarray(A).tolist())


def stage_precal(cfg, out, run=None, test=None):
    """Finite schedule state machine (module docstring). run / test are injectable for the deterministic tests only."""
    run = run or run_protocol; test = test or PR.periodic_test
    sch = precal_schedule(cfg); pc = cfg['precal']; pcfg = cfg['periodic']; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    dec_path = out / 'precal_decision.json'; tries = []; accepted = None; raw_sha = {}
    eqo = [eq_out(cfg)] if cfg.get('eq_run') else []
    forbidden = [p for p in EQ.BASE.glob('*/pred')] + [e / 'pred' for e in eqo]
    with G_.AccessLog([EQ.BASE, HERE, HERE.parent] + eqo) as acc:
        for i, n in enumerate(sch):
            res = {}
            for p0 in cfg['protocols']:
                if p0['kind'] != 'periodic':
                    continue
                p = precal_protocol(p0, n)
                for L in pc['sizes']:
                    for ch in pc['chains']:
                        rows = []
                        for r in range(pc['n_rep']):
                            label = f'precal|t{i}|n{n}|r{r}|ch{ch}'; t0 = time.time()
                            q, raw = _precal_run(cfg, out, p, L, ch, label, run); raw_sha[raw.name] = G_.sha256(raw)
                            rows.append(dict(rep=r, label=label, **_precal_eval(q, p, pcfg, r, test), time_s=time.time() - t0))
                            print('precal', p['name'], 'try', i, 'n', n, L, ch, r, rows[-1]['fixed_passed'], flush=True)
                        res[f"{p['name']}_L{L}_ch{ch}"] = dict(rows=rows, fixed_pass_rate=float(np.mean([x['fixed_passed'] for x in rows])),
                                                                 suffix_found_rate=float(np.mean([x['earliest_suffix_start'] is not None for x in rows])))
            ok = all(all(x['fixed_passed'] for x in v['rows']) for k, v in res.items() if k.endswith(f"_ch{pc['accept_chains']}"))
            tries.append(dict(try_index=i, n_periods=n, window_start=n // 3, accepted=bool(ok), results=res))
            if ok:
                accepted = dict(try_index=i, n_periods=n, window_start=n // 3); break
        verification = None
        if accepted is not None and pc.get('verify_reps', 0):
            vres = {}
            for p0 in cfg['protocols']:
                if p0['kind'] != 'periodic':
                    continue
                p = precal_protocol(p0, accepted['n_periods'])
                for L in pc['sizes']:
                    rows = []
                    for r in range(pc['verify_reps']):
                        label = f"precal_verify|n{accepted['n_periods']}|r{r}|ch{pc['accept_chains']}"
                        q, raw = _precal_run(cfg, out, p, L, pc['accept_chains'], label, run); raw_sha[raw.name] = G_.sha256(raw)
                        rows.append(dict(rep=r, label=label, **_precal_eval(q, p, pcfg, 1000 + r, test)))
                    vres[f"{p['name']}_L{L}_ch{pc['accept_chains']}"] = dict(rows=rows, pass_rate=float(np.mean([x['fixed_passed'] for x in rows])),
                                                                          n=len(rows))
            verification = dict(results=vres, note='independent runs AFTER acceptance; this (not the acceptance sample) is the reported pass rate; '
                                                   'it does not change the decision')
    files = acc.files
    G_.assert_no_method_outputs(files, forbidden)
    dec = dict(schema='potts_precal_decision_v1', status='accepted' if accepted else 'failed', accepted=accepted,
               final_failure_rule=pc.get('final_failure', 'periodic primary NOT_AVAILABLE; no protocol production runs; no further tries'),
               schedule=sch, max_tries=len(sch), tries=tries, verification=verification, precal_cfg=pc, periodic_cfg=pcfg,
               protocols=[p for p in cfg['protocols'] if p['kind'] == 'periodic'], schedule_sha256=G_.sha_obj(dict(schedule=sch, precal=pc)),
               code=G_.code_sha(PRECAL_CODE), raw=raw_sha, files_opened=files, method_outputs_opened=[], device=DEV, utc=G_.utc())
    if G_.quarantine_unreadable_json(dec_path, out / 'work', 'precal decision') is not None:   # truncated by a crash
        print('precal: unreadable precal_decision.json quarantined (work/invalidated); recomputed from the raw runs', flush=True)
    if dec_path.exists():
        old = json.loads(dec_path.read_text())
        if {k: old.get(k) for k in ('status', 'accepted', 'raw', 'schedule_sha256')} != {k: dec[k] for k in ('status', 'accepted', 'raw', 'schedule_sha256')}:
            raise RuntimeError('precal: recomputed decision differs from the recorded precal_decision.json (refusing)')
        print('precal: recorded decision reproduced', flush=True); return old
    G_.exclusive_write_json(dec_path, dec)                                                   # create-once + crash-safe
    md = ['# Potts periodic-window pre-freeze calibration (microscopic runs only)', '', f"status: **{dec['status']}** {accepted}", '',
          '| try | n_periods | protocol / L / chains | fixed-window pass (acceptance sample) | earliest suffix found |', '|---|---:|---|---:|---:|']
    for t in tries:
        md += [f"| {t['try_index']} | {t['n_periods']} | {k} | {v['fixed_pass_rate']:.2f} ({len(v['rows'])}) | {v['suffix_found_rate']:.2f} |" for k, v in t['results'].items()]
    if verification:
        md += ['', 'Independent verification (reported pass rate): ' + ', '.join(f"{k} {v['pass_rate']:.2f} ({v['n']})" for k, v in verification['results'].items())]
    G_.atomic_write_text(out / 'precal.md', '\n'.join(md) + '\n'); print('\n'.join(md)); return dec


def verify_precal_decision(path, draft):
    """Fail-closed check of a precal decision against a (draft) protocol config: exists, parses, same schedule / precal /
    periodic cfg / protocols, raw files present with the recorded hashes, code unchanged. Returns the decision."""
    path = Path(path)
    if not path.exists():
        raise ProvenanceError(f'precal decision missing: {path}')
    try:
        dec = json.loads(path.read_text())
    except ValueError as e:
        raise ProvenanceError(f'precal decision unreadable: {e}') from e
    bad = []
    sch = precal_schedule(draft)
    if dec.get('schedule') != sch or dec.get('precal_cfg') != draft['precal'] or dec.get('periodic_cfg') != draft['periodic']:
        bad.append('schedule / precal / periodic cfg differs from the config')
    base = [{k: v for k, v in p.items() if k not in ('n_periods', 'window_start')} for p in draft['protocols'] if p['kind'] == 'periodic']
    if [{k: v for k, v in p.items() if k not in ('n_periods', 'window_start')} for p in dec.get('protocols', [])] != base:
        bad.append('periodic protocols differ from the config')
    if EQ.CHECK_CODE and dec.get('code') != G_.code_sha(PRECAL_CODE):
        bad.append('precal code changed since the decision')
    for n, h in (dec.get('raw') or {}).items():
        f = path.parent / 'precal_raw' / n
        if not f.exists() or G_.sha256(f) != h:
            bad.append(f'raw file {n} missing or changed')
    if dec.get('status') not in ('accepted', 'failed') or (dec['status'] == 'accepted') != (dec.get('accepted') is not None):
        bad.append('inconsistent status')
    if dec.get('method_outputs_opened'):
        bad.append('method outputs were opened during precal')
    if bad:
        raise ProvenanceError('precal decision rejected: ' + '; '.join(bad))
    return dec


GEN_CODE = [Path(__file__).resolve()]


def _generate(draft, dec, dec_rel, dec_sha, net_sha):
    """Pure generation of the main protocol config from the draft + precal decision + selected-net hashes (no time, no
    paths other than the given relative decision path): finalize_cfg writes it, verify_precal_binding re-derives it."""
    cfg = json.loads(json.dumps(draft))
    if dec['status'] == 'accepted':
        for p in cfg['protocols']:
            if p['kind'] == 'periodic':
                p['n_periods'] = dec['accepted']['n_periods']; p['window_start'] = dec['accepted']['window_start']
    else:
        cfg['periodic_primary_status'] = NOT_AVAILABLE_PRECAL
    cfg['net_sha256'] = {src: net_sha[src] for src in cfg['kernels'].values()}
    cfg['precal_decision'] = dict(path=dec_rel, sha256=dec_sha)
    cfg.pop('placeholder', None); cfg.pop('derived_from', None)
    return cfg


def verify_precal_binding(cfg):
    """Non-smoke protocol configs: the precal decision file (path + hash) verifies against the
    config, AND the config is exactly the generation of {draft file (hash), generation code (hash), precal decision
    (hash), selected-net hashes (+ their EQ selection manifests' hashes)}: re-derived here and compared field by field."""
    b = cfg.get('precal_decision')
    if not b or 'path' not in b or 'sha256' not in b:
        raise ProvenanceError('main protocol config must carry precal_decision {path, sha256} (generated by finalize_cfg)')
    path = (EQ.BASE / b['path']).resolve()
    if not path.exists() or G_.sha256(path) != b['sha256']:
        raise ProvenanceError('precal decision file missing or changed since the config was generated')
    dec = verify_precal_decision(path, cfg)
    df = cfg.get('derived_from') or {}; bad = []
    for k in ('draft', 'draft_sha256', 'generation_code_sha256', 'precal_decision_sha256', 'net_sha256', 'eq_net_manifest_sha256'):
        if k not in df:
            bad.append(f'derived_from.{k} missing')
    if not bad:
        dp = (EQ.BASE / df['draft']).resolve()
        if not dp.exists() or G_.sha256(dp) != df['draft_sha256']:
            bad.append('draft file missing or changed since generation')
        if EQ.CHECK_CODE and df['generation_code_sha256'] != G_.code_sha(GEN_CODE):
            bad.append('generation code changed since the config was generated (regenerate)')
        if df['precal_decision_sha256'] != b['sha256']:
            bad.append('derived_from precal decision hash differs from precal_decision.sha256')
        if df['net_sha256'] != cfg.get('net_sha256'):
            bad.append('derived_from net hashes differ from net_sha256')
        if not bad:
            regen = _generate(json.loads(dp.read_text()), dec, b['path'], b['sha256'], df['net_sha256'])
            mine = {k: v for k, v in cfg.items() if k != 'derived_from'}
            diff = sorted(k for k in set(regen) | set(mine) if G_.canon(regen.get(k)) != G_.canon(mine.get(k)))
            if diff:
                bad.append(f'config differs from its generation from draft + decision + net hashes: {diff}')
        em = df.get('eq_net_manifest_sha256')                                                # one entry per selected net
        if not isinstance(em, dict) or set(em) != set(cfg.get('net_sha256') or {}) or not em:
            bad.append('derived_from.eq_net_manifest_sha256 must hold exactly one EQ selection manifest hash per selected method')
        else:
            eqo = (EQ.BASE / cfg['eq_run']).resolve() if cfg.get('eq_run') else None
            for src, h in em.items():
                m = eqo / 'pred' / f'net_{src}.manifest.json' if eqo is not None else None
                if m is None or not m.exists() or G_.sha256(m) != h:
                    bad.append(f'EQ selection manifest of {src} missing or changed since generation')
    if bad:
        raise ProvenanceError('protocol config generation binding rejected: ' + '; '.join(bad))
    if dec['status'] == 'failed':
        if cfg.get('periodic_primary_status') != NOT_AVAILABLE_PRECAL:
            raise ProvenanceError('precal failed but the config does not mark the periodic primary NOT_AVAILABLE')
        return dec
    a = dec['accepted']
    for p in cfg['protocols']:
        if p['kind'] == 'periodic' and (p['n_periods'] != a['n_periods'] or p['window_start'] != a['window_start']):
            raise ProvenanceError(f"protocol {p['name']}: n_periods/window_start {p['n_periods']}/{p['window_start']} != precal decision "
                                  f"{a['n_periods']}/{a['window_start']}")
    return dec


def finalize_cfg(draft_path, precal_out, eqout, dest):
    draft = json.loads(Path(draft_path).read_text()); dpath = Path(precal_out).resolve() / 'precal_decision.json'
    dec = verify_precal_decision(dpath, draft)
    eqout = Path(eqout).resolve(); ecfg = json.loads((eqout / 'cfg_effective.json').read_text())
    net_sha = {src: EQ.verify_net(ecfg, eqout, src)['net_sha256'] for src in draft['kernels'].values()}
    if os.path.relpath(eqout, EQ.BASE) != draft['eq_run']:
        raise ProvenanceError(f"eq_run {draft['eq_run']} is not the verified EQ output {eqout}")
    rel = os.path.relpath(dpath, EQ.BASE); dsha = G_.sha256(dpath)
    cfg = _generate(draft, dec, rel, dsha, net_sha)
    cfg['derived_from'] = dict(draft=os.path.relpath(Path(draft_path).resolve(), EQ.BASE), draft_sha256=G_.sha256(draft_path),
                               generation_code_sha256=G_.code_sha(GEN_CODE), precal_decision_sha256=dsha, net_sha256=net_sha,
                               eq_net_manifest_sha256={src: G_.sha256(eqout / 'pred' / f'net_{src}.manifest.json') for src in net_sha},
                               utc=G_.utc())
    G_.atomic_write_text(dest, json.dumps(cfg, indent=1)); verify_precal_binding(json.loads(Path(dest).read_text()))
    print('wrote', dest, cfg['net_sha256'], dec['status'], flush=True); return cfg


# ------------------------------------------------------------------------------------------------ classical
def stage_classical(cfg, out):
    EQ.refuse_after_lock(out, 'classical'); check_cfg(cfg, 'classical')
    C = contract_of(cfg); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); ev = cfg['eval']; t0 = time.time()
    win = cfg.get('gpfss_relative_window', .25)
    tsm, gate = h2h.gpfss_input(C, pred / 'gpfss_input' / 'tsm_protocol.npz', win)
    Tall = np.concatenate([PR.schedule(p)[0] for p in cfg['protocols']]); allL = sorted({L for p in cfg['protocols'] for L in sizes_of(p, ev)})
    Ls, Ts, _ = fssw.scan_pairs(allL, Tall.min() - .01, Tall.max() + .01, cfg.get('gpfss_scan_points', 161))
    res = fssw.run_gpfss(tsm, Ls, Ts, pred / 'gpfss.json', method=cfg.get('gpfss_method', 'all'), max_size=max(allL), relative_window=win)
    tab = fssw.table(res); par = res['model']['parameters']
    tau, tinfo = PR.fit_tau(C, par['Tc'], par['nu']); eceq = C.ec_eq_fn()
    info = dict(gpfss=par, relative_window=win, **gate, tau_fit=tinfo, contract_id=contract_id(C.dir), gpfss_s=time.time() - t0)
    eqcs = {L: EqCurve(C, tab, L) for L in allL}
    for L in allL:
        info[f'support_L{L}'] = [eqcs[L].T_lo, eqcs[L].T_hi]
    for p in cfg['protocols']:
        for L in sizes_of(p, ev):
            r = PR.relax_predict(p, L, eqcs[L], tau, eceq); info[f"relax_fallback_{p['name']}_L{L}"] = r.pop('fallback_fraction')
            G_.atomic_savez(pred / f"relax_{p['name']}_L{L}.npz", **r)
    t1 = time.time()
    for p in cfg['protocols']:
        small = {}
        for Ls_ in C.sizes:
            small[Ls_] = run_protocol('truth', None, Ls_, p, cfg['tierB']['chains'], burn_of(p, ev), 'tierB_small')
            G_.atomic_savez(pred / f"small_{p['name']}_L{Ls_}.npz", **small[Ls_])
        for L in sizes_of(p, ev):
            s0 = small[C.sizes[0]]
            G_.atomic_savez(pred / f"fss_t_{p['name']}_L{L}.npz", t=s0['t'], T=s0['T'], **PR.fss_t_predict(small, L))
    info['tierB_s'] = time.time() - t1
    G_.atomic_write_json(pred / 'classical_info.json', info); print('classical ok', json.dumps(info, default=float)[:600], flush=True)


# ------------------------------------------------------------------------------------------------ kernels
def proto_identity(cfg, name, src, man, p, L):
    ev = cfg['eval']
    return dict(schema='potts_proto_rollout_v1', method=name, source=src, net_sha256=man['net_sha256'],
                net_manifest_sha256=G_.sha256(eq_out(cfg) / 'pred' / f'net_{src}.manifest.json'), contract_id=man['contract_id'],
                protocol=p, L=int(L), chains=ev['chains'], burn=burn_of(p, ev), rng=['protocol', name, p['name'], int(L)],
                code=G_.code_sha(EQ.ROLL_CODE + [HERE / 'pottslib' / 'protoreuse.py']), device=DEV, torch=torch.__version__, compile=False)


def _eq_cfg(cfg):
    return json.loads((eq_out(cfg) / 'cfg_effective.json').read_text())


def stage_kernels(cfg, out, only=None, protocols=None, sizes=None, ckpt_every_s=900., ckpt_every_steps=None):
    """Protocol rollouts. only / protocols / sizes select kernel names / protocol names / L (one runner job
    = one (kernel, protocol, L) = one output file pred/<k>_<p>_L<L>.npz + its sidecar + its checkpoint; nothing else is
    written here - the per-kernel info file is written once by the lock stage from the verified sidecars)."""
    EQ.refuse_after_lock(out, 'kernels'); check_cfg(cfg, 'kernels')
    eqo = eq_out(cfg); ecfg = _eq_cfg(cfg); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); ev = cfg['eval']; wk = EQ.work(out)
    pn = None if protocols is None else {str(x) for x in protocols}; Ls = None if sizes is None else {int(x) for x in sizes}
    if pn is not None and not pn <= {p['name'] for p in cfg['protocols']}:
        raise ValueError(f'unknown protocols {sorted(pn - {p["name"] for p in cfg["protocols"]})}')
    for name, src in cfg['kernels'].items():
        if only and name not in only:
            continue
        todo = [(p, L) for p in cfg['protocols'] if pn is None or p['name'] in pn for L in sizes_of(p, ev) if Ls is None or int(L) in Ls]
        if not todo:
            continue
        net, man = EQ.load_net(ecfg, eqo, src, expected_sha=cfg['net_sha256'][src])
        if man['contract_id'] != contract_id(eqo / 'contract'):
            raise ProvenanceError(f'{src}: not selected on the contract of the protocol task')
        for p, L in todo:
            f = pred / f"{name}_{p['name']}_L{L}.npz"; ident = proto_identity(cfg, name, src, man, p, L); job = f"proto:{name}:{p['name']}:L{L}"
            if G_.ensure_or_invalidate(f, ident, wk):
                print(job, 'complete (sidecar verified), skipped', flush=True); continue
            ck = G_.Ckpt(wk / 'ckpt' / (f.name + '.ckpt'), ident, wk, ckpt_every_s, ckpt_every_steps, job); t0 = time.time()
            r = run_protocol('emu', net, L, p, ev['chains'], burn_of(p, ev), name, ckpt=ck, job=job)
            G_.write_output(f, {k: np.asarray(v) for k, v in r.items()}, ident, extra=dict(wall_s=time.time() - t0, checkpoint_saves=ck.saves), job=job)
            ck.done(); print(job, f'{time.time() - t0:.0f}s', flush=True)


def write_kernel_info(cfg, out):
    """pred/<k>_info.json (locked): static provenance + per-(protocol, L) rollout wall time read from the verified sidecars.
    Called by stage_lock only (single writer), before the lock."""
    EQ.refuse_after_lock(out, 'kernel info'); eqo = eq_out(cfg); ecfg = _eq_cfg(cfg); ev = cfg['eval']
    for name, src in cfg['kernels'].items():
        man = EQ.verify_net(ecfg, eqo, src, expected_sha=cfg['net_sha256'][src])
        info = dict(source=src, net_sha256=man['net_sha256'], contract_id=man['contract_id'], headline=True,
                    sees='eq-task contract frames (equilibrium + quench fraction); never a temperature protocol')
        for p in cfg['protocols']:
            for L in sizes_of(p, ev):
                sc = G_.sidecar_of(out / 'pred' / f"{name}_{p['name']}_L{L}.npz")
                info[f"roll_s_{p['name']}_L{L}"] = json.loads(sc.read_text()).get('wall_s') if sc.exists() else None
        G_.atomic_write_json(out / 'pred' / f'{name}_info.json', info)


def expected_predictions(cfg):
    r = ['pred/classical_info.json', 'pred/gpfss.json'] + [f'pred/{n}_info.json' for n in cfg['kernels']]
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            r += [f"pred/{n}_{p['name']}_L{L}.npz" for n in list(cfg['kernels']) + ['relax', 'fss_t']]
            r += [f"pred/{n}_{p['name']}_L{L}.npz.sidecar.json" for n in cfg['kernels']]
    return r


def verify_parent(cfg):
    """The parent EQ lock must exist and pass preflight; the registered nets must be in ITS locked set."""
    eqo = eq_out(cfg); el = eqo / 'LOCK.json'
    if not el.exists():
        raise ProvenanceError('protocol lock requires the parent EQ LOCK.json')
    lock.preflight(el, eqo, EQ.CHECK_CODE); rec = json.loads(el.read_text()); bad = []
    for src in cfg['kernels'].values():
        h = rec['predictions'].get(f'pred/net_{src}.pt')
        if h != cfg['net_sha256'][src]:
            bad.append(f'{src}: EQ-locked net hash {str(h)[:12]} != registered {cfg["net_sha256"][src][:12]}')
        if f'pred/net_{src}.manifest.json' not in rec['predictions']:
            bad.append(f'{src}: selection manifest not in the EQ locked set')
    if bad:
        raise ProvenanceError('; '.join(bad))
    return lock.current_sha(el)


def verify_predictions(cfg, out):
    eqo = eq_out(cfg); ecfg = _eq_cfg(cfg); bad = []
    stray = [str(p) for p in (out / 'pred').rglob('*') if p.name.startswith('.') or p.name.endswith(('.tmp', '.ckpt'))]
    if stray:
        bad.append(f'temporary files under pred/: {stray[:3]}')
    if json.loads((out / 'pred' / 'classical_info.json').read_text()).get('contract_id') != contract_id(eqo / 'contract'):
        bad.append('classical predictions were made on a different contract')
    for name, src in cfg['kernels'].items():
        try:
            man = EQ.verify_net(ecfg, eqo, src, expected_sha=cfg['net_sha256'][src])
        except ProvenanceError as e:
            bad.append(str(e)); continue
        for p in cfg['protocols']:
            for L in sizes_of(p, cfg['eval']):
                ok, why = G_.check_output(out / 'pred' / f"{name}_{p['name']}_L{L}.npz", proto_identity(cfg, name, src, man, p, L))
                if not ok:
                    bad.append(f"{name}_{p['name']}_L{L}: {why}")
    if bad:
        raise ProvenanceError('refusing to lock: ' + ' | '.join(bad))


def stage_lock(cfg, out, cfg_path):
    if EQ.prepare_lock(out, 'protocol lock'):
        print('LOCK verified (already locked)', flush=True); return
    check_cfg(cfg, 'lock'); esha = verify_parent(cfg); verify_predictions(cfg, out); eqo = eq_out(cfg)
    write_kernel_info(cfg, out)
    code = [str(p) for p in CODE] + [str(eqo / 'contract' / 'contract.json'), str(eqo / 'LOCK.json')]
    code += [str(eqo / 'pred' / f'net_{s}{x}') for s in cfg['kernels'].values() for x in ('.pt', '.manifest.json')]
    G_.check_fence('protocol lock')
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], code, cfg_path, ['truth/**'], note=cfg.get('lock_note', '') + f' | parent EQ lock {esha}',
                         task_ledger=EQ_TASK_LEDGER(), artifact_dirs=[eqo / 'contract'], required=expected_predictions(cfg))
    G_.maybe_fault('after_lock', 'proto')
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files; parent EQ lock', esha[:16], flush=True)


def expected_truth(cfg):
    r = []
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            r.append(f"truth/truth_{p['name']}_L{L}.npz")
            if p['kind'] == 'periodic':
                r.append(f"truth/pilot_{p['name']}_L{L}.npz")
    return r + ['truth/TRUTH_ACCESS.json']


def stage_truth(cfg, out, ckpt_every_s=900., ckpt_every_steps=None):
    check_cfg(cfg, 'truth'); tm = out / 'truth' / 'TRUTH_MANIFEST.json'
    if G_.quarantine_unreadable_json(tm, EQ.work(out), 'protocol TRUTH_MANIFEST.json') is not None:
        print('proto truth: truncated TRUTH_MANIFEST.json quarantined (work/invalidated); finishing again', flush=True)
    if tm.exists():
        raise RuntimeError('truth already finalized: refusing to regenerate')
    if EQ.digest_override(out):
        d = EQ.digest_override(out)
    else:
        lock.preflight(out / 'LOCK.json', out, EQ.CHECK_CODE); d = lock.current_sha(out / 'LOCK.json')
    tag = f'truth|{d[:16]}'
    tr = out / 'truth'; tr.mkdir(exist_ok=True); ev = cfg['eval']; wk = EQ.work(out); files = []
    for p in cfg['protocols']:
        for L in sizes_of(p, ev):
            for kind, lab in [('truth', tag)] + ([('pilot', 'pilot|' + tag)] if p['kind'] == 'periodic' else []):
                f = tr / f"{kind}_{p['name']}_L{L}.npz"; job = f"truth:{kind}:{p['name']}:L{L}"
                ident = dict(schema='potts_proto_truth_v1', lock_sha=d, protocol=p, L=int(L), chains=ev['chains'], burn=burn_of(p, ev),
                             rng=['protocol', lab, p['name'], int(L)], code=G_.code_sha(EQ.ROLL_CODE), device=DEV, torch=torch.__version__)
                ws = wk / 'truth' / f.name
                if G_.ensure_or_invalidate(ws, ident, wk):
                    r = dict(np.load(ws))
                else:
                    with G_.AccessLog([out, eq_out(cfg)]) as acc:
                        ck = G_.Ckpt(wk / 'ckpt' / (f.name + '.ckpt'), ident, wk, ckpt_every_s, ckpt_every_steps, job)
                        r = run_protocol('truth', None, L, p, ev['chains'], burn_of(p, ev), lab, ckpt=ck, job=job)
                    files += acc.files; G_.write_output(ws, {k: np.asarray(v) for k, v in r.items()}, ident, job=job); ck.done()
                G_.check_fence(f'protocol truth {f.name}')
                G_.atomic_savez(f, lock_sha=d, **{k: np.asarray(v) for k, v in r.items()})
    G_.assert_no_method_outputs(files, [out / 'pred', eq_out(cfg) / 'pred'])
    G_.check_fence('protocol truth manifest')
    G_.atomic_write_json(tr / 'TRUTH_ACCESS.json', dict(lock_sha=d, files_opened_during_truth=sorted(set(files)), method_outputs_opened=[]))
    ms = lock.write_truth_manifest(out, expected_truth(cfg), d, digest_source='override' if EQ.digest_override(out) else 'lock')
    print('truth ok', tag, 'manifest', ms[:16], flush=True)


def stage_score(cfg, out):
    """Same estimators and bootstrap as proto.stage_score (errors, noise floors, cycles_report)."""
    check_cfg(cfg, 'score')
    v = lock.verify(out / 'LOCK.json', out, EQ.CHECK_CODE); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: {json.dumps(v)[:600]} {tmf}')
    P = lock.Locked(out / 'LOCK.json', out); tr = out / 'truth'; nb = cfg.get('nboot', 200); rs = np.random.RandomState(20261017)
    Tc = P.json('pred/classical_info.json')['gpfss']['Tc']
    res = dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], Tc_split=Tc, primary=cfg.get('primary'), protocols={})
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            key = f"{p['name']}_L{L}"; t = dict(np.load(tr / f'truth_{key}.npz')); T = t['T']; B = t['m'].shape[1]
            K = {n: P.npz(f'pred/{n}_{key}.npz') for n in cfg['kernels']}; Q = {n: P.npz(f'pred/{n}_{key}.npz') for n in ('relax', 'fss_t')}

            def errs(ti, ki):
                m2t, ect = (t['m'][:, ti] ** 2).mean(1), t['ec'][:, ti].mean(1)
                r = {n: PR.errors(p, T, (k['m'][:, ki[n]] ** 2).mean(1), k['ec'][:, ki[n]].mean(1), m2t, ect, Tc) for n, k in K.items()}
                r.update({n: PR.errors(p, T, q['m2'], q['ec'], m2t, ect, Tc) for n, q in Q.items()}); return r
            point = errs(np.arange(B), {n: np.arange(k['m'].shape[1]) for n, k in K.items()})
            boots = [errs(strat_resample(rs, B), {n: strat_resample(rs, k['m'].shape[1]) for n, k in K.items()}) for _ in range(nb)]
            summ = {m: {k_: dict(point=_f(x), se=_f(np.nanstd([b[m][k_] for b in boots], ddof=1))) for k_, x in r.items()} for m, r in point.items()}
            fl = []
            for _ in range(100):
                a, b = strat_halves(rs, B)
                fl.append(PR.errors(p, T, (t['m'][:, a] ** 2).mean(1), t['ec'][:, a].mean(1), (t['m'][:, b] ** 2).mean(1), t['ec'][:, b].mean(1), Tc))
            floor = {k_: dict(half_split=_f(np.nanmean([f[k_] for f in fl])), rollout=_f(np.nanmean([f[k_] for f in fl]) / np.sqrt(2)),
                              point=_f(np.nanmean([f[k_] for f in fl]) / 2)) for k_ in fl[0]}
            entry = dict(protocol=p, L=L, summary=summ, noise_floor=floor)
            if p['kind'] == 'periodic':
                pr = cfg.get('primary'); pr = pr if pr and pr.get('protocol') == p['name'] and pr.get('L') == L else None
                entry['cycles'] = PR.cycles_report(p, t, dict(np.load(tr / f'pilot_{key}.npz')), K, Q, rs, nb, cfg.get('periodic'), pr,
                                                   replication=cfg.get('replication_methods') if pr else None)
                if pr:
                    res['primary_result'] = dict(entry['cycles']['primary'], distribution_over_units=entry['cycles'].get('primary_distribution'))
            res['protocols'][key] = entry
    res['integrity'] = dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], scorer_sha256=scorer_code_sha())
    G_.atomic_write_text(out / 'score.json', json.dumps(res, indent=1, default=_f))
    EQ.write_binding(out, v['lock_sha256'], tmf['manifest_sha256'], code=SCORER_CODE)
    print(json.dumps(res.get('primary_result'), default=_f)[:2000], flush=True)


def scorer_code_sha():
    return {str(p): G_.sha256(p) for p in SCORER_CODE}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*'); ap.add_argument('--eq-out'); ap.add_argument('--write')
    ap.add_argument('--base', help='base directory of relative config paths (default $POTTS_BASE or <data root>/potts)')
    ap.add_argument('--lock-digest', help='truth: use this hex digest instead of sha256(LOCK.json); skips the preflight')
    ap.add_argument('--no-code-hash', action='store_true', help='lock verification skips the code-file hashes')
    a = ap.parse_args(argv)
    if a.base:
        EQ.BASE = Path(a.base).resolve()
    EQ.CHECK_CODE = not a.no_code_hash
    if a.lock_digest:
        EQ.LOCK_DIGESTS[str(Path(a.out).resolve())] = a.lock_digest
    if a.stage == 'finalize_cfg':
        finalize_cfg(a.cfg, a.out, a.eq_out, a.write); return
    out = Path(a.out).resolve()
    if a.stage == 'precal':
        cfg = json.loads(Path(a.cfg).read_text()); stage_precal(cfg, out); return
    cfg, eff = EQ.effective_cfg(a.cfg, out)
    st = ['classical', 'kernels', 'lock', 'truth', 'score'] if a.stage == 'all' else [a.stage]
    for s in st:
        if s == 'classical': stage_classical(cfg, out)
        elif s == 'kernels': stage_kernels(cfg, out, a.only)
        elif s == 'lock': stage_lock(cfg, out, eff)
        elif s == 'truth': stage_truth(cfg, out)
        elif s == 'score': stage_score(cfg, out)
        else: raise ValueError(s)


if __name__ == '__main__':
    main()
