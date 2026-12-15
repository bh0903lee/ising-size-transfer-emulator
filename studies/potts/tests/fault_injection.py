"""N4-05 forced-interruption test with the REAL runner (potts_run.py subprocesses) on the CPU fixture (tests/fixture.py).

  baseline  one uninterrupted pipeline (EQ + protocol) in <root>/base
  faulted   the same pipeline in <root>/fault, killed (os._exit(91), the process dies with its claim held) at: a selection
            candidate before its commit, an EQ rollout in the burn and in the record, before the final tensor write,
            before the final sidecar, right after the EQ lock, in the EQ truth pass 1 record, in the truth extension, a
            protocol rollout record, right after the protocol lock, in the protocol truth, and (re-audit R4-04) inside
            the per-candidate commit after the pt move / after the json move / after the sidecar move; after each kill the next
            runner invocation must reclaim the dead claim and continue
Checks: every pre-lock prediction array of 'fault' == 'base' (exact); truth pass 1 / extension / protocol truth of
'fault' == an uninterrupted in-process recomputation with the same lock tag (exact); no completed job ran twice
(run_ok == 1 per job); every kill was followed by a stale-claim reclaim; production after the lock refused; outputs
interrupted before their sidecar were invalidated (kept with a reason), not trusted.
Usage: H2H_DEVICE=cpu python tests/fault_injection.py ROOT   -> ROOT/fault_injection.json (+ copy in logs/)
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(Path(__file__).resolve().parent))
PY = sys.executable


def runner(root, d, args, fault=None, log=None):
    env = dict(os.environ, POTTS_TASK_LEDGER=str(root / 'ledger.txt'))
    env.pop('POTTS_FAULT', None)
    if fault:
        env['POTTS_FAULT'] = fault
    cmd = [PY, '-B', str(HERE / 'potts_run.py'), '--eq-cfg', str(d / 'cfg_eq.json'), '--eq-out', str(d / 'eq'), '--poll-s', '0.2',
           '--max-wait-s', '20', '--stale-s', '3600', '--ckpt-every-steps', '2'] + args
    t0 = time.time(); p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if log is not None:
        log.append(dict(fault=fault, rc=p.returncode, wall_s=time.time() - t0, tail=p.stdout[-600:] + p.stderr[-1500:],
                        pending_commit_completed=p.stdout.count('pending commit completed')))
    return p.returncode


def pipeline(root, d, faults_a, faults_b1, faults_b2, log, optional=()):
    """A: selection jobs; B1: the rest of the EQ graph; B2: EQ + protocol graph. A fault in `optional` may not trigger
    (it depends on the truth realisation, e.g. no extended cell): then the run completes its phase (rc 0) and is logged."""
    import fixture
    fixture.make(d)
    sel = ['--only-prefix', 'eq:contract', 'eq:classical', 'eq:sel', 'eq:selfinal']
    for f in faults_a:
        assert runner(root, d, sel, f, log) == 91, log[-1]
    assert runner(root, d, sel, None, log) == 0, log[-1]
    after_lock = None
    for f in faults_b1:
        rc = runner(root, d, ['--only-prefix', 'eq:'], f, log)
        assert rc == 91 or (f in optional and rc == 0), log[-1]
        log[-1]['triggered'] = rc == 91
        if f.startswith('after_lock@eq'):
            after_lock = production_after_lock(root, d)
    assert runner(root, d, ['--only-prefix', 'eq:'], None, log) == 0, log[-1]
    eo = d / 'eq'; sha = {n: json.loads((eo / 'pred' / f'net_{n}.manifest.json').read_text())['net_sha256'] for n in ('emu_s1', 'emu_s2')}
    fixture.proto_cfg(d, eo, sha); both = ['--proto-cfg', str(d / 'cfg_proto.json'), '--proto-out', str(d / 'proto')]
    for f in faults_b2:
        assert runner(root, d, both, f, log) == 91, log[-1]
    assert runner(root, d, both, None, log) == 0, log[-1]
    return after_lock


def production_after_lock(root, d):
    code = ("import sys,json; sys.path.insert(0,%r); import potts_eq as EQ; from pathlib import Path; o=Path(%r); "
            "c=json.loads((o/'cfg_effective.json').read_text())\ntry:\n EQ.stage_kernels(c,o); print('NOT REFUSED')\n"
            "except RuntimeError as e:\n print('REFUSED', e)") % (str(HERE), str(d / 'eq'))
    p = subprocess.run([PY, '-B', '-c', code], env=dict(os.environ, POTTS_TASK_LEDGER=str(root / 'ledger.txt')), capture_output=True, text=True)
    return p.stdout.strip()[-300:]


def arrays_equal(a, b):
    diff = []
    for f in sorted(a.rglob('*.npz')):
        rel = f.relative_to(a); g = b / rel
        if '/gpfss_input/' in str(f) or rel.parts[0] != 'pred':
            continue
        if not g.exists():
            diff.append(f'{rel}: missing'); continue
        x, y = dict(np.load(f)), dict(np.load(g))
        if set(x) != set(y) or any(not np.array_equal(x[k], y[k], equal_nan=True) for k in x):
            diff.append(str(rel))
    return diff


def truth_recompute(d):
    import torch
    import potts_eq as EQ
    import potts_proto as PP
    from pottslib import rollout as R
    eo = d / 'eq'; cfg = json.loads((eo / 'cfg_effective.json').read_text()); tg = cfg['targets']; dd, tag, Gd = EQ.truth_ctx(eo); bad = []
    dec = json.loads((eo / 'work' / 'truth' / 'extension_decision.json').read_text())
    for L in tg['sizes']:
        r, st = R.eq_curve('truth', None, L, Gd[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], tag, return_state=True)
        p1 = dict(np.load(eo / 'work' / 'truth' / f'pass1_L{L}.npz'))
        bad += [f'pass1 L{L} {k}' for k in r if not np.array_equal(r[k], p1[k])]
        cells = dec['sizes'][str(L)]['extend_cells']
        if cells:
            e = R.eq_extend(L, Gd[L], tg['chains'], cells, st, tg['nrec'][str(L)]); ef = dict(np.load(eo / 'work' / 'truth' / f'ext_L{L}.npz'))
            bad += [f'ext L{L} {k}' for k in e if not np.array_equal(e[k].numpy(), ef[k])]
    po = d / 'proto'; pc = json.loads((po / 'cfg_effective.json').read_text()); ptag = 'truth|' + EQ.lock.current_sha(po / 'LOCK.json')[:16]
    for p in pc['protocols']:
        for L in pc['eval']['sizes']:
            for kind, lab in (('truth', ptag), ('pilot', 'pilot|' + ptag)):
                r = R.run_protocol('truth', None, L, p, pc['eval']['chains'], PP.burn_of(p, pc['eval']), lab)
                f = dict(np.load(po / 'truth' / f"{kind}_{p['name']}_L{L}.npz"))
                bad += [f'proto {kind} {k}' for k in r if not np.array_equal(np.asarray(r[k]), f[k])]
    return bad, {L: dec['sizes'][str(L)]['extend_cells'] for L in tg['sizes']}


def events(d):
    ev = [json.loads(x) for x in (d / 'eq' / 'work' / 'runner' / 'events.jsonl').read_text().splitlines()]
    ok = {}
    for e in ev:
        if e['ev'] == 'run_ok':
            ok[e['job']] = ok.get(e['job'], 0) + 1
    return ev, ok


def main(root):
    root = Path(root); shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); log = []; t0 = time.time()
    pipeline(root, root / 'base', [], [], [], log)
    faults_a = ['before_commit@sel:emu_s1:cand_lr0.002_it8',
                'cand_after_pt@sel:emu_s1:cand_lr0.005_it4',          # re-audit R4-04: inside the per-candidate commit
                'cand_after_json@sel:emu_s1:cand_lr0.005_it8',        # (in job order: each fault hits a not-yet-done candidate)
                'cand_after_sidecar@sel:emu_s2:cand_lr0.002_it4']
    faults_b1 = ['burn@eq:emu_s1:L8@3', 'record@eq:emu_s1:L12@9', 'before_output@eq:emu_s2:L8', 'before_sidecar@eq:emu_s2:L12',
                 'after_lock@eq', 'record@truth:pass1:L12@9', 'record@truth:ext@5']
    faults_b2 = ['record@proto:emu:hyst:L8@21', 'after_lock@proto', 'record@truth:truth:hyst:L8@21']
    after_lock = pipeline(root, root / 'fault', faults_a, faults_b1, faults_b2, log, optional=('record@truth:ext@5',))
    faults_b = faults_b1 + faults_b2
    res = dict(faults=faults_a + faults_b, runs=log, production_after_eq_lock=after_lock)
    res['prediction_array_differences_eq'] = arrays_equal(root / 'base' / 'eq', root / 'fault' / 'eq')
    res['prediction_array_differences_proto'] = arrays_equal(root / 'base' / 'proto', root / 'fault' / 'proto')
    for n in ('emu_s1', 'emu_s2'):
        a = json.loads((root / 'base' / 'eq' / 'pred' / f'net_{n}.manifest.json').read_text())
        b = json.loads((root / 'fault' / 'eq' / 'pred' / f'net_{n}.manifest.json').read_text())
        res[f'net_sha_equal_{n}'] = a['net_sha256'] == b['net_sha256']
        import torch
        sa, sb = (torch.load(root / x / 'eq' / 'pred' / f'net_{n}.pt') for x in ('base', 'fault'))
        res[f'net_weights_equal_{n}'] = set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    res['truth_recompute_differences'], res['extended_cells'] = truth_recompute(root / 'fault')
    ev, ok = events(root / 'fault')
    res['jobs_run_ok_more_than_once'] = {j: n for j, n in ok.items() if n > 1}
    res['n_jobs_run_ok'] = len(ok); res['stale_reclaims'] = [e['job'] for e in ev if e['ev'] == 'stale_reclaimed']
    inv = []
    for p in (root / 'fault').rglob('INVALIDATED.jsonl'):
        inv += [json.loads(x) for x in p.read_text().splitlines()]
    res['invalidated'] = [dict(source=Path(x['source']).name, reason=x['reason']) for x in inv]
    res['decisions_exist'] = {k: (root / 'fault' / k / 'decision.json').exists() for k in ('eq', 'proto')}
    import decide
    res['decisions_verified'] = {k: decide.check_final(root / 'fault' / k, k) for k in ('eq', 'proto')}
    res['candidate_commits_completed_from_record'] = sum(r.get('pending_commit_completed', 0) for r in log)
    crash_jobs = len(faults_a) + len([f for f in faults_b if not f.startswith('after_lock')]) - sum(1 for r in log if r.get('triggered') is False)
    res['PASS'] = bool(not res['prediction_array_differences_eq'] and not res['prediction_array_differences_proto'] and
                       not res['truth_recompute_differences'] and not res['jobs_run_ok_more_than_once'] and
                       res['net_sha_equal_emu_s1'] and res['net_sha_equal_emu_s2'] and res['net_weights_equal_emu_s1'] and res['net_weights_equal_emu_s2'] and len(res['stale_reclaims']) >= crash_jobs and
                       str(after_lock).startswith('REFUSED') and all(res['decisions_exist'].values()) and
                       all(v[0] for v in res['decisions_verified'].values()) and
                       any('no sidecar' in x['reason'] for x in res['invalidated']))
    res['wall_s'] = time.time() - t0
    (root / 'fault_injection.json').write_text(json.dumps(res, indent=1))
    (HERE / 'logs' / 'fault_injection.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'runs'}, indent=1))
    return res['PASS']


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1]) else 1)
