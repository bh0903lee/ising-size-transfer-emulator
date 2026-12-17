"""potts_c12 freeze (PLAN.md section 11): FREEZE_MANIFEST.json = sha256 of every file this study needs (NEED), written
AFTER the independent audit (Audit request review/AUDIT_REQUEST.md) and before any GPU job.

  python -B freeze_pc12.py           check the preconditions, then write FREEZE_MANIFEST.json (refuses if it exists)
  python -B freeze_pc12.py --check   exit 0 iff the manifest exists, lists exactly NEED, every hash matches now, and every
                                     file of the frozen manifests reached from NEED (walked transitively) still matches
  python -B freeze_pc12.py --dry     print the precondition problems; write nothing
  python -B freeze_pc12.py --amend REASON [--from DIR] [--dry]
                                     (after the launch) replace the manifest by an amended one (modelled on
                                     rf_match_j2/rf_freeze.py amend). Refused unless: the manifest exists; no result the
                                     changed code could affect exists (RESULTS: logs/FINAL_p*, logs/FINALIZED_p*, cfg_p?_proto.json,
                                     OUT_p*_proto, OUT_p*_bb lock / score / phase result / lock-score done records, data-set-2
                                     relay receipts); every precondition except 'no outputs / run records' passes; NEED is
                                     unchanged; the ONLY changed files are AMENDABLE (pc12.py, tests/test_pc12.py, this script;
                                     none is in any LOCK.json code list); the last section of tests_pc12_cpu.log ('===== ...'
                                     header) names 'sha256 <file>=<hash>' of every changed file with its NEW hash and holds the
                                     unittest 'OK' line and no FAILED line. --from DIR: the new versions are taken from DIR
                                     (same relative paths, e.g. DIR/pc12.py, DIR/tests/test_pc12.py) and installed together
                                     with the manifest in one short step (tmp copies first, then os.replace of each file and
                                     of the manifest), so the running card loops (freeze check every pass) never see changed
                                     files under the old manifest for more than milliseconds. Without --from the files must
                                     already be in place. The old manifest is kept as freeze_history/FREEZE_MANIFEST_<utc>_<sha12>.json,
                                     FREEZE_LEDGER.txt gets one line (utc, amend, old sha, new sha, reason) before the swap, the
                                     new manifest keeps frozen_utc and appends {utc, reason, previous_manifest_sha256, changed,
                                     outputs_present} to 'amendments'. --dry: every check, nothing written. As this script is
                                     itself amended, run the NEW version from the study folder (see the amendment record).

NEED = our files (OURS) + the frozen code entry points we run (potts_run.py / potts_eq.py / potts_proto.py, G1 bq.py /
pbb.py / phase_metrics_gated.py ...; all also listed in their own frozen manifests) + the frozen manifests themselves
(potts, G1 run, G1 analysis, headtohead, protocol, ml_baselines) + the data-set-0 precal decision and its raw files (the
frozen finalize_cfg re-verifies them too) + the three frozen source configs of make_cfgs.py.
Copy sites (r2, PLAN.md section 9.4): on nodeC (/home/user/mirror) and nodeD (/home/user/p3pc12) --check is the
same check on the copy, with two additions: absolute NAS paths inside the frozen manifests are re-rooted onto the copy
(NAS_ROOT), and studies/potts_c12/PC12_SITE.json (written by pc12_copy.py push) must name the site and carry the
sha256 of the frozen COPY_LIST_CODE.txt. Every file of COPY_LIST_CODE.txt is either in NEED or listed in a reachable
frozen manifest, so nothing may be absent on a copy (no optional files). On the NAS a PC12_SITE.json is refused.
Preconditions: every NEED file exists; pc12_copy.py list --check passes (the copy list is current); make_cfgs.py --check passes (configs = generation from the frozen sources); every
file of every reachable frozen manifest matches; tests_pc12_cpu.log has the unittest 'OK' line and no FAILED line; no output folder OUT_p* exists;
the generated protocol configs cfg_p<k>_proto.json do not exist yet (they are produced by finalize after the freeze and
verified by the frozen verify_precal_binding at every use).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
S = 'studies/potts_c12/'
OURS = ('PLAN.md', 'make_cfgs.py', 'pc12.py', 'pq.py', 'freeze_pc12.py', 'run_pc12.sh', 'cards.json', 'tests/test_pc12.py',
        'pc12_copy.py', 'COPY_LIST_CODE.txt',
        'cfg_p1_eq.json', 'cfg_p1_proto_draft.json', 'cfg_p1_bb.json', 'cfg_p2_eq.json', 'cfg_p2_proto_draft.json', 'cfg_p2_bb.json')
ENTRY = ('studies/potts/potts_run.py', 'studies/potts/potts_eq.py', 'studies/potts/potts_proto.py', 'studies/potts/decide.py',
         'studies/potts/cfg_main.json', 'studies/potts/cfg_proto_main_draft.json',
         'studies/backbone_j2_potts/bq.py', 'studies/backbone_j2_potts/pbb.py', 'studies/backbone_j2_potts/cfg_potts.json',
         'studies/backbone_j2_potts/phase_metrics.py', 'studies/backbone_j2_potts/phase_metrics_gated.py',
         'shared/fss/fss.py')
MANIFESTS = ('studies/potts/FREEZE_MANIFEST.json', 'studies/backbone_j2_potts/FREEZE_MANIFEST.json',
             'studies/backbone_j2_potts/ANALYSIS_MANIFEST.json', 'studies/headtohead/FREEZE_MANIFEST.json',
             'studies/protocol/FREEZE_MANIFEST.json', 'studies/ml_baselines/FREEZE_MANIFEST.json')
PRECAL = 'studies/potts/precal_L128/'
MANIFEST = HERE / 'FREEZE_MANIFEST.json'
LEDGER = HERE / 'FREEZE_LEDGER.txt'
HISTORY = HERE / 'freeze_history'
TESTS_LOG = HERE / 'tests_pc12_cpu.log'
AMENDABLE = ('pc12.py', 'tests/test_pc12.py', 'freeze_pc12.py')     # files an amendment may change (in no LOCK.json code list)
RESULTS = ('logs/FINAL_p*.json', 'logs/FINALIZED_p*.json', 'cfg_p?_proto.json', 'OUT_p*_proto', 'OUT_p*_bb/LOCK.json', 'OUT_p*_bb/score*.json',
           'OUT_p*_bb/phase_metrics*.json', 'OUT_p*_bb/queue/done/lock.json', 'OUT_p*_bb/queue/done/score.json', 'XFER/g9/OUT_p*_bb',
           'logs/DATA_p*.json', 'logs/BB_p*.json', 'logs/RETURN*.json')
NAS_ROOT = Path('.')   # absolute paths inside the frozen manifests
SITE_FILE = HERE / 'PC12_SITE.json'
FILE_KEYS = ('files', 'configs', 'code_files', 'contract_json', 'nets', 'precal', 'result_template')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def precal_files():
    dec = json.loads((REPO / PRECAL / 'precal_decision.json').read_text())
    return [PRECAL + 'precal_decision.json'] + [PRECAL + 'precal_raw/' + n for n in sorted(dec.get('raw') or {})]


def need():
    return sorted({S + f for f in OURS} | set(ENTRY) | set(MANIFESTS) | set(precal_files()))


def manifest_files(fm):
    """[(listed path, resolved path or None, sha256)] of every file map of a frozen manifest (absolute paths inside REPO are
    re-rooted; relative paths are tried against REPO, then against the manifest's folder)."""
    m = json.loads((REPO / fm).read_text()); out = []
    for key in FILE_KEYS:
        v = m.get(key)
        if not isinstance(v, dict):
            continue
        for f, h in v.items():
            if not (isinstance(h, str) and len(h) == 64):
                continue
            if os.path.isabs(f):
                q = []
                for root in (REPO, NAS_ROOT):        # a NAS absolute path is re-rooted onto a copy (r2)
                    try:
                        q.append(REPO / Path(f).relative_to(root)); break
                    except ValueError:
                        pass
                q = q or [Path(f)]
            else:
                q = [REPO / f, REPO / os.path.dirname(fm) / f]
            out.append((f, next((x for x in q if x.is_file()), None), h))
    return out


def walk_manifests(start=MANIFESTS):
    """Problems of every frozen manifest reachable from start (a listed file named FREEZE_MANIFEST.json is walked too)."""
    seen, todo, bad = set(), list(start), []
    while todo:
        fm = todo.pop()
        if fm in seen:
            continue
        seen.add(fm)
        if not (REPO / fm).is_file():
            bad.append(f'frozen manifest missing: {fm}'); continue
        for f, p, h in manifest_files(fm):
            if p is None:
                bad.append(f'{fm}: listed file missing: {f}')
            elif sha(p) != h:
                bad.append(f'{fm}: file changed since its freeze: {f}')
            elif p.name == 'FREEZE_MANIFEST.json':
                todo.append(str(p.relative_to(REPO)))
    return bad, sorted(seen)


def check():
    """[] iff the study is frozen and nothing it needs changed (used by pc12.py, pq.py and run_pc12.sh before every pass)."""
    if not MANIFEST.exists():
        return ['FREEZE_MANIFEST.json missing (not frozen)']
    m = json.loads(MANIFEST.read_text()); bad = site_problems()
    if sorted(m.get('files', {})) != need():
        bad.append('manifest file list differs from NEED')
    for f, h in m.get('files', {}).items():
        p = REPO / f
        if not p.is_file():
            bad.append(f'missing: {f}')
        elif sha(p) != h:
            bad.append(f'changed since the freeze: {f}')
    wb, _ = walk_manifests(); bad += wb
    return bad


def site_problems():
    """[] on the NAS without a site file, or on a copy whose PC12_SITE.json names rtx / g9 and the current copy list."""
    if not SITE_FILE.exists():
        return [] if REPO == NAS_ROOT or os.environ.get('PC12_TEST_UNFROZEN') == '1' else [f'copy without {SITE_FILE.name} (use pc12_copy.py push)']
    if REPO == NAS_ROOT:
        return [f'{SITE_FILE.name} exists in the NAS repository (only copies have one)']
    d = json.loads(SITE_FILE.read_text()); lst = HERE / 'COPY_LIST_CODE.txt'
    bad = [] if d.get('site') in ('rtx', 'g9') else [f'{SITE_FILE.name}: unknown site {d.get("site")!r}']
    if not lst.is_file() or d.get('copy_list_sha256') != sha(lst):
        bad.append(f'{SITE_FILE.name}: copy list hash differs from COPY_LIST_CODE.txt (copy made from another list)')
    return bad


def preconditions(amend=False):
    """amend=True: the output folders / run records of the launched study are allowed (the amendment checks RESULTS and
    the test-log binding itself)."""
    bad = [f'missing: {f}' for f in need() if not (REPO / f).is_file()]
    r = subprocess.run([sys.executable, '-B', str(HERE / 'pc12_copy.py'), 'list', '--check'], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if r.returncode != 0:
        bad.append('pc12_copy.py list --check fails: ' + (r.stdout + r.stderr).strip()[-300:])
    r = subprocess.run([sys.executable, '-B', str(HERE / 'make_cfgs.py'), '--check'], capture_output=True, text=True)
    if r.returncode != 0:
        bad.append('make_cfgs.py --check fails: ' + r.stderr.strip()[-300:])
    wb, _ = walk_manifests(); bad += wb
    log = HERE / 'tests_pc12_cpu.log'
    lines = log.read_text().splitlines() if log.exists() else []
    if 'OK' not in lines or any(l.startswith('FAILED') for l in lines):
        bad.append('tests_pc12_cpu.log missing, without the unittest OK line, or with FAILED')
    if amend:
        return bad
    bad += [f'output folder exists already: {p.name}' for p in HERE.glob('OUT_p*')]
    bad += [f'generated protocol config exists before the freeze: {p.name}' for p in HERE.glob('cfg_p?_proto.json')]
    bad += [f'run record exists before the freeze: logs/{p.name}' for p in (HERE / 'logs').glob('*_p[12]*.json')]
    return bad


def results_present(here=None):
    """Study-relative paths of every existing RESULTS entry (anything the amended code could have produced or affected)."""
    here = Path(here or HERE)
    return sorted({str(p.relative_to(here)) for g in RESULTS for p in here.glob(g)})


def amend_problems(old, new, prefix=S):
    """Why an amendment from the old manifest's file map to the new one is refused ([] = allowed)."""
    bad = [f'in the old manifest but not in NEED: {f}' for f in sorted(set(old) - set(new))]
    bad += [f'in NEED but not in the old manifest: {f}' for f in sorted(set(new) - set(old))]
    changed = sorted(f for f in set(old) & set(new) if old[f] != new[f])
    allowed = {prefix + f for f in AMENDABLE}
    bad += [f'changed but not amendable: {f}' for f in changed if f not in allowed]
    if not changed and not bad:
        bad.append('nothing changed: no amendment needed')
    return bad


def last_test_section(text):
    """(header, lines) of the last '===== ... =====' section of the test log ((None, []) if there is none)."""
    lines = text.splitlines(); heads = [i for i, l in enumerate(lines) if l.startswith('===== ')]
    return (lines[heads[-1]], lines[heads[-1] + 1:]) if heads else (None, [])


def test_log_problems(text, changed, prefix=S):
    """The last test-log section must name 'sha256 <file>=<new hash>' of every changed file and hold OK, no FAILED."""
    head, body = last_test_section(text)
    if head is None:
        return ['tests_pc12_cpu.log: no dated section (===== ... =====)']
    bad = [f'tests_pc12_cpu.log last section does not name {f[len(prefix):]}={h} (tests not run on this version)'
           for f, h in sorted(changed.items()) if f'{f[len(prefix):]}={h}' not in head]
    if 'OK' not in body or any(l.startswith('FAILED') for l in body) or not any(l.startswith('Ran ') for l in body):
        bad.append('tests_pc12_cpu.log last section: no unittest OK / Ran line, or a FAILED line')
    return bad


def amend(reason, src=None, dry=False):
    """See the module docstring (--amend). Returns 0 (amended / dry run passed) or 1; raises SystemExit on refusal."""
    if not MANIFEST.exists():
        raise SystemExit('refusing to amend: FREEZE_MANIFEST.json missing (use the plain freeze)')
    res = results_present()
    if res:
        raise SystemExit('refusing to amend: results the changed code could affect exist: ' + ', '.join(res))
    staged = {}
    if src is not None:
        src = Path(src).resolve()
        if not src.is_dir():
            raise SystemExit(f'refusing to amend: --from {src} is not a folder')
        files = sorted(str(q.relative_to(src)) for q in src.rglob('*') if q.is_file() and '__pycache__' not in q.parts)
        extra = [f for f in files if f not in AMENDABLE]
        if extra:
            raise SystemExit(f'refusing to amend: --from holds files that are not amendable: {extra}')
        if not files:
            raise SystemExit('refusing to amend: --from holds no file')
        staged = {S + f: src / f for f in files}
    bad = preconditions(amend=True)
    if bad:
        raise SystemExit('refusing to amend:\n  ' + '\n  '.join(bad))
    old_sha = sha(MANIFEST); old = json.loads(MANIFEST.read_text())
    new = {f: sha(staged.get(f, REPO / f)) for f in need()}
    bad = amend_problems(old['files'], new)
    changed_new = {f: new[f] for f in new if old['files'].get(f) != new[f]}
    bad += test_log_problems(TESTS_LOG.read_text() if TESTS_LOG.exists() else '', changed_new)
    if src is not None:      # the installed files must still be the frozen ones (nobody edited them meanwhile)
        bad += [f'{f} in place differs from the old manifest (edited outside the amendment)' for f in staged if sha(REPO / f) != old['files'].get(f)]
    if bad:
        raise SystemExit('refusing to amend:\n  ' + '\n  '.join(bad))
    utc = time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())
    changed = {f: dict(old=old['files'][f], new=new[f]) for f in sorted(changed_new)}
    present = sorted(p.name for p in HERE.glob('OUT_p*'))
    rec = dict(old, files=new, amendments=list(old.get('amendments') or []) + [
        dict(utc=utc, reason=reason, previous_manifest_sha256=old_sha, changed=changed, outputs_present=present,
             installed_from=str(src) if src is not None else None)])
    if dry:
        print('amend --dry: would change', ', '.join(changed), '| outputs present:', ', '.join(present) or 'none', '| nothing written'); return 0
    tag = f'{utc[:10]}T{utc[11:19].replace(":", "")}Z_{old_sha[:12]}'
    HISTORY.mkdir(exist_ok=True); hist = HISTORY / f'FREEZE_MANIFEST_{tag}.json'
    shutil.copyfile(MANIFEST, hist); os.chmod(hist, 0o444)
    tmps = {}
    mtmp = MANIFEST.with_name(f'.{MANIFEST.name}.tmp.{os.getpid()}')
    try:
        for f, q in staged.items():          # tmp copies beside their targets (same file system: os.replace is atomic)
            dst = REPO / f; t = dst.with_name(f'.{dst.name}.amend.{os.getpid()}')
            shutil.copyfile(q, t); shutil.copymode(dst, t); tmps[f] = t
            if sha(t) != new[f]:
                raise SystemExit(f'refusing to amend: copy of {f} does not hash to {new[f]}')
        mtmp.write_text(json.dumps(rec, indent=1) + '\n'); os.chmod(mtmp, 0o444); new_sha = sha(mtmp)
        if sha(MANIFEST) != old_sha:
            raise SystemExit('refusing to amend: FREEZE_MANIFEST.json changed during the amendment')
        with open(LEDGER, 'a') as fh:
            fh.write(f'{utc} amend {old_sha} -> {new_sha} {json.dumps(reason)} (old manifest: freeze_history/{hist.name})\n')
        for f, t in tmps.items():            # the short step: files, then the manifest
            os.replace(t, REPO / f)
        os.replace(mtmp, MANIFEST)
    finally:
        for t in list(tmps.values()) + [mtmp]:
            if t.exists():
                t.unlink()
    bad = check()
    print('amended', MANIFEST, f'{old_sha[:12]} -> {new_sha[:12]};', len(changed), 'files changed:', ', '.join(changed),
          '| check:', 'manifest verifies' if not bad else bad); return 1 if bad else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--amend' in argv:
        i = argv.index('--amend')
        if i + 1 >= len(argv) or not argv[i + 1].strip() or argv[i + 1].startswith('--'):
            raise SystemExit('usage: freeze_pc12.py --amend REASON [--from DIR] [--dry] (a non-empty reason is required)')
        src = None
        if '--from' in argv:
            j = argv.index('--from')
            if j + 1 >= len(argv) or argv[j + 1].startswith('--'):
                raise SystemExit('usage: --from DIR')
            src = argv[j + 1]
        return amend(argv[i + 1].strip(), src, dry='--dry' in argv)
    if '--check' in argv:
        bad = check()
        for b in bad[:20]:
            print(b)
        print('freeze check', 'OK' if not bad else f'FAILED ({len(bad)})'); return 0 if not bad else 1
    bad = preconditions()
    if '--dry' in argv or bad:
        for b in bad:
            print(b)
        print('preconditions', 'OK' if not bad else f'FAILED ({len(bad)})'); return 0 if not bad else 1
    if MANIFEST.exists():
        print('FREEZE_MANIFEST.json exists: a new freeze needs a deliberate removal first'); return 1
    _, reached = walk_manifests()
    rec = dict(study='potts_c12 (Potts data sets 1 and 2)', plan='studies/potts_c12/PLAN.md', frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
               files={f: sha(REPO / f) for f in need()}, frozen_manifests_reached=reached)
    MANIFEST.write_text(json.dumps(rec, indent=1) + '\n'); os.chmod(MANIFEST, 0o444)
    print('wrote', MANIFEST, len(rec['files']), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
