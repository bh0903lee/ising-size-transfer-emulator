"""potts_c12 operations (PLAN.md sections 6, 9, 11). Scheduling and wiring only: every number is made by FROZEN code run
unchanged as a subprocess (studies/potts/potts_run.py, potts_proto.py finalize_cfg; G1 pbb.py through pq.py).

  python -B pc12.py run --ds K --smi I --uuid U [--max-wait-s S]
        one equilibrium/protocol runner pass of Potts data set K on ONE card: frozen potts_run.py with
        --eq-cfg cfg_p<K>_eq.json --eq-out OUT_p<K>_eq (+ --proto-cfg cfg_p<K>_proto.json --proto-out OUT_p<K>_proto once
        finalize has written that config). Exit: 0 every job of data set K complete (protocol included), 5 nothing
        claimable now (runner timeout / waiting), 2 blocked (exhausted jobs), 8 freeze check fails, 9 card refused,
        other = runner error.
  python -B pc12.py finalize --ds K
        once all three emulator selections of data set K are final: frozen `potts_proto.py finalize_cfg` (draft + the
        FROZEN data-set-0 precal decision studies/potts/precal_L128 + the verified net hashes) -> cfg_p<K>_proto.json,
        then fixes OUT_p<K>_proto/cfg_effective.json (frozen effective_cfg) and the backbone plan (pq.py plan --write).
        Idempotent and serialised (flock); exit 0 done or already done, 5 not ready yet. If the config exists but the receipt
        logs/FINALIZED_p<K>.json does not (a stop between the two writes), the existing config is re-verified (frozen
        verify_precal_binding + our draft / precal / EQ run / current net hashes) and the receipt recovered; else refused.
        Data set 2 (rtx site): the backbone plan is NOT written here; it is written on nodeD (g9 site) by run_pc12.sh
        once the data receipt of pc12_copy.py arrives there (PLAN.md section 9.2).
        Device identity (amendment 2026-12-13, review/AMEND_20261213_device.md): the frozen verify_net compares the
        selection identity, which contains device = H2H_DEVICE. finalize therefore runs the frozen Potts code with
        H2H_DEVICE = the device written in the EQ net manifests (all methods must agree, else refused, exit 1) and
        CUDA_VISIBLE_DEVICES='' (no card is touched; the device is only a label in the identity).
  python -B pc12.py final --ds K
        the final step of data set K (run_pc12.sh card loop, CPU, on the site holding the reference: ds 1 nas, ds 2 rtx):
        every backbone GPU job done (pq.gpu_state 'complete') -> CPU lock + score worker -> frozen phase_metrics_gated.py
        (an existing result is verified and reused) -> logs/FINAL_p<K>.json written atomically ONLY if final_problems() is
        empty (done records, LOCK / score / phase result bound by sha256 to each other and to the protocol LOCK and truth
        manifest). Exit 0 FINAL exists, 5 not ready, 1 failed (no FINAL; a person checks).
        No Potts selection identity is recomputed on this path (the G1 lock / score identities use the config's exec.device;
        jq runs the lock / score jobs with H2H_DEVICE=cpu and no card, as for data set 0), so it needs no device label.
  python -B pc12.py status            runner status of the data sets of this site (read-only) and the backbone queues
Sites (r2, PLAN.md section 9): this repository copy's site is studies/potts_c12/PC12_SITE.json 'site' (written by
pc12_copy.py push; 'nas' if absent). Runner of data set 1 = site nas, host nodeA; data set 2 = site rtx, host nodeC
(the frozen runner state is host-pinned). A card may run a runner only if it is a row of cards.json with role n4, this
site, this host, this data set, and nvidia-smi reports its UUID.
Environment set for every runner (the frozen code reads it):
  POTTS_TASK_LEDGER = studies/potts_c12/LOCK_LEDGER_p<K>.txt  (one per data set; else the frozen default would append to
                      studies/potts/LOCK_LEDGER_GLOBAL.txt, a frozen folder), PYTHONDONTWRITEBYTECODE=1 (no
                      __pycache__ written into frozen folders), H2H_DEVICE=cuda, CUDA_DEVICE_ORDER=PCI_BUS_ID,
                      CUDA_VISIBLE_DEVICES=<UUID> (pinned; nodeA GPU 3 is dead so ordinals differ from nvidia-smi indices).
Tests: --cfg-eq/--cfg-proto/--eq-out/--proto-out/--draft/--precal-out override the table, --cpu runs on CPU with a card
lock key (no nvidia-smi), PC12_TEST_UNFROZEN=1 skips the freeze check (and says so).
"""
import argparse
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
REPO = NEXT.parent
POTTS = NEXT / 'potts'
PY = os.environ.get('P3_PY') or sys.executable
PRECAL = POTTS / 'precal_L128'
FORBID = 'nodeA:3,nodeB:5,nodeD:2,nodeD:3,nodeC:0,nodeC:1,nodeC:2,nodeC:3,nodeC:4'
DS_SITE = {1: ('nas', 'nodeA'), 2: ('rtx', 'nodeC')}     # (site, host) of the equilibrium/protocol runner
SITE_FILE = HERE / 'PC12_SITE.json'
ASSIGN = NEXT / 'CARD_ASSIGNMENT_20261213.json'   # shared host/GPU -> study table (also read by the prior_work_v3 launcher)


def study(k):
    return f'potts_c12_ds{int(k)}'


def assignment_problem(k, host, smi, uuid, path=None):
    """None iff the shared assignment file gives (host, nvidia-smi index) to this study's data set k (and, where the file
    lists a UUID for the card, it is this UUID); else the reason (missing / unreadable file is a refusal)."""
    path = Path(path or ASSIGN)
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return f'card assignment file {path} unreadable: {e}'
    got = (d.get(host) or {}).get(str(int(smi)))
    if got != study(k):
        return f'{path.name}: {host} GPU {smi} is assigned to {got!r}, not {study(k)!r}'
    want = ((d.get('_meta') or {}).get('uuid') or {}).get(host, {}).get(str(int(smi)))
    if want is not None and want != uuid:
        return f'{path.name}: {host} GPU {smi} has UUID {want}, not {uuid}'
    return None


def site():
    """'nas' unless this copy has PC12_SITE.json (written by pc12_copy.py push on the copy; never on the NAS)."""
    if SITE_FILE.exists():
        s = json.loads(SITE_FILE.read_text()).get('site')
        if s not in ('rtx', 'g9'):
            raise RuntimeError(f'{SITE_FILE}: unknown site {s!r}')
        return s
    return 'nas'


def ledger(k):
    return HERE / f'LOCK_LEDGER_p{int(k)}.txt'
EXIT_DONE, EXIT_BLOCKED, EXIT_WAIT, EXIT_FREEZE, EXIT_CARD = 0, 2, 5, 8, 9


def paths(k, a=None):
    g = lambda n, d: Path(getattr(a, n)).resolve() if a is not None and getattr(a, n, None) else d
    return dict(eq_cfg=g('cfg_eq', HERE / f'cfg_p{k}_eq.json'), eq_out=g('eq_out', HERE / f'OUT_p{k}_eq'),
                draft=g('draft', HERE / f'cfg_p{k}_proto_draft.json'), proto_cfg=g('cfg_proto', HERE / f'cfg_p{k}_proto.json'),
                proto_out=g('proto_out', HERE / f'OUT_p{k}_proto'), precal=g('precal_out', PRECAL), bb_task=f'q{k}')


def runner_env(k, cpu=False, uuid=None, ident_device=None):
    """cpu=True: no card visible; H2H_DEVICE = ident_device (the device label of the selection identities, see
    selection_device) or 'cpu'."""
    e = dict(os.environ, POTTS_TASK_LEDGER=str(ledger(k)), PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    if os.environ.get('PC12_TEST_LEDGER'):
        e['POTTS_TASK_LEDGER'] = os.environ['PC12_TEST_LEDGER']
    if cpu:
        e.update(H2H_DEVICE=ident_device or 'cpu', CUDA_VISIBLE_DEVICES='')
    else:
        e.update(H2H_DEVICE='cuda', CUDA_VISIBLE_DEVICES=uuid)
    return e


class DeviceError(RuntimeError):
    pass


DEVICE_RE = re.compile(r'(cpu|cuda(:[0-9]+)?)')


def selection_device(p):
    """The device label of the EQ selections (field 'device' of every pred/net_<method>.manifest.json of the eq config's
    methods). The frozen verify_net recomputes the selection identity with device = H2H_DEVICE, so every frozen call that
    verifies these nets must run with this label. DeviceError if a manifest is missing / unreadable, a label is not
    cpu / cuda[:N], or the methods disagree."""
    cfg = json.loads(Path(p['eq_cfg']).read_text()); pred = Path(p['eq_out']) / 'pred'; dev = {}
    for m in sorted(cfg['methods']):
        f = pred / f'net_{m}.manifest.json'
        try:
            dev[m] = json.loads(f.read_text()).get('device')
        except (OSError, ValueError) as e:
            raise DeviceError(f'{f.name} missing or unreadable: {e}')
        if not isinstance(dev[m], str) or not DEVICE_RE.fullmatch(dev[m]):
            raise DeviceError(f'{f.name}: device {dev[m]!r} is not cpu / cuda[:N]')
    if len(set(dev.values())) != 1:
        raise DeviceError(f'the EQ selections disagree on the device: {dev}')
    return next(iter(dev.values()))


def ident_env(k, p):
    """Environment of the frozen Potts calls that verify the selected nets (finalize_cfg, the recovery check, --status):
    no card visible, H2H_DEVICE = selection_device(p)."""
    return runner_env(k, cpu=True, ident_device=selection_device(p))


def freeze_ok():
    if os.environ.get('PC12_TEST_UNFROZEN') == '1':
        print('PC12_TEST_UNFROZEN=1: freeze check SKIPPED (tests only)', flush=True); return True
    import freeze_pc12
    bad = freeze_pc12.check()
    if bad:
        print('refusing: freeze_pc12.check() fails: ' + '; '.join(bad[:5]), file=sys.stderr, flush=True)
    return not bad


def smi_uuid(smi):
    r = subprocess.run(['nvidia-smi', '-i', str(smi), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else None


def card_row(site_, host, smi, uuid, table=HERE / 'cards.json'):
    rows = [c for c in json.loads(Path(table).read_text())['cards']
            if (c['site'], c['host'], int(c['smi']), c['uuid']) == (site_, host, int(smi), uuid)]
    return rows[0] if len(rows) == 1 else None


def check_card(k, smi, uuid, host=None, uuid_of=smi_uuid, site_=None, assign=None):
    """None if this (site, host, nvidia-smi index, UUID) may run the runner of data set k, else the reason."""
    host = host or socket.gethostname(); site_ = site_ or site()
    if DS_SITE.get(int(k)) != (site_, host):
        return f'the runner of data set {k} is pinned to site/host {DS_SITE.get(int(k))}, not {(site_, host)}'
    row = card_row(site_, host, smi, uuid)
    if row is None:
        return f'card {(site_, host, smi, uuid)} is not a row of cards.json'
    if 'n4' not in row['roles'] or int(row['ds']) != int(k):
        return f'card {(site_, host, smi)} has roles {row["roles"]} for data set {row["ds"]}, not the runner of data set {k}'
    why = assignment_problem(k, host, smi, uuid, assign)
    if why:
        return why
    seen = uuid_of(smi)
    if seen != uuid:
        return f'nvidia-smi index {smi} reports {seen!r}, not the pinned UUID {uuid!r}'
    return None


def runner_argv(k, p, a, with_proto):
    argv = [PY, '-B', str(POTTS / 'potts_run.py'), '--eq-cfg', str(p['eq_cfg']), '--eq-out', str(p['eq_out'])]
    if with_proto:
        argv += ['--proto-cfg', str(p['proto_cfg']), '--proto-out', str(p['proto_out'])]
    argv += ['--worker', f'{socket.gethostname()}:{a.smi if a.smi is not None else "cpu"}:{os.getpid()}', '--forbid-gpus', FORBID]
    if a.max_wait_s is not None:
        argv += ['--max-wait-s', str(a.max_wait_s)]
    if a.cpu:
        argv += ['--card-lock-key', f'test{k}', '--gpu-lock-dir', str(Path(a.eq_out or p['eq_out']).parent / 'gpu_locks')]
    return argv


def runner_result(stdout):
    for ln in reversed(stdout.splitlines()):
        if ln.startswith('RUNNER '):
            return json.loads(ln[len('RUNNER '):])
    return None


def cmd_run(a):
    k = int(a.ds); p = paths(k, a)
    if not freeze_ok():
        return EXIT_FREEZE
    if not a.cpu:
        why = check_card(k, a.smi, a.uuid)
        if why:
            print('refusing:', why, file=sys.stderr, flush=True); return EXIT_CARD
    with_proto = p['proto_cfg'].exists()
    argv = runner_argv(k, p, a, with_proto)
    print(f'{utc()} pc12 run ds {k}: {" ".join(argv[2:])}', flush=True)
    r = subprocess.run(argv, env=runner_env(k, a.cpu, a.uuid), cwd=str(POTTS), capture_output=True, text=True)
    sys.stdout.write(r.stdout[-20000:]); sys.stderr.write(r.stderr[-20000:]); sys.stdout.flush()
    res = runner_result(r.stdout)
    if res is None:
        print(f'{utc()} runner ended without a RUNNER line (rc {r.returncode})', flush=True); return r.returncode or 1
    st = res.get('status')
    if st == 'complete':
        return EXIT_DONE if with_proto else EXIT_WAIT      # the protocol part needs finalize first
    if st == 'blocked':
        return EXIT_BLOCKED
    return EXIT_WAIT


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())


def nets_final(k, p):
    """True iff every method of the eq config has its selected net + manifest (cheap existence test; the frozen
    finalize_cfg then verifies them fully)."""
    cfg = json.loads(p['eq_cfg'].read_text()); pred = p['eq_out'] / 'pred'
    return all((pred / f'net_{m}.pt').exists() and (pred / f'net_{m}.manifest.json').exists() for m in cfg['methods'])


def cmd_finalize(a):
    k = int(a.ds); p = paths(k, a)
    if not freeze_ok():
        return EXIT_FREEZE
    if not a.cpu and DS_SITE[k][0] != site():
        print(f'refusing: data set {k} is finalized on site {DS_SITE[k][0]}, this copy is site {site()}', file=sys.stderr); return EXIT_CARD
    env = runner_env(k, cpu=True)          # G1 plan (pq.py): device-free identities (cfg exec.device), CPU as before
    lockf = HERE / 'logs' / f'.finalize_p{k}.lock'; lockf.parent.mkdir(exist_ok=True)
    recd = HERE / 'logs' if p['proto_cfg'] == HERE / f'cfg_p{k}_proto.json' else p['proto_cfg'].parent   # tests: beside their config
    receipt = recd / f'FINALIZED_p{k}.json'
    with open(lockf, 'w') as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)
        if not p['proto_cfg'].exists():
            if not nets_final(k, p):
                print(f'finalize ds {k}: emulator selection not final yet'); return EXIT_WAIT
            try:
                ienv = ident_env(k, p)
            except DeviceError as e:
                print(f'finalize ds {k}: refused: {e}', file=sys.stderr); return 1
            print(f'finalize ds {k}: selection device {ienv["H2H_DEVICE"]!r} (from the EQ net manifests; no card visible)')
            r = subprocess.run([PY, '-B', str(POTTS / 'potts_proto.py'), 'finalize_cfg', '--cfg', str(p['draft']), '--out', str(p['precal']),
                                '--eq-out', str(p['eq_out']), '--write', str(p['proto_cfg'])], env=ienv, cwd=str(POTTS), capture_output=True, text=True)
            print(r.stdout[-4000:], r.stderr[-4000:])
            if r.returncode != 0:
                if p['proto_cfg'].exists():
                    p['proto_cfg'].rename(p['proto_cfg'].with_suffix('.rejected.json'))
                return r.returncode
            write_receipt(receipt, k, p, recovered=False)
        elif not receipt.exists():
            # P4 (Audit r2): the config was written but the run stopped before the receipt. Re-verify the existing config
            # with the frozen binding check (draft, generation code, precal decision, net + EQ manifest hashes) and that its
            # nets are the current verified nets of our EQ run, then write the receipt (recovered=True). Refused otherwise.
            try:
                why = verify_existing_cfg(k, p, ident_env(k, p))
            except DeviceError as e:
                why = str(e)
            if why:
                print(f'finalize ds {k}: existing {p["proto_cfg"].name} without receipt does NOT verify: {why}', file=sys.stderr); return 1
            write_receipt(receipt, k, p, recovered=True); print(f'finalize ds {k}: receipt recovered for the verified existing config')
        # protocol cfg_effective (frozen effective_cfg through the read-only --status path) and the backbone plan
        if not (p['proto_out'] / 'cfg_effective.json').exists():
            try:
                ienv = ident_env(k, p)
            except DeviceError as e:
                print(f'finalize ds {k}: refused: {e}', file=sys.stderr); return 1
            r = subprocess.run([PY, '-B', str(POTTS / 'potts_run.py'), '--eq-cfg', str(p['eq_cfg']), '--eq-out', str(p['eq_out']), '--proto-cfg',
                                str(p['proto_cfg']), '--proto-out', str(p['proto_out']), '--status'], env=ienv, cwd=str(POTTS), capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr[-4000:]); return r.returncode
        if a.skip_bb_plan or (k == 2 and not a.bb_cfg):   # data set 2: the backbone plan is written on nodeD (PLAN 9.2)
            print(f'finalize ds {k}: done (backbone plan not written on this site)'); return EXIT_DONE
        bbo = Path(a.bb_out).resolve() if a.bb_out else HERE / f'OUT_p{k}_bb'
        if not (bbo / 'queue' / 'plan.json').exists():
            argv = [PY, '-B', str(HERE / 'pq.py'), 'plan', '--write'] + (['--cfg', a.bb_cfg, '--out', str(bbo)] if a.bb_cfg else ['--task', p['bb_task']])
            r = subprocess.run(argv, env=env, cwd=str(HERE), capture_output=True, text=True)
            print(r.stderr[-2000:])
            if r.returncode != 0:
                return r.returncode
    print(f'finalize ds {k}: done'); return EXIT_DONE


def sha(f):
    import hashlib
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def atomic_write(path, text, exclusive=False):
    """tmp + rename (exclusive: os.link, refuses an existing target)."""
    path = Path(path); tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    try:
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_receipt(receipt, k, p, recovered):
    rec = dict(utc=utc(), cfg=str(p['proto_cfg']), sha256=sha(p['proto_cfg']), draft_sha256=sha(p['draft']),
               precal_decision_sha256=sha(p['precal'] / 'precal_decision.json'), recovered=bool(recovered))
    atomic_write(receipt, json.dumps(rec, indent=1))


VERIFY_CFG = r"""
import json, sys
from pathlib import Path
import potts_proto as P, potts_eq as EQ
cfg_p, draft_p, precal_p, eq_out = (Path(x).resolve() for x in sys.argv[1:5])
cfg = json.loads(cfg_p.read_text()); bad = []
try:
    P.verify_precal_binding(cfg)
except Exception as e:
    bad.append(f'frozen verify_precal_binding: {e}')
df = cfg.get('derived_from') or {}
if (P.HERE / df.get('draft', '/nonexistent')).resolve() != draft_p:
    bad.append(f'derived_from.draft {df.get("draft")} is not {draft_p}')
if (P.HERE / (cfg.get('precal_decision') or {}).get('path', '/nonexistent')).resolve() != precal_p / 'precal_decision.json':
    bad.append('precal decision path is not the data-set-0 decision')
if (P.HERE / cfg.get('eq_run', '/nonexistent')).resolve() != eq_out:
    bad.append(f'eq_run {cfg.get("eq_run")} is not {eq_out}')
if not bad:
    ecfg = json.loads((eq_out / 'cfg_effective.json').read_text())
    for src, h in (cfg.get('net_sha256') or {}).items():
        if EQ.verify_net(ecfg, eq_out, src)['net_sha256'] != h:
            bad.append(f'net {src}: hash differs from the verified net of the EQ run')
print(json.dumps(bad))
"""


def verify_existing_cfg(k, p, env):
    """None iff the existing protocol config verifies (frozen binding + our draft / precal / EQ run / current nets)."""
    r = subprocess.run([PY, '-B', '-c', VERIFY_CFG, str(p['proto_cfg']), str(p['draft']), str(p['precal']), str(p['eq_out'])],
                       env=env, cwd=str(POTTS), capture_output=True, text=True)
    try:
        bad = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return f'verification crashed (rc {r.returncode}): {r.stderr[-1500:]}'
    return '; '.join(bad) if bad else None


# ------------------------------------------------------------------ final step (P1, Audit r2)
G1 = NEXT / 'backbone_j2_potts'
PHASE_NAME = 'phase_metrics_v2.json'                  # frozen phase_metrics_gated.RESULT_NAME
PHASE_SCHEMA = 'g1_phase_metrics_v2_gated'
EXIT_FINAL_FAILED = 1


def _run(argv, cwd):
    r = subprocess.run([str(x) for x in argv], cwd=str(cwd), capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    sys.stdout.write(r.stdout[-6000:]); sys.stderr.write(r.stderr[-6000:]); sys.stdout.flush()
    return r.returncode


def score_file(bbo):
    bbo = Path(bbo)
    return bbo / ('score_i9.json' if (bbo / 'score_i9.json').exists() else 'score.json')   # same choice as phase_metrics_gated


def final_problems(k, p, bbo):
    """[] iff the backbone outputs of data set k are a complete, bound final state: lock and score jobs have done records,
    LOCK.json + score file exist and the score names this LOCK, the gated phase result exists with its schema and its
    provenance binds exactly this score file, our LOCK, the protocol run's LOCK and truth manifest; both runner decisions exist."""
    bbo = Path(bbo); bad = []
    for part in ('eq_out', 'proto_out'):
        if not (Path(p[part]) / 'decision.json').is_file():
            bad.append(f'{part}: decision.json missing')
    for j in ('lock', 'score'):
        if not (bbo / 'queue' / 'done' / f'{j}.json').is_file():
            bad.append(f'queue/done/{j}.json missing (job not completed)')
    lk, sf, ph = bbo / 'LOCK.json', score_file(bbo), bbo / PHASE_NAME
    for f in (lk, sf, ph):
        if not f.is_file():
            bad.append(f'{f.name} missing')
    if bad:
        return bad
    try:
        sc = json.loads(sf.read_text()); pm = json.loads(ph.read_text())
    except ValueError as e:
        return [f'unreadable json: {e}']
    if (sc.get('our_lock') or {}).get('lock_sha256') != sha(lk):
        bad.append(f'{sf.name}: our_lock.lock_sha256 is not sha256(LOCK.json)')
    if not sc.get('protocols'):
        bad.append(f'{sf.name}: no protocols scored')
    pv = pm.get('provenance') or {}
    ext = Path(p['proto_out']).resolve()
    tm = ext / 'truth' / 'TRUTH_MANIFEST.json'
    want = dict(score_sha256=sha(sf), our_lock_sha256=sha(lk), external_lock_sha256=sha(ext / 'LOCK.json') if (ext / 'LOCK.json').is_file() else None,
                truth_manifest_sha256=sha(tm) if tm.is_file() else None)
    if pm.get('schema') != PHASE_SCHEMA:
        bad.append(f'{PHASE_NAME}: schema {pm.get("schema")!r}')
    for key, v in want.items():
        if v is None or pv.get(key) != v:
            bad.append(f'{PHASE_NAME}: provenance.{key} does not bind the current file')
    if Path(str(pv.get('external_run', '/nonexistent'))).resolve() != ext:
        bad.append(f'{PHASE_NAME}: external_run {pv.get("external_run")} is not {ext}')
    if not ((pm.get('result') or {}).get('protocols')):
        bad.append(f'{PHASE_NAME}: empty result')
    return bad


def final_record(k, p, bbo, extra):
    """The FINAL record: hashes of every bound file + one combined digest; training failures reported apart from success."""
    bbo = Path(bbo); sf = score_file(bbo)
    files = {str(f): sha(f) for f in sorted([bbo / 'LOCK.json', sf, bbo / PHASE_NAME, Path(p['eq_out']) / 'decision.json',
                                             Path(p['proto_out']) / 'decision.json', Path(p['eq_out']) / 'LOCK.json',
                                             Path(p['proto_out']) / 'LOCK.json'], key=str) if Path(f).is_file()}
    import hashlib
    comb = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    sc = json.loads(sf.read_text())
    return dict(schema='pc12_final_v2', utc=utc(), site=site(), host=socket.gethostname(), ds=int(k), files=files, combined_sha256=comb,
                training_failed_units=sc.get('training_failed') or [],
                note='workflow complete; units in training_failed_units are reported as not available (PLAN 7.7), not as results',
                **extra)


def final_step(k, p, bbo, bb_cfg, task, logs, run=_run, pq_args=None):
    """Lock + score of the backbones of data set k, the frozen gated phase post-processing, then FINAL_p<k>.json, published
    atomically and only when final_problems() is empty. Returns 0 (FINAL exists), 5 (not ready), 1 (failed: no FINAL)."""
    logs = Path(logs); logs.mkdir(parents=True, exist_ok=True); bbo = Path(bbo)
    fin = logs / f'FINAL_p{k}.json'
    with open(logs / f'.final_p{k}.lock', 'w') as fl:
        try:
            fcntl.flock(fl, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f'final ds {k}: another final step holds the lock'); return EXIT_WAIT
        if fin.exists():
            bad = final_problems(k, p, bbo)
            print(f'final ds {k}: FINAL exists;', 'outputs still bound' if not bad else f'WARNING outputs changed: {bad}'); return EXIT_DONE if not bad else EXIT_FINAL_FAILED
        for part in ('eq_out', 'proto_out'):
            if not (Path(p[part]) / 'decision.json').is_file():
                print(f'final ds {k}: {part}/decision.json missing'); return EXIT_WAIT
        import pq
        st = pq.gpu_state(bbo)
        if st['state'] != 'complete':
            print(f'final ds {k}: backbone GPU jobs not complete ({st["state"]}, {len(st["left"])} left, failed {st["failed"][:5]})')
            return EXIT_WAIT if st['state'] == 'pending' else EXIT_FINAL_FAILED
        qa = pq_args if pq_args is not None else ['--task', task]
        rl = None
        if not all((bbo / 'queue' / 'done' / f'{j}.json').is_file() for j in ('lock', 'score')):
            rl = run([PY, '-B', HERE / 'pq.py', 'worker'] + qa + ['--gpu', 'cpu', '--kinds', 'lock', 'score', '--idle-exit', '--poll', '1'], HERE)
            if rl != 0 or not all((bbo / 'queue' / 'done' / f'{j}.json').is_file() for j in ('lock', 'score')):
                print(f'final ds {k}: backbone lock/score rc {rl}, done records '
                      f'{[j for j in ("lock", "score") if (bbo / "queue" / "done" / f"{j}.json").is_file()]} (no FINAL; a person checks)'); return EXIT_FINAL_FAILED
        rp = None
        if (bbo / PHASE_NAME).exists():
            print(f'final ds {k}: {PHASE_NAME} exists: verified and reused (the frozen tool never overwrites)')
        else:
            rp = run([PY, '-B', G1 / 'phase_metrics_gated.py', '--kind', 'potts', '--cfg', bb_cfg, '--out', bbo], G1)
            if rp != 0:
                print(f'final ds {k}: phase metrics rc {rp} (no FINAL; a person checks)'); return EXIT_FINAL_FAILED
        bad = final_problems(k, p, bbo)
        if bad:
            print(f'final ds {k}: outputs do not form a bound final state (no FINAL): {bad}'); return EXIT_FINAL_FAILED
        rec = final_record(k, p, bbo, dict(lock_score_rc=rl, phase_rc=rp))
        try:
            atomic_write(fin, json.dumps(rec, indent=1), exclusive=True)
        except FileExistsError:
            print(f'final ds {k}: FINAL appeared meanwhile'); return EXIT_DONE
        print('final', k, rec['combined_sha256']); return EXIT_DONE


def cmd_final(a):
    k = int(a.ds); p = paths(k, a)
    if not freeze_ok():
        return EXIT_FREEZE
    want = {1: 'nas', 2: 'rtx'}[k]
    if not a.cpu and site() != want:
        print(f'refusing: the final step of data set {k} runs on site {want}, this copy is {site()}', file=sys.stderr); return EXIT_CARD
    bbo = Path(a.bb_out).resolve() if a.bb_out else HERE / f'OUT_p{k}_bb'
    bbc = Path(a.bb_cfg).resolve() if a.bb_cfg else HERE / f'cfg_p{k}_bb.json'
    logs = Path(a.logs).resolve() if a.logs else HERE / 'logs'
    qa = ['--cfg', str(bbc), '--out', str(bbo)] if (a.bb_out or a.bb_cfg) else None
    return final_step(k, p, bbo, bbc, f'q{k}', logs, pq_args=qa)


def cmd_status(a):
    for k in (1, 2):
        p = paths(k)
        if not p['eq_out'].exists():
            print(f'data set {k}: not started'); continue
        try:            # the runners' own identities use device 'cuda' (runner_env); after selection: the manifests' label
            env = ident_env(k, p)
        except DeviceError:
            env = runner_env(k, cpu=True, ident_device='cuda')
        argv = [PY, '-B', str(POTTS / 'potts_run.py'), '--eq-cfg', str(p['eq_cfg']), '--eq-out', str(p['eq_out']), '--status']
        if p['proto_cfg'].exists():
            argv[5:5] = ['--proto-cfg', str(p['proto_cfg']), '--proto-out', str(p['proto_out'])]
        r = subprocess.run(argv, env=env, cwd=str(POTTS), capture_output=True, text=True)
        try:
            st = json.loads(r.stdout)
        except ValueError:
            print(f'data set {k}: status failed', r.stderr[-800:]); continue
        cnt = {}
        for j, v in st.items():
            key = 'done' if v['done'] else v['state']
            cnt[key] = cnt.get(key, 0) + 1
        print(f'data set {k}: {len(st)} runner jobs {cnt}; protocol cfg {"finalized" if p["proto_cfg"].exists() else "not yet"}')
        for j, v in st.items():
            if not v['done'] and v['state'] not in ('pending',):
                print(f'   {j}: {v["state"]} attempts {v["attempts"]}')
    subprocess.run([PY, '-B', str(HERE / 'pq.py'), 'status'], cwd=str(HERE))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'finalize', 'final', 'status'])
    ap.add_argument('--ds', type=int, choices=[1, 2]); ap.add_argument('--smi'); ap.add_argument('--uuid')
    ap.add_argument('--max-wait-s', type=float, default=600.); ap.add_argument('--cpu', action='store_true')
    for o in ('cfg-eq', 'eq-out', 'draft', 'cfg-proto', 'proto-out', 'precal-out', 'bb-cfg', 'bb-out', 'logs'):
        ap.add_argument('--' + o)
    ap.add_argument('--skip-bb-plan', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd in ('run', 'finalize', 'final') and a.ds is None:
        ap.error('--ds 1|2 required')
    if a.cmd == 'run' and not a.cpu and (a.smi is None or not a.uuid):
        ap.error('run needs --smi I --uuid U (or --cpu for tests)')
    if a.cpu and os.environ.get('PC12_TEST_UNFROZEN') != '1':
        ap.error('--cpu is for tests only (set PC12_TEST_UNFROZEN=1)')
    return dict(run=cmd_run, finalize=cmd_finalize, final=cmd_final, status=cmd_status)[a.cmd](a)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    sys.exit(main())
