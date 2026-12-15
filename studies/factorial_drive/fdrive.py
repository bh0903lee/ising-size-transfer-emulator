"""N11 factorial_drive: the trained I1 factorial models (studies/factorial) under periodic temperature driving.

  python fdrive.py list    [--out OUT]                 job table and status counts per group (read-only)
  python fdrive.py worker  [--out OUT]                 claim and run prediction jobs on the visible GPU until none is left
  python fdrive.py lock    [--out OUT] [--group G]     complete group -> OUT/LOCK_<G>.json (default: every complete, unlocked group)
  python fdrive.py score   [--out OUT] [--group G]     refuses unless the group's lock verifies; then reads its references
  python fdrive.py driver  [--out OUT]                 CPU loop: lock + score each group when complete, OUT/DONE at the end
  python fdrive.py bench   [--out OUT_bench]           seconds per step of every (structure, L) at full chains -> bench.json
  python fdrive.py benchsum [--out OUT_bench]          recompute GPU-h / makespan of the current design from bench.json (no GPU)
  python fdrive.py freezecheck                         exit 1 on a data problem; code / config hash mismatches are warnings
  python fdrive.py freezelist                          print the required file list with current sha256 (input for a new manifest)

FREEZE AND EXTERNAL INPUTS (r2, Audit F06/F07). Every external file that determines schedules, scoring windows,
stationarity settings, the model list or a calibration value is read ONLY through pinned_bytes(): its sha256 is compared
with the pin in cfg ('pinned_inputs' / 'ref_files'), the bytes are cached and are the only content used afterwards. In the
released code only DATA pins (ref_files) are enforced; a configuration file whose hash differs from its pin
(pinned_inputs), a code or config file that differs from FREEZE_MANIFEST.json or from a LOCK's code list, and a missing
manifest give a warning, not a refusal.
The trained factorial checkpoints are pinned by cfg factorial.inventory_sha256 (digest of the 515 recorded sha256).
code_files() = own files + LIBS (every repository module this program imports, directly or transitively) + the pinned
external cfgs + every repository module actually loaded in the process; it is the LOCK 'code' list AND the list
FREEZE_MANIFEST.json must cover (freeze_problems). r2b (internal audit N11-1, N11-2): a run is PRODUCTION when its
OUT resolves to the production OUT, or its cfg has the production identity (same bytes as cfg.json, or the production
rng_root without the test-only 'only_jobs'); the cfg path does not matter, so a copy of cfg.json cannot bypass the
freeze. For a production run the freeze is re-checked at the start of every worker job, of every lock and of every
score (not only at process start), every LOCK records the manifest sha256, and verify_lock compares every LOCK code
hash with the manifest (warnings only, see above). The LOCK also stores the resolved protocols,
windows and stationarity settings ('effective'); verify_lock refuses if they differ now, and the scorer refuses a
prediction whose meta (protocol incl. window_start and burn, L, chains, job, net sha256, RNG label) differs from the
scoring configuration.

GROUPS (cfg 'groups'): tier1 (515 models x hyst, hystslow, L128 + calibration hyst), tier2 (stage-B 80 x P1600, P6400, L128 +
calibration P1600), tier2_big (L256, P1600). Jobs run in this group order (calibration first, then longest first). Every
group has its own lock and score; the reference keys (protocol, L) of different groups are disjoint.
MODELS. Every factorial model is the checkpoint its equilibrium evaluation used: factorial/run.py::run_eval loads
out_full/fine_{struct}_{arm}_s{seed}/net.pt (the fine phase of the arm; pre_* is the shared NLL pre-training state and is
never evaluated). The sha256 is checked against the outputs record of out_full/done/fine_*.json at load. Calibration
kernels: the three I9 C4r5 emulators (headtohead/MAIN_OUT/s0/pred/net_emu_s{1,2,3}.pt) loaded with fmodel.from_p2
(strict state dict; bitwise-equal stepping to h2hlib.FieldEmu, tests.py).
ROLLOUT (= proto.run_protocol for kernels, generalised to hist > 1, plus checkpoints). Control sequence T_k = proto.schedule(p);
initial state h2hlib.rollout.kernel_init_eq (chain%3 == 0 all +1, == 1 all -1, == 2 random 5-valued), history = the
initial frame repeated hist times (as evaluate.py and kernel_run); burn = proto.burn_of(p, ...) blocks at T_k[0]; then
one step per block at T_k; records m = mean coarse field and ec = coarse_energy after the blocks proto.schedule lists.
RNG: gen(rng_root, model_id, protocol, L), one stream per job; resuming from a checkpoint restores generator and history.
METRICS (window W = window_start .. n_periods-1; float64 chain means = the N8/N9 dxi convention; the I9 float32 convention
is available as Rep(..., f64=False) and differs by <= 2e-7):
  A          = mean over W of proto.cycle_areas of the chain-mean m^2 curve;  r = A / A_ref - 1  (r_e likewise for ec)
  E_m2_phase = mean over phases of |log m2_pred(phase) - log m2_ref(phase)|, proto.phase_curves over W (N8/N9 E^log; NOT
               the all-times E_m2 of I9 score.json / tab:protocol)
  m2_ratio   = window-mean m^2 (pred) / window-mean m^2 (ref)
  stationarity: proto.periodic_test with the I9 'periodic' block (pass / fail and the six checks)
  intervals: stratified (chain % 3) bootstrap; ONE set of reference replicates per (protocol, L) shared by every run,
  an independent replicate set per run; point +- 1.96 SD (h2hlib.score.paired_ci). Replicates are saved for paired
  contrasts between runs. Noise floor: stratified half-splits of the reference, SCALED to the run's chain number
  (factor sqrt((1/n + 1/n_ref) / (4/n_ref)), 1/sqrt2 for n = n_ref); only the scaled floor is used downstream.
"""
import argparse, hashlib, json, math, os, socket, sys, threading, time, traceback, uuid, warnings, zipfile
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(NEXT / 'factorial')); sys.path.insert(0, str(NEXT / 'protocol'))
import proto  # noqa: E402  (adds headtohead and inhomog to sys.path)
from proto import cycle_of, periodic_test, phase_curves, schedule  # noqa: E402
from h2hlib.rollout import kernel_init_eq  # noqa: E402
from h2hlib.score import paired_ci, strat_halves, strat_resample  # noqa: E402
from h2hlib.sim import DEV, TAU, coarse_energy, gen, seed_of  # noqa: E402
import fmodel  # noqa: E402
import run as frun  # noqa: E402  (factorial/run.py, read-only: structures, arms, sname, spec_of)

HOST = socket.gethostname()
CFG = HERE / 'cfg.json'
# Every repository module imported by this program, directly or transitively (proto -> h2hlib, h2h, inh; h2hlib.kernels ->
# pilot2/p2; factorial/run -> fcore, train, evaluate, analysis -> r1). tests.py `deps` asserts that the modules actually
# loaded after a rollout and a scoring pass are all in this list.
LIBS = [NEXT / 'protocol' / 'proto.py', NEXT / 'headtohead' / 'h2h.py', NEXT / 'inhomog' / 'inh.py', NEXT / 'pilot2' / 'p2.py'] \
    + [NEXT / 'factorial' / f for f in ('fmodel.py', 'run.py', 'fcore.py', 'train.py', 'evaluate.py', 'analysis.py', 'r1.py')] \
    + [NEXT / 'factorial' / 'configs' / 'full.json'] + sorted((NEXT / 'headtohead' / 'h2hlib').glob('*.py'))
OWN = [HERE / f for f in ('fdrive.py', 'tests.py', 'run_all.sh', 'cfg.json', 'PLAN.md')]
MANIFEST = HERE / 'FREEZE_MANIFEST.json'
PROD_OUT = HERE / 'OUT'
REPO = NEXT.parent
METRICS = ('r', 'r_e', 'm2_ratio', 'E_m2_phase')


def res(rel):
    return (HERE / rel).resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_cfg(path=CFG):
    c = json.loads(Path(path).read_text()); c['_path'] = str(Path(path).resolve()); return c


def ledger(cfg):
    return Path(cfg.get('global_ledger', HERE / 'LOCK_LEDGER_GLOBAL.txt'))


# ------------------------------------------------------------------------------------------------ design

_PIN = {}


def pinned_bytes(cfg, rel):
    """Content of an external input file. Its sha256 must equal the pin in cfg ('pinned_inputs' or 'ref_files'); the
    verified bytes are cached per process, so the pinned content is the only content ever used (Audit F06)."""
    pins = {**cfg.get('ref_files', {}), **cfg.get('pinned_inputs', {})}
    if rel not in pins:
        raise RuntimeError(f'{rel}: external input without a sha256 pin in cfg (pinned_inputs / ref_files)')
    k = (str(res(rel)), pins[rel])
    if k not in _PIN:
        b = res(rel).read_bytes(); h = hashlib.sha256(b).hexdigest()
        if h != pins[rel]:
            if rel in cfg.get('pinned_inputs', {}) and rel not in cfg.get('ref_files', {}):   # a configuration file: not pinned
                warnings.warn(f'{rel}: sha256 {h} differs from the pin {pins[rel]} in cfg (configuration file; used as is)')
            else:
                raise RuntimeError(f'{rel}: sha256 {h} differs from the pin {pins[rel]} in cfg')
        _PIN[k] = (b, h)
    return _PIN[k][0]


def pinned_hash(cfg, rel):
    """sha256 of the content actually used for an external input (cached at first read; r2b: not the file on disk now)."""
    pinned_bytes(cfg, rel); pins = {**cfg.get('ref_files', {}), **cfg.get('pinned_inputs', {})}
    return _PIN[(str(res(rel)), pins[rel])][1]


def pinned_json(cfg, rel):
    return json.loads(pinned_bytes(cfg, rel))


def ext_cfgs(cfg):
    """The external configuration files whose content enters the design (schedules, windows, stationarity, model list)."""
    return [cfg['i9_cfg'], cfg['n9_cfg'], cfg['factorial']['config']]


def protocols(cfg):
    """name -> protocol dict (with 'burn' and 'window_start'). I9 entries verbatim; N9 periods as dxi.proto_of."""
    i9, n9 = pinned_json(cfg, cfg['i9_cfg']), pinned_json(cfg, cfg['n9_cfg']); P = {}
    for n in cfg['tier1']['protocols']:
        p = dict(next(x for x in i9['protocols'] if x['name'] == n)); p['burn'] = proto.burn_of(p, i9['eval']); P[n] = p
    for per in sorted(set(cfg['tier2']['P']) | set(cfg['tier2_big']['P'])):
        r = next(x for x in n9['periods'] if x['P'] == per)
        P[f'P{per}'] = dict(name=f'P{per}', **n9['drive'], period=per, n_periods=r['n'], rec_every=r['rec_every'], burn=n9['burn'],
                            window_start=r['window_start'])
    return P


def periodic_cfg(cfg):
    return pinned_json(cfg, cfg['i9_cfg'])['periodic']


def effective(cfg):
    """The resolved settings taken from the external cfgs: protocol dicts (schedule, burn, window_start), scoring
    windows and the periodic-stationarity block, as plain JSON. Stored in every LOCK and compared at score time."""
    P = protocols(cfg)
    return json.loads(json.dumps(dict(protocols=P, windows={n: [window(p)[0], window(p)[-1]] for n, p in P.items()},
                                      periodic=periodic_cfg(cfg), inputs={r: pinned_hash(cfg, r) for r in ext_cfgs(cfg)})))


def window(p):
    return list(range(p['window_start'], p['n_periods']))


def models(cfg):
    """Every trained factorial model (480 grid + 35 F10 controls) in run.py order, then the calibration emulators."""
    fc = pinned_json(cfg, cfg['factorial']['config']); out = []
    for sp in frun.structures(fc):
        sn = frun.sname(sp)
        for an in frun.arms(fc):
            if sp.get('_arms') is not None and an not in sp['_arms']:
                continue
            for seed in fc['seeds']:
                mid = f'{sn}_{an}_s{seed}'
                out.append(dict(id=mid, kind='factorial', struct=sn, spec=frun.spec_of(sp), arm=an, seed=seed, grid=bool(sp['_grid']),
                                net=cfg['factorial']['checkpoint'].format(struct=sn, arm=an, seed=seed)))
    for name, c in cfg['calib']['nets'].items():
        out.append(dict(id=f"i9_{name}", kind='p2', struct='rf5_ar4_h1', spec=dict(rf=5, ar=4, hist=1), arm='i9', seed=int(name[-1]),
                        grid=False, net=c['net'], sha256=c['sha256'], variant=cfg['calib']['variant']))
    return out


def struct_key(spec, L):
    return f"{fmodel.struct_name(spec['hist'], spec['rf'], spec['ar'], spec.get('rf_mode', 'depth'), spec.get('hidden', 64), spec.get('depth', 4))}_L{L}"


def est_s_per_step(spec, L, bench=None):
    """Cost model for job ordering (bench.json overrides): ~0.055 s x ar x 3x3-depth at L128 / 1320 chains, x4 per doubling of L."""
    if bench and struct_key(spec, L) in bench:
        return bench[struct_key(spec, L)]
    n = spec.get('depth', 4) if spec.get('rf_mode') == 'fixeddepth' else (spec['rf'] - 1) // 2
    return 0.055 * spec['ar'] * max(n, 1) * (spec.get('hidden', 64) / 64) ** 2 * (L / 128) ** 2


def jobs(cfg, bench=None):
    """Job list in RUN ORDER: groups in cfg order; within a group calibration first, then longest first."""
    P = protocols(cfg); M = models(cfg); J = []

    def add(m, pn, L, tier, group, **kw):
        p = P[pn]; K = len(schedule(p)[0]); jid = f"{m['id']}__{pn}_L{L}"
        J.append(dict(id=jid, model=m, protocol=pn, L=L, key=f'{pn}_L{L}', tier=tier, group=group, file=f'pred/{jid}.npz',
                      blocks=p['burn'] + K, nrec=len(schedule(p)[1]), cost=(p['burn'] + K) * est_s_per_step(m['spec'], L, bench), **kw))
    fac = [m for m in M if m['kind'] == 'factorial']
    for m in fac:
        for pn in cfg['tier1']['protocols']:
            add(m, pn, cfg['tier1']['L'], 'tier1', 'tier1')
    for key in ('tier2', 'tier2_big'):
        t2 = cfg[key]; extra = {(e['struct'], e['arm']) for e in t2.get('extra', [])}
        for m in fac:
            if m['grid'] and ((m['struct'] in t2['structs'] and m['arm'] in t2['arms']) or (m['struct'], m['arm']) in extra):
                for per in t2['P']:
                    add(m, f'P{per}', t2['L'], key, key)
    for c in cfg['calib']['jobs']:
        add(next(m for m in M if m['id'] == f"i9_{c['net']}"), c['protocol'], c['L'], 'calib', c['group'], calib=c)
    if cfg.get('only_jobs'):          # smoke tests only: restrict the design to these job ids
        J = [j for j in J if j['id'] in set(cfg['only_jobs'])]
    order = {g: i for i, g in enumerate(cfg['groups'])}
    return sorted(J, key=lambda j: (order[j['group']], j['tier'] != 'calib', -j['cost']))


def net_record(cfg, m):
    """Recorded sha256 of a model's checkpoint (factorial: outputs record of done/fine_*.json; calibration: cfg)."""
    if m['kind'] != 'factorial':
        return m['sha256']
    store = res(cfg['factorial']['store'])
    return json.loads((store / 'done' / f"{Path(m['net']).parent.name}.json").read_text())['outputs'][m['net']]['sha256']


def inventory_digest(cfg):
    """sha256 over 'net-path recorded-sha256' lines of every factorial model in design order: pins the 515 trained
    checkpoints (through their done records) before the run; cfg factorial.inventory_sha256."""
    h = hashlib.sha256()
    for m in models(cfg):
        if m['kind'] == 'factorial':
            h.update(f"{m['net']} {net_record(cfg, m)}\n".encode())
    return h.hexdigest()


def net_path(cfg, m):
    return res(cfg['factorial']['store']) / m['net'] if m['kind'] == 'factorial' else res(m['net'])


def load_model(cfg, m):
    """The trained network of a model, sha256-verified (factorial: against done/fine_*.json; calib: against cfg)."""
    path = net_path(cfg, m); rec = net_record(cfg, m)
    net = fmodel.build(m['spec'], DEV) if m['kind'] == 'factorial' else None
    sha = sha256(path)
    if sha != rec:
        raise RuntimeError(f'{path}: sha256 {sha} != recorded {rec}')
    sd = torch.load(path, map_location=DEV)
    if net is None:
        net = fmodel.from_p2(m['variant'], sd, DEV)
    else:
        net.load_state_dict(sd, strict=True)
    return net.eval(), sha


# ------------------------------------------------------------------------------------------------ rollout

class Interrupted(RuntimeError):
    pass


@torch.no_grad()
def advance(net, ys, g, k0, k1, T_of, obs):
    """Steps k0..k1-1 (identical arithmetic and random-number use to evaluate._curve_chunk and h2hlib kernel_run)."""
    for k in range(k0, k1):
        yn = net.step(ys, T_of(k), g)
        ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
        obs(k, yn)
    return ys


@torch.no_grad()
def rollout(net, L, p, chains, label, ckpt=None, ckpt_every_s=600., stop_after=None, tick=None):
    """Driven rollout -> dict(t, T, m [nrec, B], ec [nrec, B]). ckpt: path of a resumable checkpoint (state history,
    generator, records); stop_after=k raises Interrupted after k blocks (tests); tick(k, N) every 50 blocks."""
    Tk, rec, ts = schedule(p); B, l, burn = chains, L // 2, int(p['burn']); N = burn + len(Tk); g = gen(*label)
    want = np.full(N, -1); want[burn + rec] = np.arange(len(rec))
    M = torch.zeros(len(rec), B, device=DEV); E = torch.zeros(len(rec), B, device=DEV)
    Tt = [torch.full((B,), float(t), device=DEV) for t in Tk]
    T_of = lambda k: Tt[0] if k < burn else Tt[k - burn]

    def obs(k, y):
        i = want[k]
        if i >= 0:
            M[i] = y.mean((1, 2)); E[i] = coarse_energy(y)
    sig = repr((L, B, sorted(p.items()), tuple(label), net.hist)); k0 = 0; ys = None
    if ckpt and Path(ckpt).exists():
        c = torch.load(ckpt, map_location='cpu', weights_only=False)
        if c.get('sig') == sig:
            k0 = c['k']; ys = c['ys'].to(DEV).float() / 2; g.set_state(c['gen']); M.copy_(c['M'].to(DEV)); E.copy_(c['E'].to(DEV))
    if ys is None:
        ys = kernel_init_eq(B, l, g)[:, None].repeat(1, net.hist, 1, 1)
    last = time.time(); k = k0
    while k < N:
        k1 = min(N, k + 50, stop_after if stop_after and stop_after > k else N)
        ys = advance(net, ys, g, k, k1, T_of, obs); k = k1
        if tick:
            tick(k, N)
        stop = stop_after is not None and k >= stop_after and k < N
        if ckpt and k < N and (stop or time.time() - last >= ckpt_every_s):
            tmp = f'{ckpt}.{HOST}.{os.getpid()}.tmp'
            torch.save(dict(sig=sig, k=k, ys=(ys * 2).round().to(torch.int8).cpu(), gen=g.get_state(), M=M.cpu(), E=E.cpu()), tmp)
            os.replace(tmp, ckpt); last = time.time()
        if stop:
            raise Interrupted(f'stopped at block {k}')
    return dict(t=ts, T=Tk[rec], m=M.cpu().numpy(), ec=E.cpu().numpy())


def savez_det(path, **arrs):
    """Deterministic compressed npz (fixed timestamps and order): the same arrays give the same bytes."""
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for k in sorted(arrs):
            zi = zipfile.ZipInfo(k + '.npy', date_time=(1980, 1, 1, 0, 0, 0)); zi.external_attr = 0o644 << 16; zi.compress_type = zipfile.ZIP_DEFLATED
            with z.open(zi, 'w', force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arrs[k]), allow_pickle=False)


def rng_label(cfg, j):
    return (cfg['rng_root'], j['model']['id'], j['protocol'], j['L'])


def job_meta(cfg, j, p, sha):
    """The meta string stored in a prediction file; the scorer compares it with the scoring configuration (meta_problems)."""
    return json.dumps(dict(job=j['id'], model={k: v for k, v in j['model'].items()}, protocol=p, L=j['L'], chains=cfg['chains'], net_sha256=sha,
                           rng_label=repr(rng_label(cfg, j))), sort_keys=True)


def run_job(cfg, out, j, tick=None, stop_after=None):
    P = protocols(cfg); p = P[j['protocol']]; m = j['model']; net, sha = load_model(cfg, m)
    label = rng_label(cfg, j); (out / 'ckpt').mkdir(exist_ok=True); t0 = time.time()
    r = rollout(net, j['L'], p, cfg['chains'], label, ckpt=out / 'ckpt' / f"{j['id']}.pt", ckpt_every_s=cfg['jobs']['ckpt_every_s'],
                stop_after=stop_after, tick=tick)
    return dict(meta=job_meta(cfg, j, p, sha), **r), dict(seconds=time.time() - t0, host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                                                   device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu')


# ------------------------------------------------------------------------------------------------ jobs on the shared NAS
# A result pred/<id>.npz is created only by exclusive os.link of a complete file and never overwritten; done/<id>.json is
# written after it (exclusive link) with its sha256. Claims (jobs/<id>/, mkdir) only avoid duplicate work: a claim is
# free when its owner process on this host is gone or its heartbeat is older than stale_s; it is then renamed aside.
# The RNG stream is a function of the job, so a duplicate run (stale takeover) produces the same trajectory; a
# different duplicate is recorded in conflict/ and the first result is kept.

def _put_json(path, obj):
    t = path.with_name(f'.{path.name}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp'); t.write_text(json.dumps(obj, indent=1)); os.replace(t, path)


def _link(tmp, dst):
    try:
        os.link(tmp, dst); return True
    except FileExistsError:
        return False
    finally:
        os.unlink(tmp)


def _alive(pid):
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def is_done(out, j):
    return (out / 'done' / f"{j['id']}.json").exists()


def fails(out, j):
    return sorted((out / 'fail').glob(f"{j['id']}.*.json"))


def card():
    return f"{HOST}_g{os.environ.get('CUDA_VISIBLE_DEVICES', '')}"


def nas_now(out):
    """Current time on the NAS clock (file mtimes there are set by the server, which is ~9 h off the hosts' clocks)."""
    f = out / 'jobs' / f'.now.{HOST}.{os.getpid()}'; f.write_text(''); t = f.stat().st_mtime; f.unlink(); return t


def claim(out, j, token, stale_s):
    d = out / 'jobs' / j['id']
    for _ in range(3):
        try:
            os.mkdir(d)
        except FileExistsError:
            try:
                o = json.loads((d / 'owner.json').read_text())
            except (OSError, ValueError):
                o = None
            try:
                age = nas_now(out) - max(f.stat().st_mtime for f in [d, *d.iterdir()])
            except (OSError, ValueError):
                age = 0.
            free = (o is not None and o['host'] == HOST and not _alive(o['pid'])) or age > stale_s or (o and (d / f"released.{o['token']}").exists())
            if not free:
                return None
            try:
                os.rename(d, out / 'jobs' / f".old_{j['id']}_{uuid.uuid4().hex[:8]}")
            except OSError:
                pass
            continue
        _put_json(d / 'owner.json', dict(host=HOST, pid=os.getpid(), card=card(), token=token, t=time.time()))
        return d
    return None


def publish(out, j, arrs, run):
    (out / 'tmp').mkdir(exist_ok=True); (out / 'pred').mkdir(exist_ok=True); (out / 'done').mkdir(exist_ok=True)
    tmp = out / 'tmp' / f"{j['id']}.{HOST}.{os.getpid()}.npz"; savez_det(tmp, **arrs); sha = sha256(tmp)
    dst = out / j['file']
    if not _link(tmp, dst) and sha256(dst) != sha:
        (out / 'conflict').mkdir(exist_ok=True); _put_json(out / 'conflict' / f"{j['id']}.{uuid.uuid4().hex[:6]}.json", dict(run, sha_new=sha))
    sha = sha256(dst); t = out / 'tmp' / f"{j['id']}.{HOST}.{os.getpid()}.json"; t.write_text(json.dumps(dict(run, job=j['id'], sha256=sha), indent=1))
    _link(t, out / 'done' / f"{j['id']}.json")
    ck = out / 'ckpt' / f"{j['id']}.pt"
    if ck.exists():
        ck.unlink()


def worker(cfg, out):
    """Runs jobs in design order (group order, calibration first, then longest first) until every job is done or failed max_fail times; exits 75 after a failure (fresh CUDA
    context; the job is then never retried on this card)."""
    bench = _bench(out); J = jobs(cfg, bench); jc = cfg['jobs']; token = uuid.uuid4().hex
    for x in ('jobs', 'fail', 'done', 'pred', 'ckpt', 'logs'):
        (out / x).mkdir(parents=True, exist_ok=True)
    while True:
        left = [j for j in J if not is_done(out, j) and len(fails(out, j)) < jc['max_fail']]
        if not left or (out / 'STOP').exists():
            return 0
        ran = False
        for j in left:
            if (out / 'STOP').exists():
                return 0
            if is_done(out, j) or any(f.name.startswith(f"{j['id']}.{card()}.") for f in fails(out, j)):
                continue
            gate(cfg, out)                 # r2b: production freeze re-checked before every job (SystemExit on drift)
            d = claim(out, j, token, jc['stale_s'])
            if d is None:
                continue
            prog = dict(k=0); stop = threading.Event()

            def hb():
                while not stop.wait(jc['heartbeat_s']):
                    try:
                        _put_json(d / f'hb.{token}', dict(t=time.time(), **prog))
                    except OSError:
                        pass
            th = threading.Thread(target=hb, daemon=True); th.start(); t0 = time.time()
            print(f"{time.strftime('%F %T')} start {j['id']} ({j['blocks']} blocks)", flush=True)
            try:
                arrs, run = run_job(cfg, out, j, tick=lambda k, N: prog.update(k=k, N=N, s=time.time() - t0))
                publish(out, j, arrs, run)
                print(f"{time.strftime('%F %T')} done {j['id']} {run['seconds']:.0f}s", flush=True)
            except Exception:
                tb = traceback.format_exc(); print(tb, flush=True)
                _put_json(out / 'fail' / f"{j['id']}.{card()}.{token[:6]}.json", dict(job=j['id'], card=card(), tb=tb, t=time.time()))
                return 75
            finally:
                stop.set(); (d / f'released.{token}').write_text(str(time.time()))
            ran = True; break
        if not ran:
            time.sleep(jc['poll_s'])


def _bench(out):
    for f in (out / 'bench.json', HERE / 'OUT_bench' / 'bench.json'):
        if f.exists():
            return json.loads(f.read_text())['s_per_step']
    return None




def status(cfg, out):
    J = jobs(cfg); c = {}
    for j in J:
        s = 'done' if is_done(out, j) else 'failed' if len(fails(out, j)) >= cfg['jobs']['max_fail'] else \
            'claimed' if (out / 'jobs' / j['id']).exists() else 'pending'
        c.setdefault(j['group'], {}).setdefault(s, 0); c[j['group']][s] += 1
    comp = {g: all(is_done(out, j) for j in J if j['group'] == g) for g in cfg['groups']}
    return dict(n_jobs=len(J), by_group=c, complete=comp, locked={g: (out / f'LOCK_{g}.json').exists() for g in cfg['groups']},
                scored={g: (out / 'score' / f'summary_{g}.json').exists() for g in cfg['groups']}, all_done=all(comp.values()))


# ------------------------------------------------------------------------------------------------ lock (per group)

def loaded_repo_files():
    """Files of every module loaded in this process that lies in the repository (direct and transitive imports)."""
    root = str(REPO) + os.sep; out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if f and os.path.isabs(f):
            rp = os.path.realpath(f)
            if rp.startswith(root) and os.path.isfile(rp):
                out.add(rp)
    return out


def code_files(cfg):
    """Own files, LIBS, the cfg in use, the pinned external cfgs and every repository module loaded right now. This is
    the 'code' list of a LOCK and the list FREEZE_MANIFEST.json has to cover."""
    return sorted({str(f) for f in OWN + LIBS if f.exists()} | {cfg['_path']} | {str(res(r)) for r in ext_cfgs(cfg)} | loaded_repo_files())


def freeze_list(cfg):
    """{path relative to the repository root: sha256} of every file the pre-run freeze must cover."""
    return {os.path.relpath(f, REPO): sha256(f) for f in code_files(cfg)}


def freeze_problems(cfg, manifest=None):
    """Data problems of the freeze: [] iff the data pins verify and the factorial checkpoint inventory equals cfg
    factorial.inventory_sha256. Code / config hashes are not pinned in the released code: a missing manifest, a file of
    code_files(cfg) not in it, or a listed file whose sha256 differs is reported as a warning."""
    manifest = Path(manifest or MANIFEST); bad = []; code = []
    if not manifest.exists():
        code.append(f'{manifest.name} missing')
    else:
        listed = {}
        for k, h in json.loads(manifest.read_text()).get('files', {}).items():
            listed[os.path.realpath(k if os.path.isabs(k) else REPO / k)] = h
        for f in code_files(cfg):
            if os.path.realpath(f) not in listed:
                code.append(f'not in the manifest: {os.path.relpath(f, REPO)}')
        for f, h in sorted(listed.items()):
            if not os.path.isfile(f) or sha256(f) != h:
                code.append(f'differs from the manifest: {os.path.relpath(f, REPO)}')
    if code:
        warnings.warn('code / config freeze (not enforced): ' + '; '.join(code[:8]) + (f' (+{len(code) - 8} more)' if len(code) > 8 else ''))
    try:
        effective(cfg)
        if inventory_digest(cfg) != cfg['factorial'].get('inventory_sha256'):
            bad.append('factorial checkpoint inventory (done records) differs from cfg factorial.inventory_sha256')
    except Exception as e:   # a pin that does not verify, a missing record
        bad.append(f'external input: {e}')
    return bad


def require_freeze(cfg):
    bad = freeze_problems(cfg)
    if bad:
        raise SystemExit('refusing: freeze does not verify: ' + '; '.join(bad[:8]) + (f' (+{len(bad) - 8} more)' if len(bad) > 8 else ''))


def _prod_cfg_identity():
    try:
        c = json.loads(CFG.read_text()); return sha256(CFG), c.get('rng_root')
    except OSError:
        return None, None


def is_production(cfg, out):
    """Production run (r2b, N11-2): OUT resolves to the production OUT, or the cfg has the production identity: the
    same bytes as cfg.json (any path), or the production rng_root without the test-only 'only_jobs' restriction."""
    if Path(out).resolve() == PROD_OUT.resolve():
        return True
    h, root = _prod_cfg_identity()
    return (h is not None and sha256(cfg['_path']) == h) or (cfg.get('rng_root') == root and not cfg.get('only_jobs'))


def gate(cfg, out):
    """Re-check the freeze for a production run (start of every worker job, every lock, every score)."""
    if is_production(cfg, out):
        require_freeze(cfg)
        return True
    return False


def manifest_files(manifest=None):
    """{real path: sha256} listed in the manifest."""
    return {os.path.realpath(k if os.path.isabs(k) else REPO / k): h
            for k, h in json.loads(Path(manifest or MANIFEST).read_text()).get('files', {}).items()}


def group_jobs(cfg, group):
    J = [j for j in jobs(cfg) if j['group'] == group]
    if not J:
        raise RuntimeError(f'group {group}: no jobs in the design')
    return J


def stage_lock(cfg, out, group):
    prod = gate(cfg, out)
    J = group_jobs(cfg, group); miss = [j['id'] for j in J if not is_done(out, j)]; lp = out / f'LOCK_{group}.json'
    if miss:
        raise RuntimeError(f'lock {group} refused: {len(miss)} predictions missing, e.g. {miss[:3]}')
    if lp.exists():
        raise RuntimeError(f'{lp.name} exists')
    preds = {}
    for j in J:
        sha = sha256(out / j['file']); rec = json.loads((out / 'done' / f"{j['id']}.json").read_text())['sha256']
        if sha != rec:
            raise RuntimeError(f"{j['file']}: sha256 differs from its done record")
        preds[j['file']] = sha
    nets = {}
    for m in {j['model']['id']: j['model'] for j in J}.values():
        p = net_path(cfg, m); nets[str(p)] = sha256(p)
        if nets[str(p)] != net_record(cfg, m):
            raise RuntimeError(f'{p}: sha256 differs from its record')
    L = dict(created_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), study=cfg['name'], group=group, predictions=preds,
             code={f: sha256(f) for f in code_files(cfg)}, nets=nets, effective=effective(cfg),
             manifest=dict(path=str(MANIFEST), sha256=sha256(MANIFEST)) if prod and MANIFEST.exists() else None,
             note='POST HOC, NOT BLIND: the references (I9 and N9 microscopic truth) existed before this study and were '
                  'generated without it; the lock fixes the group predictions before the scorer reads any of its references.')
    t = out / f'.LOCK_{group}.{uuid.uuid4().hex[:6]}.tmp'; t.write_text(json.dumps(L, indent=1))
    if not _link(t, lp):
        raise RuntimeError(f'{lp.name} created concurrently')
    d = sha256(lp); line = f"{L['created_utc']} {d} {lp}\n"
    for led in (out / 'LOCK_LEDGER.txt', ledger(cfg)):
        with open(led, 'a') as f:
            f.write(line)
    print('LOCK', group, d, flush=True); return d


def verify_lock(cfg, out, group):
    """ok iff every locked prediction and net is unchanged, the locked set is exactly the group's design,
    no file in pred/ lies outside the design of all groups, both ledgers have exactly one entry with this digest and the
    resolved protocols / windows / stationarity settings equal the locked ones. Changed locked code files, a config in use
    that is not the locked one, files used now but not in the LOCK code list and manifest differences give a warning."""
    lp = out / f'LOCK_{group}.json'; L = json.loads(lp.read_text()); bad = []
    code = []      # code / config hash differences: warnings only (not pinned in the released code)
    for part in ('predictions', 'code', 'nets'):
        for f, h in L[part].items():
            p = out / f if part == 'predictions' else Path(f)
            if not p.exists() or sha256(p) != h:
                (code if part == 'code' else bad).append(f'{part}: {f}')
    if cfg['_path'] not in L['code'] or sha256(cfg['_path']) != L['code'][cfg['_path']]:
        code.append(f"config in use ({cfg['_path']}) is not the locked config")
    try:
        miss = sorted(set(code_files(cfg)) - set(L['code']))
        if miss:
            code.append(f'files used now but not in the LOCK code list: {[os.path.relpath(f, REPO) for f in miss[:3]]}')
        if L.get('effective') != effective(cfg):
            bad.append('resolved protocols / windows / stationarity settings differ from the locked ones')
    except RuntimeError as e:          # an external input whose pin does not verify
        bad.append(f'external input: {e}'); return dict(ok=False, problems=bad, lock_sha256=sha256(lp), group=group)
    if is_production(cfg, out):       # r2b (N11-1): the LOCK must record the freeze and every locked code hash must equal it
        mf = L.get('manifest')
        if not mf:
            code.append('production LOCK without a manifest record')
        elif not Path(mf['path']).exists() or sha256(mf['path']) != mf['sha256']:
            code.append('FREEZE_MANIFEST.json differs from the one recorded in the LOCK')
        else:
            listed = manifest_files(mf['path'])
            off = sorted(os.path.relpath(f, REPO) for f, h in L['code'].items() if listed.get(os.path.realpath(f)) != h)
            if off:
                code.append(f'LOCK code hashes differ from the manifest (or are not in it): {off[:3]}')
    if code:
        warnings.warn(f'LOCK_{group}: code / config differences (not enforced): ' + '; '.join(code[:5]))
    if set(L['predictions']) != {j['file'] for j in group_jobs(cfg, group)}:
        bad.append('locked set differs from the group design')
    design = {j['file'] for j in jobs(cfg)}
    extra = sorted(set(str(p.relative_to(out)) for p in (out / 'pred').glob('*.npz')) - design)
    if extra:
        bad.append(f'prediction files outside the design: {extra[:3]}')
    d = sha256(lp)
    for led in (out / 'LOCK_LEDGER.txt', ledger(cfg)):
        ent = [x for x in (led.read_text().splitlines() if led.exists() else []) if x.endswith(f' {lp}')]
        if len(ent) != 1 or d not in ent[0]:
            bad.append(f'ledger {led.name}')
    return dict(ok=not bad, problems=bad, lock_sha256=d, group=group)


# ------------------------------------------------------------------------------------------------ metrics

def areas(t, T, Y, p):
    """proto.cycle_areas for many curves at once: Y [nrec, n] -> [n_periods, n]."""
    cyc = cycle_of(t, p); T = np.asarray(T, float); out = []
    for c in range(p['n_periods']):
        s = cyc == c; x, v = T[s], np.asarray(Y, float)[s]
        out.append(np.abs(x @ np.roll(v, -1, 0) - np.roll(x, -1) @ v) / 2)
    return np.array(out)


class Rep:
    """One run (prediction or reference) on window W: point estimates (f64: float64 chain means = N8/N9 convention;
    f64=False: float32 chain means = I9 proto.cycles_report convention) and bootstrap replicates for weights w [nb, B]."""

    def __init__(s, d, p, w=None, f64=True):
        s.t, s.T, W = d['t'], d['T'], window(p); m, ec = d['m'], d['ec']; s.B = m.shape[1]
        if f64:
            m, ec = m.astype(np.float64), ec.astype(np.float64)
        m2c, ecc = (m ** 2).mean(1), ec.mean(1)
        s.A_cycles = proto.cycle_areas(s.t, s.T, m2c, p); s.A = s.A_cycles[W].mean(); s.Ae = proto.cycle_areas(s.t, s.T, ecc, p)[W].mean()
        s.ph = phase_curves(s.t, m2c, p, W); s.m2w = s.ph.mean()
        if w is not None:
            Y = (d['m'].astype(np.float64) ** 2) @ w.T; Ye = d['ec'].astype(np.float64) @ w.T          # [nrec, nb]
            s.bA = areas(s.t, s.T, Y, p)[W].mean(0); s.bAe = areas(s.t, s.T, Ye, p)[W].mean(0)
            s.bph = phase_curves(s.t, Y, p, W); s.bm2w = s.bph.mean(0)


def errs(a, c, boot=False):
    g = (lambda o, k: getattr(o, 'b' + k)) if boot else (lambda o, k: getattr(o, k))
    return dict(r=g(a, 'A') / g(c, 'A') - 1, r_e=g(a, 'Ae') / g(c, 'Ae') - 1, m2_ratio=g(a, 'm2w') / g(c, 'm2w'),
                E_m2_phase=np.abs(np.log(g(a, 'ph')) - np.log(g(c, 'ph'))).mean(0))


def weights(rs, B, nb):
    return np.stack([np.bincount(strat_resample(rs, B), minlength=B) for _ in range(nb)]) / B


def rng(cfg, *key):
    return np.random.RandomState(seed_of(cfg['rng_root'], 'score', *key) % 2 ** 32)


def summarize(pt, bs):
    o = {}
    for k in pt:
        lo, hi, sd = paired_ci(float(pt[k]), bs[k]); o[k] = dict(point=float(pt[k]), sd=sd, ci95=[lo, hi])
    return o


def half_split(cfg, d, p, key):
    """Mean over stratified half-splits of the reference of |r|, E_m2_phase, |log m2_ratio| (two half-size samples)."""
    rs = rng(cfg, 'halves', key); B = d['m'].shape[1]; e = []
    for _ in range(cfg['n_halfsplit']):
        a, b = strat_halves(rs, B)
        e.append(errs(Rep(dict(d, m=d['m'][:, a], ec=d['ec'][:, a]), p), Rep(dict(d, m=d['m'][:, b], ec=d['ec'][:, b]), p)))
    return dict(abs_r=float(np.mean([abs(x['r']) for x in e])), E_m2_phase=float(np.mean([x['E_m2_phase'] for x in e])),
                abs_log_m2_ratio=float(np.mean([abs(math.log(x['m2_ratio'])) for x in e])))


def scaled_floor(hs, n, n_ref):
    """Noise floor for an n-chain prediction against the n_ref-chain reference (dxi floor_of): half-split x factor."""
    f = math.sqrt((1 / n + 1 / n_ref) / (4 / n_ref)); return dict(factor=f, **{k: v * f for k, v in hs.items()})


_G = {}


def meta_problems(d, p, exp=None):
    """Prediction (or reference) meta against the scoring configuration. d: npz dict; p: the scoring protocol dict
    (schedule, burn, window_start); exp: expected job / L / chains / net_sha256 / rng_label of an own prediction (None
    for a file of a source study, where only the protocol is compared). Returns (problems, level): level 'full',
    'protocol', or 'none' when the file carries no meta (I9 files; their t/T are compared separately)."""
    if 'meta' not in d:
        return (['no meta in an own prediction'] if exp else []), 'none'
    meta = json.loads(str(d['meta'])); bad = []
    if meta.get('protocol') != json.loads(json.dumps(p)):
        bad.append(f"protocol {meta.get('protocol')} != scoring protocol {p}")
    if exp:
        got = dict(job=meta.get('job'), L=meta.get('L'), chains=meta.get('chains'), net_sha256=meta.get('net_sha256'), rng_label=meta.get('rng_label'),
                   model=meta.get('model'))
        bad += [f'{k}: {got[k]!r} != {v!r}' for k, v in exp.items() if got[k] != v]
        if int(np.asarray(d['m']).shape[1]) != exp['chains']:
            bad.append(f"chains in the file {np.asarray(d['m']).shape[1]} != {exp['chains']}")
    return bad, ('full' if exp else 'protocol')


def _score_one(item):
    """(who, path, sha, exp) -> per-run result and replicate rows; reference and its replicates from _G (fork)."""
    who, path, sha, exp = item; cfg, p, ref, key, pc, hs = _G['cfg'], _G['p'], _G['ref'], _G['key'], _G['pc'], _G['hs']
    if sha256(path) != sha:
        raise RuntimeError(f'{path}: sha256 differs from the lock / cfg')
    d = dict(np.load(path)); B = d['m'].shape[1]
    mbad, mlevel = meta_problems(d, p, exp)
    if mbad:
        raise RuntimeError(f'{path}: prediction meta does not match the scoring configuration: {mbad}')
    if not (np.array_equal(d['t'], ref.t) and np.array_equal(d['T'], ref.T)):
        raise RuntimeError(f'{path}: t/T differ from the reference')
    a = Rep(d, p, weights(rng(cfg, who, key), B, cfg['nboot']))
    st = periodic_test(d['t'], d['T'], d['m'], d['ec'], p, window(p), pc, rng(cfg, 'stat', who, key))
    pt, bs = errs(a, ref), errs(a, ref, boot=True)
    o = dict(who=who, chains=B, A=float(a.A), A_e=float(a.Ae), m2w=float(a.m2w), A_cycles=a.A_cycles.tolist(), m2_phase=a.ph.tolist(),
             stationary=bool(st['passed']), stationary_checks=st['checks'], stationary_ci=st['ci'], metrics=summarize(pt, bs),
             noise_floor=scaled_floor(hs, B, ref.B), meta_check=mlevel)
    if who.startswith('reffile_'):     # reproduction of the source study's own point values (I9: float32 convention)
        o['point_f32'] = {k: float(v) for k, v in errs(Rep(d, p, f64=False), _G['ref32']).items()}
    return o, {k: np.asarray(v, float) for k, v in bs.items()}


def stage_score(cfg, out, group):
    gate(cfg, out)
    v = verify_lock(cfg, out, group)
    if not v['ok']:
        raise RuntimeError(f"score {group} refused: lock does not verify: {v['problems'][:5]}")
    L = json.loads((out / f'LOCK_{group}.json').read_text()); P = protocols(cfg); pc = periodic_cfg(cfg); J = group_jobs(cfg, group)
    (out / 'score').mkdir(exist_ok=True); summary = dict(group=group, lock=v, keys={})
    import multiprocessing as mp
    mi = {m['id']: m for m in models(cfg)}
    for key in sorted({j['key'] for j in J}):
        rf = cfg['references'][key]; path = res(rf['file'])
        if sha256(path) != rf['sha256']:
            raise RuntimeError(f'reference {path}: sha256 differs from cfg')
        GJ = [j for j in J if j['key'] == key]; p = P[GJ[0]['protocol']]
        d = {k: v_ for k, v_ in np.load(path).items() if k in ('t', 'T', 'm', 'ec', 'meta')}; Bt = d['m'].shape[1]
        rbad, rlevel = meta_problems(d, p)
        if rbad:
            raise RuntimeError(f'{key}: reference meta does not match the scoring configuration: {rbad}')
        d.pop('meta', None); Tk, rec, ts = schedule(p)
        if not (np.array_equal(d['t'], ts) and np.array_equal(d['T'], Tk[rec])):
            raise RuntimeError(f'{key}: reference t/T differ from proto.schedule')
        ref = Rep(d, p, weights(rng(cfg, 'reference', key), Bt, cfg['nboot']))
        rst = periodic_test(d['t'], d['T'], d['m'], d['ec'], p, window(p), pc, rng(cfg, 'stat', 'reference', key))
        hs = half_split(cfg, d, p, key)
        _G.update(cfg=cfg, p=p, ref=ref, ref32=Rep(d, p, f64=False), key=key, pc=pc, hs=hs)
        items = [(j['model']['id'], str(out / j['file']), L['predictions'][j['file']],
                  dict(job=j['id'], L=j['L'], chains=cfg['chains'], net_sha256=L['nets'][str(net_path(cfg, j['model']))], rng_label=repr(rng_label(cfg, j)),
                       model=json.loads(json.dumps(j['model']))))
                 for j in GJ]
        items += [(f"reffile_{j['calib']['net']}", str(res(j['calib']['ref_pred'])), cfg['ref_files'][j['calib']['ref_pred']], None)
                  for j in GJ if j['tier'] == 'calib']
        with mp.get_context('fork').Pool(cfg['score_procs']) as pool:
            R = pool.map(_score_one, items, chunksize=1)
        rows = {o['who']: o for o, _ in R}; reps = {o['who']: b for o, b in R}
        for w, o in rows.items():
            if w in mi:
                o['model'] = {k: mi[w][k] for k in ('struct', 'spec', 'arm', 'seed', 'grid', 'kind')}
        g = dict(key=key, group=group, protocol=p, window=window(p), periodic=pc,
                 reference=dict(file=rf['file'], sha256=rf['sha256'], chains=Bt, meta_check=rlevel, A=float(ref.A), A_e=float(ref.Ae), m2w=float(ref.m2w),
                                A_cycles=ref.A_cycles.tolist(), stationary=bool(rst['passed']), stationary_checks=rst['checks']),
                 noise_floor=dict(half_split=hs, scaled_n_ref=scaled_floor(hs, Bt, Bt),
                                  note='scaled = half-split x sqrt((1/n + 1/n_ref)/(4/n_ref)) (1/sqrt2 for n = n_ref); per run in runs[*].noise_floor'),
                 comparison='periodic-stationary reference' if rst['passed'] else 'reference NOT periodic-stationary on W: transient comparison only',
                 runs=rows)
        cal = [j for j in GJ if j['tier'] == 'calib']
        if cal:
            g['calibration'] = calibration(cfg, cal, rows, reps)
        (out / 'score' / f'{key}.json').write_text(json.dumps(g, indent=1, default=float))
        ids = sorted(reps); savez_det(out / 'score' / f'{key}_reps.npz', who=np.array(ids), **{k: np.stack([reps[i][k] for i in ids]) for k in METRICS})
        summary['keys'][key] = dict(n_runs=len(rows), n_stationary=sum(o['stationary'] for o in rows.values()),
                                    reference_stationary=g['reference']['stationary'], calibration=g.get('calibration'))
        print(key, json.dumps(summary['keys'][key], default=float)[:800], flush=True)
    write_table(out)
    (out / 'score' / f'summary_{group}.json').write_text(json.dumps(summary, indent=1, default=float))
    return summary


def calibration(cfg, cal, rows, reps):
    """Own rollout of each calibration emulator vs the source study's prediction file, both scored here on the SAME
    reference replicates. Per seed: Delta = own - file for r, m2_ratio, E_m2_phase with the paired interval (only the
    two prediction samplings vary) and the looser combined criterion |Delta| <= 1.96 sqrt(SD_own^2 + SD_file^2).
    PRIMARY: the mean of Delta over the seeds (replicate-wise mean -> paired interval) must contain 0. A single per-seed
    paired failure that agrees on the combined criterion is reported and flagged, not re-run. Scorer reproduction: our
    point values on the file vs the source study's score.json (I9: float32 convention, rel_A_m / rel_A_e; N9: float64,
    r / E_m2 / m2_ratio)."""
    i9 = pinned_json(cfg, cfg['calib']['i9_score'])['protocols']; n9 = pinned_json(cfg, cfg['calib']['n9_score'])['P']
    per, mean_rep = {}, {}
    for j in cal:
        c = j['calib']; a, b = f"i9_{c['net']}", f"reffile_{c['net']}"; o = {}
        for k in ('r', 'm2_ratio', 'E_m2_phase'):
            ra, rb = rows[a]['metrics'][k], rows[b]['metrics'][k]; dl = reps[a][k] - reps[b][k]
            lo, hi, sd = paired_ci(ra['point'] - rb['point'], dl); comb = 1.96 * math.sqrt(ra['sd'] ** 2 + rb['sd'] ** 2)
            o[k] = dict(own=ra['point'], file=rb['point'], delta=ra['point'] - rb['point'], delta_ci95=[lo, hi], agree_paired=bool(lo <= 0 <= hi),
                        combined_halfwidth=comb, agree_combined=bool(abs(ra['point'] - rb['point']) <= comb))
            mean_rep.setdefault(k, []).append((ra['point'] - rb['point'], dl))
        if c['ref_score'] == 'i9':
            s = i9[j['key']]['cycles']['methods'][c['method']]; f32 = rows[b]['point_f32']
            o['scorer_reproduction'] = dict(source='I9 score.json', diff_r=f32['r'] - s['rel_A_m'], diff_r_e=f32['r_e'] - s['rel_A_e'],
                                            ok=bool(abs(f32['r'] - s['rel_A_m']) <= 1e-9 and abs(f32['r_e'] - s['rel_A_e']) <= 1e-9))
        else:
            s = n9[str(P_of(j))]['models'][c['method']]; m = rows[b]['metrics']
            dd = {k: m[k2]['point'] - s[k]['point'] for k, k2 in (('r', 'r'), ('E_m2', 'E_m2_phase'), ('m2_ratio', 'm2_ratio'))}
            o['scorer_reproduction'] = dict(source='N9 score.json', diffs=dd, ok=bool(max(abs(x) for x in dd.values()) <= 1e-8))
        o['flag_single_paired_failure'] = bool(any(not o[k]['agree_paired'] and o[k]['agree_combined'] for k in ('r', 'm2_ratio', 'E_m2_phase')))
        per[c['net']] = o
    prim = {}
    for k, v in mean_rep.items():
        pt = float(np.mean([x[0] for x in v])); bs = np.mean([x[1] for x in v], 0); lo, hi, sd = paired_ci(pt, bs)
        prim[k] = dict(mean_delta=pt, ci95=[lo, hi], agree=bool(lo <= 0 <= hi), n_seeds=len(v))
    return dict(primary_mean_over_seeds=prim, per_seed=per, rule=cfg['calib']['rule'])


def P_of(j):
    return int(j['protocol'][1:])


def write_table(out):
    """One row per (run, protocol, L): factors, metrics, intervals, stationarity and the run's scaled noise floors (tab separated)."""
    hdr = ['key', 'who', 'struct', 'rf', 'ar', 'hist', 'arm', 'seed', 'grid', 'chains', 'stationary', 'ref_stationary']
    for k in ('r', 'E_m2_phase', 'm2_ratio', 'r_e'):
        hdr += [k, f'{k}_lo', f'{k}_hi']
    hdr += ['floor_abs_r', 'floor_E_m2_phase', 'floor_abs_log_m2_ratio']; lines = ['\t'.join(hdr)]
    for f in sorted((out / 'score').glob('*_L*.json')):
        g = json.loads(f.read_text())
        for w, o in sorted(g['runs'].items()):
            md = o.get('model', {}); sp = md.get('spec', {}); M = o['metrics']; fl = o['noise_floor']
            row = [g['key'], w, md.get('struct', ''), sp.get('rf', ''), sp.get('ar', ''), sp.get('hist', ''), md.get('arm', ''), md.get('seed', ''),
                   md.get('grid', ''), o['chains'], o['stationary'], g['reference']['stationary']]
            for k in ('r', 'E_m2_phase', 'm2_ratio', 'r_e'):
                row += [M[k]['point'], *M[k]['ci95']]
            lines.append('\t'.join(map(str, row + [fl['abs_r'], fl['E_m2_phase'], fl['abs_log_m2_ratio']])))
    (out / 'score' / 'table.tsv').write_text('\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------ bench, driver, CLI

def bench_summary(cfg, out):
    """Re-derive the cost table from an existing bench.json (s/step) for the current design (no GPU)."""
    stage_bench(cfg, out, seen=json.loads((out / 'bench.json').read_text())['s_per_step'])


def stage_bench(cfg, out, steps=8, seen=None):
    """s/step of every distinct (structure, L) in the design at full chains (random-init weights: cost does not depend
    on the values), then GPU-hours per tier and a longest-first makespan on 15 and 8 GPUs."""
    out.mkdir(parents=True, exist_ok=True); J = jobs(cfg); measured = seen is None; seen = seen or {}; B = cfg['chains']
    for j in J if measured else []:
        sp, L = j['model']['spec'], j['L']; key = f"{fmodel.struct_name(sp['hist'], sp['rf'], sp['ar'], sp.get('rf_mode', 'depth'), sp.get('hidden', 64), sp.get('depth', 4))}_L{L}"
        if key in seen:
            continue
        net = fmodel.build(sp, DEV).eval(); g = gen('bench', key); ys = kernel_init_eq(B, L // 2, g)[:, None].repeat(1, net.hist, 1, 1)
        T = torch.full((B,), 2.27, device=DEV); obs = lambda k, y: (y.mean((1, 2)), coarse_energy(y))
        cu = DEV == 'cuda'; ys = advance(net, ys, g, 0, 2, lambda k: T, obs); cu and torch.cuda.synchronize(); t0 = time.time()
        advance(net, ys, g, 0, steps, lambda k: T, obs); cu and torch.cuda.synchronize(); seen[key] = (time.time() - t0) / steps
        print(key, f'{seen[key]:.4f} s/step', f'{torch.cuda.max_memory_allocated() / 1e9 if cu else 0:.1f} GB', flush=True)
        del net, ys; cu and torch.cuda.empty_cache()
    J = jobs(cfg, seen); tiers = {}
    for j in J:
        tiers.setdefault(j['tier'], 0.); tiers[j['tier']] += j['cost'] / 3600

    def makespan(n):
        """list scheduling in the design order (group order, longest first within a group): finish time of each group."""
        load, fin = [0.] * n, {}
        for j in J:
            i = int(np.argmin(load)); load[i] += j['cost']; fin[j['group']] = max(fin.get(j['group'], 0.), load[i] / 3600)
        return dict(total=max(load) / 3600, group_complete_h=fin)
    res_ = dict(device=(torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu') if measured else json.loads((out / 'bench.json').read_text())['device'], chains=B, steps=steps, s_per_step=seen, gpu_h_by_tier=tiers, gpu_h_total=sum(tiers.values()),
                longest_job_h=max(j['cost'] for j in J) / 3600, makespan_h={n: makespan(n) for n in (8, 15)}, n_jobs=len(J),
                note='compute only (no NAS / scoring overhead); 15 GPUs = nodeA 0-7 + nodeB 0-4, 6, 7')
    (out / 'bench.json').write_text(json.dumps(res_, indent=1)); print(json.dumps({k: v for k, v in res_.items() if k != 's_per_step'}, indent=1))
    return res_




def driver(cfg, out):
    """Locks and scores each group as soon as it is complete (group order); OUT/DONE when every group is scored."""
    while True:
        s = status(cfg, out); _put_json(out / 'STATUS.json', dict(s, t=time.strftime('%F %T'), host=HOST))
        if any(v.get('failed') for v in s['by_group'].values()):
            (out / 'FAILED').write_text(json.dumps(s)); return 2
        for g in cfg['groups']:
            if s['complete'][g] and not s['locked'][g]:
                stage_lock(cfg, out, g)
            if s['complete'][g] and not s['scored'][g]:
                stage_score(cfg, out, g)
        s = status(cfg, out)
        if all(s['scored'].values()):
            (out / 'DONE').write_text(time.strftime('%F %T')); return 0
        time.sleep(cfg['jobs']['poll_s'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['list', 'worker', 'lock', 'score', 'driver', 'bench', 'benchsum', 'freezecheck', 'freezelist'])
    ap.add_argument('--cfg', default=str(CFG)); ap.add_argument('--out', default=None); ap.add_argument('--group', default=None)
    a = ap.parse_args(argv); cfg = load_cfg(a.cfg)
    if a.stage == 'freezelist':
        print(json.dumps(dict(files=freeze_list(cfg)), indent=1)); return 0
    if a.stage == 'freezecheck':
        bad = freeze_problems(cfg); print('\n'.join(bad) if bad else f'freeze ok: {len(code_files(cfg))} required files'); return 1 if bad else 0
    out = Path(a.out) if a.out else HERE / ('OUT_bench' if a.stage.startswith('bench') else 'OUT')
    if a.stage in ('worker', 'driver', 'lock', 'score'):
        gate(cfg, out)             # production (OUT or cfg identity, r2b): never run, lock or score outside the audited freeze
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'list':
        print(json.dumps(status(cfg, out), indent=1)); return 0
    if a.stage == 'worker':
        return worker(cfg, out)
    if a.stage in ('lock', 'score'):
        s = status(cfg, out)
        gs = [a.group] if a.group else [g for g in cfg['groups'] if s['complete'][g] and (a.stage == 'score' or not s['locked'][g])]
        for g in gs:
            (stage_lock if a.stage == 'lock' else stage_score)(cfg, out, g)
        return 0
    if a.stage == 'driver':
        return driver(cfg, out)
    if a.stage == 'benchsum':
        bench_summary(cfg, out); return 0
    stage_bench(cfg, out); return 0


if __name__ == '__main__':
    sys.exit(main())
