"""dynamics_z (see PLAN.md). Reuses observables/obs.py (and through it pilot2/p2.py) by import; writes only to this folder.
Lean Tc-only runners (m and coarse-energy series, int32), resumable from checkpoints, plus estimators, gates and decision rules.

Revision 2026-10-19 (Audit audit N5-01..04, see CHANGES_after_audit_20261019.md):
  * every final output is written atomically (tmp + fsync + os.replace) with a sidecar <out>.meta.json holding the job identity
    (kind, net state hash, L, chains, lengths, tag, prefix, RNG label, device type) and the sha256 of the .npz. An existing
    final is accepted only if checksum AND identity match; a corrupt/partial final is quarantined (renamed, kept) and
    recomputed; a valid final of a DIFFERENT job raises IdentityMismatch (never silently skipped or overwritten).
  * the resume checkpoint stores the same identity; a checkpoint of a different job raises IdentityMismatch.
  * checkpoint files are pinned by sha256 (pilot nets, I5 nets) or by the training manifest (new C4r5h2 s2/s3).
  * training implements the PLAN rule: non-finite val NLL or parameters -> one replacement with seed+10; both fail -> exit 4.
  * per-job GPU memory cap (DZ_GPU_CAP_GB, default 6) enforced with torch.cuda.set_per_process_memory_fraction.
  * analysis autocovariance runs on CPU in chain chunks with the unchanged obs.acov_chains (DZ_DEVICE / ACOV_CHUNK).
  * unit gates (finite positive tau, window closed, bootstrap closure, stationarity, estimability) and gated decisions.
Exit codes of the CLI: 0 ok, 3 identity mismatch (permanent), 4 training failed after seed+10 (permanent), other = retryable.

Revision 2026-10-19 (Audit RE-audit R5-01 and §7 completion state, see CHANGES_after_audit_reaudit_20261019.md):
  * load_final(path, expected, shapes) compares the file against the EXPECTED identity of the registered job (parse_job +
    model_identity + expected_identity: jobs_main.txt line, pinned checkpoint sha256 -> state-dict sha256, seed, L, kind, RNG label,
    chains, burn/record, rec interval, quench batch/x0 label) and exact int32 array shapes; never against the file's own claims.
  * verify_job / CLI 'verify <job>': check-only verification of a completed output, used by worker.py --reconcile."""
import os, sys, json, math, time, hashlib, datetime
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', 'observables')))
import obs  # noqa: E402  (also puts pilot2 on sys.path)
import p2  # noqa: E402
DEV = os.environ.get('DZ_DEVICE', obs.DEV)
if DEV != obs.DEV: obs.DEV = p2.DEV = DEV  # module globals are read at call time (p2.gen, p2.Micro, Emu.stages, obs.*)
TC = obs.TC; RAW = os.environ.get('DZ_RAW', os.path.join(HERE, 'raw')); os.makedirs(RAW, exist_ok=True)  # DZ_RAW: dry-run redirect
NB = 1000
GPU_CAP_GB = float(os.environ.get('DZ_GPU_CAP_GB', 6))
P3 = os.path.normpath(os.path.join(HERE, '..', '..'))
I5_PRED = os.path.join(P3, 'studies', 'headtohead', 'MAIN_OUT', 's0', 'pred')  # I5 contract seed 0 = the I9 nets (protocol/cfg_main.json)
NETS = os.environ.get('DZ_NETS', os.path.join(HERE, 'nets'))

# ---- model registry. sha256 pinned 2026-10-19 before any main run (pilot nets: files used by doc 86; I5 nets: protocol/FREEZE_MANIFEST.json)
MODELS = {
    ('C4r5', 1): dict(path=os.path.join(obs.P2, 'net_C4r5_s1.pt'), variant='C4r5', layer='pilot', sha256='71bb4e8494211daa6e628e2c59a8659af6ef3d7e69bd3a4d958dc4a6d2f65cd9'),
    ('C4r5', 2): dict(path=os.path.join(obs.P2B, 'net_C4r5_s2.pt'), variant='C4r5', layer='pilot', sha256='a154411fbf8f5f6e5206dfb376b074d93fb263f57852a45943a3a3426b9de77c'),
    ('C4r5', 3): dict(path=os.path.join(obs.P2B, 'net_C4r5_s3.pt'), variant='C4r5', layer='pilot', sha256='480a4e0ad18bed02ff66ca0d62f9245e60b842d7720bde307f06c47a5da85951'),
    ('C4r5h2', 1): dict(path=os.path.join(obs.P2, 'net_C4r5h2_s1.pt'), variant='C4r5h2', layer='pilot', sha256='8ea4254f705cc555ad878b1335f87c9b642f330da35651e29741f05832bd131e'),
    ('C4r5h2', 2): dict(path=os.path.join(NETS, 'net_C4r5h2_s2.pt'), variant='C4r5h2', layer='pilot', sha256=None),  # from training manifest
    ('C4r5h2', 3): dict(path=os.path.join(NETS, 'net_C4r5h2_s3.pt'), variant='C4r5h2', layer='pilot', sha256=None),
    ('I5H1', 1): dict(path=os.path.join(I5_PRED, 'net_emu_s1.pt'), variant='C4r5', layer='i5', method='emu_s1', sha256='100b31a35c12f42b75ede41d1a0dd1b30c7a535ad0c2cddd412fcf9d9ca0f600'),
    ('I5H1', 2): dict(path=os.path.join(I5_PRED, 'net_emu_s2.pt'), variant='C4r5', layer='i5', method='emu_s2', sha256='6374d746ed4f15916810317059ccfa7d504fd625fb9cabcd8248eb052b105d53'),
    ('I5H1', 3): dict(path=os.path.join(I5_PRED, 'net_emu_s3.pt'), variant='C4r5', layer='i5', method='emu_s3', sha256='58ec31baec5b38d9ce526c17482903cc3689bd2d1966b66b43ac02f9d3b0320a'),
}
CKPT = {k: v['path'] for k, v in MODELS.items()}  # backward-compatible view
I5_CONTRACT_ID = '98ed11bb74f68abc2c9aa1f8072e1d1550d4477e9aca1b0769663e71bc2379a8'
P2_DATA = {'data_train.pt': '5d38771d934afe06be7d96e10cda6402a5f203a3895109c60667536be9fdb99f',
           'data_val.pt': 'd05993078355ce49fc63acf87ca007c7f87f6df4bf50c472ec17aad715b669dd'}


class IdentityMismatch(RuntimeError):
    """An existing final/checkpoint/net belongs to a different job or does not match its pinned hash. Permanent (exit 3)."""


def sha256_file(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(bs), b''): h.update(b)
    return h.hexdigest()


def state_sha(net):
    """sha256 over the state dict (keys, dtypes, shapes, bytes) of the weights actually used."""
    if net is None: return None
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        t = v.detach().cpu().contiguous(); h.update(f'{k}|{t.dtype}|{tuple(t.shape)}|'.encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def _atomic_write_bytes(path, data):
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as fh: fh.write(data); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json_atomic(path, obj): _atomic_write_bytes(path, json.dumps(obj, indent=1, default=float).encode())


def quarantine(path, why, log=sys.stdout):
    """Never delete evidence: rename a bad file (and its sidecar) to <path>.invalid-<utc>."""
    stamp = utc(); moved = []
    for p in (path, path + '.meta.json'):
        if os.path.exists(p): q = f'{p}.invalid-{stamp}'; os.replace(p, q); moved.append(q)
    print(f'QUARANTINE {os.path.basename(path)}: {why} -> {moved}', file=log, flush=True); return moved


def save_final(out, ident, **arrays):
    """Atomic .npz + sidecar meta (identity + sha256). The .npz is replaced first, then the meta: a crash between the two leaves
    an .npz without meta, which check_final treats as corrupt (quarantined, recomputed from the still-present checkpoint)."""
    tmp = f'{out}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as fh: np.savez(fh, identity=json.dumps(ident, sort_keys=True), **arrays); fh.flush(); os.fsync(fh.fileno())
    sha = sha256_file(tmp); os.replace(tmp, out)
    write_json_atomic(out + '.meta.json', dict(identity=ident, npz_sha256=sha, shapes={k: list(np.shape(v)) for k, v in arrays.items()},
                                                 written_utc=utc()))


def check_final(out, ident, shapes=None):
    """-> 'missing' | 'valid' | 'corrupt'. Raises IdentityMismatch if a checksum-valid final belongs to another job."""
    if not os.path.exists(out): return 'missing'
    mp = out + '.meta.json'
    try:
        meta = json.load(open(mp))
        if sha256_file(out) != meta['npz_sha256']: return 'corrupt'
        with np.load(out) as d:
            inner = json.loads(str(d['identity'])); got = {k: (list(d[k].shape), d[k].dtype) for k in (shapes or {})}
            scal = {k: str(d[k]) for k in _SCALARS if k in d.files}
    except Exception:  # missing/unreadable meta, truncated/garbage npz, missing key
        return 'corrupt'
    if inner != meta['identity']: return 'corrupt'
    if meta['identity'] != ident:
        diff = {k: (meta['identity'].get(k), ident.get(k)) for k in set(ident) | set(meta['identity']) if meta['identity'].get(k) != ident.get(k)}
        raise IdentityMismatch(f'{out}: existing final belongs to another job: {diff}')
    # same content checks as load_final (audit 2026-10-20 F-1): the runner's and the analysis's notion of 'valid' must agree,
    # otherwise reconcile requeues a file the runner then accepts, forever.
    if shapes and any(got[k][0] != list(v) or got[k][1] != np.int32 for k, v in shapes.items()): return 'corrupt'
    if any(k in ident and scal.get(k) != str(ident[k]) for k in _SCALARS): return 'corrupt'
    return 'valid'


_SCALARS = ('L', 'chains', 'burn_sw', 'nrec_sw', 'total_sw', 'rec_sw', 'batch', 'tag', 'prefix')


def _ident_diff(got, exp):
    return {k: (got.get(k), exp.get(k)) for k in sorted(set(got) | set(exp)) if got.get(k) != exp.get(k)}


def load_final(path, expected=None, shapes=None):
    """Read a final for analysis. Verifies checksum and inner/outer identity agreement and, when `expected` is given (re-audit
    R5-01, 2026-10-19), that the identity equals the EXPECTED identity of the registered job (built from jobs_main.txt + the pinned
    model registry, never from the file), that every array in `shapes` exists with that exact shape and dtype int32, and that the
    scalar copies stored in the npz agree with the expected identity. Any failure raises IdentityMismatch. Returns (arrays, identity)."""
    meta = json.load(open(path + '.meta.json'))
    if sha256_file(path) != meta['npz_sha256']: raise IdentityMismatch(f'{path}: checksum mismatch')
    with np.load(path) as d:
        arr = {k: d[k] for k in d.files}
    if json.loads(str(arr['identity'])) != meta['identity']: raise IdentityMismatch(f'{path}: inner/outer identity differ')
    if expected is not None:
        if meta['identity'] != expected: raise IdentityMismatch(f'{path}: not the registered job: {_ident_diff(meta["identity"], expected)}')
        for k, shp in (shapes or {}).items():
            if k not in arr: raise IdentityMismatch(f'{path}: array {k} missing')
            if tuple(arr[k].shape) != tuple(shp) or arr[k].dtype != np.int32:
                raise IdentityMismatch(f'{path}: array {k} shape/dtype {arr[k].shape}/{arr[k].dtype} != registered {tuple(shp)}/int32')
        for k in _SCALARS:
            if k in expected and (k not in arr or str(arr[k]) != str(expected[k])):
                raise IdentityMismatch(f'{path}: stored {k}={arr.get(k)} != registered {expected[k]}')
    return arr, meta['identity']


# ---------------- registered jobs -> expected identity (re-audit R5-01 / R5 completion state) ----------------
def parse_job(line):
    """One jobs_main.txt line -> dict. 'eq NAME SEED L CHAINS BURN NREC [PREFIX]', 'quench NAME SEED L CHAINS TOTAL [PREFIX]', 'train SEED'."""
    a = line.split(); mode = a[0]
    if mode == 'train': return dict(mode='train', seed=int(a[1]), line=line.strip())
    name, seed, L, C = a[1], int(a[2]), int(a[3]), int(a[4]); tag = 'truth' if name == 'truth' else f'{name}_s{seed}'
    d = dict(mode=mode, name=name, seed=seed, L=L, chains=C, tag=tag, kind='truth' if name == 'truth' else 'emu', line=line.strip())
    if mode == 'eq': d.update(burn_sw=int(a[5]), nrec_sw=int(a[6]), prefix=a[7] if len(a) > 7 else 'dz-eq')
    elif mode == 'quench': d.update(total_sw=int(a[5]), prefix=a[6] if len(a) > 6 else 'dz-q', batch=256)  # PLAN §5: 256-chain batches
    else: raise ValueError(f'unknown job mode {mode}')
    d['file'] = f"{d['prefix']}_{tag}_L{L}.npz"; return d


def model_identity(name, seed):
    """Pinned file sha256 (or training manifest) -> verified file, loaded on DEV -> state-dict sha256 the outputs must declare."""
    if (name, seed) not in MODELS: raise IdentityMismatch(f'unknown model {(name, seed)} (not in the registry)')
    fsha = model_file_ok(name, seed); return dict(name=name, seed=seed, path=MODELS[(name, seed)]['path'], file_sha256=fsha,
                                                   state_sha256=state_sha(load(name, seed)), layer=MODELS[(name, seed)]['layer'])


def expected_identity(job, net_state_sha256, device_type):
    """Expected identity + array shapes of a parsed job, from the registered job only (same constructor as the runner)."""
    if job['mode'] == 'eq':
        ident = eq_identity(job['kind'], None, job['L'], job['chains'], job['burn_sw'], job['nrec_sw'], job['tag'], job['prefix'],
                            net_sha=net_state_sha256, device_type=device_type)
        nr = job['nrec_sw'] // 2; return ident, dict(A=(nr, job['chains']), E=(nr, job['chains']))
    ident = quench_identity(job['kind'], None, job['L'], job['chains'], job['total_sw'], job['tag'], job['batch'], job['prefix'],
                            net_sha=net_state_sha256, device_type=device_type)
    return ident, dict(A=(job['total_sw'] // 2 + 1, job['chains']))


def verify_job(line, raw=None, device_type=None):
    """Check-only verification of one registered job's completed output (no recomputation, no quarantine, nothing written).
    -> (status, detail) with status in valid | missing | corrupt | mismatch | model_error."""
    job = parse_job(line); raw = raw or RAW; device_type = device_type or os.environ.get('DZ_RUN_DEVICE_TYPE', 'cuda')
    if job['mode'] == 'train':
        out = os.path.join(NETS, f"net_C4r5h2_s{job['seed']}.pt"); mp = out.replace('.pt', '.manifest.json')
        try:
            man = json.load(open(mp))
        except FileNotFoundError: return 'missing', f'{mp} missing'
        except Exception as exc: return 'corrupt', f'{mp} unreadable: {exc!r}'
        if man.get('status') != 'ok': return 'mismatch', f'training manifest status {man.get("status")}'
        if not os.path.exists(out): return 'missing', f'{out} missing'
        return ('valid', out) if sha256_file(out) == man.get('net_sha256') else ('corrupt', f'{out}: sha256 != manifest')
    try:
        ns = None if job['kind'] == 'truth' else model_identity(job['name'], job['seed'])['state_sha256']
    except Exception as exc:
        return 'model_error', repr(exc)
    ident, shapes = expected_identity(job, ns, device_type); out = os.path.join(raw, job['file'])
    if not os.path.exists(out): return 'missing', out
    try:
        load_final(out, ident, shapes)
    except IdentityMismatch as exc:
        msg = str(exc)
        return ('mismatch' if 'not the registered job' in msg else 'corrupt'), msg
    except Exception as exc:  # missing/unreadable meta, truncated npz
        return 'corrupt', repr(exc)
    return 'valid', out


# ---------------- models ----------------
def model_file_ok(name, seed):
    """Returns the verified sha256 of the checkpoint file or raises IdentityMismatch."""
    m = MODELS[(name, seed)]; f = m['path']
    if not os.path.exists(f): raise FileNotFoundError(f)
    sha = sha256_file(f)
    if m['sha256'] is None:  # trained here: manifest written atomically by train_h2 after the net
        man = json.load(open(f.replace('.pt', '.manifest.json')))
        if man.get('status') != 'ok' or man.get('net_sha256') != sha: raise IdentityMismatch(f'{f}: training manifest not ok or hash differs')
    elif sha != m['sha256']: raise IdentityMismatch(f'{f}: sha256 {sha} != pinned {m["sha256"]}')
    if m['layer'] == 'i5':  # cross-check the I5 selection manifest (read-only)
        man = json.load(open(f.replace('.pt', '.manifest.json')))
        bad = [k for k, v in dict(net_sha256=sha, variant='C4r5', type='p2', method=m['method'], contract_seed=0, contract_id=I5_CONTRACT_ID).items() if man.get(k) != v]
        if bad: raise IdentityMismatch(f'{f}: I5 manifest fields differ: {bad}')
    return sha


def load(name, seed):
    model_file_ok(name, seed)
    net = p2.Emu(**p2.VARS[MODELS[(name, seed)]['variant']]).to(DEV)
    net.load_state_dict(torch.load(MODELS[(name, seed)]['path'], map_location=DEV)); return net.eval()


def enforce_gpu_cap(cap_gb=None):
    """Hard per-process allocator cap (PLAN §5: <= 6 GB per job on shared GPUs). No-op on CPU."""
    cap_gb = GPU_CAP_GB if cap_gb is None else cap_gb
    if str(DEV).startswith('cuda') and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory; frac = min(1.0, cap_gb * 2 ** 30 / tot)
        torch.cuda.set_per_process_memory_fraction(frac, 0); return frac
    return None


def _devtype(): return torch.device(DEV).type


# ---------------- runners ----------------
def eq_identity(kind, net, L, chains, burn_sw, nrec_sw, tag, prefix, net_sha=None, device_type=None):
    """net_sha / device_type: used only by the analysis/verification side to build the EXPECTED identity of a registered job."""
    return dict(schema='dz_eq_v2', kind=kind, net_state_sha256=net_sha if net_sha is not None else state_sha(net), L=int(L), chains=int(chains),
                burn_sw=int(burn_sw), nrec_sw=int(nrec_sw), rec_sw=2, tag=str(tag), prefix=str(prefix), rng_label=repr((prefix, tag, L)),
                T=float(TC), device_type=device_type or _devtype())


@torch.no_grad()
def eq_run(kind, net, L, chains, burn_sw, nrec_sw, tag, out, prefix='dz-eq', ckpt_every=20000, log=sys.stdout, stop_after=None):
    """Equilibrium at Tc. Record every 2 sweeps (emulator: every step). A = 2*sum(y) (= sum micro spins / 2), E = 4*sum_bonds y_i y_j, int32.
    Resumable: state (field, generator, records so far, identity) saved to out+'.ckpt' every ckpt_every steps. stop_after (steps) = test hook.
    Returns 'skipped' (valid final of this job exists), 'stopped' (test hook) or 'done'."""
    obs.check_series_dtype(L); assert burn_sw % 2 == 0 and nrec_sw % 2 == 0
    nb, nr = burn_sw // 2, nrec_sw // 2; ck = out + '.ckpt'; ident = eq_identity(kind, net, L, chains, burn_sw, nrec_sw, tag, prefix)
    st_ = check_final(out, ident, shapes=dict(A=(nr, chains), E=(nr, chains)))
    if st_ == 'valid': return 'skipped'
    if st_ == 'corrupt': quarantine(out, 'final failed checksum/identity/shape check', log)
    T = np.full(chains, TC)
    g = p2.gen(prefix, tag, L)
    if kind == 'truth': sm = p2.Micro(L, T, g); st = sm.init(chains)
    else: Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); st = obs.emu_init(net, L, chains, g)
    A = torch.zeros(nr, chains, dtype=torch.int32, device=DEV); E = torch.zeros_like(A); i0 = 0
    if os.path.exists(ck):
        try:
            c = torch.load(ck, map_location=DEV)
        except Exception as exc:  # unreadable checkpoint: keep it, start over
            quarantine(ck, f'unreadable checkpoint ({exc!r})', log); c = None
        if c is not None:
            if c.get('identity') != ident: raise IdentityMismatch(f'{ck}: checkpoint of another job: {c.get("identity")} vs {ident}')
            k = max(c['i'] - nb, 0)
            if tuple(c['A'].shape) != (k, chains) or tuple(c['E'].shape) != (k, chains) or not (0 < c['i'] <= nb + nr):
                raise IdentityMismatch(f'{ck}: checkpoint arrays inconsistent with its step counter')
            st = c['st']; g.set_state(c['g'].cpu() if c['g'].device.type != 'cpu' else c['g']); i0 = c['i']
            A[:k] = c['A']; E[:k] = c['E']
    t0 = time.time()
    for i in range(i0, nb + nr):
        if kind == 'truth':
            st = sm.step(sm.step(st)); y = p2.coarse(st)
        else:
            y = net.step(st, Tt, g); st = torch.cat([y[:, None], st[:, :-1]], 1)
        if i >= nb:
            j = i - nb; A[j] = (2 * y.sum((1, 2))).round().to(torch.int32); E[j] = (4 * obs.bond_sum(y)).round().to(torch.int32)
        done = i + 1
        if done % ckpt_every == 0 or (stop_after is not None and done == stop_after):
            k = max(done - nb, 0)
            torch.save(dict(st=st, g=g.get_state(), i=done, A=A[:k].clone(), E=E[:k].clone(), identity=ident), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            print(f'{os.path.basename(out)} {done}/{nb + nr} {time.time() - t0:.0f}s', file=log, flush=True)
            if stop_after is not None and done == stop_after: return 'stopped'
    save_final(out, ident, A=A.cpu().numpy(), E=E.cpu().numpy(), L=L, chains=chains, burn_sw=burn_sw, nrec_sw=nrec_sw, rec_sw=2, tag=tag, prefix=prefix)
    if os.path.exists(ck): os.remove(ck)
    return 'done'


def quench_identity(kind, net, L, chains, total_sw, tag, batch, prefix, net_sha=None, device_type=None):
    return dict(schema='dz_quench_v2', kind=kind, net_state_sha256=net_sha if net_sha is not None else state_sha(net), L=int(L), chains=int(chains),
                total_sw=int(total_sw), rec_sw=2, tag=str(tag), batch=int(batch), prefix=str(prefix), rng_label=repr((prefix, tag, L, 'b')),
                x0_label=repr((prefix + '-init', L, 'b')), T=float(TC), device_type=device_type or _devtype())


@torch.no_grad()
def quench_run(kind, net, L, chains, total_sw, tag, out, batch=256, prefix='dz-q', log=sys.stdout):
    """Infinite-T -> Tc quench. x0 per batch from label (prefix+'-init', L, b), shared by all models (paired by chain index).
    Records A at every 2 sweeps incl. t=0: [total_sw/2 + 1, chains] int32. Atomic final with identity (no partial resume: cheap)."""
    obs.check_series_dtype(L); assert chains % batch == 0 and total_sw % 2 == 0; n = total_sw // 2
    ident = quench_identity(kind, net, L, chains, total_sw, tag, batch, prefix)
    st_ = check_final(out, ident, shapes=dict(A=(n + 1, chains)))
    if st_ == 'valid': return 'skipped'
    if st_ == 'corrupt': quarantine(out, 'final failed checksum/identity/shape check', log)
    A = np.zeros((n + 1, chains), np.int32); t0 = time.time()
    for b in range(chains // batch):
        gi = p2.gen(prefix + '-init', L, b); x0 = (torch.randint(0, 2, (batch, L, L), device=DEV, generator=gi) * 2 - 1).float()
        g = p2.gen(prefix, tag, L, b); T = np.full(batch, TC); y = p2.coarse(x0); Ab = torch.zeros(n + 1, batch, dtype=torch.int32, device=DEV)
        Ab[0] = (2 * y.sum((1, 2))).round().to(torch.int32)
        if kind == 'truth': sm = p2.Micro(L, T, g); x = x0
        else: Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); ys = y[:, None].repeat(1, net.hist, 1, 1)
        for i in range(1, n + 1):
            if kind == 'truth': x = sm.step(sm.step(x)); y = p2.coarse(x)
            else: y = net.step(ys, Tt, g); ys = torch.cat([y[:, None], ys[:, :-1]], 1)
            Ab[i] = (2 * y.sum((1, 2))).round().to(torch.int32)
        A[:, b * batch:(b + 1) * batch] = Ab.cpu().numpy()
        print(f'{os.path.basename(out)} batch {b + 1}/{chains // batch} {time.time() - t0:.0f}s', file=log, flush=True)
    save_final(out, ident, A=A, L=L, chains=chains, total_sw=total_sw, rec_sw=2, tag=tag, batch=batch, prefix=prefix)
    return 'done'


# ---------------- training (C4r5h2 s2/s3, PLAN §1) ----------------
def net_finite(net, info):
    return math.isfinite(info.get('val_nll', float('nan'))) and all(bool(torch.isfinite(p).all()) for p in net.parameters())


def train_h2(seed, iters=4000, nets_dir=None, train_fn=None, log=sys.stdout):
    """p2.train('C4r5h2', seed, iters) on the pilot-2 data, no selection. Failure rule (PLAN §1, fixed before any run): a training
    run fails iff its val NLL or any parameter is non-finite (NaN/inf loss propagates to both). Then exactly one replacement with
    seed+10; if that also fails, a 'failed' manifest is written and TrainFailed is raised (dependants are blocked, not waited on)."""
    nets_dir = nets_dir or NETS; os.makedirs(nets_dir, exist_ok=True); train_fn = train_fn or p2.train
    out = os.path.join(nets_dir, f'net_C4r5h2_s{seed}.pt'); mp = out.replace('.pt', '.manifest.json')
    if os.path.exists(mp):
        man = json.load(open(mp))
        if man.get('status') == 'ok' and os.path.exists(out) and sha256_file(out) == man['net_sha256']: return man
        if man.get('status') == 'failed': raise TrainFailed(f'{mp}: training already failed permanently')
        quarantine(out, 'net/manifest mismatch', log); quarantine(mp, 'net/manifest mismatch', log)
    elif os.path.exists(out): quarantine(out, 'net without manifest (interrupted save)', log)
    for fn, sha in P2_DATA.items():  # p2.make_data would silently CREATE data in pilot2/ if missing: refuse instead
        f = os.path.join(obs.P2, fn)
        if not os.path.exists(f) or (train_fn is p2.train and sha256_file(f) != sha): raise IdentityMismatch(f'{f}: pilot-2 data missing or changed')
    attempts = []; cwd = os.getcwd()
    for s_used in (seed, seed + 10):
        t0 = time.time(); os.chdir(obs.P2)
        try:
            net, info = train_fn('C4r5h2', s_used, iters)
        finally:
            os.chdir(cwd)
        ok = net_finite(net, info); attempts.append(dict(seed=s_used, val_nll=info.get('val_nll'), finite=ok, train_s=time.time() - t0))
        print(f'train C4r5h2 seed {seed}: attempt seed {s_used} finite={ok} val_nll={info.get("val_nll")}', file=log, flush=True)
        if ok: break
    base = dict(variant='C4r5h2', seed_requested=seed, iters=iters, attempts=attempts, data_sha256=P2_DATA,
                p2_sha256=sha256_file(os.path.join(obs.P2, 'p2.py')), rule='non-finite val NLL or parameter -> seed+10 once; then failed')
    if not attempts[-1]['finite']:
        write_json_atomic(mp, dict(base, status='failed', written_utc=utc())); raise TrainFailed(f'C4r5h2 seed {seed}: both {seed} and {seed + 10} non-finite')
    buf = out + f'.tmp.{os.getpid()}'; torch.save(net.state_dict(), buf); os.replace(buf, out)
    man = dict(base, status='ok', seed_used=attempts[-1]['seed'], replaced=len(attempts) > 1, info=info, net_sha256=sha256_file(out), written_utc=utc())
    write_json_atomic(mp, man); return man


class TrainFailed(RuntimeError):
    pass


# ---------------- estimators ----------------
def wmat(C, nb=NB, seed=0):
    return np.random.RandomState(seed).multinomial(C, np.full(C, 1. / C), size=nb).astype(np.float64) / C


def m2_series(A, L): return (2 * A.astype(np.float64) / L ** 2) ** 2


ACOV_CHUNK = int(os.environ.get('ACOV_CHUNK', 16))


def acov_chunked(x, maxlag, mu, chunk=None):
    """obs.acov_chains (unchanged code, per-chain FFT autocovariance) applied to chain chunks. Each chain's result depends only on its
    own column, so the concatenation equals the one-shot call (same formula; FFT rounding only). Peak memory ~ 48 * nf * chunk bytes
    with nf = next pow2 >= 2n (L128 truth: n = 753 500, nf = 2^21 -> 1.6 GB at chunk 16, vs ~19 GB for 192 chains at once)."""
    chunk = chunk or ACOV_CHUNK; x = np.asarray(x); mu = np.asarray(mu)
    return np.concatenate([obs.acov_chains(x[:, c0:c0 + chunk], maxlag, mu[c0:c0 + chunk]) for c0 in range(0, x.shape[1], chunk)])


def tau_m2_full(A, L, rec_sw=2, maxlag=None, W=None, boot_chunk=100):
    """tau_int(m^2) in sweeps from series A [n, C]. Returns dict(point, boot, closed, boot_closed_frac)."""
    x = m2_series(A, L); n, C = x.shape; maxlag = maxlag or n // 4
    g = acov_chunked(x, maxlag, np.full(C, x.mean())); del x
    tp, _, ok = obs.tau_int(g.mean(0)); W = wmat(C) if W is None else W
    tb, cl = [], []
    for r0 in range(0, W.shape[0], boot_chunk):  # bootstrap in row blocks: [boot_chunk, maxlag] instead of [NB, maxlag]
        for gb in W[r0:r0 + boot_chunk] @ g:
            t_, _, o_ = obs.tau_int(gb); tb.append(t_); cl.append(o_)
    return dict(point=tp * rec_sw, boot=np.array(tb) * rec_sw, closed=bool(ok), boot_closed_frac=float(np.mean(cl)))


def tau_m2(A, L, rec_sw=2, maxlag=None, W=None):
    """Backward-compatible: (point, bootstrap samples, window_closed)."""
    r = tau_m2_full(A, L, rec_sw, maxlag, W); return r['point'], r['boot'], r['closed']


def ols_slope(x, Y):
    """x [k], Y [..., k] -> slope [...]."""
    x = np.asarray(x, float); xc = x - x.mean(); return (np.asarray(Y) - np.asarray(Y).mean(-1, keepdims=True)) @ xc / (xc @ xc)


def z_tau(Ls, taus):
    """taus: list over L of arrays (point or bootstrap samples, same length). z = OLS slope of ln tau vs ln L (an effective exponent
    over the fitted sizes, not the asymptotic z)."""
    return ols_slope(np.log(Ls), np.log(np.stack(taus, -1)))


def qgrid(total_sw):
    g = []; p = 1
    while 4 * p <= total_sw:
        g += [4 * p] + ([6 * p] if 6 * p <= total_sw else []); p *= 2
    return np.array(sorted(set(g)))


def z_quench(A, L, window, W=None, rec_sw=2):
    """z_q = 1.75 / slope of ln<m^2>(t) vs ln t over grid points in window (effective exponent in that window, not asymptotic z).
    Returns (point, bootstrap samples or None)."""
    tg = qgrid((A.shape[0] - 1) * rec_sw); tg = tg[(tg >= window[0]) & (tg <= window[1])]
    m2 = m2_series(A[tg // rec_sw], L)  # [k, C]
    with np.errstate(divide='ignore', invalid='ignore'):
        pt = 1.75 / ols_slope(np.log(tg), np.log(m2.mean(1)))
        bs = None if W is None else 1.75 / ols_slope(np.log(tg), np.log(W @ m2.T))
    return float(pt), bs


def ci(x): return [float(v) for v in np.percentile(x, [2.5, 97.5])]


# ---------------- gates (PLAN §3a, fixed 2026-10-19 before any main run) ----------------
GATE = dict(drift_max=0.05, boot_closed_min=0.95, nrec_per_tau_min=50., burn_per_tau_min=10., quench_min_points=4)


def tau_gates(r, A, L, nrec_sw, burn_sw):
    """Unit gate for one tau_int(m^2) estimate. r = tau_m2_full(...). Returns dict(passed, checks, drift)."""
    m2 = m2_series(A, L); h = m2.shape[0] // 2; drift = float(abs(m2[:h].mean() / m2[h:].mean() - 1))
    tp, tb = r['point'], r['boot']
    fin = bool(math.isfinite(tp) and tp > 0 and np.all(np.isfinite(tb)) and np.all(tb > 0))
    checks = dict(finite_positive=fin, window_closed=bool(r['closed']), boot_window_closed=r['boot_closed_frac'] >= GATE['boot_closed_min'],
                  stationary=bool(math.isfinite(drift) and drift <= GATE['drift_max']),
                  estimable=bool(fin and nrec_sw >= GATE['nrec_per_tau_min'] * tp and burn_sw >= GATE['burn_per_tau_min'] * tp))
    return dict(passed=all(checks.values()), checks=checks, drift=drift)


def quench_gates(A, L, window, zp, zb, rec_sw=2):
    tg = qgrid((A.shape[0] - 1) * rec_sw); tg = tg[(tg >= window[0]) & (tg <= window[1])]
    m2 = m2_series(A[tg // rec_sw], L).mean(1)
    checks = dict(enough_points=len(tg) >= GATE['quench_min_points'], m2_finite_positive=bool(np.all(np.isfinite(m2)) and np.all(m2 > 0)),
                  finite_positive=bool(math.isfinite(zp) and zp > 0 and zb is not None and np.all(np.isfinite(zb)) and np.all(zb > 0)))
    return dict(passed=all(checks.values()), checks=checks)


# ---------------- decision rules (PLAN §3) ----------------
def decide_z(ci95, point, margin=0.10, small=0.05):
    lo, hi = ci95
    if lo >= -margin and hi <= margin: return 'AGREE'
    if (lo > 0 or hi < 0) and abs(point) >= small: return 'DIFFER'
    return 'UNRESOLVED'


def decide_memory(diff_abs_ci, bh_ci, lo=math.log(0.95), hi=math.log(1.05)):
    a = diff_abs_ci[0] > 0; b = bh_ci[0] >= lo and bh_ci[1] <= hi
    return 'MEMORY_REMOVES_BIAS' if a and b else 'MEMORY_REDUCES_BIAS' if a else 'NOT_CONFIRMED'


def gated(units, decide, *args):
    """Gate first: every unit the estimand uses must pass, else NOT_ASSESSABLE (never re-averaged over the remaining seeds).
    units: {name: gate dict}. Returns (decision, failing unit names)."""
    bad = sorted(k for k, v in units.items() if not v['passed'])
    if bad: return 'NOT_ASSESSABLE', bad
    try:
        if not all(np.all(np.isfinite(np.asarray(a, float))) for a in args): return 'NOT_ASSESSABLE', ['non-finite estimate']
    except (TypeError, ValueError):
        pass
    return decide(*args), []


def _model_of(name):
    return None if name == 'truth' else name


if __name__ == '__main__':
    a = sys.argv[1:]; mode = a[0]; t0 = time.time(); enforce_gpu_cap()
    try:
        if mode == 'eq':  # eq KIND(truth|C4r5|C4r5h2|I5H1) SEED L CHAINS BURN NREC [PREFIX]
            name, seed, L, C, b, n = a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]); pre = a[7] if len(a) > 7 else 'dz-eq'
            tag = 'truth' if name == 'truth' else f'{name}_s{seed}'
            r = eq_run('truth' if name == 'truth' else 'emu', None if name == 'truth' else load(name, seed), L, C, b, n, tag,
                       os.path.join(RAW, f'{pre}_{tag}_L{L}.npz'), prefix=pre, ckpt_every=int(os.environ.get('DZ_CKPT_EVERY', 20000)))
        elif mode == 'quench':  # quench NAME SEED L CHAINS TOTAL [PREFIX]
            name, seed, L, C, tot = a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]); pre = a[6] if len(a) > 6 else 'dz-q'
            tag = 'truth' if name == 'truth' else f'{name}_s{seed}'
            r = quench_run('truth' if name == 'truth' else 'emu', None if name == 'truth' else load(name, seed), L, C, tot, tag,
                           os.path.join(RAW, f'{pre}_{tag}_L{L}.npz'), prefix=pre)
        elif mode == 'verify':  # verify <job words> : check-only (re-audit §7 reconcile); exit 0 valid, 10 missing, 11 corrupt, 3 mismatch, 12 model error
            r, det = verify_job(' '.join(a[1:])); print('VERIFY', r, det, flush=True)
            sys.exit(dict(valid=0, missing=10, corrupt=11, mismatch=3, model_error=12)[r])
        elif mode == 'train':  # train SEED : p2.train('C4r5h2', SEED, 4000) on the pilot-2 data (pilot2/ read-only)
            r = train_h2(int(a[1])); print(json.dumps({k: r[k] for k in ('seed_requested', 'seed_used', 'replaced', 'net_sha256')}))
        else:
            raise SystemExit(f'unknown mode {mode}')
    except IdentityMismatch as exc:
        print('IDENTITY_MISMATCH', exc, flush=True); sys.exit(3)
    except TrainFailed as exc:
        print('TRAIN_FAILED', exc, flush=True); sys.exit(4)
    print('DONE', *a, r, f'{time.time() - t0:.0f}s', flush=True)
