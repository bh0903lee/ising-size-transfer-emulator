"""N8 driven_xi: correlation length under periodic temperature driving and a period scan (PLAN.md r4).

Usage:  python dxi.py <stage> --cfg cfg.json --out OUT
        stages: bench [--only mpnn] | plan | small | emu | baseline | lock | truth | score | worker | driver | statuscheck
(The first call writes OUT/cfg_effective.json; later calls must use the identical config; the lock hashes it.)

STAGE -> PLAN SECTION
  bench     s8   dedicated-card seconds per block / record of every configuration (C4r5 L128 x 1320, L256 x 660, MPNN
                 L128 x 1320 with compile warm-up timed separately, microscopic sizes), implied cost of every job, the
                 stop rule (non-MPNN total) and the MPNN inclusion as computed numbers (OUT_bench/bench.json).
  plan      s8   job list; first use fixes OUT/pred/DROPPED.json (stop rule + MPNN inclusion with the measured rate),
                 decided from the benchmark only, before any result; the file is in the locked prediction set.
  small     s3   microscopic runs L = 8, 16, 24 of the same drive (baseline inputs, tier B)  -> pred/small_P*_L*.npz
  emu       s2-3 learned-model rollouts: C4r5 emulators (h2h.load_trained) and N3's MPNN (mlb.load_net), import only,
                 both checked against the same contract                                     -> pred/{emu,mpnn}_s*_P*_L*.npz
  baseline  s5   FSS_t (proto.fss_t_predict), SA, two-term NNLS, crossover NNLS              -> pred/base_P*_L*.npz
  lock      s7   h2hlib.lock.create over pred/** + cfg + PLAN.md + this file + imported libraries + nets + bench.json
  truth     s7   refuses without LOCK.json; RNG role 'truth|<sha16>'; lock_sha in every npz   -> truth/truth_P*_L*.npz
  score     s5-7 phase states, estimators, paired contrasts, bootstrap, tables A-C, figures, I9/N3 reproducibility
  worker    s8   claims and runs jobs on one GPU; publication by the invariants listed above `worker` (results are
                 never moved or overwritten; first published result wins; done markers by exclusive link; per-attempt
                 pending records and checkpoints); a job never reruns on a card where it failed and is given up
                 after failing on 3 distinct cards; small/emu any time, truth only after the lock (TRUTH_GO)
  driver    s7   (small || emu) -> baseline -> lock -> truth -> score; OUT/STATUS.json with per-job progress, monotonic
                 stall alarms and conflicts (no kills), hashes each result once, OUT/DONE or OUT/FAILED
  statuscheck s7 external watch: exit 0 ok/DONE, 2 FAILED, 3 FATAL conflict, 1 stale/unreadable, 4 alarms

PLAN r4: every phase gets one xi state (valid / over_quarter / l128_l256_disagree / noisy / undefined_nonOZ /
undefined_low); xi_valid_max and the ratios /24, /128, /10 come only from valid phases (pointwise, not
selection-adjusted; no bound is derived from the other states); R_half is a separate length; interpretations are
descriptive: s labels with delta (first condition first), training-size wording from a simultaneous max-|t| bootstrap
band over the fixed valid set (sim_band / train_label), paired baseline-model contrasts labelled by the sign of their
interval (the truth-noise floor only as an auxiliary flag).

RUNNER (s4, s7 tests 1-2). run_driven reproduces proto.run_protocol operation for operation (same generator label,
initial state, burn at T_0 := T_k[0], block-held schedule, record alignment), so m and ec are bit-identical, and it
additionally records, at every record time and per chain, S10 S11 S20 S30 S40 (mode powers P_k = |sum_r y e^{-ik.r}|^2
/ l^2, float64 FFT, Q2Meter normalisation), s0 = sum_{k != 0} P_k and s1 = sum_k |k| P_k (exactly Q2Meter's
expressions), and the chain-mean 2D <P_k> (rfft half; `Sk`). `SkA` is the same mean over the fixed stratified half
(chain // 3) % 2 == 0 - an addition to the plan that makes a half-split noise floor of R_half possible.
The run is cut at cycle boundaries and every seg_max blocks; kernel_run re-initialises its history from the state,
which is exact because kernel.hist == 1 (asserted); a checkpoint stores state, generator state and the records so far.

INFORMATION FLOW (s7). small / emu / baseline open only cfg, the nets (+ manifests, contract.json) and pred/small_*.
Nothing but `score` opens truth/, studies/protocol/MAIN_OUT or studies/ml_baselines/MAIN_OUT/i9 results.
Reused code is imported, never edited.
"""
import argparse
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
sys.path.insert(0, str(P3 / 'shared/scale' / 'src')); sys.path.insert(0, str(NEXT / 'protocol'))
import proto  # noqa: E402  (adds headtohead and inhomog to sys.path)
from proto import cycle_areas, cycle_of, fss_t_predict, periodic_test, phase_curves, schedule  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run, micro_run  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402
from h2hlib.sim import DEV, TAU, Micro, coarse, coarse_energy, gen, seed_of  # noqa: E402
import h2h  # noqa: E402
import inh  # noqa: E402
from b1.quench import Q2Meter, R_from_sums, shell_map  # noqa: E402

HOST = socket.gethostname()
REC = ('m', 'ec', 'S10', 'S11', 'S20', 'S30', 'S40', 's0', 's1')
BASE = ('fss_t', 'sa', 'two', 'cross')
LIBS = [NEXT / 'protocol' / 'proto.py', NEXT / 'inhomog' / 'inh.py', P3 / 'shared/scale' / 'src' / 'b1' / 'quench.py',
        P3 / 'shared/scale' / 'src' / 'b1' / 'common.py', P3 / 'shared/main' / 'src' / 'sim.py', P3 / 'shared/main' / 'src' / 'jobs.py',
        P3 / 'shared/main' / 'src' / 'calib.py']   # the last three: imported (unused) by b1/common.py; locked and listed for the freeze (MINOR 2)
MLB = NEXT / 'ml_baselines'
LIBS += [MLB / 'mlb.py'] + sorted((MLB / 'mlblib').glob('*.py'))   # MPNN kernels (import only)


# ------------------------------------------------------------------------------------------------ design (s3)

def proto_of(cfg, P):
    r = next(x for x in cfg['periods'] if x['P'] == P)
    return dict(name=f'P{P}', **cfg['drive'], period=P, n_periods=r['n'], rec_every=r['rec_every'], burn=cfg['burn'],
                window_start=r['window_start'])


def window(p):
    return list(range(p['window_start'], p['n_periods']))


def family_of(cfg, role):
    k = cfg['kernels'].get(role)
    return 'micro' if k is None else k.get('family', 'emu')


def jobs(cfg, drop=None):
    """Every job (role, P, L) of the design, minus the stop-rule drops and outside the locked MPNN inclusion.
    stage: small | emu (every learned model: C4r5 emulators and MPNN) | truth; family: micro | emu | mpnn."""
    drop = drop or dict(P=[], emu_big=False, mpnn_jobs=[]); eb = cfg['emu_big']; mp = cfg.get('mpnn'); J = []
    inc = {(int(a), int(b)) for a, b in drop.get('mpnn_jobs', [])}
    for r in cfg['periods']:
        P = r['P']
        if P in drop['P']:   # S3 (r4): a period dropped by the stop rule loses its MPNN jobs too (no truth, no evaluation)
            continue
        if mp:   # MPNN: own inclusion rule and budget
            J += [dict(stage='emu', role=f'mpnn_s{s}', P=P, L=mp['L'], chains=mp['chains']) for s in mp['seeds'] if (P, s) in inc]
        J += [dict(stage='small', role='small', P=P, L=L, chains=cfg['chains']) for L in cfg['small_sizes']]
        J += [dict(stage='emu', role=f'emu_s{s}', P=P, L=cfg['emu']['L'], chains=cfg['chains']) for s in cfg['emu']['seeds']]
        if P in eb['P'] and not drop['emu_big']:
            J += [dict(stage='emu', role=f'emu_s{s}', P=P, L=eb['L'], chains=eb['chains']) for s in eb['seeds']]
        J += [dict(stage='truth', role='truth', P=P, L=L, chains=cfg['chains']) for L in cfg['truth_sizes']]
    for j in J:
        p = proto_of(cfg, j['P']); j['id'] = f"{j['role']}_P{j['P']}_L{j['L']}"; j['family'] = family_of(cfg, j['role'])
        j['file'] = ('truth/' if j['stage'] == 'truth' else 'pred/') + j['id'] + '.npz'
        j['blocks'] = cfg['burn'] + p['period'] * p['n_periods'] // TAU; j['nrec'] = len(schedule(p)[1])
    return J


def bench_key(j):
    return f"{j['family']}_L{j['L']}_B{j['chains']}"


def job_cost(j, bench):
    c = bench['configs'][bench_key(j)]
    return j['blocks'] * c['s_per_block'] + j['nrec'] * c['s_per_record']


def all_mpnn(cfg):
    return [[r['P'], s] for r in cfg['periods'] for s in cfg['mpnn']['seeds']]


def mpnn_decision(cfg, bench):
    """PLAN r3 MPNN inclusion rule, from the dedicated-card benchmark only (before any result): <= fast_max_s_per_block
    -> every period x every seed; otherwise every seed x slow_P, plus `extra` (P, seed) if its estimate <= extra_max_h.
    Returns dict(mpnn_jobs, rate, rule, gpu_h, longest_job_h) - the GPU-h are computed from the same benchmark."""
    if not cfg.get('mpnn'):
        return dict(mpnn_jobs=[], rate=None, rule='no MPNN in cfg')
    mp = cfg['mpnn']; inc = mp['inclusion']; c = (bench or {}).get('configs', {}).get(inc['bench_key'])
    if c is None:
        raise RuntimeError(f"MPNN inclusion needs the benchmark entry {inc['bench_key']} in {cfg['stop_rule'].get('bench')} (run: dxi.py bench --only mpnn)")
    rate = c['s_per_block']; full = all_mpnn(cfg)
    one = lambda P, s: next(x for x in jobs(cfg, dict(P=[], emu_big=False, mpnn_jobs=[[P, s]])) if x['role'] == f'mpnn_s{s}' and x['P'] == P)
    hours = lambda P, s: job_cost(one(P, s), bench) / 3600
    if rate <= inc['fast_max_s_per_block']:
        sel, why = full, f"rate {rate:.3f} s/block <= {inc['fast_max_s_per_block']}: all periods x all seeds"
    else:
        sel = [[P, s] for P in inc['slow_P'] for s in mp['seeds']]; eP, es = inc['extra']; h = hours(eP, es)
        why = f"rate {rate:.3f} s/block > {inc['fast_max_s_per_block']}: seeds x P {inc['slow_P']}"
        if h <= inc['extra_max_h']:
            sel.append([eP, es]); why += f"; + P{eP} seed {es} (estimate {h:.1f} h <= {inc['extra_max_h']} h)"
        else:
            why += f"; P{eP} seed {es} not included (estimate {h:.1f} h > {inc['extra_max_h']} h)"
    hs = {f'P{P}_s{s}': hours(P, s) for P, s in sel}
    return dict(mpnn_jobs=sel, rate_s_per_block=rate, rule=why, gpu_h=sum(hs.values()), job_h=hs, longest_job_h=max(hs.values()) if hs else 0.)


def dropped(cfg, out):
    """Stop rule (s8) and MPNN inclusion (PLAN r3): fixed once, from the benchmark only, before any job runs; lives in
    pred/ and is locked. The stop rule's total excludes MPNN (separate budget)."""
    f = out / 'pred' / 'DROPPED.json'
    if not f.exists():
        sr = cfg['stop_rule']; d = dict(P=[], emu_big=False, rule=sr, total_gpu_h=None, mpnn_jobs=[]); b = None
        if sr.get('bench'):
            b = json.loads(inh.resolve_from(HERE, sr['bench']).read_text()); d['total_gpu_h'] = b['total_gpu_h']
            if b['total_gpu_h'] > sr['max_gpu_h']:
                d.update(P=list(sr['drop_P']), emu_big=bool(sr['drop_emu_big']))
        if cfg.get('mpnn'):
            md = mpnn_decision(cfg, b) if b is not None else dict(mpnn_jobs=all_mpnn(cfg), rule='no benchmark configured (tests): all periods x seeds')
            d['mpnn_jobs'] = [x for x in md['mpnn_jobs'] if x[0] not in d['P']]; d['mpnn_decision'] = md
            d['mpnn_dropped_by_stop_rule'] = [x for x in md['mpnn_jobs'] if x[0] in d['P']]
        f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f'.DROPPED.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}')
        tmp.write_text(json.dumps(d, indent=1))
        try:
            os.link(tmp, f)          # atomic exclusive create: the first writer wins
        except FileExistsError:
            pass
        tmp.unlink()
    return json.loads(f.read_text())


def base_files(cfg, drop):
    return [f"pred/base_P{r['P']}_L{L}.npz" for r in cfg['periods'] if r['P'] not in drop['P'] for L in cfg['truth_sizes']]


# ------------------------------------------------------------------------------------------------ measurement (s4)

class SkMeter:
    """Per-chain mode powers and Q2Meter sums of the coarse field y [B, l, l], and chain-mean <P_k> (rfft half)."""

    def __init__(s, L, B, chunk=256):
        s.l = L // 2; s.q = Q2Meter(L, DEV); s.chunk = chunk; s.lh = s.l // 2 + 1
        s.half = (torch.arange(B, device=DEV) // 3) % 2 == 0; s.nA = int(s.half.sum())

    def __call__(s, y):
        B, l = y.shape[0], s.l; o = {k: torch.full((B,), float('nan'), device=y.device) for k in REC[2:]}
        sk = torch.zeros(l, s.lh, dtype=torch.float64, device=y.device); ska = torch.zeros_like(sk)
        for a in range(0, B, s.chunk):
            P = torch.fft.fft2(y[a:a + s.chunk].to(torch.float64)).abs() ** 2 / l ** 2; F = P.reshape(P.shape[0], -1)
            c = slice(a, a + P.shape[0])
            o['s0'][c] = (F.sum(1) - F[:, 0]).float(); o['s1'][c] = (F * s.q.k).sum(1).float()
            o['S11'][c] = ((P[:, 1, 1] + P[:, 1, l - 1]) / 2).float()
            for n in (1, 2, 3, 4):
                if n <= l // 2:   # modes beyond the Nyquist index alias (tiny lattices only): left NaN
                    o[f'S{n}0'][c] = ((P[:, n, 0] + P[:, 0, n]) / 2).float()
            H = P[:, :, :s.lh]; sk += H.sum(0); ska += H[s.half[c]].sum(0)
        return o, (sk / B).float(), (ska / max(s.nA, 1)).float()


# ------------------------------------------------------------------------------------------------ runner (s4, s7)

class Interrupted(RuntimeError):
    pass


def _enc(x):
    y = (x * 2).round()
    return ('i8', y.to(torch.int8).cpu()) if torch.equal(y / 2, x) else ('f32', x.cpu())


def _dec(e):
    return (e[1].to(DEV).float() / 2) if e[0] == 'i8' else e[1].to(DEV)


@torch.no_grad()
def run_driven(kind, kernel, L, p, chains, burn, label, J2=0., ckpt=None, ckpt_min_s=0., seg_max=1000, segmented=True,
               stop_after=None, chunk=256, log=None, progress=None, remove_ckpt=True, resume=None, abort=None, lineage=None, who=None):
    """kind 'truth' (microscopic) or 'emu' (any hist-1 kernel). label: RNG label tuple -> gen(*label). Returns dict(t, T,
    m, ec, S10..S40, s0, s1 [nrec, B] float32, Sk, SkA [nrec, l, l//2+1] float32).
    Segments end at every cycle boundary and at least every seg_max blocks (S7); a checkpoint (state, generator,
    records) is written at a segment end when ckpt_min_s has passed. resume: checkpoint paths to resume from (default
    [ckpt]); the readable one with the matching run signature and the largest block index is used, read only (B3: a
    checkpoint of any attempt is a valid state of the same trajectory). abort: threading.Event checked after EVERY
    block (a displaced worker stops within one block). progress(k, N) after every segment. stop_after=n raises
    Interrupted after n segments (tests). remove_ckpt=False: the caller removes its checkpoint after the result is
    published (S3). lineage (M3, r4): a list filled with the checkpoint lineage - every saved checkpoint records
    {host, gpu, device, token, k} (who) and a resume adds {resumed_from, k0}; it is returned through this list (the
    caller puts it in the run / pending / done JSON), never into the arrays, so the npz bytes stay deterministic."""
    Tk, rec, ts = schedule(p); B = chains; K = len(Tk); l = L // 2; N = burn + K; g = gen(*label)
    want = {int(k): i for i, k in enumerate(rec)}; meter = SkMeter(L, B, chunk)
    R = {k: torch.zeros(len(rec), B, device=DEV) for k in REC}
    Sk = torch.zeros(len(rec), l, l // 2 + 1, device=DEV); SkA = torch.zeros_like(Sk)
    T0 = torch.full((B,), float(Tk[0]), device=DEV)
    sched = lambda k: T0 if k < burn else torch.full((B,), float(Tk[k - burn]), device=DEV)

    def obs(k, y):
        if abort is not None and abort.is_set():
            raise Interrupted(f'aborted at block {k + 1} (claim lost)')
        i = want.get(k - burn)
        if i is not None:
            R['m'][i] = y.mean((1, 2)); R['ec'][i] = coarse_energy(y)
            o, a, b = meter(y); Sk[i] = a; SkA[i] = b
            for q, v in o.items():
                R[q][i] = v
    cyc = p['period'] // TAU; cuts = [N]
    if segmented:
        if kind != 'truth' and kernel.hist != 1:
            raise RuntimeError('segmented rollout needs kernel.hist == 1 (kernel_run re-initialises the history)')
        cuts = sorted(set(range(seg_max, N, seg_max)) | {burn + c * cyc for c in range(p['n_periods'] + 1)} - {0})
    sig = repr((kind, L, B, burn, J2, sorted(p.items()), tuple(label))); k0 = 0; x = None
    sm = Micro(L, np.full(B, Tk[0]), g, J2=J2) if kind == 'truth' else None
    best = None
    for cp in (resume if resume is not None else ([ckpt] if ckpt else [])):
        if not Path(cp).exists():
            continue
        try:
            ck = torch.load(cp, map_location='cpu', weights_only=False)
        except Exception as e:   # truncated or vanished file: ignore
            print('checkpoint unreadable, ignored:', cp, e, flush=True); continue
        if ck.get('sig') == sig and (best is None or ck['k'] > best['k']):
            best = ck; best['_path'] = Path(cp).name
    if best is not None:
        ck = best; k0 = ck['k']; nr = ck['nr']; x = _dec(ck['state']); g.set_state(ck['gen'])
        lin = list(ck.get('lineage', [])) + [dict(resumed_from=ck['_path'], k0=k0)]
        for q in REC:
            R[q][:nr] = ck['R'][q].to(DEV)
        Sk[:nr] = ck['Sk'].to(DEV); SkA[:nr] = ck['SkA'].to(DEV)
        if log:
            log(f'resumed at block {k0}/{N}')
        if progress:
            progress(k0, N)
    if x is None:
        x = sm.init(B) if kind == 'truth' else kernel_init_eq(B, l, g)
    if best is None:
        lin = []
    last = time.time(); nseg = 0
    for c in cuts:
        if c <= k0:
            continue
        b0 = k0
        if kind == 'truth':
            x = micro_run(sm, x, c - b0, lambda j: sched(b0 + j), lambda j, xx: obs(b0 + j, coarse(xx)))
        else:
            x = kernel_run(kernel, x, c - b0, lambda j: sched(b0 + j), g, lambda j, y: obs(b0 + j, y))
        k0 = c; nseg += 1; stop = stop_after is not None and nseg >= stop_after and k0 < N
        if ckpt and k0 < N and (stop or time.time() - last >= ckpt_min_s):
            nr = int(np.searchsorted(rec, k0 - burn)); tmp = str(ckpt) + f'.{HOST}.{os.getpid()}.tmp'
            lin.append(dict(who or {}, host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), k=k0))
            torch.save(dict(sig=sig, k=k0, nr=nr, lineage=lin, state=_enc(x), gen=g.get_state(), R={q: v[:nr].cpu() for q, v in R.items()},
                            Sk=Sk[:nr].cpu(), SkA=SkA[:nr].cpu()), tmp)
            os.replace(tmp, ckpt); last = time.time()
        if log:
            log(f'block {k0}/{N}')
        if progress:
            progress(k0, N)
        if stop:
            raise Interrupted(f'stopped after {nseg} segments at block {k0}')
    if remove_ckpt and ckpt and Path(ckpt).exists():
        os.remove(ckpt)
    if lineage is not None:
        lineage[:] = lin
    return dict(t=ts, T=Tk[rec], **{q: v.cpu().numpy() for q, v in R.items()}, Sk=Sk.cpu().numpy(), SkA=SkA.cpu().numpy())


_KERNELS = {}


def _mlb():
    if str(NEXT / 'ml_baselines') not in sys.path:
        sys.path.insert(0, str(NEXT / 'ml_baselines'))
    import mlb  # noqa: E402  (studies/ml_baselines, import only)
    from mlblib import numerics
    return mlb, numerics


def kernel_of(cfg, name):
    """Learned kernel by name. The file hash must equal the one frozen in cfg, provenance is verified by the owning
    library against the manifest (h2h.load_trained for the C4r5 emulators; mlb.load_net for N3's MPNN: net hash,
    contract id, J2, train sizes), and the training contract must be cfg['contract_id'] (the one of the emulators).
    MPNN additionally requires N3's declared runtime flags on CUDA. Returns (kernel, sha256 measured now)."""
    if name not in _KERNELS:
        mc = cfg['kernels'][name]; path = inh.resolve_from(HERE, mc['net']); sha = lock.sha256(path)
        if sha != mc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {mc["sha256"]}')
        C = Contract(inh.resolve_from(HERE, cfg['contract']), verify=False)
        if contract_id(C.dir) != cfg['contract_id']:
            raise RuntimeError(f"contract {C.dir} has id {contract_id(C.dir)}, cfg says {cfg['contract_id']}")
        if mc['type'] == 'mlb':
            mlb, NUM = _mlb(); k, man = mlb.load_net(path.parent, name, C, chunk=0); cid = man['contract_id']
            if DEV == 'cuda':
                NUM.check_runtime()
        else:
            k, prov = h2h.load_trained(dict(type=mc['type'], variant=mc['variant']), path, C)
            if not prov.get('headline'):
                raise RuntimeError(f'{name}: provenance not verified: {prov}')
            cid = prov['provenance']['contract_id']
        if cid != cfg['contract_id'] or getattr(k, 'hist', None) != 1:
            raise RuntimeError(f'{name}: training contract {cid} != {cfg["contract_id"]} or hist != 1')
        _KERNELS[name] = (k, sha)
    return _KERNELS[name]


def savez_det(path, **arrs):
    """np.savez with fixed zip timestamps and order: the same arrays give the same bytes (npz are deterministic;
    run-specific facts such as host, GPU and timing live in the done JSON). Readable by np.load."""
    import zipfile
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for k in sorted(arrs):
            zi = zipfile.ZipInfo(k + '.npy', date_time=(1980, 1, 1, 0, 0, 0)); zi.external_attr = 0o644 << 16
            with z.open(zi, 'w', force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arrs[k]), allow_pickle=False)


def _stage_tmp(out, rel, arrs):
    (out / 'tmp').mkdir(exist_ok=True); (out / rel).parent.mkdir(parents=True, exist_ok=True)
    tmp = out / 'tmp' / f'{Path(rel).stem}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}.npz'; savez_det(tmp, **arrs); return tmp


def _link(tmp, dst):
    """Publish by exclusive hard link (never overwrites). Returns True if published, False if dst already existed."""
    try:
        os.link(tmp, dst); return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def _savez(out, rel, **arrs):
    """Deterministic write + exclusive publish (baseline predictions). An existing file is kept, never overwritten."""
    return _link(_stage_tmp(out, rel, arrs), out / rel)


def _tmp_json(path, obj):
    t = path.with_name(f'.{path.name}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp')
    with open(t, 'w') as f:
        json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    return t


def _put_json(path, obj):
    """Complete JSON written to a unique tmp, then renamed over `path` (heartbeats, owner, fail, pending, conflict)."""
    os.replace(_tmp_json(path, obj), path)


def _link_json(path, obj):
    """Complete JSON published by exclusive link (done markers): True if created, False if `path` already existed."""
    return _link(_tmp_json(path, obj), path)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def truth_tag(out):
    """('truth|<sha16>', sha) - refuses without LOCK.json (s7)."""
    if not (out / 'LOCK.json').exists():
        raise RuntimeError('truth refuses to run without LOCK.json (run the lock stage after all predictions)')
    d = lock.current_sha(out / 'LOCK.json'); return f'truth|{d[:16]}', d


def ckpts_of(out, j):
    """Checkpoints of every attempt of a job (ckpt/<id>.<token>.pt)."""
    return sorted((out / 'ckpt').glob(f"{j['id']}.*.pt"))


def run_job(cfg, out, j, token, log=None, progress=None, abort=None):
    """Computes one job. Writes only its own checkpoint ckpt/<id>.<token>.pt and resumes from the most advanced valid
    checkpoint of ANY attempt (read only). Returns (arrays for the npz incl. the deterministic meta, run facts for the
    done JSON). Nothing is written to pred/ or truth/ here."""
    p = proto_of(cfg, j['P']); jc = cfg['jobs']; extra = {}; kernel = None; role = j['role']
    meta = dict(job=j['id'], chains=j['chains'], burn=cfg['burn'], protocol=p, family=j['family'])
    if j['stage'] == 'truth':
        role, d = truth_tag(out); extra['lock_sha'] = d
    elif j['stage'] == 'emu':
        kernel, meta['net_sha256'] = kernel_of(cfg, role)
    label = (cfg['rng_root'], role, f"P{j['P']}", j['L']); t0 = time.time(); (out / 'ckpt').mkdir(exist_ok=True); lin = []
    r = run_driven('emu' if j['stage'] == 'emu' else 'truth', kernel, j['L'], p, j['chains'], cfg['burn'], label, J2=cfg['J2'],
                   ckpt=out / 'ckpt' / f"{j['id']}.{token}.pt", resume=ckpts_of(out, j), ckpt_min_s=jc['ckpt_min_s'], seg_max=jc['seg_max'],
                   chunk=cfg['fft_chunk'], log=log, progress=progress, remove_ckpt=False, abort=abort, lineage=lin,
                   who=dict(token=token, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'))
    meta['rng_label'] = repr(label)
    run = dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
               device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', seconds_this_attempt=time.time() - t0, checkpoint_lineage=lin)
    return dict(meta=json.dumps(meta, sort_keys=True), **extra, **r), dict(meta, **run)


# ------------------------------------------------------------------------------------------------ worker (s8)
# INVARIANTS (PLAN r3 / verify_audit_r2 B3; they hold under any interleaving of workers on both hosts):
#   * a result file in pred/ or truth/ is created only by an exclusive os.link of a complete file and is never moved,
#     renamed or overwritten; the first published result of a job is THE result;
#   * done/<id>.json is a complete JSON created only by exclusive link; its sha256 is that of the published file as
#     re-read after publication; a done whose sha differs from the file is a FATAL conflict (loud stop, files kept);
#   * a different duplicate (same RNG stream on another card, possibly different bits) is recorded in conflict/ and the
#     first result is kept (information, not a failure);
#   * pending records and checkpoints are per attempt (token) and nobody deletes another attempt's files;
#   * claims only avoid duplicated work: heartbeats and releases are token-named files (hb.<token>, released.<token>)
#     inside the claim directory, so a write into a directory that has meanwhile been taken over is harmless; a
#     displaced worker notices within heartbeat_s and stops within one block.

class CardUnusable(RuntimeError):
    pass


def _alive(pid):
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _nas_now(out, me):
    """'Now' on the file server's clock (host clocks and the NAS clock differ by hours): mtime of a file just written."""
    f = out / 'jobs' / f'.now_{me}'; f.write_text('x'); return f.stat().st_mtime


def card_id():
    """(host, GPU) key of failures (S2). CUDA_VISIBLE_DEVICES is a PCI-bus index (run_all.sh sets CUDA_DEVICE_ORDER)."""
    return f"{HOST}:{os.environ.get('CUDA_VISIBLE_DEVICES', '-')}"


def gpu_preflight(cfg):
    """Before claiming, the card must initialise, compute, and have min_free_gb free; else CardUnusable (no job is
    charged a failure)."""
    if DEV != 'cuda':
        return
    try:
        a = torch.randn(512, 512, device=DEV); float((a @ a).sum()); torch.cuda.synchronize(); free, tot = torch.cuda.mem_get_info()
    except Exception as e:
        raise CardUnusable(f'{card_id()}: CUDA preflight failed: {e!r}')
    if free < cfg['jobs']['min_free_gb'] * 1e9:
        raise CardUnusable(f"{card_id()}: only {free / 1e9:.1f} GB free < {cfg['jobs']['min_free_gb']} GB")


def _owner(d):
    return _read_json(d / 'owner.json')


def owns(d, token):
    o = _owner(d); return bool(o and o.get('token') == token)


def beat(d, token, prog):
    _put_json(d / f'hb.{token}', dict(token=token, t=time.time(), **prog))


def claim(out, j, me, stale_s, token):
    """Claim by mkdir (efficiency only; integrity does not depend on it). An existing claim is free if its owner token T
    has released.<T>, its owner process on this host is dead, or hb.<T> (else owner.json / the directory) is older than
    stale_s on the NAS clock. A free claim is moved aside by rename and the moved directory's token is checked: if it
    is not T, a newer claim was displaced (recorded in jobs/.displaced_*.json; its worker stops by itself)."""
    d = out / 'jobs' / j['id']
    for _ in range(3):
        try:
            os.mkdir(d)
        except FileExistsError:
            o = _owner(d); T = (o or {}).get('token')
            if T and (d / f'released.{T}').exists():
                free = True
            elif o and o.get('host') == HOST and not _alive(o.get('pid', -1)):
                free = True
            else:
                ref = None
                for f in ((d / f'hb.{T}') if T else None, d / 'owner.json', d):
                    try:
                        ref = f.stat().st_mtime if f is not None else None
                    except OSError:
                        ref = None
                    if ref is not None:
                        break
                free = ref is None or _nas_now(out, me) - ref > stale_s
            if not free:
                return None
            moved = out / 'jobs' / f".old_{j['id']}_{uuid.uuid4().hex[:8]}"
            try:
                os.rename(d, moved)
            except OSError:
                continue
            mt = (_owner(moved) or {}).get('token')
            if mt != T:
                _put_json(out / 'jobs' / f".displaced_{j['id']}_{uuid.uuid4().hex[:8]}.json", dict(job=j['id'], expected=T, moved=mt, by=me, host=HOST, t=time.time()))
            continue
        _put_json(d / 'owner.json', dict(host=HOST, pid=os.getpid(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), t=time.time(), token=token))
        beat(d, token, dict(block=0, N=j['blocks'])); return d
    return None


def release(d, token):
    """Token-named release marker (never removes or renames anything)."""
    try:
        (d / f'released.{token}').write_text(str(time.time()))
    except OSError:
        pass


def done_path(out, j):
    return out / 'done' / f"{j['id']}.json"


def done_rec(out, j):
    r = _read_json(done_path(out, j)); return r if isinstance(r, dict) and isinstance(r.get('sha256'), str) else None


def is_done(out, j):
    """Parsable done record + result file present (the sha is checked once per job by the driver and at the lock)."""
    return done_rec(out, j) is not None and (out / j['file']).exists()


def fails(out, j):
    r = []
    for f in sorted((out / 'fail').glob(f"{j['id']}.*.json")):
        x = _read_json(f)
        if isinstance(x, dict) and x.get('card'):   # unparsable / partial records are not counted
            r.append(x)
    return r


def failed_cards(out, j):
    return {f['card'] for f in fails(out, j)}


def exhausted(out, j, cfg):
    """A job is given up only after it failed on more than `retries` DISTINCT cards."""
    return len(failed_cards(out, j)) > cfg['jobs']['retries'] and not is_done(out, j)


def fatal(out, j=None):
    return sorted((out / 'conflict').glob(f"{j['id'] if j else '*'}.FATAL.*.json")) if (out / 'conflict').exists() else []


def conflict(out, j, kind, **kw):
    (out / 'conflict').mkdir(exist_ok=True); tok = uuid.uuid4().hex[:12]
    p = out / 'conflict' / (f"{j['id']}.FATAL.{tok}.json" if kind == 'FATAL' else f"{j['id']}.{tok}.json")
    _put_json(p, dict(job=j['id'], kind=kind, host=HOST, card=card_id(), t=time.time(), **kw)); return p


def truth_ready(out):
    g = out / 'TRUTH_GO'
    return (out / 'LOCK.json').exists() and g.exists() and g.read_text().strip() == lock.current_sha(out / 'LOCK.json')


def truth_go(out):
    """Lock preflight (all non-truth verify items) once, then the gate file the workers wait for."""
    _, d = truth_tag(out)
    if not truth_ready(out):
        lock.preflight(out / 'LOCK.json', out); (out / 'TRUTH_GO').write_text(d)
    return d


def make_done(out, j, rec, sha_file, say):
    """Create done/<id>.json for the published file (sha_file = its re-read hash). An unparsable (e.g. empty) done is
    moved aside (it is a marker, not a result) and replaced. An existing done with another sha is a FATAL conflict."""
    rec = dict(rec, sha256=sha_file, done_utc=time.strftime('%F %T', time.gmtime()))
    for _ in range(2):
        if _link_json(done_path(out, j), rec):
            return True
        ex = done_rec(out, j)
        if ex is None:
            if done_rec(out, j) is not None:   # optional re-read just before the rename (S1): repaired meanwhile
                continue
            try:
                os.rename(done_path(out, j), out / 'done' / f".broken_{j['id']}_{uuid.uuid4().hex[:8]}.json")
            except OSError:
                pass
            continue
        if ex['sha256'] == sha_file:
            return True
        conflict(out, j, 'FATAL', reason='done sha differs from the published file', done_sha=ex['sha256'], file_sha=sha_file)
        say('FATAL conflict: done record and published file differ (files kept)'); return False
    return False


ADOPT_TRIES, ADOPT_WAIT_S = 3, 10.   # S1 (r4): re-checks before a FATAL conflict (NFS listing delay, transient IO errors)


def adopt(out, j, say):
    """A published file without a valid done marker: adopt it if some attempt's pending record (pending records are
    kept after success, S1) or a set-aside done record (done/.broken_*) carries its hash. Before declaring a FATAL
    conflict, is_done and the full search are repeated ADOPT_TRIES times, ADOPT_WAIT_S apart (files are kept)."""
    f = out / j['file']
    if is_done(out, j) or not f.exists():
        return is_done(out, j)
    sha = lock.sha256(f)
    for t in range(ADOPT_TRIES):
        if t:
            time.sleep(ADOPT_WAIT_S)
        if is_done(out, j):
            return True
        for pp in sorted((out / 'done').glob(f"{j['id']}.pending.*.json")) + sorted((out / 'done').glob(f".broken_{j['id']}_*.json")):
            pr = _read_json(pp)
            if isinstance(pr, dict) and pr.get('sha256') == sha:
                say(f'adopting published result (record {pp.name})'); return make_done(out, j, dict(pr, adopted=True), sha, say)
    if is_done(out, j):
        return True
    conflict(out, j, 'FATAL', reason='published file without a matching pending record', file_sha=sha)
    say('FATAL conflict: published file has no matching pending record (files kept)'); return False


def finish(out, j, token, arrs, run, say):
    """Publish one attempt's result: deterministic npz staged in tmp/, its hash in done/<id>.pending.<token>.json,
    exclusive link to the final path (first publisher wins), re-hash of the final file, done marker for THAT file
    (from the pending record whose hash it carries), then this attempt's checkpoint is removed. The pending record
    is KEPT (S1, r4): it is the commit evidence that lets any later adopter repair a damaged done marker."""
    tmp = _stage_tmp(out, j['file'], arrs); sha = lock.sha256(tmp)
    rec = dict(run, sha256=sha, token=token, card=card_id(), finished_utc=time.strftime('%F %T', time.gmtime()))
    pend = out / 'done' / f"{j['id']}.pending.{token}.json"; _put_json(pend, rec)
    pub = _link(tmp, out / j['file']); sha_file = lock.sha256(out / j['file'])
    if sha_file == sha:
        ok = make_done(out, j, rec, sha_file, say)
        if not pub:
            say('result already published with the same hash')
    else:
        conflict(out, j, 'different_duplicate', kept_sha=sha_file, ours_sha=sha, note='first published result kept; ours discarded')
        say('different duplicate: first published result kept (conflict recorded)'); ok = adopt(out, j, say)
    ck = out / 'ckpt' / f"{j['id']}.{token}.pt"
    if ok and ck.exists():
        ck.unlink()
    return ok


def _fail(out, j, tb):
    _put_json(out / 'fail' / f"{j['id']}.{uuid.uuid4().hex[:8]}.json", dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), card=card_id(), error=tb))


def worker(cfg, out, stages, wait=True):
    """Run claimable jobs of `stages` until none is open. Returns 0 (nothing left for this card), 75 (a job failed: the
    caller restarts the process so a broken CUDA context cannot poison the next job), 3 (card unusable: preflight),
    1 (FAILED present and nothing to do). A job that failed on this card is never retried here; a job with a FATAL
    conflict is never run."""
    me = f'{HOST}_{os.getpid()}'; jc = cfg['jobs']; drop = dropped(cfg, out); card = card_id()
    for s in ('jobs', 'done', 'fail', 'logs', 'ckpt'):
        (out / s).mkdir(exist_ok=True)
    say0 = lambda s: print(time.strftime('%F %T'), me, s, flush=True)
    est = (lambda j: job_cost(j, BENCH[0])) if BENCH[0] else (lambda j: j['blocks'] * j['chains'] * j['L'] ** 2 * (14 if j['family'] == 'mpnn' else 1))
    while True:
        if (out / 'STOP').exists() or (out / 'DONE').exists():
            return 0
        op = [j for j in jobs(cfg, drop) if j['stage'] in stages and not is_done(out, j) and not exhausted(out, j, cfg)
              and card not in failed_cards(out, j) and not fatal(out, j)]
        if not op:
            return 0
        ready = [j for j in op if j['stage'] != 'truth' or truth_ready(out)]
        try:
            gpu_preflight(cfg)
        except CardUnusable as e:
            say0(f'card unusable, no job claimed: {e}'); return 3
        for j in sorted(ready, key=lambda j: (j['stage'] != 'emu', -est(j))):   # longest first
            token = uuid.uuid4().hex; d = claim(out, j, me, jc['stale_s'], token)
            if d is None:
                continue
            say = lambda s: print(time.strftime('%F %T'), me, j['id'], s, flush=True)
            if is_done(out, j) or ((out / j['file']).exists() and adopt(out, j, say)) or fatal(out, j):
                release(d, token); continue
            stop, abort = threading.Event(), threading.Event(); prog = dict(block=0, N=j['blocks'])

            def progress(k, N):
                prog.update(block=k, N=N)

            def hb():
                while not stop.wait(jc['heartbeat_s']):
                    try:
                        if not owns(d, token):   # displaced: stop within one block
                            abort.set(); return
                        beat(d, token, prog)
                    except OSError:
                        pass
            threading.Thread(target=hb, daemon=True).start(); t0 = time.time()
            say(f'start on {card} (failures so far on cards {sorted(failed_cards(out, j))})')
            try:
                arrs, run = run_job(cfg, out, j, token, say, progress, abort)
                if finish(out, j, token, arrs, run, say):
                    say(f'done in {time.time() - t0:.0f} s')
            except Interrupted as e:
                say(f'stopped: {e}')
                continue
            except Exception:
                tb = traceback.format_exc(); say('FAILED\n' + tb); _fail(out, j, tb)
                return 75
            finally:
                stop.set(); release(d, token)
            break
        else:
            if (out / 'FAILED').exists() or not wait:
                return 1
            time.sleep(jc['poll_s'])


BENCH = [None]   # benchmark (cfg stop_rule.bench) for job ordering and stall thresholds; loaded in main


# ------------------------------------------------------------------------------------------------ baselines (s5, tier B)

def nnls2(A, Y):
    """argmin_{x >= 0} |A x - y|^2 for two unknowns: A [n, 2], Y [n, ...] -> x [2, ...]. Exact: the optimum is the
    unconstrained solution if feasible, else the best one-column fit (clipped at 0)."""
    A = np.asarray(A, float); Y = np.asarray(Y, float); sh = Y.shape[1:]; Y = Y.reshape(len(A), -1)
    c = [np.linalg.lstsq(A, Y, rcond=None)[0]]
    for i in (0, 1):
        x = np.zeros((2, Y.shape[1])); x[i] = np.maximum(A[:, i] @ Y / (A[:, i] @ A[:, i]), 0); c.append(x)
    res = np.array([((A @ x - Y) ** 2).sum(0) for x in c]); res[0, (c[0] < 0).any(0)] = np.inf
    return np.take_along_axis(np.array(c), res.argmin(0)[None, None], 0)[0].reshape((2,) + sh)


def base_curves(m2, ec, Lt, sa_L):
    """m2, ec: {L_small: chain-mean curves [nrec] or [nrec, n]} -> the four tier-B predictions of <m2> at size Lt."""
    Ls = np.array(sorted(m2), float); Y = np.array([m2[int(a)] for a in Ls]); sh = Y.shape[1:]
    f = fss_t_predict({int(a): dict(m=np.sqrt(m2[int(a)]).reshape(-1, 1), ec=np.asarray(ec[int(a)], float).reshape(-1, 1)) for a in Ls}, Lt)
    a = nnls2(np.c_[np.ones(len(Ls)), Ls ** -2.], Y); c = nnls2(np.c_[np.ones(len(Ls)), Ls ** 2.], 1 / Y)
    with np.errstate(divide='ignore'):
        clen = np.sqrt(c[0] / c[1])
    return dict(fss_t=f['m2'].reshape(sh), fss_t_ec=f['ec'].reshape(sh), sa=m2[sa_L] * (sa_L / Lt) ** 2, two=a[0] + a[1] * Lt ** -2.,
                cross=1 / (c[0] + c[1] * Lt ** 2.), cross_len=clen)


def stage_baseline(cfg, out):
    """Reads pred/small_* only. FSS_t exactly as I9 (proto.fss_t_predict on the per-chain arrays)."""
    drop = dropped(cfg, out)
    for r in cfg['periods']:
        P = r['P']
        if P in drop['P']:
            continue
        S = {L: np.load(out / 'pred' / f'small_P{P}_L{L}.npz') for L in cfg['small_sizes']}
        sm = {L: dict(m=S[L]['m'], ec=S[L]['ec']) for L in S}
        m2 = {L: (d['m'].astype(np.float64) ** 2).mean(1) for L, d in sm.items()}; ec = {L: d['ec'].astype(np.float64).mean(1) for L, d in sm.items()}
        for Lt in cfg['truth_sizes']:
            b = base_curves(m2, ec, Lt, cfg['sa_L']); f = fss_t_predict(sm, Lt); b['fss_t'], b['fss_t_ec'] = f['m2'], f['ec']
            _savez(out, f'pred/base_P{P}_L{Lt}.npz', t=S[cfg['small_sizes'][0]]['t'], T=S[cfg['small_sizes'][0]]['T'], **b)
    print('baseline ok', flush=True)


# ------------------------------------------------------------------------------------------------ lock (s7)

def plan_sha():
    """sha256 of the study plan if present (the plan document is not part of the code release)."""
    return lock.sha256(HERE / 'PLAN.md') if (HERE / 'PLAN.md').exists() else None


def lock_code(cfg, cfg_src):
    code = h2h.shared_code() + [str(HERE / 'dxi.py'), str(Path(cfg_src).resolve())] + [str(x) for x in LIBS]
    if (HERE / 'PLAN.md').exists():   # M3
        code.append(str(HERE / 'PLAN.md'))
    code.append(str(inh.resolve_from(HERE, cfg['contract']) / 'contract.json'))
    if cfg['stop_rule'].get('bench'):   # MINOR 1: the benchmark that decided DROPPED.json
        code.append(str(inh.resolve_from(HERE, cfg['stop_rule']['bench'])))
    for mc in cfg['kernels'].values():
        p = inh.resolve_from(HERE, mc['net']); code += [str(p), str(p.with_name(p.stem + '.manifest.json'))]
    return sorted(set(code))


def stage_lock(cfg, out, cfg_path, cfg_src):
    drop = dropped(cfg, out); J = jobs(cfg, drop)
    req = [j['file'] for j in J if j['stage'] != 'truth'] + base_files(cfg, drop) + ['pred/DROPPED.json']
    note = json.dumps(dict(plan='studies/driven_xi/PLAN.md r4', plan_sha256=plan_sha(),
                           dropped=dict(P=drop['P'], emu_big=drop['emu_big'], total_gpu_h=drop['total_gpu_h'], mpnn_jobs=drop.get('mpnn_jobs')),
                           net_sha256={n: lock.sha256(inh.resolve_from(HERE, m['net'])) for n, m in cfg['kernels'].items()}))
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], lock_code(cfg, cfg_src), cfg_path, ['truth/**'], note=note,
                         task_ledger=out.parent / 'LOCK_LEDGER_GLOBAL.txt', required=req)
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


def truth_manifest(cfg, out):
    if not (out / 'truth' / 'TRUTH_MANIFEST.json').exists():
        _, d = truth_tag(out)
        lock.write_truth_manifest(out, [j['file'] for j in jobs(cfg, dropped(cfg, out)) if j['stage'] == 'truth'], d)


# ------------------------------------------------------------------------------------------------ estimators (s5)

def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def ci(point, boots, kind='pct', min_frac=0.):
    """kind 'pct': percentile 95% interval (descriptive quantities). 'pc': point +- 1.96 SD (errors and paired
    contrasts, as I9's paired_ci: resampling inflates a method's error once more, so percentiles are mis-centred; such
    an interval of a non-negative error can extend below 0). n_boot = replicates where the quantity is defined; with
    min_frac > 0 no interval is given when fewer than min_frac of the replicates are defined (S1)."""
    b = np.asarray(boots, float).ravel(); nt = int(b.size); b = b[np.isfinite(b)]; point = _f(point)
    if point is None or len(b) < 2 or len(b) < min_frac * nt:
        return dict(point=point, sd=None, ci95=None, n_boot=int(len(b)), n_boot_total=nt)
    sd = float(b.std(ddof=1)); lo, hi = np.percentile(b, [2.5, 97.5]) if kind == 'pct' else (point - 1.96 * sd, point + 1.96 * sd)
    return dict(point=point, sd=sd, ci95=[float(lo), float(hi)], n_boot=int(len(b)), n_boot_total=nt)


def band(b):
    """Percentile band and SD along the bootstrap axis of [n_phase, nb], NaN-aware."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanpercentile(b, 2.5, 1), np.nanpercentile(b, 97.5, 1), np.nanstd(b, 1, ddof=1)


def xi12(S1, S2, l):
    """k = 0-free correlation length in MICRO units: xi = 2 xi_12, xi_12^2 = (rho - 1) / (khat_2^2 - rho khat_1^2),
    rho = <S10>/<S20>, khat_n^2 = 4 sin^2(pi n / l). NaN ('undefined') where numerator or denominator <= 0."""
    k1, k2 = 4 * math.sin(math.pi / l) ** 2, 4 * math.sin(2 * math.pi / l) ** 2
    with np.errstate(all='ignore'):
        rho = S1 / S2; num, den = rho - 1, k2 - rho * k1
        return np.where((num > 0) & (den > 0), 2 * np.sqrt(np.abs(num / den)), np.nan)


def r_half(Sk, l):
    """R_half [micro units] per phase from <P_k> [n_phase, l, l//2+1]: C(r) = irfft2 (k = 0 included), radial mean over
    shells round(|r|), radius where C = C(0) / 2 by linear interpolation (NaN if never reached within l/2)."""
    C = np.fft.irfft2(Sk, s=(l, l)).reshape(len(Sk), -1); j, nn, J = shell_map(l); j, nn = j.ravel(), nn.ravel()
    cnt = np.bincount(j, minlength=J + 1).astype(float); cnt[0] = 1
    rad = np.bincount(j, nn, J + 1) / cnt; rad[0] = 0
    prof = np.array([np.bincount(j, c, J + 1) / cnt for c in C]); prof[:, 0] = C[:, 0]; out = np.full(len(C), np.nan)
    for i, pr in enumerate(prof):
        b = np.where(pr < pr[0] / 2)[0]
        if len(b) and pr[0] > 0:
            b = b[0]; out[i] = 2 * (rad[b - 1] + (pr[b - 1] - pr[0] / 2) / (pr[b - 1] - pr[b]) * (rad[b] - rad[b - 1]))
    return out


class Run:
    """One run on its window: per-chain phase curves, full <m2> series, bootstrap weights (one stratified index vector
    per replicate, used for every metric of the run; s5)."""

    def __init__(s, d, p, L, key, cfg):
        s.t, s.T, s.p, s.L, s.W = d['t'], d['T'], p, L, window(p); s.m_raw, s.ec_raw = d['m'], d['ec']
        m = d['m'].astype(np.float64); s.B = m.shape[1]; s.m2s = m ** 2; s.sf = 'S10' in d; s.u4max = cfg['thresholds']['u4_disordered']
        src = dict(m=m, m2=s.m2s, m4=m ** 4, **({k: d[k].astype(np.float64) for k in ('S10', 'S20', 's0', 's1')} if s.sf else {}))
        s.ph = {k: phase_curves(s.t, v, p, s.W) for k, v in src.items()}            # [n_phase, B]
        if s.sf:
            a, b = (phase_curves(s.t, d[k].astype(np.float64), p, s.W) for k in ('Sk', 'SkA')); nA = int((np.arange(s.B) // 3 % 2 == 0).sum())
            s.Rh = r_half(a, L // 2); s.RhA = r_half(b, L // 2); s.RhB = r_half((s.B * a - nA * b) / max(s.B - nA, 1), L // 2)
        rs = np.random.RandomState(seed_of(cfg['boot_label'], *key) % 2 ** 32)
        s.w0 = np.full((1, s.B), 1 / s.B)
        s.w = np.stack([np.bincount(strat_resample(rs, s.B), minlength=s.B) for _ in range(cfg['nboot'])]) / s.B


def quant(R, w):
    """Chain-weighted estimators; w [n, B] rows sum to 1 -> arrays with a trailing axis n (n = 1: point estimate)."""
    g = lambda k: R.ph[k] @ w.T
    m2, m4 = g('m2'), g('m4'); l = R.L // 2
    with np.errstate(all='ignore'):
        q = dict(m2=m2, m2w=m2.mean(0), mw=g('m').mean(0), U4=1 - m4 / (3 * m2 ** 2),
                 A=np.array([cycle_areas(R.t, R.T, y, R.p)[R.W].mean() for y in (R.m2s @ w.T).T]))
        if R.sf:
            S1, S2 = g('S10'), g('S20'); x2 = l * l * m2 / S1 - 1
            q.update(xi=xi12(S1, S2, l), rho=S1 / S2, RB1=R_from_sums(g('s0')[..., None], g('s1')[..., None]),
                     xi2=np.where((q['U4'] < R.u4max) & (x2 > 0), np.sqrt(np.abs(x2)) / math.sin(math.pi / l), np.nan))
    return q


def rng_of(cfg, *key):
    return np.random.RandomState(seed_of(cfg['boot_label'], *key) % 2 ** 32)


def stationarity(R, cfg, key, point=None):
    """Diagnostic only (s3): proto.periodic_test with the I9 'periodic' block."""
    r = periodic_test(R.t, R.T, None if point else R.m_raw, None if point else R.ec_raw, R.p, R.W, cfg['periodic'], rng_of(cfg, 'periodic', *key), point=point)
    return dict(passed=bool(r['passed']), checks={k: bool(v) for k, v in r.get('checks', {}).items()}, reason=r.get('reason'))




STATES = ('valid', 'over_quarter', 'l128_l256_disagree', 'noisy', 'undefined_nonOZ', 'undefined_low')


def init_diag(R, b):
    """Initial-state strata (+1, -1, random; chain % 3): window <m2> and <m> per stratum and their PAIRED differences
    (the stratified replicate j resamples all three strata, so differences per replicate are the bootstrap of the
    difference; B2). Label 'differ' only when the 95% interval of a difference excludes 0."""
    if R.B % 3:
        return None
    nm = ('plus', 'minus', 'random'); o = dict(strata={}, diffs={}); v = {}
    for k, n in enumerate(nm):
        w = R.w[:, k::3] * 3; w0 = np.full(R.B // 3, 3 / R.B)
        v[n] = {q: (R.ph[q][:, k::3] @ w0, R.ph[q][:, k::3] @ w.T) for q in ('m2', 'm')}      # ([n_phase], [n_phase, nb])
        o['strata'][n] = {f'{q}w': ci(v[n][q][0].mean(), v[n][q][1].mean(0)) for q in ('m2', 'm')}
    for a, c in (('plus', 'minus'), ('plus', 'random'), ('minus', 'random')):
        d = {}
        for q in ('m2', 'm'):
            c_ = ci(v[a][q][0].mean() - v[c][q][0].mean(), v[a][q][1].mean(0) - v[c][q][1].mean(0))
            c_['label'] = 'no difference resolved' if not c_['ci95'] or c_['ci95'][0] <= 0 <= c_['ci95'][1] else 'differ'
            d[f'd_{q}w'] = c_
        lo, hi, _ = band(v[a]['m2'][1] - v[c]['m2'][1]); d['frac_phases_m2_diff_excludes_0'] = float(np.mean((lo > 0) | (hi < 0)))
        o['diffs'][f'{a}-{c}'] = d
    o['label'] = 'differ' if any(x[f'd_{q}w']['label'] == 'differ' for x in o['diffs'].values() for q in ('m2', 'm')) else 'no difference resolved'
    return o


def xi_state(xi, bxi, rho, L, th, extra_fs=None):
    """PLAN r3 s5: one state per phase for xi = 2 xi_12 at size L (point xi [n_phase], replicates bxi [n_phase, nb]):
      undefined_low       rho <= 1 (or S20 = 0): no correlation resolved by the first two modes
      undefined_nonOZ     rho >= khat_2^2/khat_1^2: the spectrum between k1 and k2 is steeper than a Lorentzian
                          (shape information, NOT a length bound)
      over_quarter        defined, xi/L > fs_xi_over_L: value kept as an L-limited diagnostic, NOT a lower bound
      l128_l256_disagree  defined, <= L/4, but L128 and L256 lie outside each other's interval (target size only)
      noisy               defined, but xi <= xi_sigma * SD or fewer than min_defined_frac of the replicates defined (S1)
      valid               everything else; the only phases used for xi_valid_max, ratios and E_xi."""
    l = L // 2; k1, k2 = 4 * math.sin(math.pi / l) ** 2, 4 * math.sin(2 * math.pi / l) ** 2; lo, hi, sd = band(bxi); ok = np.isfinite(xi)
    nb = np.isfinite(bxi).sum(1); st = np.full(len(xi), 'valid', dtype=object)
    with np.errstate(invalid='ignore'):
        st[ok & ((xi <= th['xi_sigma'] * sd) | (nb < th['min_defined_frac'] * bxi.shape[1]))] = 'noisy'
        if extra_fs is not None:
            st[ok & extra_fs] = 'l128_l256_disagree'
        st[ok & (xi / L > th['fs_xi_over_L'])] = 'over_quarter'
        st[~ok & (rho * k1 >= k2)] = 'undefined_nonOZ'
        st[~ok & ~(rho * k1 >= k2)] = 'undefined_low'
    return dict(state=st, ok=ok, use=st == 'valid', lo=lo, hi=hi, sd=sd, nb=nb)


def counts(st, mask=None):
    st = st if mask is None else st[mask]; return {s: int((st == s).sum()) for s in STATES}


def valid_max(xi, bxi, v):
    """(phase index, ci) of the maximum of xi over valid phases; interval at that FIXED phase; (None, None) if none."""
    if not v['use'].any():
        return None, None
    im = int(np.argmax(np.where(v['use'], xi, -np.inf))); return im, ci(xi[im], bxi[im])


def raw_max(xi, rho, v):
    """Diagnostic only: maximum over all defined phases, with rho and the state there."""
    if not v['ok'].any():
        return None
    i = int(np.nanargmax(xi)); return dict(point=_f(xi[i]), phase=i, rho=_f(rho[i]), state=v['state'][i], note='diagnostic only')


def ratio_ci(c, x):
    return None if not c or c.get('point') is None else dict(point=c['point'] / x, ci95=[y / x for y in c['ci95']] if c.get('ci95') else None)


def sim_band(xi, bxi, use, level=0.95):
    """PLAN r4 s5 (verify_audit_r3 B1, option 2): simultaneous max-|t| bootstrap band over the FIXED valid set V = use.
    z_b(phi) = |log xi_b(phi) - log xi_hat(phi)| / sd_log(phi), sd_log = nanstd(log xi_b, ddof=1), phi in V;
    T_b = max_V z_b, or +inf if replicate b is undefined on any phase of V (conservative); c = 95% quantile of T
    (numpy method 'higher'; c = inf when more than 5% of the T_b are inf); band lo/hi = xi_hat exp(-+c sd_log).
    Returns c, n_V, the share of infinite T_b, the phase / value of the largest lo and the largest hi."""
    nV = int(use.sum()); o = dict(level=level, n_V=nV, c=None, frac_inf=None, lo_max=None, lo_max_phase=None, hi_max=None)
    if not nV:
        return o
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lx, lb = np.log(xi[use]), np.log(bxi[use]); sd = np.nanstd(lb, 1, ddof=1)
        z = np.abs(lb - lx[:, None]) / sd[:, None]
        T = np.where(np.isfinite(z).all(0), z.max(0), np.inf)
    c = float(np.quantile(T, level, method='higher')); o['frac_inf'] = float(np.mean(~np.isfinite(T)))
    if not np.isfinite(c):
        return o
    lo, hi = xi[use] * np.exp(-c * sd), xi[use] * np.exp(c * sd); iv = np.flatnonzero(use); i = int(np.argmax(lo))
    o.update(c=c, lo_max=float(lo[i]), lo_max_phase=int(iv[i]), hi_max=float(hi.max()))
    return o


NOT_ASSESSABLE = ('over_quarter', 'undefined_nonOZ', 'l128_l256_disagree')


def train_label(bd, cnt, TL):
    """PLAN r4 s6.5: wording about the training size from the simultaneous band `bd` (sim_band) and the state counts.
    Exceeds only if max lo > TL; easy case only if max hi < TL AND no over_quarter / undefined_nonOZ /
    l128_l256_disagree phase; with such phases and max hi < TL the cycle is undetermined."""
    if not bd['n_V']:
        return 'no valid phase'
    if bd['c'] is None:
        return 'undetermined (no simultaneous band)'
    if bd['lo_max'] > TL:
        return f"measured correlation length exceeds the training size in part of the cycle (simultaneous 95% band over {bd['n_V']} valid phases)"
    if bd['hi_max'] < TL:
        k = {s: cnt[s] for s in NOT_ASSESSABLE if cnt.get(s)}
        if not k:
            return 'consistent with the easy case on all phases (objection not rejected)'
        return (f"valid phases below training size; {sum(k.values())} phases not assessable (states "
                + ', '.join(f'{s} {n}' for s, n in k.items()) + '): undetermined for the cycle')
    return 'undetermined'


def truth_block(R, q, b, cfg, big=None):
    """Table A entries of one truth run (PLAN r3 s5-6). big = (q, b) of the L256 truth at the same P (target size only)."""
    th = cfg['thresholds']; L = R.L; xi = q['xi'][:, 0]; rho = q['rho'][:, 0]; nph = len(xi); extra = None
    if big:
        lo, hi, _ = band(b['xi']); xb = big[0]['xi'][:, 0]; lb, hb, _ = band(big[1]['xi'])
        with np.errstate(invalid='ignore'):
            extra = np.isfinite(xi) & np.isfinite(xb) & ((xi < lb) | (xi > hb)) & ((xb < lo) | (xb > hi))
    v = xi_state(xi, b['xi'], rho, L, th, extra); use = v['use']; im, xm = valid_max(xi, b['xi'], v); st = v['state']
    oq = st == 'over_quarter'
    o = dict(L=L, n_phase=nph, phase=((np.arange(nph) + 1) / nph).tolist(), xi=[_f(x) for x in xi], xi_lo=[_f(x) for x in v['lo']], xi_hi=[_f(x) for x in v['hi']],
             xi_n_boot=v['nb'].tolist(), xi_state=st.tolist(), state_counts=counts(st), n_valid=int(use.sum()), phase_max=im,
             phase_max_coord=(im + 1) / nph if im is not None else None, xi_valid_max=xm, xi_valid_max_note='pointwise, not selection-adjusted', xi_valid_min=_f(xi[use].min()) if use.any() else None,
             over_quarter_max=dict(point=_f(xi[oq].max()), note='xi_12 at L exceeds L/4: L-limited diagnostic, not a lower bound') if oq.any() else None,
             xi_max_raw=raw_max(xi, rho, v), m2w=ci(q['m2w'][0], b['m2w']), mw=ci(q['mw'][0], b['mw']), A=ci(q['A'][0], b['A']),
             m2=q['m2'][:, 0].tolist(), U4=q['U4'][:, 0].tolist(), U4_range=[_f(np.nanmin(q['U4'])), _f(np.nanmax(q['U4']))],
             R_B1_range=[_f(np.nanmin(q['RB1'])), _f(np.nanmax(q['RB1']))], R_half=[_f(x) for x in R.Rh])
    o['ratios'] = {k: ratio_ci(xm, x) for k, x in (('train_L', th['train_L']), ('target_L', th['target_L']), ('rf', th['rf_micro']))}
    o['ratios_note'] = 'pointwise, not selection-adjusted (interval at the selected maximum phase); descriptive only'
    o['ratio_flags'] = [s for s in ('over_quarter', 'undefined_nonOZ') if o['state_counts'][s]]
    o['train_band'] = sim_band(xi, b['xi'], use); o['train_label'] = train_label(o['train_band'], o['state_counts'], th['train_L'])
    x2 = q['xi2'][:, 0]; o['xi_2nd'] = dict(n_phase=int(np.isfinite(x2).sum()), range=[_f(np.nanmin(x2)), _f(np.nanmax(x2))] if np.isfinite(x2).any() else None)
    if big and im is not None:
        vb = xi_state(big[0]['xi'][:, 0], big[1]['xi'], big[0]['rho'][:, 0], cfg['big_L'], th)
        o['big_at_phase_max'] = dict(ci(big[0]['xi'][im, 0], big[1]['xi'][im], min_frac=th['min_defined_frac']), state=vb['state'][im])
    # R_half: a separate length (never mixed with xi): only where U4 > u4_disordered or xi_12 is undefined
    rf = np.isfinite(R.Rh)
    with np.errstate(invalid='ignore'):
        ru = rf & ((q['U4'][:, 0] > th['u4_disordered']) | ~v['ok'])
    iR = int(np.argmax(np.where(ru, R.Rh, -np.inf))) if ru.any() else None
    o.update(R_half_used=ru.tolist(), R_half_n_used=int(ru.sum()), R_half_n_nan=int((~rf).sum()), R_half_used_states=counts(st, ru), phase_max_R_half=iR,
             R_half_max=_f(R.Rh[iR]) if iR is not None else None,
             R_half_over_quarter=None if iR is None else bool(R.Rh[iR] > th['fs_rhalf_over_L'] * L))
    return o, dict(use=use, im=im, iR=iR, state=st)


def s_label(c, delta):
    """B2: three-way descriptive label of an effective exponent s (two finite sizes, given window). The FIRST condition
    takes precedence (M1): an interval inside [2 - delta, 2 + delta] is 'compatible' even if it excludes 2."""
    if not c or not c.get('ci95'):
        return 'undetermined (no interval)'
    lo, hi = c['ci95']
    if lo >= 2 - delta and hi <= 2 + delta:
        return f'compatible with self-averaging within delta = {delta:g}'
    if lo > 2 or hi < 2:
        return 'deviates from 2'
    return 'undetermined'


def s_block(La, Lb, A, Bq, delta):
    """Effective self-averaging exponent s_{a,b} = -dlog<m2>/dlog L between two finite sizes on the window; A, Bq =
    (point, boot) quant dicts of independent runs."""
    f = lambda a, b: -(np.log(b) - np.log(a)) / math.log(Lb / La)
    sp = f(A[0]['m2'][:, 0], Bq[0]['m2'][:, 0]); lo, hi, _ = band(f(A[1]['m2'], Bq[1]['m2']))
    w = ci(f(A[0]['m2w'][0], Bq[0]['m2w'][0]), f(A[1]['m2w'], Bq[1]['m2w']))
    ex = bool(w['ci95'] and (w['ci95'][0] > 2 or w['ci95'][1] < 2)); ins = bool(w['ci95'] and w['ci95'][0] >= 2 - delta and w['ci95'][1] <= 2 + delta)
    return dict(window=w, label=s_label(w, delta), ci_excludes_2=ex, ci_inside_delta=ins, phase_range=[float(sp.min()), float(sp.max())], phase=sp.tolist(), phase_lo=lo.tolist(), phase_hi=hi.tolist())


def errs(a, c, use=None, im=None):
    """Prediction a against reference c (quant-like dicts, trailing axis n). E_xi on the FIXED phase set `use` (the
    point-estimate mask; a replicate with any of them undefined is NaN; S1); xi ratio at the phase im."""
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = dict(E_m2=np.abs(np.log(a['m2']) - np.log(c['m2'])).mean(0), m2_ratio=a['m2w'] / c['m2w'], r=a['A'] / c['A'] - 1, m2w=a['m2w'], A=a['A'])
        if use is not None and 'xi' in a:
            n = a['xi'].shape[1]
            e['E_xi'] = np.abs(np.log(a['xi'][use]) - np.log(c['xi'][use])).mean(0) if use.any() else np.full(n, np.nan)
            e['xi_ratio'] = a['xi'][im] / c['xi'][im] if im is not None else np.full(n, np.nan)
    return e


def err_ci(pt, bs, min_frac):
    return {k: ci(pt[k][0], bs[k], 'pct' if k in ('m2w', 'A') else 'pc', min_frac if k in ('E_xi', 'xi_ratio') else 0.) for k in pt}


def noise_half(R, aux, cfg, key):
    """Half-split noise of one truth run, once per (P, L), shared by every method (mean over n_halfsplit stratified
    splits). S6: |dlog xi| is kept per phase and split, so each method's E_xi floor is averaged over ITS OWN fixed phase
    set. Ratio-type metrics as |log ratio| and |r|. R_half: the one fixed split."""
    rs = rng_of(cfg, 'halves', *key); B = R.B; wa, wb = np.zeros((cfg['n_halfsplit'], B)), np.zeros((cfg['n_halfsplit'], B))
    for i in range(cfg['n_halfsplit']):
        a, b = strat_halves(rs, B); wa[i, a] = 1 / len(a); wb[i, b] = 1 / len(b)
    qa, qb = quant(R, wa), quant(R, wb); e = errs(qa, qb)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h = dict(E_m2=np.mean(e['E_m2']), m2_ratio=np.mean(np.abs(np.log(e['m2_ratio']))), r=np.mean(np.abs(e['r'])),
                 R_half_ratio=abs(math.log(R.RhA[aux['iR']] / R.RhB[aux['iR']])) if aux['iR'] is not None else np.nan)
        dxi = np.abs(np.log(qa['xi']) - np.log(qb['xi']))                                     # [n_phase, n_split]
    return dict(n_t=B, half_split={k: _f(v) for k, v in h.items()}, dxi=dxi, im=aux['im'])


def floor_of(h, n_p, use=None):
    """Noise floor for a method with n_p chains: half-split x sqrt[(1/n_p + 1/n_t) / (4/n_t)]; E_xi on the method's
    phase set `use` (S6), xi_ratio at the truth valid-max phase."""
    f = math.sqrt((1 / n_p + 1 / h['n_t']) / (4 / h['n_t'])); hs = dict(h['half_split'])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hs['E_xi'] = _f(np.nanmean(h['dxi'][use].mean(0))) if use is not None and use.any() else None
        hs['xi_ratio'] = _f(np.nanmean(h['dxi'][h['im']])) if h['im'] is not None else None
    return dict(factor=f, half_split=hs, floor={k: None if v is None else v * f for k, v in hs.items()},
                note='floor = half_split x factor; m2_ratio, xi_ratio, R_half_ratio as |log ratio|, r as |r|')


def multiples(o, fl):
    """|metric| / truth noise floor (descriptive ratio to the truth sampling noise)."""
    g = lambda k, f=abs: None if (o.get(k) or {}).get('point') is None or not fl.get(k) else _f(f(o[k]['point']) / fl[k])
    return dict(r=g('r'), E_m2=g('E_m2'), E_xi=g('E_xi'), m2_ratio=g('m2_ratio', lambda x: abs(math.log(x)) if x > 0 else np.nan))


def model_block(R, q, b, RT, qt, bt, aux, h, cfg, key):
    """A learned model (C4r5 emulator or MPNN) against the truth of the same L. Returns (report dict, replicate arrays
    of E_m2 and r on the SHARED truth replicates, for the paired contrasts with the baselines)."""
    th = cfg['thresholds']; xi = q['xi'][:, 0]; v = xi_state(xi, b['xi'], q['rho'][:, 0], R.L, th)
    use = aux['use'] & v['use']                        # fixed E_xi phase set: truth valid and prediction valid
    pt, bs = errs(q, qt, use, aux['im']), errs(b, bt, use, aux['im'])
    o = err_ci(pt, bs, th['min_defined_frac']); o['E_xi']['n_phase'] = int(use.sum())
    o['excluded_truth_valid_phases'] = counts(v['state'], aux['use'] & ~v['use'])            # S1: why truth-valid phases were dropped
    im = aux['im']; o['xi_ratio']['pred_state_at_phase'] = v['state'][im] if im is not None else None
    iR = aux['iR']; o['R_half_ratio'] = _f(R.Rh[iR] / RT.Rh[iR]) if iR is not None else None
    jm, xm = valid_max(xi, b['xi'], v); nf = floor_of(h, R.B, use)
    o.update(L=R.L, chains=R.B, family=key[0].split('_s')[0], xi=[_f(x) for x in xi], xi_state=v['state'].tolist(), state_counts=counts(v['state']),
             xi_n_boot=v['nb'].tolist(), R_half=[_f(x) for x in R.Rh], m2=q['m2'][:, 0].tolist(), xi_valid_max=xm, xi_valid_max_phase=jm,
             xi_max_raw=raw_max(xi, q['rho'][:, 0], v), stationarity=stationarity(R, cfg, key), init=init_diag(R, b), noise_floor=nf)
    o['train_band'] = sim_band(xi, b['xi'], v['use']); o['train_label'] = train_label(o['train_band'], o['state_counts'], th['train_L'])
    o['floor_multiples'] = multiples(o, nf['floor'])
    return o, dict(E_m2=(pt['E_m2'][0], bs['E_m2']), r=(pt['r'][0], bs['r']), floor=nf['floor'], n=R.B)


def paired(base, model, margin, n_truth=None, n_model=None):
    """B2/S2: paired contrast baseline - model on the same truth replicates (model and small-system chains are
    independent and resampled independently, so the replicate-wise difference is the bootstrap of the difference).
    Primary label by the sign of the 'pc' interval only. Auxiliary: within_truth_noise_floor = interval inside
    +-margin (the model's (P, L) truth-noise floor of that metric) with margin, n_truth, n_model - a description of the
    sampling noise at these chain counts, not an equivalence claim."""
    c = ci(base[0] - model[0], base[1] - model[1], 'pc')
    if not c['ci95']:
        c['label'] = 'undetermined (no interval)'
    elif c['ci95'][0] > 0:
        c['label'] = 'baseline worse'
    elif c['ci95'][1] < 0:
        c['label'] = 'baseline better'
    else:
        c['label'] = 'difference unresolved (CI includes 0)'
    c['within_truth_noise_floor'] = bool(c['ci95'] and margin is not None and -margin <= c['ci95'][0] and c['ci95'][1] <= margin)
    c.update(margin=margin, n_truth=n_truth, n_model=n_model)
    if c['within_truth_noise_floor']:
        c['label_aux'] = '; difference within the truth sampling-noise floor at these chain counts'
    return c


def base_block(S, RT, qt, bt, locked, Lt, cfg, key, models, h):
    """Four tier-B baselines against one truth run; small-system chains resampled independently per L, the truth
    replicate j is paired with small replicate j. The point curves must equal the LOCKED prediction file. Paired
    contrasts dE_m2 = E_base - E_model and d|r| = |r_base| - |r_model| per model (B2). The ratio to the truth half-split
    noise (n_p = n_t) is descriptive only (S6): the baselines' own uncertainty is in their intervals."""
    p, W = RT.p, RT.W
    cur = lambda w: base_curves({L: R.m2s @ getattr(R, w).T for L, R in S.items()}, {L: R.ec_raw.astype(np.float64) @ getattr(R, w).T for L, R in S.items()}, Lt, cfg['sa_L'])
    pt, bs = cur('w0'), cur('w'); o = {}
    Q = lambda y: dict(m2=phase_curves(RT.t, y, p, W), m2w=phase_curves(RT.t, y, p, W).mean(0), A=np.array([cycle_areas(RT.t, RT.T, c, p)[W].mean() for c in y.T]))
    for n in BASE:
        if not np.allclose(pt[n][:, 0], locked[n], rtol=1e-4, atol=0):
            raise RuntimeError(f'baseline {n} {key}: recomputed curve differs from the locked prediction')
        e0, eb = errs(Q(pt[n]), qt), errs(Q(bs[n]), bt); o[n] = err_ci(e0, eb, 0.)
        st = periodic_test(RT.t, RT.T, None, None, p, W, cfg['periodic'], point=(locked[n], locked['fss_t_ec']))
        o[n]['stationarity_m'] = bool(all(v for k, v in st.get('checks', {'_m': False}).items() if k.endswith('_m')))
        o[n]['m2'] = Q(pt[n])['m2'][:, 0].tolist(); o[n]['ratio_to_truth_noise'] = multiples(o[n], floor_of(h, h['n_t'])['floor'])
        o[n]['paired'] = {m: dict(dE_m2=paired((e0['E_m2'][0], eb['E_m2']), mv['E_m2'], mv['floor'].get('E_m2'), RT.B, mv['n']),
                                  d_abs_r=paired((abs(e0['r'][0]), np.abs(eb['r'])), (abs(mv['r'][0]), np.abs(mv['r'][1])), mv['floor'].get('r'), RT.B, mv['n']))
                          for m, mv in models.items()}
    cl = phase_curves(RT.t, pt['cross_len'][:, 0], p, W); fin = np.isfinite(cl)
    o['cross']['implied_length_range'] = [_f(cl[fin].min()), _f(cl[fin].max())] if fin.any() else None
    o['cross']['implied_length_n_infinite'] = int((~fin).sum())
    return o


def score_P(cfg, P, drop, load, locked):
    p = proto_of(cfg, P); Lt, Lb = cfg['target_L'], cfg['big_L']; th = cfg['thresholds']
    T = {L: Run(load(f'truth/truth_P{P}_L{L}.npz'), p, L, ('truth', P, L), cfg) for L in cfg['truth_sizes']}
    QT = {L: (quant(R, R.w0), quant(R, R.w)) for L, R in T.items()}; aux = {}
    o = dict(protocol=p, phase=(np.arange(len(QT[Lt][0]['m2'])) + 1).tolist(), phase_coord=((np.arange(len(QT[Lt][0]['m2'])) + 1) / len(QT[Lt][0]['m2'])).tolist(),
             T_phase=phase_curves(T[Lt].t, T[Lt].T, p, T[Lt].W).tolist(), truth={}, s={}, models={}, baselines={}, small={})
    for L, R in T.items():
        o['truth'][str(L)], aux[L] = truth_block(R, *QT[L], cfg, QT[Lb] if L == Lt and Lb in T and Lb != L else None)
        o['truth'][str(L)].update(stationarity=stationarity(R, cfg, ('truth', P, L)), init=init_diag(R, QT[L][1]))
    NF = {L: noise_half(R, aux[L], cfg, ('floor', P, L)) for L, R in T.items()}
    o['noise_half_split'] = {str(L): h['half_split'] for L, h in NF.items()}
    for a, b in cfg['s_pairs']:
        o['s'][f'{a}_{b}'] = s_block(a, b, QT[a], QT[b], th['s_delta'])
    E, rep = {}, {}
    for j in [j for j in jobs(cfg, drop) if j['stage'] == 'emu' and j['P'] == P]:
        name, L = j['role'], j['L']; R = Run(locked(j['file']), p, L, (name, P, L), cfg); E[(name, L)] = (R, quant(R, R.w0), quant(R, R.w))
        o['models'][f'{name}_L{L}'], rep[(name, L)] = model_block(*E[(name, L)], T[L], *QT[L], aux[L], NF[L], cfg, (name, P, L))
    for (name, L) in list(E):
        if L == Lt and (name, Lb) in E:
            o['s'][f'{name}_{Lt}_{Lb}'] = s_block(Lt, Lb, E[(name, Lt)][1:], E[(name, Lb)][1:], th['s_delta'])
    ks = ('r', 'E_m2', 'E_xi', 'xi_ratio', 'm2_ratio'); o['seed_range'] = {}
    for fam in sorted({v['family'] for v in o['models'].values()}):
        main = [v for v in o['models'].values() if v['family'] == fam and v['L'] == Lt]
        o['seed_range'][fam] = {k: [_f(min(e[k]['point'] for e in main if e[k]['point'] is not None)), _f(max(e[k]['point'] for e in main if e[k]['point'] is not None))]
                                if any(e[k]['point'] is not None for e in main) else None for k in ks}
    S = {L: Run(locked(f'pred/small_P{P}_L{L}.npz'), p, L, ('small', P, L), cfg) for L in cfg['small_sizes']}; QS = {}
    for L, R in S.items():
        QS[L] = (quant(R, R.w0), quant(R, R.w))
        o['small'][str(L)] = dict(m2w=ci(QS[L][0]['m2w'][0], QS[L][1]['m2w']), stationarity=stationarity(R, cfg, ('small', P, L)))
    for a, b in cfg.get('s_pairs_small', []):
        o['s'][f'{a}_{b}'] = s_block(a, b, QS[a], QS[b], th['s_delta'])
    for L in cfg['truth_sizes']:
        o['baselines'][str(L)] = base_block(S, T[L], *QT[L], locked(f'pred/base_P{P}_L{L}.npz'), L, cfg, (P, L),
                                            {f'{n}_L{L2}': v for (n, L2), v in rep.items() if L2 == L}, NF[L])
    return o


def repro(cfg, res):
    """s7 reproducibility check (report, not a verdict): the same estimators applied to the frozen I9 files
    (studies/protocol/MAIN_OUT; truth, emulators, small systems -> FSS_t) and to N3's I9 MPNN rollouts
    (studies/ml_baselines/MAIN_OUT/i9/pred) for P = 200, 400; 'within' = |N8 - I9| <= 1.96 sqrt(sd_N8^2 + sd_I9^2);
    rows without halfwidth95 are file checks, not interval comparisons."""
    rp = cfg.get('repro'); rows = []
    if not rp:
        return rows
    D = inh.resolve_from(HERE, rp['dir']); ic = json.loads((D / 'cfg_effective.json').read_text()); L = rp['L']
    for Ps, pn in rp['protocols'].items():
        if Ps not in res['P']:
            continue
        p9 = next(p for p in ic['protocols'] if p['name'] == pn); n8 = res['P'][Ps]; p8 = n8['protocol']
        same = all(p9[k] == p8[k] for k in ('T_mid', 'amp', 'period', 'n_periods', 'rec_every', 'burn', 'window_start')) and ic['eval']['chains'] == cfg['chains']
        ld = lambda f: dict(np.load(f)); RT = Run(ld(D / f'truth/truth_{pn}_L{L}.npz'), p9, L, ('i9', 'truth', pn), cfg)
        qt, bt = quant(RT, RT.w0), quant(RT, RT.w)

        def add(method, k, a, b):
            ok = None; hw = None
            if a['point'] is not None and b['point'] is not None and a['sd'] is not None and b['sd'] is not None:
                hw = 1.96 * math.hypot(a['sd'], b['sd']); ok = bool(abs(a['point'] - b['point']) <= hw)
            rows.append(dict(P=int(Ps), method=method, quantity=k, n8=a['point'], i9=b['point'], diff=_f(a['point'] - b['point']) if a['point'] is not None and b['point'] is not None else None,
                             halfwidth95=hw, within=ok, protocol_identical=bool(same)))
        add('truth', 'm2w', n8['truth'][str(L)]['m2w'], ci(qt['m2w'][0], bt['m2w'])); add('truth', 'A', n8['truth'][str(L)]['A'], ci(qt['A'][0], bt['A']))
        for src, mp in ((D / 'pred', rp.get('emu', {})), (inh.resolve_from(HERE, rp['mpnn_dir']) if rp.get('mpnn_dir') else None, rp.get('mpnn', {}))):
            for a, b in mp.items():
                f = src / f'{b}_{pn}_L{L}.npz' if src else None
                if f'{a}_L{L}' in n8['models'] and f is not None and f.exists():
                    R = Run(ld(f), p9, L, ('i9', b, pn), cfg); e = err_ci(errs(quant(R, R.w0), qt), errs(quant(R, R.w), bt), 0.)
                    for k in ('m2w', 'r', 'E_m2'):
                        add(a, k, n8['models'][f'{a}_L{L}'][k], e[k])
        S = {s: Run(ld(D / f'pred/small_{pn}_L{s}.npz'), p9, s, ('i9', 'small', pn, s), cfg) for s in cfg['small_sizes']}
        cur = lambda w: base_curves({s: R.m2s @ getattr(R, w).T for s, R in S.items()}, {s: R.ec_raw.astype(np.float64) @ getattr(R, w).T for s, R in S.items()}, L, cfg['sa_L'])['fss_t']
        Q = lambda y: dict(m2=phase_curves(RT.t, y, p9, RT.W), m2w=phase_curves(RT.t, y, p9, RT.W).mean(0), A=np.array([cycle_areas(RT.t, RT.T, c, p9)[RT.W].mean() for c in y.T]))
        pt = cur('w0'); e = err_ci(errs(Q(pt), qt), errs(Q(cur('w')), bt), 0.)
        rows.append(dict(P=int(Ps), method='fss_t', quantity='recomputed I9 curve equals pred/fss_t npz', within=bool(np.allclose(pt[:, 0], ld(D / f'pred/fss_t_{pn}_L{L}.npz')['m2'], rtol=1e-4))))
        for k in ('m2w', 'r', 'E_m2'):
            add('fss_t', k, n8['baselines'][str(L)]['fss_t'][k], e[k])
    return rows


# ------------------------------------------------------------------------------------------------ score: stage, tables, figures (s6)

def stage_score(cfg, out):
    v = lock.verify(out / 'LOCK.json', out); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:800]} truth manifest {tmf}')
    Lk = lock.Locked(out / 'LOCK.json', out); drop = Lk.json('pred/DROPPED.json')
    res = dict(plan='studies/driven_xi/PLAN.md r4 (post hoc exploratory study; no pass/fail criterion)', lock=v, truth_manifest=tmf, dropped=drop,
               chronology='truth RNG label and every truth npz carry the LOCK.json digest (lock_sha); the inherited mtime check of lock.verify remains part of the integrity gate (it passes trivially because the NAS clock runs ~8.8 h ahead); chronology evidence is the lock_sha binding only',
               binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], scorer_sha256=lock.sha256(HERE / 'dxi.py'), plan_sha256=plan_sha()),
               net_sha256=json.loads(Lk.rec['note'])['net_sha256'], nboot=cfg['nboot'], P={})
    for r in cfg['periods']:
        if r['P'] not in drop['P']:
            t0 = time.time(); res['P'][str(r['P'])] = score_P(cfg, r['P'], drop, lambda f: dict(np.load(out / f)), Lk.npz)
            print(f"scored P={r['P']} in {time.time() - t0:.0f} s", flush=True)
    res['reproducibility_I9'] = repro(cfg, res)
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=_f)); md = report(res, cfg)
    (out / 'score.md').write_text(md); figures(res, cfg, out); print(md, flush=True)


def _n(x, d=3):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}g}'


def _c(c, d=3):
    if not c or c.get('point') is None:
        return '—'
    return f"{_n(c['point'], d)}" + (f" [{_n(c['ci95'][0], d)}, {_n(c['ci95'][1], d)}]" if c.get('ci95') else '')


def _tab(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows] + ['']


def _cx(c, d=3):
    """Interval with the number of defined bootstrap replicates (next to every xi interval)."""
    return '—' if not c or c.get('point') is None else f"{_c(c, d)} (n {c.get('n_boot')}/{c.get('n_boot_total')})"


def _band(b):
    return '—' if not b or b.get('c') is None else f"c {b['c']:.2f}, n_V {b['n_V']}, lo {b['lo_max']:.3g} @ {b['lo_max_phase']}, hi {b['hi_max']:.3g}"


def _sc(c):
    return ', '.join(f'{k} {v}' for k, v in c.items() if v)


FLAG = {'over_quarter': '‡', 'undefined_nonOZ': '§'}
BOUNDARY = [('length at most the training size, s close to 2', 'consistent with extrapolating local statistics and with self-averaging',
             "rejection of the 'easy case' objection"),
            ('validated length above 24 and an accurate prediction', 'evidence that correlation statistics beyond the training range are reproduced',
             'an advantage specific to this architecture, or a causal mechanism'),
            ('L128 finite-size-limited', 'whether the L128 finite-system response is reproduced', 'the bulk driven response, infinite-size generalisation'),
            ('xi undefined, or L256 also limited', 'a limit of the present length estimate', "a physical lower bound '>= L/4'"),
            ('stationarity or initial-strata agreement not established', 'a result for this initialisation and observation window', 'the mechanism of a stationary periodic response')]


def report(res, cfg):
    Lt, Lb = str(cfg['target_L']), str(cfg['big_L']); th = cfg['thresholds']; pairs = [f'{a}_{b}' for a, b in cfg['s_pairs'] + cfg.get('s_pairs_small', [])]
    win = lambda s: 'periodic-stationary' if s['passed'] else 'finite-time window response'
    fl = lambda t: ''.join(FLAG[s] for s in t['ratio_flags'])
    out = ['# N8 driven_xi score', '',
           f"Post hoc exploratory study (PLAN.md r4): effect sizes and intervals, no pass/fail criterion. lock ok {res['lock']['ok']} sha {res['lock']['lock_sha256'][:16]} "
           f"({res['lock']['created_utc']}); truth manifest ok {res['truth_manifest']['ok']}; dropped by the stop rule: P {res['dropped']['P']}, emulator L{Lb} {res['dropped']['emu_big']}; "
           f"MPNN inclusion: {(res['dropped'].get('mpnn_decision') or {}).get('rule')}.",
           f"Chronology: {res['chronology']}.",
           f"Intervals: stratified chain bootstrap, {res['nboot']} replicates; descriptive quantities percentile 95%, errors and paired contrasts point ± 1.96 SD (truth replicate shared by all methods; "
           'such an interval of a non-negative error can extend below 0). (n k/N) = replicates in which the quantity is defined; E_xi and xi ratios get no interval below 95% definition. '
           'Lengths in microscopic lattice units. xi = 2 xi_12 (k = 0-free, modes (1,0) and (2,0)); 2x2 blocking multiplies S(k) by cos²(kx/2)cos²(ky/2), not corrected (negligible for xi ≳ 3).',
           f"Phase states (PLAN r4): valid (defined, xi/L ≤ {th['fs_xi_over_L']}, above {th['xi_sigma']:g} SD, ≥ {th['min_defined_frac']:.0%} replicates defined), over_quarter (‡; L-limited diagnostic, not a bound), "
           'l128_l256_disagree, noisy, undefined_nonOZ (§; rho ≥ khat_2²/khat_1²: the spectrum is steeper than a Lorentzian between k1 and k2 - shape information, not a length bound), undefined_low (rho ≤ 1). '
           'xi_valid_max and the ratios /24, /128, /10 come only from valid phases (point and interval at the fixed phase of the maximum: pointwise, not selection-adjusted, descriptive only); ‡/§ mark periods with such phases. '
           f"The training-size wording uses a simultaneous 95% max-|t| bootstrap band over the fixed valid set V (log scale; a replicate undefined on any phase of V counts as +inf; more than 5% such replicates -> no band): "
           f"'exceeds' only if max lo > {th['train_L']}; 'easy case' only if max hi < {th['train_L']} and there is no over_quarter, undefined_nonOZ or l128_l256_disagree phase. "
           'The same rule is applied at every L and to model curves. '
           f"R_half is reported separately, only on phases with U4 > {th['u4_disordered']} or undefined xi_12 (on the disordered side it is far below xi); R_B1 is dominated by thermal fluctuations near criticality.",
           f"Self-averaging exponent s: effective exponent between two finite sizes on the given window; labels with delta = {th['s_delta']} (CI inside [2-delta, 2+delta], first condition takes precedence / CI excludes 2 / undetermined); never 'the target self-averages'. "
           'L256 is a finite-size sensitivity check (same-phase comparison and its own valid maximum), not a bulk value; error metrics are always against the truth of the same L. '
           'Emulator size generalisation is measured only for seed 1 at P = 1600-6400.',
           'Information tiers: emulators and MPNN = tier A (contract-0 equilibrium and quench data only); FSS_t, SA, two-term, crossover = tier B (small-system runs of the SAME drive, more information; post hoc baselines; '
           f"SA from L = {cfg['sa_L']} is weak because L = {cfg['sa_L']} need not self-average under this drive). Scope: a mechanism diagnosis of these frozen models; baselines are compared with each model only through paired contrasts.", '',
           '## Interpretation boundaries (fixed before the run)', '']
    out += _tab(['observation', 'allowed conclusion', 'still not shown'], BOUNDARY)
    out += [f'## Table A: truth, L = {Lt}', '']
    rows = []
    for P, r in res['P'].items():
        t = r['truth'][Lt]; s = r['s']; tb = r['truth'].get(Lb); ba = t.get('big_at_phase_max')
        rows.append([P, _n(t.get('xi_valid_min')), _cx(t.get('xi_valid_max')), _n(t['phase_max_coord'], 2), (_cx(ba) + f" [{ba['state']}]") if ba else '—',
                     _sc(t['state_counts']), _n((t.get('over_quarter_max') or {}).get('point')), (_cx(tb['xi_valid_max']) + fl(tb)) if tb and Lb != Lt else '—',
                     f"{_n(t['R_half_max'])}{' >L/4' if t['R_half_over_quarter'] else ''} ({t['R_half_n_used']} used: {_sc(t['R_half_used_states'])}; {t['R_half_n_nan']} NaN)",
                     *[_c(t['ratios'][k]) + fl(t) for k in ('train_L', 'target_L', 'rf')], _band(t['train_band']), t['train_label'], _c(t['m2w']),
                     *[f"{_c(s[k]['window'])}; φ {_n(s[k]['phase_range'][0])}..{_n(s[k]['phase_range'][1])}; {s[k]['label']}" if k in s else '—' for k in pairs],
                     f"{_n(t['U4_range'][0])}..{_n(t['U4_range'][1])}", win(t['stationarity']), (t['init'] or {}).get('label', '—')])
    out += _tab(['P', 'xi min (valid)', 'xi_valid_max (interval at that phase)', 'phase', f'L{Lb} same phase [state]', 'phase states', 'over_quarter max (diagnostic)', f'xi_valid_max L{Lb}',
                 'R_half max (phases used: states; NaN)', f"xi_valid_max/{th['train_L']} (pointwise)", f"/{th['target_L']}", f"/{th['rf_micro']}", 'simultaneous band (c, n_V, max lo @ phase, max hi)', 'training-size wording', 'window <m²>',
                 *[f's_{k} window; phase range; label' for k in pairs], 'U4 range', 'window', 'initial strata (paired differences)'], rows)
    dv = [f"{P} ({k})" for P, r in res['P'].items() for k, v in r['s'].items() if v['label'] == 'deviates from 2']
    aux = [f"{P} ({k})" for P, r in res['P'].items() for k, v in r['s'].items() if v['ci_inside_delta'] and v['ci_excludes_2']]
    out += [f"Periods where s 'deviates from 2' (label, outside the delta band): {', '.join(dv) or 'none'}. Auxiliary: interval inside the delta band but excluding 2: {', '.join(aux) or 'none'}.", '',
            'xi_valid_max is the maximum over valid phases of a noisy curve (biased upward); its interval is taken at that fixed phase (pointwise, not selection-adjusted). Other truth sizes:', '']
    rows = [[P, L, _n(t.get('xi_valid_min')), _cx(t.get('xi_valid_max')) + fl(t), t['train_label'], _sc(t['state_counts']), f"{_n(t['R_half_max'])} ({t['R_half_n_used']}, {t['R_half_n_nan']})",
             _c(t['m2w']), win(t['stationarity']), f"{_n(t['R_B1_range'][0])}..{_n(t['R_B1_range'][1])}",
             f"{_n(t['xi_2nd']['range'][0])}..{_n(t['xi_2nd']['range'][1])} ({t['xi_2nd']['n_phase']})" if t['xi_2nd']['range'] else '—']
            for P, r in res['P'].items() for L, t in r['truth'].items()]
    out += _tab(['P', 'L', 'xi min (valid)', 'xi_valid_max', 'training-size wording', 'phase states', 'R_half max (used, NaN)', 'window <m²>', 'window', 'R_B1 range', 'xi_2nd range (phases with U4 < 0.1)'], rows)
    out += ['## Table B: learned models against truth', '',
            'Per model seed (three seeds of one contract: their spread is a range, not an interval). Noise floor = truth half-split (one per P and L; E_xi on the model\'s own phase set) × √[(1/n_p + 1/n_t)/(4/n_t)]; '
            '×floor = |value| / floor (log ratio for <m²>). E_xi on the fixed phase set where truth and model are valid; "excluded" = truth-valid phases the model does not have as valid, by its state.', '']
    rows = []
    for P, r in res['P'].items():
        for k, e in r['models'].items():
            f_ = e['noise_floor']['floor']; mu = e['floor_multiples']
            rows.append([P, k, _c(e['r']), _n(f_['r']), _n(mu['r'], 2), _c(e['E_m2']), _n(f_['E_m2']), _n(mu['E_m2'], 2), _c(e['m2_ratio']), _n(mu['m2_ratio'], 2),
                         f"{_cx(e['E_xi'])} ({e['E_xi']['n_phase']} phases)", _n(f_['E_xi']), _n(mu['E_xi'], 2), _sc(e['excluded_truth_valid_phases']) or '—',
                         _cx(e['xi_ratio']) + (f" [{e['xi_ratio'].get('pred_state_at_phase')}]" if e['xi_ratio'].get('pred_state_at_phase') else ''), _n(f_['xi_ratio']),
                         _cx(e['xi_valid_max']), _sc(e['state_counts']), _n(e['R_half_ratio']), _n(f_['R_half_ratio']), win(e['stationarity']), (e['init'] or {}).get('label', '—')])
        for fam, rg in r['seed_range'].items():
            f = lambda k: f"{_n(rg[k][0])}..{_n(rg[k][1])}" if rg[k] else '—'
            rows.append([P, f'{fam}: range over L{Lt} seeds', f('r'), '', '', f('E_m2'), '', '', f('m2_ratio'), '', f('E_xi'), '', '', '', f('xi_ratio'), '', '', '', '', '', '', ''])
    out += _tab(['P', 'run', 'r = A_pred/A_ref − 1', 'floor |r|', '×floor', 'E_m2', 'floor', '×floor', 'window <m²> ratio', '×floor', 'E_xi', 'floor', '×floor', 'excluded',
                 'xi ratio at truth valid-max phase [model state]', 'floor |log|', 'model xi_valid_max', 'model phase states', 'R_half ratio at truth R_half-max phase', 'floor |log|',
                 'window', 'initial strata'], rows)
    es = [(P, k, v) for P, r in res['P'].items() for k, v in r['s'].items() if not k[0].isdigit()]
    if es:
        out += _tab(['P', 'model pair', 's window', 'phase range', 'label'], [[P, k, _c(v['window']), f"{_n(v['phase_range'][0])}..{_n(v['phase_range'][1])}", v['label']] for P, k, v in es])
    out += ['## Table C: tier-B baselines against truth', '',
            'r, E_m2 and window <m²> ratio as in Table B; (×) = ratio to the truth sampling noise (half-split/√2), descriptive only. Paired contrasts per model: dE_m2 = E_base − E_model and '
            'd|r| = |r_base| − |r_model| on the same truth replicates (point ± 1.96 SD); the label is set by the sign of the interval only; "within floor" = the interval lies inside ± the model\'s (P, L) truth sampling-noise floor at these chain counts (description of noise, not an equivalence claim).', '']
    rows = []
    for P, r in res['P'].items():
        for L, bl in r['baselines'].items():
            rows.append([P, L, *[x for n in BASE for x in (_c(bl[n]['r']) + f" ({_n(bl[n]['ratio_to_truth_noise']['r'], 2)}×)",
                                                            _c(bl[n]['E_m2']) + f" ({_n(bl[n]['ratio_to_truth_noise']['E_m2'], 2)}×)", _c(bl[n]['m2_ratio']))],
                         f"{_n(bl['cross']['implied_length_range'][0])}..{_n(bl['cross']['implied_length_range'][1])}" if bl['cross']['implied_length_range'] else '—'])
    out += _tab(['P', 'L', *[f'{n} {k}' for n in BASE for k in ('r', 'E_m2', '<m²> ratio')], 'crossover implied length (c0/c1)^½ range'], rows)
    lab = lambda x: x['label'] + (' (within floor)' if x['within_truth_noise_floor'] else '')
    rows = [[P, L, n, m, _c(c['dE_m2']), lab(c['dE_m2']), _c(c['d_abs_r']), lab(c['d_abs_r'])]
            for P, r in res['P'].items() for L, bl in r['baselines'].items() for n in BASE for m, c in bl[n]['paired'].items()]
    if rows:
        out += _tab(['P', 'L', 'baseline', 'model', 'dE_m2', 'label', 'd|r|', 'label'], rows)
    if res['reproducibility_I9']:
        out += ['## Reproducibility against I9 and N3 (report, not a verdict)', '', 'Same estimators on the frozen I9 files and N3 MPNN rollouts; within = |N8 − I9| ≤ 1.96 √(sd² + sd²).', '']
        out += _tab(['P', 'method', 'quantity', 'N8', 'I9/N3', 'difference', '95% half-width', 'within'],
                    [[x['P'], x['method'], x['quantity'], _n(x.get('n8'), 4), _n(x.get('i9'), 4), _n(x.get('diff'), 2), _n(x.get('halfwidth95'), 2),
                      '—' if x['within'] is None else ('yes' if x['within'] else 'NO')] for x in res['reproducibility_I9']])
    return '\n'.join(out)


def figures(res, cfg, out):
    """s6 item 4: fig_a (xi and R_half against phase), fig_b (errors against P), fig_c (s against phase, <m2> against L)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']; ink, mute = '#0b0b0b', '#52514e'
    seq = ['#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#104281', '#0d366b']
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': mute, 'axes.labelcolor': ink, 'xtick.color': mute, 'ytick.color': mute, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': .5, 'lines.linewidth': 1.4, 'legend.frameon': False})
    Ps = list(res['P']); Lt, Lb = str(cfg['target_L']), str(cfg['big_L']); n = len(Ps); arr = lambda v: np.array([np.nan if x is None else x for x in v], float)
    emus = sorted({k for r in res['P'].values() for k in r['models']}); ls = ['-', '--', ':', '-.']
    fig, ax = plt.subplots(2, n, figsize=(2.3 * n, 4.4), squeeze=False, sharex=True)
    for i, P in enumerate(Ps):
        r = res['P'][P]; t = r['truth'][Lt]; x = np.arange(1, t['n_phase'] + 1) / t['n_phase']
        vm = lambda o: np.where(np.array(o['xi_state']) == 'valid', arr(o['xi']), np.nan)      # xi drawn on valid phases; all defined phases faint
        va = np.array(t['xi_state']) == 'valid'; ax[0, i].fill_between(x, np.where(va, arr(t['xi_lo']), np.nan), np.where(va, arr(t['xi_hi']), np.nan), color=C[0], alpha=.2, lw=0)
        ax[0, i].plot(x, arr(t['xi']), color=C[0], lw=.6, alpha=.35); ax[0, i].plot(x, vm(t), color=C[0], label=f'truth L{Lt} (valid phases)')
        ax[0, i].axhline(cfg['thresholds']['fs_xi_over_L'] * int(Lt), color=mute, lw=.8, ls=':')
        ax[1, i].plot(x, arr(t['R_half']), color=C[0], label=f'truth L{Lt}')
        if Lb in r['truth'] and Lb != Lt:
            ax[0, i].plot(x, vm(r['truth'][Lb]), color=C[2], label=f'truth L{Lb}'); ax[1, i].plot(x, arr(r['truth'][Lb]['R_half']), color=C[2], label=f'truth L{Lb}')
        for k in emus:
            if k in r['models']:
                e = r['models'][k]; big = e['L'] != cfg['target_L']; kw = dict(color=C[3] if big else (C[6] if e['family'] == 'mpnn' else C[1]), ls=ls[emus.index(k) % 4], lw=1, label=k)
                ax[0, i].plot(x, vm(e), **kw); ax[1, i].plot(x, arr(e['R_half']), **kw)
        ax[0, i].set_title(f'P = {P}', color=ink); ax[1, i].set_xlabel('phase (fraction of period)')
    ax[0, 0].set_ylabel('xi (micro units; dotted: L/4)'); ax[1, 0].set_ylabel('R_half (micro units)')
    h, l = ax[0, -1].get_legend_handles_labels(); h2, l2 = ax[0, 0].get_legend_handles_labels(); d = dict(zip(l2 + l, h2 + h))
    fig.legend(d.values(), d.keys(), loc='lower center', ncol=len(d), bbox_to_anchor=(.5, -.04)); fig.tight_layout(); fig.savefig(out / 'fig_a.pdf', bbox_inches='tight'); plt.close(fig)

    x = np.array([int(P) for P in Ps], float); ks = [('r', '|r| (loop area)'), ('E_m2', 'E_m2'), ('E_xi', 'E_xi')]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for a, (k, lab) in zip(ax, ks):
        g = lambda f: np.array([abs(v) if v is not None else np.nan for v in (f(res['P'][P]) for P in Ps)], float)
        mods = sorted({m for r in res['P'].values() for m, e in r['models'].items() if e['L'] == int(Lt)})
        for j, m in enumerate(mods):
            g_ = lambda r, m=m: (r['models'].get(m) or {}).get(k, {}).get('point')
            a.plot(x, g(g_), color=C[6] if m.startswith('mpnn') else C[0], ls=ls[j % 4], marker='o', ms=4, label=m)
        a.plot(x, g(lambda r: (r['models'].get(f"emu_s{cfg['emu']['seeds'][0]}_L{Lt}") or {}).get('noise_floor', {}).get('floor', {}).get(k)), color=mute, ls='--', lw=1, label=f"noise floor (emu_s{cfg['emu']['seeds'][0]})")
        if k != 'E_xi':
            for j, b in enumerate(BASE):
                a.plot(x, g(lambda r: r['baselines'][Lt][b][k]['point']), color=C[1 + j], marker='s', ms=4, label=f'{b} (tier B)')
        pos = any((np.asarray(ln.get_ydata(), float) > 0).any() for ln in a.get_lines())   # display guard only: no positive value -> linear axis
        a.set_xscale('log'); a.set_yscale('log' if pos else 'linear')
        if not pos:
            a.text(.5, .5, 'no defined values', transform=a.transAxes, ha='center', color=mute)
        a.set_xlabel('period P (sweeps)'); a.set_ylabel(lab); a.set_xticks(x); a.set_xticklabels(Ps); a.minorticks_off()
        top = a.secondary_xaxis('top'); top.set_xticks(x); top.minorticks_off(); top.set_xlabel(f"truth xi_valid_max / {cfg['thresholds']['train_L']}")
        top.set_xticklabels([_n((res['P'][P]['truth'][Lt]['ratios']['train_L'] or {}).get('point'), 2) + ''.join(FLAG[s] for s in res['P'][P]['truth'][Lt]['ratio_flags']) for P in Ps])
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=len(l), bbox_to_anchor=(.5, -.08)); fig.tight_layout()
    fig.savefig(out / 'fig_b.pdf', bbox_inches='tight'); plt.close(fig)

    pairs = [f'{a}_{b}' for a, b in cfg['s_pairs'] + cfg.get('s_pairs_small', [])]; fig, ax = plt.subplots(1, len(pairs) + 1, figsize=(3.6 * (len(pairs) + 1), 3.3))
    col = lambda i: seq[min(int(round(i * (len(seq) - 1) / max(n - 1, 1))), len(seq) - 1)]
    for a, k in zip(ax, pairs):
        for i, P in enumerate(Ps):
            s = res['P'][P]['s'][k]; ph = np.arange(1, len(s['phase']) + 1) / len(s['phase']); a.plot(ph, s['phase'], color=col(i), label=f'P = {P}')
        for y in (2, .25):
            a.axhline(y, color=mute, lw=.8, ls=':')
        a.set_xlabel('phase (fraction of period)'); a.set_ylabel(f's ({k.replace("_", ", ")})  [2 self-averaging, 1/4 critical]')
    for i, P in enumerate(Ps):
        r = res['P'][P]; pts = sorted([(int(L), v['m2w']['point']) for L, v in r['small'].items()] + [(int(L), v['m2w']['point']) for L, v in r['truth'].items()])
        ax[-1].plot(*zip(*pts), color=col(i), marker='o', ms=3.5, label=f'P = {P}')
    ax[-1].set_xscale('log'); ax[-1].set_yscale('log' if any((np.asarray(ln.get_ydata(), float) > 0).any() for ln in ax[-1].get_lines()) else 'linear'); ax[-1].set_xticks(sorted(set(cfg['small_sizes'] + cfg['truth_sizes']))); ax[-1].set_xticklabels(sorted(set(cfg['small_sizes'] + cfg['truth_sizes'])))
    ax[-1].tick_params(axis='x', which='minor', bottom=False, labelbottom=False); ax[-1].set_xlabel('L'); ax[-1].set_ylabel('window <m²> (microscopic runs)')
    h, l = ax[-1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=len(l), bbox_to_anchor=(.5, -.07)); fig.tight_layout()
    fig.savefig(out / 'fig_c.pdf', bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------------------------------------ bench (s8)

@torch.no_grad()
def stage_bench(cfg, out, nblk=300, nrec=40, only=None, warm=10):
    """Dedicated-card benchmark (results-blind). only='mpnn': measure the MPNN config only and MERGE it into an existing
    bench.json (the other entries are kept). Warm-up blocks (for MPNN: torch.compile) are timed separately. Writes the
    cost of every job, the stop rule (non-MPNN total) and the MPNN inclusion decision as computed numbers."""
    sync = torch.cuda.synchronize if DEV == 'cuda' else (lambda: None); p0 = proto_of(cfg, cfg['periods'][0]['P']); Tk = schedule(p0)[0]
    bf = out / 'bench.json'; b = json.loads(bf.read_text()) if bf.exists() and only else dict(configs={})
    eb = cfg['emu_big']; mp = cfg.get('mpnn')
    todo = [('emu', cfg['emu']['L'], cfg['chains'], nblk), ('emu', eb['L'], eb['chains'], nblk)]
    todo += [('micro', L, cfg['chains'], max(nblk // 3, 20)) for L in cfg['small_sizes'] + cfg['truth_sizes']]
    if mp:
        todo.append(('mpnn', mp['L'], mp['chains'], nblk))
    if only:
        todo = [x for x in todo if x[0] == only]
    for kind, L, B, n in todo:
        if DEV == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        g = gen('driven_xi_bench', kind, L); Tt = [torch.full((B,), float(t), device=DEV) for t in Tk[:50]]; meter = SkMeter(L, B, cfg['fft_chunk'])
        if kind == 'micro':
            sm = Micro(L, np.full(B, Tk[0]), g, J2=cfg['J2']); x = sm.init(B); run = lambda x, n: micro_run(sm, x, n, lambda k: Tt[k % 50], lambda k, x: None)
        else:
            k_ = kernel_of(cfg, f"{kind}_s{(mp if kind == 'mpnn' else cfg['emu'])['seeds'][0]}")[0]; x = kernel_init_eq(B, L // 2, g)
            run = lambda x, n: kernel_run(k_, x, n, lambda k: Tt[k % 50], g, lambda k, y: None)
        sync(); t0 = time.time(); x = run(x, warm); sync(); tw = time.time() - t0
        t0 = time.time(); x = run(x, n); sync(); sb = (time.time() - t0) / n
        y = coarse(x) if kind == 'micro' else x; meter(y); sync(); t0 = time.time()
        for _ in range(nrec):
            y.mean((1, 2)); coarse_energy(y); meter(y)
        sync(); sr = (time.time() - t0) / nrec
        b['configs'][f'{kind}_L{L}_B{B}'] = dict(s_per_block=sb, s_per_record=sr, blocks_timed=n, warmup_blocks=warm, warmup_s=tw,
                                                 peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else None,
                                                 host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), utc=time.strftime('%F %T', time.gmtime()))
        print(f'{kind} L{L} B{B}: warm-up {warm} blocks {tw:.1f} s; {sb:.4f} s/block, {sr:.4f} s/record', flush=True); del x, y
    b.update(host=b.get('host', HOST), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu')
    md = mpnn_decision(cfg, b) if mp else dict(mpnn_jobs=[])
    J = jobs(cfg, dict(P=[], emu_big=False, mpnn_jobs=all_mpnn(cfg) if mp else []))
    b['jobs'] = {j['id']: dict(blocks=j['blocks'], nrec=j['nrec'], chains=j['chains'], hours=job_cost(j, b) / 3600) for j in J if bench_key(j) in b['configs']}
    grp = lambda j: 'mpnn' if j['family'] == 'mpnn' else 'emu_big' if j['stage'] == 'emu' and j['L'] == eb['L'] else j['stage']
    b['group_gpu_h'] = {g_: sum(b['jobs'][j['id']]['hours'] for j in J if grp(j) == g_ and j['id'] in b['jobs']) for g_ in ('emu', 'emu_big', 'small', 'truth', 'mpnn')}
    b['group_gpu_h']['mpnn_all_periods_x_seeds'] = b['group_gpu_h'].pop('mpnn')
    b['total_gpu_h'] = sum(v for k, v in b['group_gpu_h'].items() if not k.startswith('mpnn'))
    b['longest_job_h'] = max((v['hours'], k) for k, v in b['jobs'].items() if not k.startswith('mpnn'))
    sr = cfg['stop_rule']; b['stop_rule'] = dict(max_gpu_h=sr['max_gpu_h'], total_gpu_h=b['total_gpu_h'], exceeded=bool(b['total_gpu_h'] > sr['max_gpu_h']),
                                                 would_drop=dict(P=sr['drop_P'], emu_big=sr['drop_emu_big']) if b['total_gpu_h'] > sr['max_gpu_h'] else None,
                                                 total_gpu_h_at_5x_contention=5 * b['total_gpu_h'], note='dedicated-card rates; applied to the non-MPNN total')
    if mp and mp['inclusion']['bench_key'] in b['configs']:
        b['mpnn_inclusion'] = dict(md, note='computed from this benchmark by cfg mpnn.inclusion; NOT locked here (dropped() writes it into the locked pred/DROPPED.json)')
    out.mkdir(parents=True, exist_ok=True); bf.write_text(json.dumps(b, indent=1))
    print(json.dumps({k: b.get(k) for k in ('group_gpu_h', 'total_gpu_h', 'longest_job_h', 'stop_rule', 'mpnn_inclusion')}, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ driver (s7)

def stall_threshold(cfg, j):
    """S7: per job, max(stall_min_s, stall_factor x expected segment time) with segment = seg_max blocks at the
    benchmark rate of the job's configuration (stall_min_s alone without a benchmark entry)."""
    jc = cfg['jobs']; b = BENCH[0]; c = (b or {}).get('configs', {}).get(bench_key(j))
    return max(jc['stall_min_s'], jc['stall_factor'] * jc['seg_max'] * c['s_per_block']) if c else jc['stall_min_s']


def status(cfg, out, stage, extra=None, mon=None, groups=('small', 'emu', 'truth')):
    """OUT/STATUS.json: stage, done/total and exhausted jobs per group, conflicts, per-job progress of running claims,
    alarms. Stall timing (S5): the driver records when it first saw each (token, block) on its own MONOTONIC clock, so
    no host or NAS wall clock enters; a job whose progress is unchanged longer than its stall threshold, or open jobs of
    the awaited groups with no running claim for stall_min_s, raise an alarm (STATUS.json + driver log, no kill). The
    external watch of updated_epoch (stage statuscheck) covers a driver or NAS stall."""
    J = jobs(cfg, dropped(cfg, out)); byid = {j['id']: j for j in J}; st = {}; now = time.monotonic(); alarms = []; mon = {} if mon is None else mon
    for s in ('small', 'emu', 'truth'):
        js = [j for j in J if j['stage'] == s]
        st[s] = dict(done=sum(is_done(out, j) for j in js), total=len(js), failed=[j['id'] for j in js if exhausted(out, j, cfg)])
    run = []; prog = mon.setdefault('prog', {})
    for d in sorted((out / 'jobs').glob('[!.]*')) if (out / 'jobs').exists() else []:
        j = byid.get(d.name); o = _owner(d) or {}; T = o.get('token')
        if j is None or T is None or (d / f'released.{T}').exists() or is_done(out, j):
            continue
        hb = _read_json(d / f'hb.{T}') or {}; blk, N = hb.get('block'), hb.get('N'); key = (T, blk)
        if prog.get(d.name, (None, None))[0] != key:
            prog[d.name] = (key, now)
        age = now - prog[d.name][1]; thr = stall_threshold(cfg, j)
        run.append(dict(job=d.name, host=o.get('host'), gpu=o.get('gpu'), block=blk, N=N, frac=_f(blk / N) if blk is not None and N else None,
                        unchanged_for_s=round(age), stall_threshold_s=round(thr)))
        if age > thr:
            alarms.append(f"{d.name}: no progress for {age / 3600:.1f} h (threshold {thr / 3600:.1f} h) on {o.get('host')}:{o.get('gpu')} (block {blk}/{N})")
    op = [j for j in J if j['stage'] in groups and not is_done(out, j) and not exhausted(out, j, cfg)]
    mon['idle_since'] = (mon.get('idle_since') or now) if op and not run else None
    if mon['idle_since'] and now - mon['idle_since'] > cfg['jobs']['stall_min_s']:
        alarms.append(f"no-worker: {len(op)} open jobs ({', '.join(sorted({j['stage'] for j in op}))}) and no running claim for {(now - mon['idle_since']) / 3600:.1f} h "
                      '(worker loops ended? see OUT/logs and OUT/fail; re-run run_all.sh)')
    for a in alarms:   # each alarm at most once per hour in the driver log
        k = a.split(':')[0]
        if now - mon.setdefault('printed', {}).get(k, -1e9) > 3600:
            print(time.strftime('%F %T'), 'ALARM', a, flush=True); mon['printed'][k] = now
    cf = sorted(p.name for p in (out / 'conflict').glob('*.json')) if (out / 'conflict').exists() else []
    s = dict(stage=stage, jobs=st, jobs_done=sum(v['done'] for v in st.values()), jobs_total=len(J), running=run, alarms=alarms,
             conflicts=dict(n=len(cf), fatal=[c for c in cf if '.FATAL.' in c]), host=HOST, pid=os.getpid(),
             updated_host_time=time.strftime('%F %T'), updated_utc=time.strftime('%F %T', time.gmtime()), updated_epoch=time.time(), **(extra or {}))
    _put_json(out / 'STATUS.json', s)
    return st


def verify_done(cfg, out, mon):
    """Driver: hash each finished result ONCE against its done record (and FATAL conflicts stop the run)."""
    ver = mon.setdefault('verified', set())
    for j in jobs(cfg, dropped(cfg, out)):
        if j['id'] not in ver and is_done(out, j):
            if lock.sha256(out / j['file']) != done_rec(out, j)['sha256']:
                conflict(out, j, 'FATAL', reason='driver: file sha differs from its done record')
            ver.add(j['id'])
    if fatal(out):
        raise RuntimeError(f'FATAL conflicts: {[p.name for p in fatal(out)]} (see OUT/conflict; results are kept unchanged)')


def driver(cfg, out, cfg_path, cfg_src, poll=60):
    if (out / 'DONE').exists():
        print('DONE already present'); return 0
    if (out / 'FAILED').exists():
        os.replace(out / 'FAILED', out / f'FAILED.prev.{int(time.time())}')
    t0 = time.time(); mon = {}
    try:
        def wait(stage, groups):
            while True:
                st = status(cfg, out, stage, dict(started_epoch=t0), mon, groups); verify_done(cfg, out, mon)
                bad = [x for g in groups for x in st[g]['failed']]
                if bad:
                    raise RuntimeError(f'jobs failed on more than {cfg["jobs"]["retries"]} distinct cards: {bad} (see OUT/fail; remove the fail records to retry)')
                if all(st[g]['done'] == st[g]['total'] for g in groups):
                    return
                if (out / 'STOP').exists():
                    raise RuntimeError('STOP file present')
                time.sleep(poll)
        drop = dropped(cfg, out); wait('small+emu', ('small', 'emu'))
        if not (out / 'LOCK.json').exists():
            status(cfg, out, 'baseline', mon=mon)
            if not all((out / f).exists() for f in base_files(cfg, drop)):
                stage_baseline(cfg, out)
            status(cfg, out, 'lock', mon=mon); stage_lock(cfg, out, cfg_path, cfg_src)
        truth_go(out); wait('truth', ('truth',)); truth_manifest(cfg, out)
        status(cfg, out, 'score', mon=mon); stage_score(cfg, out)
        (out / 'DONE').write_text(time.strftime('%F %T') + '\n'); status(cfg, out, 'done', dict(started_epoch=t0), mon)
        for f in (out / 'ckpt').glob('*'):   # every attempt's checkpoints, only after DONE
            f.unlink()
        return 0
    except Exception:
        tb = traceback.format_exc(); (out / 'FAILED').write_text(tb); print(tb, flush=True)
        try:
            status(cfg, out, 'failed', dict(reason=tb.strip().splitlines()[-1]), mon)
        except Exception:
            pass
        return 1


def statuscheck(cfg, out):
    """External watch (S4/S7, r4). Exit codes, decided in this order:
       0 DONE present (or, at the end, fresh STATUS without alarms)
       2 OUT/FAILED present or STATUS stage == 'failed'
       3 a FATAL conflict record exists
       1 STATUS.json stale (not updated within status_stale_s) or unreadable
       4 STATUS fresh but alarms present
    Call it under a timeout from outside (run_all.sh header): `timeout -k 10 120 $PY -B dxi.py statuscheck ...`;
    exit 124 / 137 there means no response (NAS stall suspected)."""
    if (out / 'DONE').exists():
        print('DONE'); return 0
    s = _read_json(out / 'STATUS.json')
    if (out / 'FAILED').exists() or (s or {}).get('stage') == 'failed':
        print('FAILED:', ((out / 'FAILED').read_text().strip().splitlines() or [''])[-1] if (out / 'FAILED').exists() else (s or {}).get('reason')); return 2
    if fatal(out):
        print('FATAL conflict:', [p.name for p in fatal(out)]); return 3
    if not s:
        print('no readable STATUS.json'); return 1
    age = time.time() - s['updated_epoch']; ok = age <= cfg['jobs']['status_stale_s']; al = s.get('alarms', [])
    print(f"STATUS {'ok' if ok else 'STALE'}: stage {s['stage']}, updated {age:.0f} s ago, {s['jobs_done']}/{s['jobs_total']} jobs, alarms {len(al)}, "
          f"conflicts {s.get('conflicts', {}).get('n')}")
    if not ok:
        return 1
    return 4 if al else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['bench', 'plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score', 'worker', 'driver', 'statuscheck'])
    ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', help='bench: measure only this family (e.g. mpnn) and merge into the existing bench.json')
    a = ap.parse_args(argv); out = Path(a.out).resolve(); st = a.stage
    if st == 'bench':
        out.mkdir(parents=True, exist_ok=True); return stage_bench(json.loads(Path(a.cfg).read_text()), out, only=a.only)
    if st == 'statuscheck':
        return statuscheck(json.loads(Path(a.cfg).read_text()), out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = h2h.effective_cfg(a.cfg, out); lock.check_method_names(cfg['kernels'])
    bf = cfg['stop_rule'].get('bench'); BENCH[0] = json.loads(inh.resolve_from(HERE, bf).read_text()) if bf and inh.resolve_from(HERE, bf).exists() else None
    if st == 'plan':
        drop = dropped(cfg, out); bf = cfg['stop_rule'].get('bench'); b = json.loads(inh.resolve_from(HERE, bf).read_text()) if bf else None
        for j in jobs(cfg, drop):
            print(f"{j['id']:28s} {j['stage']:5s} chains {j['chains']:5d} blocks {j['blocks']:6d} nrec {j['nrec']:5d}" + (f" est {job_cost(j, b) / 3600:6.2f} h" if b else '')
                  + ('  done' if is_done(out, j) else ''))
        print('dropped:', json.dumps(drop)); return 0
    if st in ('small', 'emu'):
        return worker(cfg, out, [st])
    if st == 'worker':
        return worker(cfg, out, ['small', 'emu', 'truth'])
    if st == 'baseline':
        return stage_baseline(cfg, out)
    if st == 'lock':
        return stage_lock(cfg, out, cfg_path, a.cfg)
    if st == 'truth':
        truth_go(out); rc = worker(cfg, out, ['truth'])
        if rc == 0 and all(is_done(out, j) for j in jobs(cfg, dropped(cfg, out)) if j['stage'] == 'truth'):
            truth_manifest(cfg, out)
        return rc
    if st == 'score':
        return stage_score(cfg, out)
    if st == 'driver':
        return driver(cfg, out, cfg_path, a.cfg)


if __name__ == '__main__':
    sys.exit(main() or 0)
