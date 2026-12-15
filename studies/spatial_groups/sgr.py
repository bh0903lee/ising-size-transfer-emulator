"""N14b spatial_groups: driven runs that ALSO record the 2D spectrum per independent chain group, so that spectral
comparisons (I(R), I_conn(R), S(k)) get intervals with G - 1 degrees of freedom instead of N14 r2's single half-split
(1 df, t1 = 12.71). The FROZEN studies/driven_xi/dxi.py (scheduler, worker, lock, truth, scorer) is used unchanged
through this adapter.

Usage (dxi stages):   python -B sgr.py <plan|small|emu|baseline|lock|truth|score|worker|driver|statuscheck> --cfg cfg.json --out OUT
       (this file):   python -B sgr.py build --cfg cfg.json | pin --cfg cfg.json | freezelist --cfg cfg.json
                      python -B sgr.py freeze --cfg cfg.json --out FREEZE_MANIFEST.json   (refuses to overwrite)

GROUP RECORD. Chain c belongs to group (c // 3) % G (cfg groups.G; chains % (3 G) == 0 is required), so every group
holds the same number of chains, an equal share of each initial-state stratum (dxi: chain % 3 = +1 / -1 / random start)
and groups are disjoint, hence independent (chains never interact). At every record the per-chain coarse power
P_k = |FFT y|^2 / l^2 (float64, exactly dxi.SkMeter's) is averaged within each group, and accumulated with the N14
aggregate weights (wsp.agg_weights on the run's record times: window, heat, cool and the 20 phase bins) into
    SkG [n_agg, G, l, l//2 + 1]  float64   = aggregate-mean of the group-mean spectrum.
Because the groups are equally sized, mean_g SkG[a, g] equals the aggregate of dxi's Sk (checked, float tolerance),
and every quantity that is LINEAR in the spectrum (I(R), I_conn(R), <m^2>_C, S(k) shells) has group values whose mean
is the full-sample value. Also stored: SkG_nper [G] (chains per group), SkG_aggs (aggregate names), SkG_rule.

RUNNER. run_driven_g is dxi.run_driven with the group accumulator added (same schedule, same RNG consumption, same
observables, same segment / checkpoint / resume / abort logic; the accumulator is saved in the checkpoint). It returns
dxi's arrays bit for bit plus the SkG arrays (tests_sgr.py). install() points dxi.run_driven at it, so dxi.run_job,
the worker, the lock and the scorer run unchanged and the extra arrays are written into the same locked npz.

MODELS (cfg). cfg['models'][name] = {code, view, key, struct, seeds, net template} as in E3: N13 nets (AR4-RF5 retrain
control, seeds 1-6; the final model chosen from N13 is added as one more entry), or {type 'p2', variant, seeds, net
template with {seed}, sha256 per seed}: the I5 AR4-RF5 checkpoints (seeds 1-3), loaded by dxi's own kernel_of.
install_runner(G) installs only the runner: colour_resample and failed_spatial record their runs through it too. Roles emu_s<100 code + seed>; `build` derives
kernels / role_map / emu.seeds; check_cfg refuses hand edits. Loader checks as colour_resample/crs_dxi.load_fmodel.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(NEXT / 'driven_xi'))
import dxi  # noqa: E402  (frozen; import only)
_DXI_LIBS0 = [str(p) for p in dxi.LIBS]   # dxi's own library list before any adapter appends study files
import sgr_runtime  # noqa: E402  (driver uniqueness / exclusive publication, Audit r2-B C-B01, C-M01)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.kernels import FieldEmu  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run, micro_run  # noqa: E402
from h2hlib.sim import DEV, Micro, coarse, coarse_energy, gen  # noqa: E402
from proto import schedule  # noqa: E402

FMODEL_PY = NEXT / 'factorial' / 'fmodel.py'
_spec = importlib.util.spec_from_file_location('sgr_fmodel', FMODEL_PY)
fmodel = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fmodel)
WSP_PY = NEXT / 'why_spatial' / 'wsp.py'
_wspec = importlib.util.spec_from_file_location('sgr_wsp', WSP_PY)
if 'sgr_wsp' in sys.modules:
    wsp = sys.modules['sgr_wsp']
else:                                                                               # N14 r2 wsp.py, import only
    wsp = importlib.util.module_from_spec(_wspec); sys.modules['sgr_wsp'] = wsp; _wspec.loader.exec_module(wsp)
STUDY = [HERE / f for f in ('PLAN.md', 'sgr.py', 'sgr_post.py', 'tests_sgr.py', 'smoke_sgr.py', 'run_sgr.sh')]
B1_INIT = P3 / 'shared/scale' / 'src' / 'b1' / '__init__.py'   # imported with b1.quench by dxi; was missing from the lock (audit MINOR 5)
ELIG_PY = NEXT / 'driven_addons' / 'eligibility.py'   # imported by dstr (Audit r2-B C-m02)
RUNTIME_PY = HERE / 'sgr_runtime.py'
EXTRA_LIBS = [p for p in [HERE / 'sgr.py', HERE / 'sgr_post.py', HERE / 'PLAN.md', FMODEL_PY, WSP_PY, NEXT / 'drive_structure' / 'dstr.py', B1_INIT, ELIG_PY, RUNTIME_PY] if p.name != 'PLAN.md' or p.exists()]   # the study plan is not released
ANALYSIS = [NEXT / 'driven_xi' / 'FREEZE_MANIFEST.json']
GROUPS = [None]          # set by install(cfg): G
_orig = dict(kernel_of=dxi.kernel_of, run_driven=dxi.run_driven, run_job=dxi.run_job, _fail=dxi._fail, lock_code=dxi.lock_code)
_K = {}
REC, Interrupted, _enc, _dec, HOST = dxi.REC, dxi.Interrupted, dxi._enc, dxi._dec, dxi.HOST


# ------------------------------------------------------------------------------------------------ groups

def group_of(B, G):
    """Group index of every chain: (chain // 3) % G; refuses unless B % (3 G) == 0 (equal groups, equal strata)."""
    if B % (3 * G):
        raise ValueError(f'chains {B} must be a multiple of 3 x G = {3 * G}')
    return (np.arange(B) // 3) % G


def agg_matrix(ts, p):
    """[n_agg, nrec] weights of the N14 aggregates (wsp.agg_weights, wsp.AGGS order) over ALL records of the run (zero
    outside the window). p: dxi protocol dict."""
    pw = dict(P=p['period'], n=p['n_periods'], window_start=p['window_start'], rec_every=p['rec_every'])
    M, idx, _, _ = wsp.agg_weights(np.asarray(ts), pw); F = np.zeros((len(wsp.AGGS), len(ts))); F[:, idx] = M
    return F


class GroupAcc:
    """Aggregate-weighted group-mean spectra: acc[a, g] += M[a, i] mean_{c in g} P_k(c) at record i (float64)."""

    def __init__(s, L, B, G, M, chunk=256):
        s.l = L // 2; s.lh = s.l // 2 + 1; s.G = G; s.chunk = chunk
        s.gid = torch.as_tensor(group_of(B, G), device=DEV); s.nper = torch.bincount(s.gid, minlength=G).to(torch.float64)
        s.M = torch.as_tensor(M, dtype=torch.float64, device=DEV); s.acc = torch.zeros(len(M), G, s.l, s.lh, dtype=torch.float64, device=DEV)

    def __call__(s, i, y):
        w = s.M[:, i]
        if not bool((w != 0).any()):
            return
        tmp = torch.zeros(s.G, s.l, s.lh, dtype=torch.float64, device=y.device)
        for a in range(0, y.shape[0], s.chunk):
            P = torch.fft.fft2(y[a:a + s.chunk].to(torch.float64)).abs() ** 2 / s.l ** 2        # = dxi.SkMeter
            g = s.gid[a:a + P.shape[0]]; P = P[:, :, :s.lh]
            for q in torch.unique(g).tolist():                  # per-group .sum: fixed order (index_add_ on CUDA is atomic)
                tmp[q] += P[g == q].sum(0)
        s.acc += w[:, None, None, None] * (tmp / s.nper[:, None, None])[None]


# ------------------------------------------------------------------------------------------------ runner

def ckpt_finite(ck, L):
    """True if every float array of a run_driven_g checkpoint is finite: the state, the records written so far
    (R[q][:nr]; S30 / S40 exempt when NaN by design, n > l/2), Sk, SkA and the group accumulator SkG."""
    l = L // 2
    def fin(x):
        x = x.float() if torch.is_tensor(x) and x.dtype in (torch.int8,) else x
        return bool(torch.isfinite(torch.as_tensor(x)).all())
    try:
        if not fin(ck['state'][1]):
            return False
        for q, v in ck['R'].items():
            if q in ('S30', 'S40') and int(q[1]) > l // 2:
                continue
            if not fin(v):
                return False
        return all(fin(ck[q]) for q in ('Sk', 'SkA', 'SkG'))
    except Exception:
        return False


@torch.no_grad()
def run_driven_g(kind, kernel, L, p, chains, burn, label, J2=0., ckpt=None, ckpt_min_s=0., seg_max=1000, segmented=True,
                 stop_after=None, chunk=256, log=None, progress=None, remove_ckpt=True, resume=None, abort=None, lineage=None, who=None, groups=None):
    """dxi.run_driven (frozen N8 runner; same arguments, same returned arrays, bit for bit) + the group record SkG."""
    G = int(groups or GROUPS[0])
    Tk, rec, ts = schedule(p); B = chains; K = len(Tk); l = L // 2; N = burn + K; g = gen(*label)
    want = {int(k): i for i, k in enumerate(rec)}; meter = dxi.SkMeter(L, B, chunk); gacc = GroupAcc(L, B, G, agg_matrix(ts, p), chunk)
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
            gacc(i, y)
    cyc = p['period'] // dxi.TAU; cuts = [N]
    if segmented:
        if kind != 'truth' and kernel.hist != 1:
            raise RuntimeError('segmented rollout needs kernel.hist == 1 (kernel_run re-initialises the history)')
        cuts = sorted(set(range(seg_max, N, seg_max)) | {burn + c * cyc for c in range(p['n_periods'] + 1)} - {0})
    sig = repr((kind, L, B, burn, J2, sorted(p.items()), tuple(label), 'sgr_groups', G)); k0 = 0; x = None
    sm = Micro(L, np.full(B, Tk[0]), g, J2=J2) if kind == 'truth' else None
    best = None
    for cp in (resume if resume is not None else ([ckpt] if ckpt else [])):
        if not Path(cp).exists():
            continue
        try:
            ck = torch.load(cp, map_location='cpu', weights_only=False)
        except Exception as e:   # truncated or vanished file: ignore
            print('checkpoint unreadable, ignored:', cp, e, flush=True); continue
        if ck.get('sig') == sig and not ckpt_finite(ck, L):   # GPU fault policy (audit M1): a checkpoint a faulty card left behind is never resumed
            print('checkpoint with non-finite content ignored:', cp, flush=True); continue
        if ck.get('sig') == sig and (best is None or ck['k'] > best['k']):
            best = ck; best['_path'] = Path(cp).name
    if best is not None:
        ck = best; k0 = ck['k']; nr = ck['nr']; x = _dec(ck['state']); g.set_state(ck['gen'])
        lin = list(ck.get('lineage', [])) + [dict(resumed_from=ck['_path'], k0=k0)]
        for q in REC:
            R[q][:nr] = ck['R'][q].to(DEV)
        Sk[:nr] = ck['Sk'].to(DEV); SkA[:nr] = ck['SkA'].to(DEV); gacc.acc.copy_(ck['SkG'].to(DEV))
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
                            Sk=Sk[:nr].cpu(), SkA=SkA[:nr].cpu(), SkG=gacc.acc.cpu()), tmp)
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
    return dict(t=ts, T=Tk[rec], **{q: v.cpu().numpy() for q, v in R.items()}, Sk=Sk.cpu().numpy(), SkA=SkA.cpu().numpy(),
                SkG=gacc.acc.cpu().numpy(), SkG_nper=gacc.nper.cpu().numpy(), SkG_aggs=np.array(wsp.AGGS), SkG_rule=np.array(f'group = (chain // 3) % {G}'))


# ------------------------------------------------------------------------------------------------ models and cfg

def derive(cfg):
    K, RM, seeds = {}, {}, []
    for name, m in cfg['models'].items():
        for s in m['seeds']:
            code = 100 * int(m['code']) + int(s); r = f'emu_s{code}'
            if m.get('type', 'fmodel') == 'p2':     # I5 checkpoints: dxi's own loader (h2h.load_trained provenance, cfg hash)
                K[r] = dict(type='p2', variant=m['variant'], net=m['net'].format(seed=s), sha256=m['sha256'][str(s)])
            else:
                K[r] = dict(type='fmodel', key=m['key'], seed=int(s), struct=dict(m['struct']), net=m['net'].format(key=m['key'], seed=s),
                            sha256=cfg.get('net_sha256', {}).get(f"{m['key']}_s{s}"))
            RM[r] = dict(model=name, family=m['view'], seed=int(s)); seeds.append(code)
    return K, RM, sorted(seeds)


def build(cfg):
    K, RM, seeds = derive(cfg); cfg['kernels'] = K; cfg['role_map'] = RM; cfg['emu'] = dict(cfg['emu'], seeds=seeds)
    return cfg


def check_cfg(cfg):
    bad = []; K, RM, seeds = derive(cfg); M = cfg['models']
    if cfg.get('kernels') != K or cfg.get('role_map') != RM or cfg['emu'].get('seeds') != seeds:
        bad.append('kernels / role_map / emu.seeds differ from what `sgr.py build` derives from models')
    if len({m['code'] for m in M.values()}) != len(M) or len({m['view'] for m in M.values()}) != len(M) or not all(m['view'].isalpha() for m in M.values()):
        bad.append('model codes / views not unique, or a view is not letters only')
    if any(max(m['seeds']) > 99 for m in M.values()):
        bad.append('model seeds must be < 100')
    G = cfg['groups']['G']
    if cfg['chains'] % (3 * G) or G < 8:
        bad.append(f'chains must be a multiple of 3 G and G >= 8 (G = {G})')
    if bad:
        raise RuntimeError('cfg check failed: ' + '; '.join(bad))
    return RM


DSTR_PY = NEXT / 'drive_structure' / 'dstr.py'
_DSTR = []


def dstr():
    """N13's frozen dstr.py, imported by path (never edited): its model_kernel is THE loader of N13 nets."""
    if not _DSTR:
        sp = importlib.util.spec_from_file_location('sgr_dstr', DSTR_PY); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); _DSTR.append(m)
    return _DSTR[0]


def load_fmodel(cfg, name):
    """(kernel, sha256) of an N13 net. Production: N13's own dstr.model_kernel(N13 cfg_effective, N13 OUT, '<key>_s<seed>')
    - one consistent bundle whose net.pt equals the selection record's chosen candidate (verify_model), manifest with this
    net's hash, contract, key, structure, seed, recipe hash, train sizes, quench and arch, and the train done record with
    the net / selection / manifest / bundle hashes - plus: file hash == the pinned cfg hash, N13 contract id == ours,
    and (ar, rf, hist) == the cfg structure. cfg n13.standin = true (tests and smokes only; freeze refuses it): the
    stand-in manifest checks below instead, because N13 has produced no nets yet."""
    mc = cfg['kernels'][name]; path = dxi.inh.resolve_from(dxi.HERE, mc['net']); sha = lock.sha256(path); st = mc['struct']
    if sha != mc['sha256']:
        raise RuntimeError(f'{name} ({path}): net hash differs from the pinned cfg hash')
    if not cfg.get('n13', {}).get('standin'):
        out = dxi.inh.resolve_from(dxi.HERE, cfg['n13']['out']).resolve(); ncfg = json.loads((out / 'cfg_effective.json').read_text())
        if ncfg['contract_id'] != cfg['contract_id'] or float(ncfg['J2']) != float(cfg['J2']):
            raise RuntimeError(f'{name}: N13 contract / J2 differ from this cfg')
        if path.resolve() != (out / 'pred' / 'models' / f"{mc['key']}_s{mc['seed']}" / 'net.pt').resolve():
            raise RuntimeError(f'{name}: net path is not N13 OUT/pred/models/<key>_s<seed>/net.pt')
        k, sha2 = dstr().model_kernel(ncfg, out, f"{mc['key']}_s{mc['seed']}")
        if sha2 != sha or (k.emu.ar, k.emu.rf, k.emu.hist) != (st['ar'], st['rf'], st['hist']):
            raise RuntimeError(f'{name}: N13 loader returned another net / structure')
        return k, sha
    man = json.loads(path.with_name(path.stem + '.manifest.json').read_text())
    C = Contract(dxi.inh.resolve_from(dxi.HERE, cfg['contract']), verify=False); bad = []
    if man.get('net_sha256') != sha:
        bad.append('net hash: file / cfg / manifest differ')
    if not (man.get('contract_id') == cfg['contract_id'] == contract_id(C.dir)):
        bad.append('contract id: manifest / cfg / contract directory differ')
    if float(man.get('contract_J2', float('nan'))) != float(cfg['J2']) or float(C.cfg['J2']) != float(cfg['J2']):
        bad.append('different J2')
    if man.get('key') != mc['key'] or man.get('seed') != mc['seed'] or any(man.get(k) != st[k] for k in ('ar', 'rf', 'hist')):
        bad.append('key / seed / structure differ from the manifest')
    if man.get('train_sizes') != cfg['train_sizes_required'] or man.get('train_on_quench') is not True:
        bad.append('not the full recipe (train sizes / quench)')
    if st['hist'] != 1:
        bad.append('hist != 1')
    if bad:
        raise RuntimeError(f'{name} ({path}): ' + '; '.join(bad))
    k = FieldEmu(fmodel.FEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'], **(man.get('arch') or {})).to(DEV))
    k.emu.load_state_dict(torch.load(path, map_location=DEV), strict=True); k.eval()
    return k, sha


def n13_name(mc):
    return f"{mc['key']}_s{mc['seed']}"


def n13_lock_files(cfg):
    """Files N13's model_kernel reads besides net.pt and its manifest (audit MINOR 5): N13 OUT/cfg_effective.json and,
    per fmodel kernel, its selection.json, bundle.json and the train done record. Locked with the predictions (and
    therefore in the freeze list). None for stand-in nets."""
    if cfg.get('n13', {}).get('standin') or not cfg.get('n13'):
        return []
    out = dxi.inh.resolve_from(dxi.HERE, cfg['n13']['out']).resolve(); fs = [out / 'cfg_effective.json']
    for mc in cfg['kernels'].values():
        if mc['type'] == 'fmodel':
            d = out / 'pred' / 'models' / n13_name(mc); fs += [d / 'selection.json', d / 'bundle.json', out / 'done' / f'train_{n13_name(mc)}.json']
    return sorted({str(p) for p in fs})


def n13_code_closure():
    """Every code file N13's loader imports (dstr.LIBS: dxi, fmodel, eligibility and dxi's libraries) plus
    eligibility.py and this study's runtime helper explicitly (Audit r2-B C-m02)."""
    own = [Path(dxi.__file__), FMODEL_PY, ELIG_PY] + [Path(p) for p in _DXI_LIBS0]   # = dstr.LIBS without study files an adapter appended to dxi.LIBS
    assert set(map(str, map(Path.resolve, map(Path, dstr().LIBS)))) >= {str(Path(p).resolve()) for p in own}
    return sorted({str(Path(p).resolve()) for p in own + [ELIG_PY, RUNTIME_PY, DSTR_PY]})


def wrap_lock_code(orig):
    def lock_code(cfg, cfg_src):
        return sorted(set(orig(cfg, cfg_src)) | set(n13_lock_files(cfg)) | set(n13_code_closure()))
    return lock_code


def n13_ready(cfg, key, seed, path):
    """pin only a FINISHED N13 net (audit MINOR 6): the train done record exists and dstr.verify_model passes with this
    net's hash. Stand-in mode: the file exists."""
    if cfg.get('n13', {}).get('standin'):
        return path.exists()
    out = dxi.inh.resolve_from(dxi.HERE, cfg['n13']['out']).resolve(); name = f'{key}_s{seed}'
    if not path.exists() or dxi.done_rec(out, dict(id=f'train_{name}')) is None:
        return False
    try:
        return dstr().verify_model(out, name)['net_sha256'] == lock.sha256(path)
    except Exception as e:
        print(f'{name}: not ready ({e})', flush=True); return False


def kernel_of(cfg, name):
    if name not in _K:
        mc = cfg['kernels'][name]
        if mc.get('sha256') is None:
            raise RuntimeError(f'{name}: sha256 is null in the cfg (an N13 output that does not exist yet: run `sgr.py pin`)')
        _K[name] = load_fmodel(cfg, name) if mc['type'] == 'fmodel' else _orig['kernel_of'](cfg, name)
    return _K[name]


# ------------------------------------------------------------------------------------------------ GPU fault policy
# docs/GPU_FAULT_POLICY.md (user, 2026-11-27): a failed job moves to another card (dxi: never on a card where it
# failed, given up after `retries` + 1 distinct cards); failure and done records carry the card UUID; non-finite
# outputs are failures; a card with failures of >= 2 DISTINCT jobs is quarantined by the launcher loop.

_UUID = {}


def card_uuid():
    """UUID of the visible card: CUDA_VISIBLE_DEVICES itself when it is a UUID (the launchers pin by UUID, audit 12-05), else
    nvidia-smi by the index in CUDA_VISIBLE_DEVICES; None on the CPU / unknown."""
    g = os.environ.get('CUDA_VISIBLE_DEVICES')
    if not g or DEV != 'cuda':
        return None
    if g.startswith(('GPU-', 'MIG-')):   # audit 12-05: the launchers pin workers by UUID (nvidia-smi -i <UUID> fails on nodeA)
        return g
    if g not in _UUID:
        try:
            import subprocess
            _UUID[g] = subprocess.run(['nvidia-smi', '-i', g, '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip() or None
        except Exception:
            _UUID[g] = None
    return _UUID[g]


def check_finite(arrs, L):
    """Raise unless every recorded float array is finite. Exception: the mode powers S30 / S40 that dxi.SkMeter leaves
    NaN by design when n > l/2 (tiny lattices only)."""
    l = L // 2; bad = []
    for k, v in arrs.items():
        a = np.asarray(v)
        if a.dtype.kind != 'f':
            continue
        if k in ('S30', 'S40') and int(k[1]) > l // 2:
            continue
        if not np.isfinite(a).all():
            bad.append(f'{k} ({int((~np.isfinite(a)).sum())} non-finite)')
    if bad:
        raise FloatingPointError('non-finite outputs: ' + ', '.join(bad))


def run_job_checked(cfg, out, j, token, log=None, progress=None, abort=None):
    """dxi.run_job + check_finite (non-finite outputs make the job FAIL, so dxi moves it to another card) + the card UUID
    in the run facts (written to the done record; the npz arrays are unchanged) + the slow-card warning. On a failure
    whose class is 'cuda' or 'nonfinite' this attempt's OWN checkpoint ckpt/<id>.<token>.pt is moved to ckpt/suspect/
    before the exception propagates, so the retry on another card recomputes instead of resuming it (audit M1; other
    attempts' files are never touched; run_driven_g also skips non-finite checkpoints)."""
    import traceback
    try:
        arrs, run = _orig['run_job'](cfg, out, j, token, log, progress, abort)
        check_finite({k: v for k, v in arrs.items() if k not in ('meta', 'lock_sha')}, j['L'])
    except Exception:
        if fault_class(traceback.format_exc()) in ('cuda', 'nonfinite'):
            own = Path(out) / 'ckpt' / f"{j['id']}.{token}.pt"
            if own.exists():
                (Path(out) / 'ckpt' / 'suspect').mkdir(parents=True, exist_ok=True)
                os.replace(own, Path(out) / 'ckpt' / 'suspect' / own.name)
        raise
    run['card_uuid'] = card_uuid()
    try:
        slow_card_check(cfg, out, j, run)
    except Exception as e:   # a warning must never fail a finished job
        print('slow-card check skipped:', e, flush=True)
    return arrs, run


def _cost_key(cfg, j):
    """Jobs comparable in speed: same stage, L, chains and (for model jobs) the same kernel spec without net / seed /
    hash (e.g. the same cut mode of the same structure)."""
    mc = cfg.get('kernels', {}).get(j['role'])
    spec = None if mc is None else json.dumps({k: v for k, v in mc.items() if k not in ('net', 'sha256', 'seed')}, sort_keys=True)
    return (j['stage'], j['L'], j['chains'], spec)


def slow_card_check(cfg, out, j, run, factor=3.0):
    """GPU fault policy item 3: warn (OUT/SLOWCARD_<host>_<gpu>.<job>.json and the log) when this attempt's seconds per
    block exceed `factor` x the median of comparable jobs (_cost_key) finished on OTHER cards. A warning, not a
    failure; resumed attempts are skipped (their time covers part of the job)."""
    if run.get('checkpoint_lineage') and any('resumed_from' in x for x in run['checkpoint_lineage']):
        return None
    me = f"{run.get('host')}:{run.get('gpu')}"; key = _cost_key(cfg, j); rate = run['seconds_this_attempt'] / max(j['blocks'], 1); others = []
    for o in dxi.jobs(cfg, dxi.dropped(cfg, out)):
        if o['id'] == j['id'] or _cost_key(cfg, o) != key:
            continue
        d = dxi.done_rec(out, o)
        if d and f"{d.get('host')}:{d.get('gpu')}" != me and d.get('seconds_this_attempt') and not any('resumed_from' in x for x in d.get('checkpoint_lineage') or []):
            others.append(d['seconds_this_attempt'] / max(o['blocks'], 1))
    if not others or rate <= factor * float(np.median(others)):
        return None
    w = dict(job=j['id'], card=me, card_uuid=run.get('card_uuid'), s_per_block=rate, median_other_cards=float(np.median(others)), n_other=len(others),
             note='GPU_FAULT_POLICY item 3: >= 3x slower than comparable jobs on other cards; check this card')
    (Path(out) / f"SLOWCARD_{run.get('host')}_{run.get('gpu')}.{j['id']}.json").write_text(json.dumps(w, indent=1)); print('SLOW CARD WARNING', w, flush=True)
    return w


def fail_record(out, j, tb):
    """dxi._fail with the card UUID added (same file name and fields, so dxi's retry rules read it unchanged)."""
    import uuid as _u
    dxi._put_json(out / 'fail' / f"{j['id']}.{_u.uuid4().hex[:8]}.json", dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), card=dxi.card_id(),
                                                                         card_uuid=card_uuid(), fault=fault_class(tb), error=tb))


FAULT_RE = re.compile(r'CUDA error|CUDA_ERROR|cudaError|CUBLAS_STATUS|cuDNN error|CUDNN_STATUS|NCCL error|illegal memory access|'
                      r'device-side assert|unspecified launch failure|misaligned address|uncorrectable ECC|ECC error|Xid|NVML|'
                      r'driver shutting down|GPU is lost|no CUDA-capable device|CUDA driver|RuntimeError: CUDA', re.I)
NOT_CARD_RE = re.compile(r'out of memory', re.I)          # occupancy (another process), not a card fault
NONFINITE = 'non-finite outputs'


def fault_class(err):
    """'cuda' (CUDA / driver fault), 'nonfinite' (sgr.check_finite), or 'job' (any other exception: a deterministic
    failure of the job, not evidence against the card). Out-of-memory is 'job' (card occupancy)."""
    err = err or ''
    if NONFINITE in err:
        return 'nonfinite'
    if FAULT_RE.search(err) and not NOT_CARD_RE.search(err):
        return 'cuda'
    return 'job'


def _qname(host, gpu, uuid):
    """Quarantine / release key: the card UUID when known (policy text), else the GPU index."""
    return f"{host}_{uuid or gpu}"


def card_records(out, host, gpu, uuid=None):
    """[(fail-record file name, job id, class)] of the CARD-ATTRIBUTABLE failures on this card (card == '<host>:<gpu>',
    or card_uuid == uuid). Card-attributable = class 'cuda' or 'nonfinite' AND the job has no failure of either class
    on another card: a job that fails that way on two or more cards is a deterministic JOB fault (audit MINOR 1: e.g.
    a device-side assert from NaN logits, an unsupported cuDNN shape), not evidence against any card."""
    out = Path(out); recs = []
    for f in sorted((out / 'fail').glob('*.json')):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get('card'):
            recs.append((f.name, f.name.split('.')[0], r, r.get('fault') or fault_class(r.get('error'))))
    cards = {}
    for _, job, r, c in recs:
        if c in ('cuda', 'nonfinite'):
            cards.setdefault(job, set()).add(r.get('card_uuid') or r['card'])
    mine = lambda r: r['card'] == f'{host}:{gpu}' or bool(uuid and r.get('card_uuid') == uuid)
    return [(fn, job, c) for fn, job, r, c in recs if mine(r) and c in ('cuda', 'nonfinite') and len(cards[job]) == 1]


def _card_quarantine(out, host, gpu, uuid=None, limit=2, write=True):
    """Card quarantine (GPU_FAULT_POLICY): distinct jobs with a card-attributable failure on this card (card_records)
    that are NOT listed as reviewed in OUT/RELEASED_<host>_<uuid|gpu>.json (audit M2: release by marker, not by
    deleting the quarantine file, since dxi keeps every fail record). An existing quarantine file is a LATCH: True is
    returned whatever the current count (Audit r2-B C-M01; e.g. reclassification after the job failed on another card
    does not release a card). At >= limit: publish OUT/QUARANTINE_<host>_<uuid|gpu> by exclusive link and return (True,
    jobs); else (False, jobs). Release only by `sgr.py release` on the card's own host."""
    out = Path(out); key = _qname(host, gpu, uuid); rel = out / f'RELEASED_{key}.json'
    reviewed = set(json.loads(rel.read_text())['reviewed_fail_records']) if rel.exists() else set()
    jobs = sorted({job for fn, job, c in card_records(out, host, gpu, uuid) if fn not in reviewed})
    q = out / f'QUARANTINE_{key}'
    if q.exists():   # latch (Audit r2-B C-M01): once quarantined, only card_release lifts it, whatever the reclassification
        return True, jobs
    if len(jobs) >= limit:
        if write:
            sgr_runtime.publish_exclusive(q, dict(host=host, gpu=gpu, card_uuid=uuid, failed_jobs=jobs, utc=time.strftime('%F %T', time.gmtime()),
                                         rule='>= 2 distinct jobs with a card-attributable failure (CUDA/driver fault or non-finite result seen on this card only)',
                                         release=f'python -B sgr.py release --out {out} --gpu {gpu} --host {host} --uuid {uuid or ""}',
                                         note='docs/GPU_FAULT_POLICY.md: no new jobs on this card until a person has checked it and released it'))
        return True, jobs
    return False, jobs


def _card_release(out, host, gpu, uuid=None, who=''):
    """A person has checked the card: mark its current card-attributable fail records as reviewed (they no longer
    count) and remove the quarantine file. New faults after the release count again."""
    if host != HOST:
        raise RuntimeError(f'release the card on its own host ({host}), not on {HOST}')
    out = Path(out); key = _qname(host, gpu, uuid); rel = out / f'RELEASED_{key}.json'
    old = json.loads(rel.read_text()) if rel.exists() else dict(reviewed_fail_records=[], history=[])
    new = sorted(set(old['reviewed_fail_records']) | {fn for fn, _, _ in card_records(out, host, gpu, uuid)})
    old['history'].append(dict(utc=time.strftime('%F %T', time.gmtime()), by=who, added=sorted(set(new) - set(old['reviewed_fail_records']))))
    old['reviewed_fail_records'] = new; tmp = rel.with_name(rel.name + f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(old, indent=1)); os.replace(tmp, rel)
    q = out / f'QUARANTINE_{key}'
    if q.exists():
        q.unlink()
    return new


def card_quarantine(out, host, gpu, uuid=None, limit=2, write=True):
    """_card_quarantine inside the card's host-local critical section (quarantine and release of one card never
    interleave on its host; Audit r2-B C-M01). Docstring of the rule: _card_quarantine."""
    with sgr_runtime.local_mutex(Path(out) / f'QUARANTINE_{_qname(host, gpu, uuid)}', 'card', blocking=True):
        return _card_quarantine(out, host, gpu, uuid, limit, write)


def card_release(out, host, gpu, uuid=None, who=''):
    """_card_release (own host only) inside the same critical section."""
    with sgr_runtime.local_mutex(Path(out) / f'QUARANTINE_{_qname(host, gpu, uuid)}', 'card', blocking=True):
        return _card_release(out, host, gpu, uuid, who)


def install_runner(G):
    """The group-recording runner and the GPU fault policy hooks (run_job with finiteness check and card UUID; failure
    records with card UUID). Used by colour_resample / failed_spatial too (they keep their own kernel_of)."""
    GROUPS[0] = int(G); dxi.run_driven = run_driven_g; dxi.run_job = run_job_checked; dxi._fail = fail_record
    return dxi


def install(cfg):
    install_runner(cfg['groups']['G']); dxi.kernel_of = kernel_of
    if not getattr(dxi.lock_code, '_sgr', False):
        dxi.lock_code = wrap_lock_code(_orig['lock_code']); dxi.lock_code._sgr = True
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


def pin(cfg_path):
    cfg_path = Path(cfg_path); cfg = json.loads(cfg_path.read_text()); pins = cfg.setdefault('net_sha256', {}); n = 0; miss = []
    for m in cfg['models'].values():
        if m.get('type', 'fmodel') != 'fmodel':
            continue
        for s in m['seeds']:
            nk = f"{m['key']}_s{s}"; p = dxi.inh.resolve_from(dxi.HERE, m['net'].format(key=m['key'], seed=s))
            if pins.get(nk):
                if p.exists() and lock.sha256(p) != pins[nk]:
                    raise RuntimeError(f'{p}: file hash differs from the pinned {nk}')
                continue
            if n13_ready(cfg, m['key'], s, p):
                pins[nk] = lock.sha256(p); n += 1
            else:
                miss.append(nk)
    cfg_path.write_text(json.dumps(build(cfg), indent=1) + '\n'); print(f'pinned {n} net hash(es); not ready / missing: {miss}'); return 1 if miss else 0


def _rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(P3.resolve())) if P3.resolve() in p.parents else str(p)


def freeze_list(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text()); install(cfg)
    return sorted({str(Path(p).resolve()) for p in STUDY + ANALYSIS + [Path(cfg_path)]} | {str(Path(p).resolve()) for p in dxi.lock_code(cfg, str(cfg_path))})


def freeze_check(manifest, cfg_path):
    cfg = json.loads(Path(cfg_path).read_text()); check_cfg(cfg)
    if any(mc.get('sha256') is None for mc in cfg['kernels'].values()):
        raise RuntimeError('cfg has null net hashes (pin first)')
    if cfg['chains'] < 1320 or cfg['emu']['L'] != 128 or cfg['nboot'] < 400:
        raise RuntimeError('not a production cfg')
    if cfg.get('n13', {}).get('standin'):
        raise RuntimeError('n13.standin is a test setting')
    m = json.loads(Path(manifest).read_text())['files']
    miss = [_rel(p) for p in freeze_list(cfg_path) if _rel(p) not in m and Path(p).exists()]
    if miss:   # code / config pinning is advisory in the released code: warn and continue
        warnings.warn(f'not in the manifest: {miss}')
    key = lambda x: Path(x) if Path(x).is_absolute() else P3 / x
    bad = [x for x, h in m.items() if not key(x).exists() or hashlib.sha256(key(x).read_bytes()).hexdigest() != h]
    if bad:
        warnings.warn(f'files differ from the manifest: {bad}')
    return len(m)


def freeze(cfg_path, dst):
    dst = Path(dst)
    if dst.exists():
        raise RuntimeError(f'{dst} exists; refusing to overwrite')
    cfg = json.loads(Path(cfg_path).read_text()); check_cfg(cfg)
    if any(mc.get('sha256') is None for mc in cfg['kernels'].values()):
        raise RuntimeError('cfg has null net hashes (pin first)')
    files = {_rel(p): lock.sha256(p) for p in freeze_list(cfg_path) if Path(p).exists()}   # files not released are left out
    dst.write_text(json.dumps(dict(study='N14b spatial_groups', frozen_utc=time.strftime('%F %T', time.gmtime()), files=files), indent=1) + '\n')
    print(f'{dst}: {len(files)} files')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'release':      # a person has checked the card (GPU_FAULT_POLICY): reviewed records stop counting
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--out', required=True); ap.add_argument('--gpu', required=True)
        ap.add_argument('--host', default=HOST); ap.add_argument('--uuid', default=''); ap.add_argument('--by', default=os.environ.get('USER', '')); a = ap.parse_args(argv)
        print('reviewed:', card_release(a.out, a.host, a.gpu, a.uuid or None, a.by)); return 0
    if argv and argv[0] == 'quarantine':   # launcher loop: exit 4 = this card is quarantined (do not start a worker on it)
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--out', required=True); ap.add_argument('--gpu', required=True)
        ap.add_argument('--host', default=HOST); ap.add_argument('--uuid', default=''); ap.add_argument('--limit', type=int, default=2); a = ap.parse_args(argv)
        q, jobs = card_quarantine(a.out, a.host, a.gpu, a.uuid or None, a.limit)
        print(time.strftime('%F %T'), f'card {a.host}:{a.gpu} ({a.uuid or "uuid ?"}): failures of {len(jobs)} distinct job(s) {jobs}' + (' -> QUARANTINED' if q else ''), flush=True)
        return 4 if q else 0
    if argv and argv[0] in ('build', 'pin', 'freezelist', 'freeze'):
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--cfg', required=True); ap.add_argument('--out')
        a = ap.parse_args(argv)
        if a.cmd == 'build':
            p = Path(a.cfg); p.write_text(json.dumps(build(json.loads(p.read_text())), indent=1) + '\n'); print('built', p); return 0
        if a.cmd == 'pin':
            return pin(a.cfg)
        if a.cmd == 'freezelist':
            print('\n'.join(freeze_list(a.cfg))); return 0
        return freeze(a.cfg, a.out)
    cfg = json.loads(Path(argv[argv.index('--cfg') + 1]).read_text()); check_cfg(cfg)
    install(cfg)
    if argv and argv[0] == 'driver':   # Audit r2-B C-B01: one driver per OUT (host pin + host-local process lock)
        return sgr_runtime.run_driver(argv, lambda: dxi.main(argv) or 0)
    return dxi.main(argv) or 0


if __name__ == '__main__':
    sys.exit(main())
