"""Shared pieces: deterministic generators, microscopic data, coarse observables, reference statistics.

Information contract: TRAINING information = microscopic heat-bath trajectories (`coarse_emulator.Micro`,
checkerboard heat-bath, frames every TAU = 2 sweeps, coarse 2x2 block mean) of size L <= 16:
  * the pilot NLL pool (L16, 22 temperatures, generator ('data', tag), identical to the output-structure pilot), and
  * the r1 reference pool (L8 and L16, role 'train', generator ('ref', 'train', L)); its per-chain statistics are r1 targets
    and (for the information-matched NLL arms) its stored coarse frames are NLL training data.
VALIDATION information = a separate microscopic pool at L24 (role 'val', generator ('ref', 'val', 24)), used only by the
L24 selector. L >= 32 microscopic truth is used only by evaluate.py. `assert_contract(L, role)` enforces this.

Generator labels (sha256 of the label repr, same rule as coarse_emulator.gen):
  ('data', tag)                 NLL frames at L=16 (pilot data_train.pt / data_val.pt, bit-identical)
  ('ref', role, L)              reference pool; role in {'train', 'val', 'valrho'} (distinct streams even at the same L)
  ('roll', 'crn_{struct}_s{seed}', L[, chunk])   evaluation rollouts (run.eval_label), common random numbers across the
                                arms of one structure and seed only; independent across structures and across seeds
  ('roll', 'truth', L)          truth (coarse_emulator rule)
  ('r1pool', job, L)            r1 persistent emulator chains of one training job
  ('val', struct, seed, L)      L24 validation rollouts (common across arms)
Every stored dataset carries a metadata dict that is checked on load: a cached file produced with other settings is
refused instead of silently reused.
"""
import os, math, hashlib, json
import numpy as np
import torch

import isingemu
isingemu.use('structure_objective_factorial')
P2DIR = str(isingemu.data_path('pilot_output_structure'))     # pilot data (curves, nets, data files)
P2BDIR = str(isingemu.data_path('pilot_large_size'))
P2_PY = str(isingemu.path('lib/coarse_emulator.py'))
import coarse_emulator as p2  # noqa: E402  (read-only reuse: Micro, coarse; importing has no side effects)


def require_cuda():
    """The study is CUDA-only (coarse_emulator.Micro and the data generators run on the GPU); refuse clearly otherwise."""
    if p2.DEV != 'cuda' or not torch.cuda.is_available():
        raise SystemExit('this study needs CUDA; ISEMU_DEVICE=cpu (or a machine without CUDA) is not supported')


def main_config_path():
    return str(isingemu.path('../experiments/structure_objective_factorial/configs/main.json'))


def main_config():
    """The configuration of the main run."""
    return json.load(open(main_config_path()))

TC = 2 / math.log(1 + math.sqrt(2))
TAU = 2                    # sweeps per emulator step (= frame spacing of all data and of every history input)
L_TRAIN_MAX = 16           # training contract (L24 is validation only)
L_VAL = (24,)              # validation-only sizes
VAL_ROLES = ('val', 'valrho')   # 'valrho': separate L24 pool for the rho pilot, never used by the main selection
TG = np.r_[np.linspace(1.6, 3.6, 21), TC]   # pilot NLL training temperature grid (contains exact Tc: disclosed oracle)
DATA_VERSION = 2


class ContractError(ValueError):
    pass


class MetadataMismatch(RuntimeError):
    pass


def seed_of(*lab):
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:8], 'little') % 2 ** 62


def gen(*lab, device='cuda'):
    g = torch.Generator(device=device)
    g.manual_seed(seed_of(*lab))
    return g


def assert_contract(L, role):
    if role == 'train' and L > L_TRAIN_MAX:
        raise ContractError(f'information contract: training data must come from L <= {L_TRAIN_MAX}, got L={L}')
    if role in VAL_ROLES and L not in L_VAL:
        raise ContractError(f'validation pool only at L in {L_VAL}, got L={L}')
    if role not in ('train',) + VAL_ROLES:
        raise ContractError(role)


def assert_small(L):   # alias: the training-role contract check
    assert_contract(L, 'train')


def coarse(x):
    return p2.coarse(x)


def to_code(y):
    """coarse value in {-1,..,1} -> int8 class code 0..4"""
    return (y * 2 + 2).round().to(torch.int8)


def from_code(c, device=None):
    if isinstance(c, np.ndarray):
        c = torch.from_numpy(np.ascontiguousarray(c))
    c = c.to(device) if device is not None else c
    return (c.float() - 2) / 2


def _canon(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def check_meta(found, expected, what):
    f, e = _canon(found), _canon(expected)
    if f != e:
        diff = {k: (f.get(k), e.get(k)) for k in set(f) | set(e) if f.get(k) != e.get(k)}
        raise MetadataMismatch(f'{what}: stored metadata differs from request: {diff}')


# ---------------------------------------------------------------- NLL training data (pilot pool)
def data_meta(tag, L, chains, nframes, temps, burn):
    return dict(kind='nll_data', version=DATA_VERSION, tag=tag, L=L, chains=chains, nframes=nframes,
                temps=[float(t) for t in temps], burn=burn, label=['data', tag] if L == 16 else ['data', tag, L], TAU=TAU)


def make_data(path, tag, L, chains, nframes, temps=TG, burn=4000):
    """Continuous coarse trajectories, frames every TAU sweeps. Returns ([nframes, B, l, l] int8 cpu codes, T [B] float32).
    For L=16 the generator label, temperature layout, burn-in and frame loop are those of coarse_emulator.make_data, so the result
    equals the pilot data files bit for bit (tests/structure_objective_factorial/test_pipeline.py). A sidecar
    `<path>.meta.json` is written and checked on reuse."""
    assert_contract(L, 'train')
    meta = data_meta(tag, L, chains, nframes, temps, burn)
    mp = path + '.meta.json'
    if os.path.exists(path):
        if not os.path.exists(mp):
            raise MetadataMismatch(f'{path} exists without metadata; refusing to reuse')
        check_meta(json.load(open(mp)), meta, path)
        d = torch.load(path)
        if tuple(d[0].shape) != (nframes, chains * len(temps), L // 2, L // 2):
            raise MetadataMismatch(f'{path}: shape {tuple(d[0].shape)}')
        return d
    g = gen('data', tag) if L == 16 else gen('data', tag, L)
    T = np.repeat(temps, chains)
    sm = p2.Micro(L, T, g)
    x = sm.init(len(T))
    for _ in range(burn):
        x = sm.step(x)
    fr = []
    for _ in range(nframes):
        fr.append((coarse(x) * 2 + 2).to(torch.int8).cpu())
        for _ in range(TAU):
            x = sm.step(x)
    d = (torch.stack(fr), torch.as_tensor(T, dtype=torch.float32))
    tmp = path + '.tmp'
    torch.save(d, tmp)
    os.replace(tmp, path)
    json.dump(meta, open(mp, 'w'))
    return d


# ---------------------------------------------------------------- coarse observables (shared by r1 and evaluation)
class Obs:
    """Per-frame observables of coarse frames y [B,l,l]. The vector f (names `fnames`) is what r1 matches in expectation:
      m2, m4            powers of the frame magnetisation m = mean(y) (= microscopic magnetisation exactly)
      e                 coarse nearest-neighbour BOND CORRELATION mean_i y_i (y_{i+x} + y_{i+y}) / 2 (positive in the ordered
                        phase; this is not the microscopic Ising energy, which has the opposite sign and other normalisation)
      S1, S11           structure factor |sum_r y_r e^{ik.r}|^2 / l^2 at k = 2pi/l (1,0),(0,1) averaged, and (1,1),(1,-1) averaged
      c{d}              lagged product m(t-d) m(t) (needs the frame d steps earlier) -> autocorrelation rho(d) = E c{d} / E m2
    """
    def __init__(s, lags=(4, 16)):
        s.lags = tuple(int(d) for d in lags)
        s.fnames = ['m2', 'm4', 'e', 'S1', 'S11'] + [f'c{d}' for d in s.lags]

    @staticmethod
    def frame(y):
        m = y.mean((1, 2))
        e = (y * (torch.roll(y, 1, 1) + torch.roll(y, 1, 2))).mean((1, 2)) / 2
        l = y.shape[-1]
        F = torch.fft.fft2(y)
        a = F.abs() ** 2 / (l * l)
        S1 = (a[:, 1, 0] + a[:, 0, 1]) / 2
        S11 = (a[:, 1, 1] + a[:, 1, l - 1]) / 2
        return m, torch.stack([m ** 2, m ** 4, e, S1, S11], -1)

    @staticmethod
    def frame_sym(y):
        """Spatial-symmetry diagnostics: bond correlation along x and y, S at (1,0) and (0,1) separately, and the
        squared staggered (checkerboard-parity) magnetisation. Returns [B, 5]."""
        ex = (y * torch.roll(y, 1, 2)).mean((1, 2))
        ey = (y * torch.roll(y, 1, 1)).mean((1, 2))
        l = y.shape[-1]
        a = torch.fft.fft2(y).abs() ** 2 / (l * l)
        ii, jj = torch.meshgrid(torch.arange(l, device=y.device), torch.arange(l, device=y.device), indexing='ij')
        st = (y * (1 - 2 * ((ii + jj) % 2)).float()).mean((1, 2))
        return torch.stack([ex, ey, a[:, 0, 1], a[:, 1, 0], st ** 2], -1)

    def series(s, frames):
        """frames: [N, B, l, l] values. Returns f [N, B, F]; lag entries for t < d are NaN (no partner frame).
        Use `lag_valid(N)` for the explicit mask (NaN is never silently replaced)."""
        N = frames.shape[0]
        ms, fs = [], []
        for t in range(N):
            m, f = s.frame(frames[t])
            ms.append(m)
            fs.append(f)
        m = torch.stack(ms)
        f = torch.stack(fs)
        lag = []
        for d in s.lags:
            c = torch.full_like(m, float('nan'))
            if d < N:
                c[d:] = m[d:] * m[:-d]
            lag.append(c)
        return torch.cat([f, torch.stack(lag, -1)], -1)

    def lag_valid(s, N, device=None):
        """[N, F] bool: entry valid (not a missing lag partner)."""
        v = torch.ones(N, len(s.fnames), dtype=torch.bool, device=device)
        for k, d in enumerate(s.lags):
            v[:min(d, N), 5 + k] = False
        return v


STAT_NAMES_DEFAULT = ['U4', 'logm2', 'e', 'logS1', 'logS11']


def stat_names(obs):
    return STAT_NAMES_DEFAULT + [f'rho{d}' for d in obs.lags]


def stats_from_moments(Ef, obs):
    """Map expectations Ef [..., F] (order obs.fnames) to the matched statistics [..., G] (order stat_names(obs))."""
    i = {n: k for k, n in enumerate(obs.fnames)}
    m2, m4 = Ef[..., i['m2']], Ef[..., i['m4']]
    out = [1 - m4 / (3 * m2 * m2), torch.log(m2), Ef[..., i['e']], torch.log(Ef[..., i['S1']]), torch.log(Ef[..., i['S11']])]
    out += [Ef[..., i[f'c{d}']] / m2 for d in obs.lags]
    return torch.stack(out, -1)


def jackknife_stats(x, obs, groups=None):
    """Bias-corrected statistics from per-chain means x [..., n, F] (chains on axis -2, independent).
    Delete-one (or delete-one-group if `groups` is given) jackknife: G_jk = n G(mean) - (n-1) mean_i G(mean_{-i}).
    Removes the O(1/n) plug-in bias of the non-linear statistics (U4, log, ratios); linear ones are unchanged."""
    n = x.shape[-2]
    if groups is not None and groups < n:
        k = torch.arange(n, device=x.device) % groups
        xs = torch.stack([x[..., k == j, :].mean(-2) for j in range(groups)], -2)   # group means as pseudo-chains
        w = torch.stack([(k == j).sum() for j in range(groups)]).to(x.dtype)
        tot = (xs * w[:, None]).sum(-2)
        mu = tot / n
        loo = (tot[..., None, :] - xs * w[:, None]) / (n - w[:, None])
        G = stats_from_moments(mu, obs)
        Gl = stats_from_moments(loo, obs)
        gn = float(groups)
        return gn * G - (gn - 1) * Gl.mean(-2)
    mu = x.mean(-2)
    loo = (mu[..., None, :] * n - x) / (n - 1)
    return n * stats_from_moments(mu, obs) - (n - 1) * stats_from_moments(loo, obs).mean(-2)


# ---------------------------------------------------------------- reference pools (microscopic, L <= 16 train, L24 val)
def ref_meta(role, L, temps, chains, burn, nrec, lags, store_frames):
    return dict(kind='ref', version=DATA_VERSION, role=role, L=L, temps=[float(t) for t in temps], chains=chains, burn=burn,
                nrec=nrec, lags=[int(d) for d in lags], store_frames=bool(store_frames), label=['ref', role, L], TAU=TAU)


@torch.no_grad()
def make_refstats(path, L, temps, chains, burn, nrec, lags, chunk=1000, role='train', store_frames=False):
    """Per-chain time averages of the observable vector f on coarse frames of microscopic heat-bath trajectories.
    Saves npz with fbar [nT, chains, F], metadata, and the statistics G (delete-one-group jackknife, 64 groups) with
    chain-bootstrap SE. Lag products use frames inside the recorded window only; the lag history is carried across chunks
    (the last max-lag frames of the whole record so far, not of the current chunk). If store_frames, the coarse codes of
    every recorded frame are written to `<path>.frames.npy` ([nrec, B, l, l] int8, B = nT * chains, temperature-major),
    which the information-matched NLL arms read."""
    assert_contract(L, role)
    obs = Obs(lags)
    dmax = max(obs.lags)
    if nrec <= dmax:
        raise ValueError(f'nrec={nrec} must exceed the largest lag {dmax}')
    if chunk < 1:
        raise ValueError('chunk >= 1')
    meta = ref_meta(role, L, temps, chains, burn, nrec, lags, store_frames)
    g = gen('ref', role, L)
    T = np.repeat(np.asarray(temps, dtype=np.float64), chains)
    B = len(T)
    sm = p2.Micro(L, T, g)
    x = sm.init(B)
    for _ in range(burn * TAU):
        x = sm.step(x)
    acc = torch.zeros(B, len(obs.fnames), device=x.device, dtype=torch.float64)
    cnt = torch.zeros(len(obs.fnames), device=x.device, dtype=torch.float64)
    hist = None                                   # last dmax frames of the whole record so far
    fp = path + '.frames.npy'
    mm = np.lib.format.open_memmap(fp + '.tmp.npy', mode='w+', dtype=np.int8, shape=(nrec, B, L // 2, L // 2)) if store_frames else None
    done = 0
    while done < nrec:
        n = min(chunk, nrec - done)
        fr = []
        for _ in range(n):
            for _ in range(TAU):
                x = sm.step(x)
            fr.append(coarse(x))
        fr = torch.stack(fr)
        if mm is not None:
            mm[done:done + n] = to_code(fr).cpu().numpy()
        full = fr if hist is None else torch.cat([hist, fr])
        f = obs.series(full)[-n:]
        ok = obs.lag_valid(full.shape[0], x.device)[-n:]
        acc += torch.where(ok[:, None, :], f, torch.zeros_like(f)).double().sum(0)
        cnt += ok.double().sum(0)
        hist = full[-dmax:]
        done += n
    if mm is not None:
        mm.flush()
        del mm
        os.replace(fp + '.tmp.npy', fp)
    fbar = (acc / cnt).view(len(temps), chains, -1).cpu().numpy()
    G, se, Gplug = ref_summary(fbar, obs)
    out = dict(fbar=fbar, temps=np.asarray(temps), L=L, chains=chains, burn=burn, nrec=nrec, lags=np.asarray(obs.lags),
               fnames=np.array(obs.fnames), stats=G, stats_se=se, stats_plugin=Gplug, stat_names=np.array(stat_names(obs)),
               role=role, meta_json=json.dumps(meta))
    tmp = path + '.tmp.npz'
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return out


def load_ref(path, expected_meta):
    """Load a reference npz and check its metadata (role, L, temps, chains, lengths, lags)."""
    a = np.load(path)
    r = {k: a[k] for k in a.files}
    if 'meta_json' not in r:
        raise MetadataMismatch(f'{path}: no metadata')
    check_meta(json.loads(str(r['meta_json'])), expected_meta, path)
    if int(r['L']) != expected_meta['L']:
        raise MetadataMismatch(f'{path}: L field {int(r["L"])}')
    return r


def ref_summary(fbar, obs, nboot=500, seed=0, groups=64):
    """Jackknife-corrected statistics, chain-bootstrap SE, and plug-in statistics. fbar [nT, C, F]."""
    x = torch.as_tensor(fbar, dtype=torch.float64)
    G = jackknife_stats(x, obs, groups=groups).numpy()
    Gplug = stats_from_moments(x.mean(1), obs).numpy()
    rs = np.random.RandomState(seed)
    C = fbar.shape[1]
    bs = [stats_from_moments(torch.as_tensor(fbar[:, rs.randint(0, C, C)].mean(1)), obs).numpy() for _ in range(nboot)]
    return G, np.std(bs, 0), Gplug


def micro_budget(L, chains_total, sweeps):
    """Microscopic spin updates of a pool: chains x L^2 x sweeps."""
    return float(chains_total) * L * L * float(sweeps)
