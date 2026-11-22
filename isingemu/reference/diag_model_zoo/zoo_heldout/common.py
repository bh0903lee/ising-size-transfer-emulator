"""Shared helpers of the held-out model zoo: imports of the legacy core (sim, jobs, calib), resumable chain runs, cost
accounting, named RNG streams and mixing diagnostics.
RNG streams keep the label 'a3' of the primary zoo on purpose, so that the shared score and tuning data are
the same streams; every model-specific stream carries the model id.
"""
import hashlib, json, os, re, signal, sys, time
from pathlib import Path

import isingemu

isingemu.use('diag_model_zoo')
DATA_ROOT = isingemu.data_path('')                       # config paths are relative to the data root
sys.dont_write_bytecode = True

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402
import sim as S                                   # noqa: E402
import jobs as MJ                                 # noqa: E402
import calib as C                                 # noqa: E402

# ------------------------------------------------------------------------------------------------ access guard (disabled)

_ROLE = {'name': None}


class AccessDenied(PermissionError):
    pass


def check_open(path, mode=None, flags=0, role=None):
    """No-op: the released code does not restrict file access per job role."""
    return None


def install_guard(role):
    """Set the role of this process (no file-access hook is installed in the released code)."""
    _ROLE['name'] = role


def role():
    return _ROLE['name']


# ------------------------------------------------------------------------------------------------ io helpers

save_npz = MJ.save_npz
save_json = MJ.save_json
lens = MJ.lens
stack = MJ.stack
pack = MJ.pack


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def p3path(rel):
    """Config paths are relative to the data root unless absolute; paths starting with 'isingemu/' lie in the repository."""
    p = Path(rel)
    if p.is_absolute():
        return p
    return (isingemu.REPO if p.parts[:1] == ('isingemu',) else DATA_ROOT) / p


def load_json(path):
    return json.loads(Path(path).read_text())


def gen(cfg, *labels):
    """Named RNG stream: (root seed, 'a3', purpose, ...), the label of the primary zoo (see the module docstring)."""
    return S.make_gen(cfg['root_seed'], 'a3', *labels)


def stream(cfg, *labels):
    return S.stream_seed(cfg['root_seed'], 'a3', *labels)


# ------------------------------------------------------------------------------------------------ interruptible chains + cost

class _SaveEvery(float):
    """`time.time() - last > save_every` in sim.run_chains asks this float subclass first (reflected comparison of a
    subclass has priority). After SIGUSR1 it answers True, so the running chain writes a fresh checkpoint at its next
    save point (every 256 burn steps / 16 records); a stop request can wait for that checkpoint."""
    flag = False

    def __lt__(self, other):
        return True if _SaveEvery.flag else float.__lt__(self, other)


def _on_usr1(signum, frame):
    _SaveEvery.flag = True


def install_save_signal():
    signal.signal(signal.SIGUSR1, _on_usr1)


COST = dict(chain_sweeps=0, site_sweeps=0, runs=0)


def run_group(cfg, sim, groups, chains, ln, ckpt, size):
    """As jobs.run_group, but with an interruptible save interval and cost accounting. `ln` already scaled by lens()."""
    u = sim.unit_sweeps; stride = max(ln['stride'] // u, 1)
    m = S.run_chains(sim, groups * chains, ln['burn'] // u, ln['nrec'], stride, ckpt,
                     save_every=_SaveEvery(cfg.get('save_every_s', 240.)), group=chains)
    sw = groups * chains * ((ln['burn'] // u) + ln['nrec'] * stride) * u
    COST['chain_sweeps'] += int(sw); COST['site_sweeps'] += int(sw) * size * size; COST['runs'] += 1
    return [S.summarize(m[:, g * chains:(g + 1) * chains]) for g in range(groups)], m


def device_name():
    if S.DEV == 'cuda' and torch.cuda.is_available():
        return f"cuda:{os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {torch.cuda.get_device_name(0)}"
    return 'cpu'


# ------------------------------------------------------------------------------------------------ diagnostics

def bulk_ess(x):
    """Rank-normalized bulk ESS (Vehtari et al. 2021) of x[time, chains] with split chains and Geyer's initial
    monotone sequence. Returns nan for constant input."""
    from scipy.special import ndtri
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    n = x.shape[0] // 2
    if n < 4 or x.shape[1] < 1:
        return float('nan')
    z = np.concatenate([x[:n], x[n:2 * n]], 1)
    r = rankdata(z.ravel()).reshape(z.shape); z = ndtri((r - 3 / 8) / (z.size + 1 / 4))
    M = z.shape[1]; zc = z - z.mean(0)
    f = np.fft.rfft(zc, n=2 * n, axis=0)
    acov = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n] / n          # [lag, chain]
    W = (acov[0] * n / (n - 1)).mean()
    if W <= 0:
        return float('nan')
    B = n * z.mean(0).var(ddof=1) if M > 1 else 0.
    var_plus = (n - 1) / n * W + B / n
    rho = 1 - (W - acov.mean(1)) / var_plus; rho[0] = 1.
    s, prev, t = 0., np.inf, 0
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0:
            break
        p = min(p, prev); s += p; prev = p; t += 2
    tau = -1 + 2 * s
    return float(n * M / max(tau, 1. / np.log10(n * M)))


def cell_diagnostics(m, chains):
    """Per cell (consecutive blocks of `chains`) rank-normalized split Rhat (m^2) and bulk ESS (m^2)."""
    from fsslib.metrics import rank_rhat
    m = np.asarray(m, np.float64); nc = m.shape[1] // chains; rh, es = [], []
    for g in range(nc):
        y = m[:, g * chains:(g + 1) * chains] ** 2
        try:
            rh.append(rank_rhat(y))
        except ValueError:
            rh.append(float('nan'))
        es.append(bulk_ess(y))
    return np.array(rh, np.float32), np.array(es, np.float32)


def mixing_summary(A, prefix, cfg):
    mx = cfg['mixing']; r = np.asarray(A[prefix + 'rhat_m2']); e = np.asarray(A[prefix + 'ess_m2'])
    return dict(cells=int(r.size), failing=int(np.sum((r >= mx['rhat_max']) | (e < mx['ess_min']))), max_rhat=float(np.nanmax(r)),
                min_ess=float(np.nanmin(e)))
