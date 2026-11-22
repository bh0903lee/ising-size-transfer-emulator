"""Descriptive diagnostics (trusted-size prefix, rank split R-hat, Fourier-mode power); never turn a missing reference into success."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def interval_metrics(lower, upper, truth, alpha=.1):
    lo, hi, y = [np.asarray(v, float) for v in (lower, upper, truth)]
    if not 0 < alpha < 1 or lo.shape != hi.shape or lo.shape != y.shape or not lo.size:
        raise ValueError('Equal nonempty shapes and 0 < alpha < 1 required')
    if not all(np.isfinite(v).all() for v in (lo, hi, y)) or (lo > hi).any():
        raise ValueError('Invalid intervals or truth; filter/report unresolved cells explicitly')
    score = hi - lo + 2 / alpha * (np.maximum(lo-y, 0) + np.maximum(y-hi, 0))
    return dict(n=int(y.size), nominal=1-alpha, coverage=float(((lo <= y) & (y <= hi)).mean()),
                width=float((hi-lo).mean()), interval_score=float(score.mean()))


def safe_size(sizes, errors, tolerance, predicted_L=None):
    """Largest *contiguous tested prefix* within tolerance, not a continuum guarantee.

    With predicted_L, also decides the claim "every evaluated size <= predicted_L is within
    tolerance": FAIL as soon as an evaluated size fails (even if a later size is None),
    UNRESOLVED if a None is reached before any failure or if predicted_L exceeds the largest
    tested size (the claim reaches unobserved sizes), PASS otherwise.
    """
    if (len(sizes) != len(errors) or not sizes or not np.isfinite(tolerance) or tolerance <= 0
            or not np.isfinite(sizes).all() or any(L <= 0 for L in sizes)
            or any(a >= b for a, b in zip(sizes, sizes[1:]))):
        raise ValueError('Need increasing sizes, aligned errors, positive tolerance')
    if any(v is not None and (not np.isfinite(v) or v < 0) for v in errors):
        raise ValueError('Nonnegative finite errors or explicit None required')
    if predicted_L is not None and (not np.isfinite(predicted_L) or predicted_L <= 0):
        raise ValueError('predicted_L must be positive and finite')
    safe, stop = None, None
    for L, e in zip(sizes, errors):
        if e is None:
            stop = 'missing'; break
        if e > tolerance:
            stop = 'failure'; break
        safe = L
    out = dict(safe_size=safe, tested_sizes=list(sizes), tolerance=tolerance,
               status='UNRESOLVED' if stop == 'missing' else 'RESOLVED',
               note='Only the contiguous tested prefix; no guarantee at unobserved sizes.')
    if predicted_L is not None:
        evaluated = [(L, e) for L, e in zip(sizes, errors) if L <= predicted_L]
        verdict, reason = 'PASS', None
        for L, e in evaluated:
            if e is None:
                verdict, reason = 'UNRESOLVED', f'missing reference at L={L}'; break
            if e > tolerance:
                verdict, reason = 'FAIL', f'error {e} > tolerance at L={L}'; break
        if verdict == 'PASS' and not evaluated:
            verdict, reason = 'UNRESOLVED', 'no evaluated size <= predicted_L'
        elif verdict == 'PASS' and predicted_L > sizes[-1]:
            verdict, reason = 'UNRESOLVED', 'predicted_L exceeds the largest tested size'
        out.update(predicted_L=predicted_L, prediction=verdict, prediction_reason=reason,
                   evaluated_sizes=[L for L, _ in evaluated])
    return out


def acf_error(pred, truth, pred_stride, truth_stride, clock=1.):
    p, t = np.asarray(pred, float), np.asarray(truth, float)
    if p.ndim != 1 or t.ndim != 1 or min(len(p), len(t)) < 2:
        raise ValueError('Two one-dimensional ACFs with >=2 lags required')
    if min(pred_stride, truth_stride, clock) <= 0 or not np.isfinite([pred_stride, truth_stride, clock]).all():
        raise ValueError('Finite positive physical times required')
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Unresolved ACF')
    xp = np.arange(len(p))*pred_stride*clock
    xt = np.arange(len(t))*truth_stride
    use = xt <= xp[-1]
    if use.sum() < 2:
        raise ValueError('Insufficient common physical lag range')
    err = np.interp(xt[use], xp, p)-t[use]
    return dict(rmse=float(np.sqrt(np.mean(err**2))), max_abs=float(np.abs(err).max()),
                n_lags=int(use.sum()), max_physical_lag=float(xt[use][-1]), clock=clock)


def _rhat(x):
    n = len(x)
    W = x.var(axis=0, ddof=1).mean()
    B = n*x.mean(axis=0).var(ddof=1)
    if W == 0:
        return float('inf')
    return float(np.sqrt(((n-1)*W/n+B/n)/W))


def rank_rhat(series):
    """Rank-normalized split Rhat, max of rank and folded-rank versions.

    No ESS or convergence guarantee is inferred from passing this diagnostic.
    Constant observations are unresolved, including constants shared by chains.
    """
    x = np.asarray(series, float)
    if x.ndim != 2 or x.shape[0] < 8 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Finite [time>=8, chains>=2] required')
    n = len(x)//2
    x = np.concatenate((x[:n], x[-n:]), axis=1)
    def ranked(z):
        r = rankdata(z.ravel()).reshape(z.shape)
        return ndtri((r-3/8)/(z.size+1/4))
    return max(_rhat(ranked(x)), _rhat(ranked(np.abs(x-np.median(x)))))


def mode_statistics(modes, stride, max_lag=128, zero_mean=True):
    """modes[time,chain,mode,real/imag]; power=<|a_k|^2>, no hidden L factor.

    zero_mean=True is a stated Z2 stationary assumption. A nonstationary quench
    requires time-resolved statistics and must not be passed as stationary data.
    The input keeps its stored dtype; only one mode at a time is converted to float64.
    """
    a = np.asarray(modes)
    if a.dtype.kind != 'f':
        a = a.astype(float)
    if a.ndim != 4 or a.shape[-1] != 2 or a.shape[0] < 8 or a.shape[1] < 2 or not np.isfinite(stride) or stride <= 0 or max_lag < 1:
        raise ValueError('Need [time>=8,chains>=2,modes,2] and positive stride/max_lag')
    n = len(a); records = []
    for k in range(a.shape[2]):
        raw = a[:, :, k, :].astype(float)
        if not np.isfinite(raw).all():
            raise ValueError('Nonfinite modes')
        x = raw if zero_mean else raw-raw.mean(axis=0, keepdims=True)
        f = np.fft.rfft(x, n=2*n, axis=0)
        ac = np.fft.irfft(f*f.conj(), n=2*n, axis=0)[:n].sum(axis=(1, 2))/(a.shape[1]*(n-np.arange(n)))
        del f
        if ac[0] <= 1e-30:
            records.append(dict(mode=k, status='ZERO_VARIANCE', power=float((raw**2).sum(-1).mean()), rho=None))
            continue
        rho = ac/ac[0]; tau=.5; closed=False
        for lag in range(1, n//2):
            tau += rho[lag]
            if tau > 0 and lag >= 6*max(.5, tau) and abs(rho[lag]) < .1:
                closed=True
                break
        r = rank_rhat((raw**2).sum(-1))
        records.append(dict(mode=k, status='RESOLVED_WINDOW' if closed else 'OPEN_WINDOW',
                            power=float((raw**2).sum(-1).mean()), rho=rho[:min(max_lag+1, n//2)].tolist(),
                            tau_sweeps=float(tau*stride) if closed else None,
                            rank_rhat_power=r if np.isfinite(r) else None))
    return dict(stride_sweeps=stride, zero_mean_assumed=zero_mean, modes=records,
                note='Rhat and a closed ACF window are diagnostics, not a guarantee of mixing.')


def sidecar_for(path):
    """The relaxation-mode study's split_save writes raw_<name>.npz next to <name>.json (meta: chains per block, T, x, order)."""
    path = Path(path)
    if not path.name.startswith('raw_'):
        return None
    side = path.with_name(path.name[len('raw_'):]).with_suffix('.json')
    return side if side.is_file() else None


def cell_blocks(n_chains, cells=None, chains_per_cell=None, meta=None, single_cell=False):
    """Contiguous chain blocks [start, stop) per temperature cell.

    Refuses an array whose sidecar shows several pooled blocks unless a split is given, and a
    raw_ file without sidecar unless a split or single_cell is explicit.
    """
    if cells is not None and chains_per_cell is not None:
        if cells * chains_per_cell != n_chains:
            raise ValueError('--cells x --chains-per-cell must equal the chain axis')
    if cells is not None:
        if cells < 1 or n_chains % cells:
            raise ValueError(f'{n_chains} chains do not split into {cells} equal cells')
        chains_per_cell = n_chains // cells
    if chains_per_cell is not None:
        if chains_per_cell < 2 or n_chains % chains_per_cell:
            raise ValueError(f'{n_chains} chains do not split into blocks of {chains_per_cell}')
        if meta is not None and meta.get('chains') is not None and meta['chains'] != chains_per_cell:
            raise ValueError(f"Split {chains_per_cell} disagrees with sidecar chains={meta['chains']}")
    elif meta is not None and meta.get('chains') is not None and n_chains != meta['chains']:
        raise ValueError(f"Chain axis {n_chains} pools {n_chains / meta['chains']:g} blocks of {meta['chains']} "
                         '(temperature cells and/or truth/replica); pass --cells or --chains-per-cell')
    elif meta is None and single_cell is not True and chains_per_cell is None:
        return None
    else:
        chains_per_cell = n_chains
    blocks = [(i, i + chains_per_cell) for i in range(0, n_chains, chains_per_cell)]
    labels = [dict(block=i) for i in range(len(blocks))]
    if meta is not None and meta.get('T') is not None:
        T, xs = meta['T'], meta.get('x', [None] * len(meta['T']))
        if len(blocks) == len(T):
            labels = [dict(block=i, T=T[i], x=xs[i]) for i in range(len(blocks))]
        elif len(blocks) == 2 * len(T) and 'replica' in str(meta.get('order', '')):
            labels = [dict(block=i, T=T[i // 2], x=xs[i // 2], role=('truth', 'replica')[i % 2]) for i in range(len(blocks))]
        else:
            raise ValueError(f'{len(blocks)} blocks cannot be mapped to {len(T)} sidecar temperatures')
    return [dict(start=a, stop=b, **lab) for (a, b), lab in zip(blocks, labels)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--key', default='a')
    p.add_argument('--stride', type=float, required=True, help='Physical sweeps per recorded step')
    p.add_argument('--max-lag', type=int, default=128)
    p.add_argument('--center', action='store_true', help='Subtract within-chain means instead of assuming Z2 zero mean')
    split=p.add_argument_group('chain split (required for arrays that pool several temperature cells)')
    split.add_argument('--cells', type=int, help='Number of equal contiguous chain blocks')
    split.add_argument('--chains-per-cell', type=int, help='Chains per contiguous block')
    split.add_argument('--single-cell', action='store_true', help='Assert that a raw_ file without sidecar is one cell')
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args(argv)
    if args.output.exists():
        p.error(f'Refusing existing output {args.output}')
    side=sidecar_for(args.input); meta=json.loads(side.read_text()) if side else None
    if meta is not None and meta.get('stride_sweeps') is not None and float(meta['stride_sweeps']) != args.stride:
        p.error(f"--stride {args.stride} disagrees with sidecar stride_sweeps={meta['stride_sweeps']}")
    data=args.input.read_bytes()
    with np.load(args.input, allow_pickle=False) as z:
        a=z[args.key]  # stored dtype kept (the relaxation-mode study's raw files are float16); float64 only per cell and mode
    try:
        blocks=cell_blocks(a.shape[1], args.cells, args.chains_per_cell, meta, args.single_cell)
    except ValueError as exc:
        p.error(str(exc))
    if blocks is None:
        if args.input.name.startswith('raw_'):
            p.error('raw_ file without sidecar: pass --cells/--chains-per-cell or --single-cell')
        blocks=[dict(start=0, stop=a.shape[1], block=0)]
    report=dict(cells=[])
    for b in blocks:
        stats=mode_statistics(a[:, b['start']:b['stop']], args.stride, args.max_lag, not args.center)
        report['cells'].append(dict(**b, **stats))
    report['split']=dict(n_blocks=len(blocks), sidecar=str(side.resolve()) if side else None)
    report['provenance']={str(args.input.resolve()):hashlib.sha256(data).hexdigest(),
                          str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if side:
        report['provenance'][str(side.resolve())]=hashlib.sha256(side.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    main()
