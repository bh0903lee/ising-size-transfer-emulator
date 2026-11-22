"""Small-size scores of the held-out zoo (unchanged copy of zoo_primary/scores.py, same score rules; no large-size truth):
S1 held-out one-step NLL, S2 size consistency at L = 24, S3 crossing
drift |E64 - E32|, S4 ensemble disagreement of the calibrated L = 64 predictions, S5 = S2 (128/24)^(1/nu_hat).
Lower is better for every score. Non-finite scores stay in the table (ranked worst in the analysis)."""
import math, warnings
import numpy as np
from .common import C, load_json, p3path, save_json, sha256
from . import models as Mo
from .jobs import tsm

warnings.filterwarnings('ignore', category=RuntimeWarning)


def score_S2(U_pred, logm_pred, U_true, logm_true, su=0.01, sm=0.05, min_frac=0.5):
    """S2 = RMS(dU4)/su + RMS(dlog m2)/sm over cells where both prediction and truth are finite.
    Returns (S2, n_used); nan if fewer than min_frac of the cells are usable."""
    a = [np.asarray(v, float) for v in (U_pred, logm_pred, U_true, logm_true)]
    ok = np.all([np.isfinite(v) for v in a], axis=0); n = int(ok.sum())
    if len(ok) == 0 or n < math.ceil(min_frac * len(ok)) or n == 0:
        return float('nan'), n
    dU = a[0][ok] - a[2][ok]; dM = a[1][ok] - a[3][ok]
    return float(np.sqrt(np.mean(dU ** 2)) / su + np.sqrt(np.mean(dM ** 2)) / sm), n


def score_S3(E32, E64):
    if E32 is None or E64 is None or not (np.isfinite(E32) and np.isfinite(E64)):
        return float('nan')
    return float(abs(E64 - E32))


def score_S4(P, min_frac=0.5):
    """P[models, cells] calibrated log<m^2> predictions at L = 64. Per cell the zoo median over finite entries;
    S4 = mean over usable cells of |P - median|; nan if fewer than min_frac of the cells are usable for the model."""
    P = np.asarray(P, float)
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in P.T])
    out = np.full(P.shape[0], np.nan)
    for i, row in enumerate(P):
        ok = np.isfinite(row) & np.isfinite(med)
        if ok.sum() >= max(1, math.ceil(min_frac * P.shape[1])):
            out[i] = float(np.mean(np.abs(row[ok] - med[ok])))
    return out, med


def nu_hat(cfg, t):
    return float(load_json(p3path(cfg['e2_fit'].format(target=t)))['model']['parameters']['nu'])


def score_S5(S2, nu, L_big=128, L_small=24):
    return float(S2 * (L_big / L_small) ** (1. / nu)) if np.isfinite(S2) else float('nan')


def pred_logm2(npz, amp):
    """Calibrated log<m^2> per cell from per-chain moments (nan rows for cells without rollout)."""
    m2 = np.asarray(npz['m2c'], float)
    return np.log(np.nanmean(m2, -1) if m2.ndim == 2 else m2) + (math.log(amp) if amp is not None and np.isfinite(amp) and amp > 0 else np.nan)


def pred_U(npz):
    return C.cell_U(np.asarray(npz['m2c'], float), np.asarray(npz['m4c'], float))


def job_scores(cfg, out, t):
    from fsslib.interventions import paired_delta
    ms = Mo.models(cfg); ids = [m['id'] for m in ms]; sc = cfg['scores']; ts, tm = tsm(cfg, t); nu = nu_hat(cfg, t)
    rows = {}; inputs = {}
    s1 = None
    if (out / 's1data.npz').exists():
        with np.load(out / 's1data.npz') as z:
            s1 = {k: z[k] for k in ('T', 'chain')}
    ref = cfg['scores']['s1_reference']; ref_nll = np.load(out / f'nll_{ref}.npz')['nll'] if (out / f'nll_{ref}.npz').exists() else None
    P64 = []; Lp = cfg['s4_size']
    for mid in ids:
        r = dict(model=mid, missing=[])
        # S1
        f = out / f'nll_{mid}.json'
        if f.exists():
            r['S1'] = load_json(f)['S1']; inputs[f.name] = sha256(f)
            if ref_nll is not None and s1 is not None:
                d = paired_delta(np.load(out / f'nll_{mid}.npz')['nll'], ref_nll, s1); r['dS1_vs_ref'] = d['delta']; r['dS1_vs_ref_se'] = d['paired_se']
        else:
            r['S1'] = float('nan'); r['missing'].append(f.stem)
        # S3
        f = out / f'ecal_{mid}.json'
        if f.exists():
            e = load_json(f); r['S3'] = score_S3(e['E32'], e['E64']); r['E32'], r['E64'] = e['E32'], e['E64']; inputs[f.name] = sha256(f)
        else:
            r['S3'] = float('nan'); r['missing'].append(f.stem)
        # S2
        fc, fs = out / f'cal_{mid}_{t}.json', out / f's2roll_{mid}_{t}.npz'
        if fc.exists() and fs.exists():
            cal = load_json(fc); z = np.load(fs); idx = z['idx']; amp = cal['amp']
            Ut = C.cell_U(ts['fine_L24_m2c'][idx], ts['fine_L24_m4c'][idx]); Mt = np.log(ts['fine_L24_m2c'][idx].mean(-1))
            if not np.allclose(z['T'], ts['T_fine'][idx]):
                raise ValueError('S2 temperatures differ from the tsm fine grid')
            Up = pred_U(z) if 'm2c' in z.files else np.full(len(idx), np.nan)
            Mp = pred_logm2(z, amp) if 'm2c' in z.files else np.full(len(idx), np.nan)
            r['S2'], r['S2_n_cells'] = score_S2(Up, Mp, Ut, Mt, sc['su'], sc['sm'], sc['min_valid_frac'])
            ok = np.isfinite(Up) & np.isfinite(Mp)
            r['S2_rms_dU'] = float(np.sqrt(np.mean((Up[ok] - Ut[ok]) ** 2))) if ok.any() else None
            r['S2_rms_dlogm2'] = float(np.sqrt(np.mean((Mp[ok] - Mt[ok]) ** 2))) if ok.any() else None
            r['amp'] = amp; r['cal_status'] = cal['status']; inputs[fc.name] = sha256(fc); inputs[fs.name] = sha256(fs)
        else:
            r['S2'] = float('nan'); r['missing'] += [x.stem for x in (fc, fs) if not x.exists()]
        r['S5'] = score_S5(r['S2'], nu, cfg['decision_size'], cfg['s2_size'])
        # S4 inputs
        fe = out / f'eval_{mid}_{t}_L{Lp}.npz'
        if fe.exists():
            z = np.load(fe); P64.append(pred_logm2(z, float(z['amp']))); inputs[fe.name] = sha256(fe)
        else:
            P64.append(np.full(len(eval_cells(cfg, tm, Lp)), np.nan)); r['missing'].append(fe.stem)
        rows[mid] = r
    S4, med = score_S4(np.array(P64), sc['min_valid_frac'])
    for i, mid in enumerate(ids):
        rows[mid]['S4'] = float(S4[i]); rows[mid]['complete_inputs'] = not rows[mid]['missing']
    res = dict(target=t, nu_hat=nu, s4_median=med.tolist(), models=ids, rows=rows, inputs_sha256=inputs,
               all_complete=all(rows[m]['complete_inputs'] for m in ids), truth_access='none (scores are locked before the analysis reads truth)')
    save_json(out / f'scores_{t}.json', res)
    return res


def eval_cells(cfg, tm, L):
    xs = cfg['x_eval_large'] if L >= cfg['large_from'] else cfg['x_eval']
    return [tm['Tref'] * (1 + x) for x in xs]
