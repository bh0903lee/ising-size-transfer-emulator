"""S2_B: the primary-zoo size-consistency score at L = 24 (zoo_primary/scores.py::score_S2, same constants) computed from
calibration B and the rollout of this study. Reads only this study's files and the target's small-size data (tsm); no
truth, no file of the zoos. The score job locks scores_<t>.json by its sha256 (state/scores_<t>.done) before the analysis may read E128_A."""
import numpy as np
from .common import C, load_json, save_json, sha256
from .jobs import tsm, models
from zoo_primary.scores import score_S2, pred_logm2, pred_U


def s2_inputs(cfg, out, mid, t):
    """(S2 pieces) of one model: predicted U, log<m^2> (with amplitude), target U, log<m^2> on the S2 cells; None if missing."""
    fc, fs = out / f'cal_{mid}_{t}.json', out / f's2roll_{mid}_{t}.npz'
    if not (fc.exists() and fs.exists()):
        return None
    ts, _ = tsm(cfg, t); cal = load_json(fc); z = np.load(fs); idx = z['idx']; amp = cal['amp']
    if not np.allclose(z['T'], ts['T_fine'][idx]):
        raise ValueError('S2 temperatures differ from the tsm fine grid')
    Ut = C.cell_U(ts['fine_L24_m2c'][idx], ts['fine_L24_m4c'][idx]); Mt = np.log(ts['fine_L24_m2c'][idx].mean(-1))
    return dict(cal=cal, amp=amp, m2c=np.asarray(z['m2c'], float), m4c=np.asarray(z['m4c'], float), Ut=Ut, Mt=Mt,
                Up=pred_U(z), Mp=pred_logm2(z, amp))


def terms(Up, Mp, Ut, Mt):
    ok = np.isfinite(Up) & np.isfinite(Mp)
    return (float(np.sqrt(np.mean((Up[ok] - Ut[ok]) ** 2))) if ok.any() else None,
            float(np.sqrt(np.mean((Mp[ok] - Mt[ok]) ** 2))) if ok.any() else None)


def job_scores(cfg, out, t):
    sc = cfg['scores']; rows = {}; inputs = {}; ids = [m for m, _ in models(cfg)]
    for mid, zoo in models(cfg):
        r = dict(model=mid, zoo=zoo, missing=[])
        fe, fw = out / f'ecal_{mid}.json', out / f'wide_{mid}.json'
        if fe.exists():
            e = load_json(fe); r.update(E32_B=e['E32'], E64_B=e['E64'], E64_B_boot_sd=e['boot_sd']['E64'], rerun_B=e['rerun'])
            inputs[fe.name] = sha256(fe)
        else:
            r['missing'].append(fe.stem)
        if fw.exists():
            r['c0_B'] = load_json(fw)['c0']; inputs[fw.name] = sha256(fw)
        else:
            r['missing'].append(fw.stem)
        d = s2_inputs(cfg, out, mid, t)
        if d is not None:
            r['S2_B'], r['S2_B_n_cells'] = score_S2(d['Up'], d['Mp'], d['Ut'], d['Mt'], sc['su'], sc['sm'], sc['min_valid_frac'])
            r['S2_B_rms_dU'], r['S2_B_rms_dlogm2'] = terms(d['Up'], d['Mp'], d['Ut'], d['Mt'])
            r['amp_B'] = d['amp']; r['cal_status_B'] = d['cal']['status']
            for f in (out / f'cal_{mid}_{t}.json', out / f's2roll_{mid}_{t}.npz'):
                inputs[f.name] = sha256(f)
        else:
            r['S2_B'] = float('nan'); r['missing'] += [f'cal_{mid}_{t}', f's2roll_{mid}_{t}']
        r['complete_inputs'] = not r['missing']
        rows[mid] = r
    res = dict(target=t, stream=cfg.get('stream', 'a3p'), models=ids, rows=rows, inputs_sha256=inputs,
               all_complete=all(rows[m]['complete_inputs'] for m in ids),
               n_unresolved_B=int(sum(not np.isfinite(rows[m]['S2_B']) for m in ids)),
               truth_access='none (S2_B is locked before the analysis reads E128_A or truth)')
    save_json(out / f'scores_{t}.json', res)
    return res
