"""N11 paired same-job hardware check (m02; site/pairs/PAIRS_PLAN.md). PREPARED, NOT RUN. NAS only, CPU.

  python -B pairs_score.py --node N [--jobs ID ..]      -> site/pairs/pairs_score_<N>.json

For each rerun prediction fetched by `n11site.py pairs --compare --node N` (site/pairs/fetched_<N>/<job>.npz) and its
production counterpart (OUT/pred/<job>.npz, sha256-checked against OUT/done), both are scored with fdrive's OWN functions
on the SAME reference replicates as the official score: Rep with weights(rng(cfg, 'reference', key)) for the reference,
and errs / paired_ci with the per-run replicate weights of the official scorer. The rerun uses its own label 'pair_<job>' for
its chain resampling. Per metric (r, r_e, E_m2_phase, m2_ratio): Delta = rerun - production, with the combined criterion
|Delta| <= 1.96 sqrt(SD_rerun^2 + SD_prod^2), as in calibration(). Also reported: sha256 equality, card models of both runs
(production: ledger lineage; rerun: its done record), the stationarity of each, and over the sample the mean Delta and its
spread across jobs.
Refuses unless the job's group is scored officially (OUT/score/summary_<group>.json exists), so a rerun never sees the
reference before the official lock and score of its group. Writes only site/pairs/.
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FD = HERE.parents[1]
sys.path.insert(0, str(FD))
import numpy as np  # noqa: E402
import fdrive as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--node', required=True); ap.add_argument('--jobs', nargs='*'); a = ap.parse_args()
    cfg = F.load_cfg(); P = F.protocols(cfg); pc = F.periodic_cfg(cfg); J = {j['id']: j for j in F.jobs(cfg)}; out = F.PROD_OUT
    led = {}
    for ln in (out / 'site_sync' / 'ledger.jsonl').read_text().splitlines():
        d = json.loads(ln); led[d['job']] = d
    res = {}
    for f in sorted((HERE / f'fetched_{a.node}').glob('*.npz')):
        jid = f.stem
        if a.jobs and jid not in a.jobs:
            continue
        j = J[jid]
        if not (out / 'score' / f"summary_{j['group']}.json").exists():
            res[jid] = dict(skipped=f"group {j['group']} not scored officially yet"); continue
        prod = out / j['file']; rec = json.loads((out / 'done' / f'{jid}.json').read_text())
        if F.sha256(prod) != rec['sha256']:
            raise SystemExit(f'{prod}: sha256 differs from its done record')
        rf = cfg['references'][j['key']]; rp = F.res(rf['file'])
        if F.sha256(rp) != rf['sha256']:
            raise SystemExit(f'reference {rp}: sha256 differs from cfg')
        p = P[j['protocol']]; d = {k: v for k, v in np.load(rp).items() if k in ('t', 'T', 'm', 'ec')}; Bt = d['m'].shape[1]
        ref = F.Rep(d, p, F.weights(F.rng(cfg, 'reference', j['key']), Bt, cfg['nboot']))
        rows = {}
        for who, path, label in (('production', prod, j['model']['id']), ('rerun', f, f'pair_{jid}')):
            x = dict(np.load(path)); B = x['m'].shape[1]
            bad, _ = F.meta_problems(x, p, dict(job=jid, L=j['L'], chains=cfg['chains'], net_sha256=json.loads(str(x['meta']))['net_sha256'],
                                                rng_label=repr(F.rng_label(cfg, j)), model=json.loads(json.dumps(j['model']))))
            if bad:
                raise SystemExit(f'{path}: meta {bad}')
            rr = F.Rep(x, p, F.weights(F.rng(cfg, label, j['key']), B, cfg['nboot']))
            st = F.periodic_test(x['t'], x['T'], x['m'], x['ec'], p, F.window(p), pc, F.rng(cfg, 'stat', label, j['key']))
            rows[who] = dict(pt=F.errs(rr, ref), bs=F.errs(rr, ref, boot=True), stationary=bool(st['passed']), sha256=F.sha256(path))
        o = dict(sha_equal=rows['production']['sha256'] == rows['rerun']['sha256'], production_lineage=(led.get(jid) or {}).get('lineage', 'unknown (pre-r3 ledger)'),
                 production_last_device=rec.get('device'), rerun_device=json.loads((HERE / f'fetched_{a.node}_done' / f'{jid}.json').read_text()).get('device')
                 if (HERE / f'fetched_{a.node}_done' / f'{jid}.json').exists() else None,
                 stationary=dict(production=rows['production']['stationary'], rerun=rows['rerun']['stationary']), metrics={})
        for k in F.METRICS:
            a_, b_ = rows['rerun'], rows['production']; dl = float(a_['pt'][k] - b_['pt'][k])
            sa, sb = float(np.std(a_['bs'][k], ddof=1)), float(np.std(b_['bs'][k], ddof=1)); comb = 1.96 * float(np.hypot(sa, sb))
            o['metrics'][k] = dict(production=float(b_['pt'][k]), rerun=float(a_['pt'][k]), delta=dl, sd_production=sb, sd_rerun=sa,
                                   combined_halfwidth=comb, within=bool(abs(dl) <= comb), delta_over_combined_sd=dl / (comb / 1.96) if comb else None)
        res[jid] = o
    done = [o for o in res.values() if 'metrics' in o]
    summ = {k: dict(mean_delta=float(np.mean([o['metrics'][k]['delta'] for o in done])), sd_delta_across_jobs=float(np.std([o['metrics'][k]['delta'] for o in done], ddof=1)) if len(done) > 1 else None,
                    n_within=sum(o['metrics'][k]['within'] for o in done), n=len(done)) for k in F.METRICS} if done else {}
    (HERE / f'pairs_score_{a.node}.json').write_text(json.dumps(dict(jobs=res, summary=summ), indent=1)); print(json.dumps(summ, indent=1)); return 0


if __name__ == '__main__':
    sys.exit(main())
