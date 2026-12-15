"""Validation simulation of the E3 primary F_rep seed-level interval (Audit r2-B E3-B01 and the narrow re-audit
audit/followups_r2b_reaudit_E3stat, section 4). CPU, synthetic only: the numbers are design stress tests, not
measurements of N13 / Ising behaviour.

  python -B crs_fcov.py [--reps 2000] [--out crs_fcov.json]

ESTIMAND (fixed, re-audit path 1): F = E[X(cut) - X(intact)] / E[X(AR1) - X(intact)], the ratio of TRAINING-SEED MEAN
differences of the finite-budget error X (E_m2_phase measured with the fixed chain number, reference sampling and
window of the protocol), i.e. 'ratio_of_seed_mean_finite_budget_error_differences'. The latent (noise-free) F is
reported alongside but the coverage evidence applies to the finite-budget target only.
DATA. X_unit = mean over 20 phases of |b + e + t|: b = net effect (AR4 net shared by intact and cut, cut adds its own
effect and optionally a rare seed-level mode; AR1 an independent net), e = chain noise of the unit, t = truth noise
shared by every unit; bootstrap replicates re-draw e and t (t shared across units within a replicate). Optional phase
correlation rho (marginal variance kept) for b, e, t.
ESTIMATOR (unchanged, crs_post): paired_joint_covariance + bounded Fieller, df = n_seeds - 1.
PER REPLICATE: full-set membership of the true F in the inverted Fieller set ((N - F D)^2 <= t^2 (V_NN - 2F V_ND + F^2 V_DD),
whether or not a bounded interval is emitted), bounded or not, and the ACTUAL gate gap_resolved = bounded AND |D| >
t sqrt(V_DD) AND all seed denominators of one sign. Coverage is reported over all replicates (full set), over the bounded
ones and over the gap-resolved ones, with counts, Wilson 95% Monte Carlo intervals and width quantiles. A row that fails
is a recorded limit of the method; it is not removed or tuned.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import special, stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NPH, NB = 20, 400
BASE = dict(mu=(0.10, 0.25, 0.60), s_net=0.06, s_cut=0.04, s_chain=0.05, s_truth=0.05)
SPREAD = dict(mu=(0.10, 0.25, 0.60), s_net=0.20, s_cut=0.12, s_chain=0.02, s_truth=0.03)
SCEN = {   # positive controls (rho 0, Gaussian) as before, then the re-audit's stress rows (fixed before running)
    'six_seeds': dict(BASE, n=6), 'three_seeds': dict(BASE, n=3),
    'large_truth_noise': dict(BASE, n=6, s_truth=0.15),
    'near_zero_denominator': dict(BASE, n=6, mu=(0.10, 0.25, 0.13)),
    'large_seed_spread': dict(SPREAD, n=6), 'large_seed_spread_three': dict(SPREAD, n=3),
    'rho09_large_seed_spread_three': dict(SPREAD, n=3, rho=0.9), 'rho09_large_seed_spread_six': dict(SPREAD, n=6, rho=0.9),
    'rho09_large_truth_noise_three': dict(BASE, n=3, s_truth=0.15, rho=0.9), 'rho09_large_truth_noise_six': dict(BASE, n=6, s_truth=0.15, rho=0.9),
    'rho09_near_zero_denominator_three': dict(BASE, n=3, mu=(0.10, 0.25, 0.13), rho=0.9),
    'rho09_near_zero_denominator_six': dict(BASE, n=6, mu=(0.10, 0.25, 0.13), rho=0.9),
    'rho09_near_zero_numerator_six': dict(BASE, n=6, mu=(0.10, 0.11, 0.60), rho=0.9),
    'rho09_rare_cut_mode_three': dict(n=3, mu=(0.10, 0.25, 0.60), s_net=0.02, s_cut=0.01, s_chain=0.01, s_truth=0.01, rho=0.9, mix_p=0.1, mix_amp=1.0),
    'rho09_rare_cut_mode_six': dict(n=6, mu=(0.10, 0.25, 0.60), s_net=0.02, s_cut=0.01, s_chain=0.01, s_truth=0.01, rho=0.9, mix_p=0.1, mix_amp=1.0),
}
POSITIVE_CONTROLS = ('six_seeds', 'three_seeds', 'large_truth_noise', 'near_zero_denominator', 'large_seed_spread', 'large_seed_spread_three')
ESTIMAND = 'ratio_of_seed_mean_finite_budget_error_differences'


def phase_noise(rs, shape, rho):
    """Standard normal [*shape, NPH] with correlation rho between phases and unit marginal variance."""
    return np.sqrt(rho) * rs.randn(*shape, 1) + np.sqrt(1 - rho) * rs.randn(*shape, NPH)


def draw(rs, sc):
    n = sc['n']; mi, mc, ma = sc['mu']; rho = sc.get('rho', 0.); pn = lambda *s: phase_noise(rs, s, rho)
    b4 = mi + sc['s_net'] * pn(n); bc = b4 + (mc - mi) + sc['s_cut'] * pn(n); b1 = ma + sc['s_net'] * pn(n)
    if sc.get('mix_p'):   # rare seed-level mode of the cut arm, mean contribution 0, acting on every phase of that seed
        bc = bc + ((rs.rand(n, 1) < sc['mix_p']) - sc['mix_p']) * sc['mix_amp']
    e = {a: sc['s_chain'] * pn(n) for a in ('intact', 'cut', 'ar1')}; t = sc['s_truth'] * pn()
    pts = {a: np.abs(b + e[a] + t).mean(-1) for a, b in (('intact', b4), ('cut', bc), ('ar1', b1))}
    tb = sc['s_truth'] * pn(NB, 1)
    boots = {a: np.abs(b[None] + e[a][None] + sc['s_chain'] * pn(NB, n) + t + tb).mean(-1) for a, b in (('intact', b4), ('cut', bc), ('ar1', b1))}
    return pts, boots


def folded(mu, sigma):
    """E|Z| for Z ~ N(mu, sigma^2)."""
    if sigma == 0:
        return abs(mu)
    return sigma * np.sqrt(2 / np.pi) * np.exp(-mu * mu / (2 * sigma * sigma)) + mu * (2 * special.ndtr(mu / sigma) - 1)


def _true_F(sc, noise):
    mi, mc, ma = sc['mu']; nv = (sc['s_chain'] ** 2 + sc['s_truth'] ** 2) if noise else 0.
    s4 = np.sqrt(sc['s_net'] ** 2 + nv); sc_ = np.sqrt(sc['s_net'] ** 2 + sc['s_cut'] ** 2 + nv); p, amp = sc.get('mix_p', 0.), sc.get('mix_amp', 0.)
    xi, xa = folded(mi, s4), folded(ma, s4); xc = (1 - p) * folded(mc - p * amp, sc_) + p * folded(mc + (1 - p) * amp, sc_)
    return float((xc - xi) / (xa - xi)) if xa != xi else None


def true_F_finite_budget(sc):
    """The estimand: ratio of seed-population mean differences of the finite-budget error (chain and truth noise of the
    protocol included). Phase correlation does not change the expectation of a phase mean."""
    return _true_F(sc, True)


def true_F_latent(sc):
    """Noise-free (infinite chains, exact reference) ratio: reported, NOT the target of the coverage evidence."""
    return _true_F(sc, False)


def evaluate_rep(pts, boots, F):
    """One replicate: full-set membership, bounded, actual gate (with the sign condition), hits, width."""
    import crs_post
    P = np.stack([pts['cut'] - pts['intact'], pts['ar1'] - pts['intact']], 1); Bt = np.stack([boots['cut'] - boots['intact'], boots['ar1'] - boots['intact']], -1)
    j = crs_post.paired_joint_covariance(P, Bt); tc = float(stats.t.ppf(0.975, j['df'])); N, D = j['point']; V = j['covariance']
    iv = crs_post.fieller_bounded(j['point'], V, tc); sign_ok = bool(np.all(P[:, 1] > 0) or np.all(P[:, 1] < 0))
    resolved = bool(iv['bounded'] and abs(D) > tc * np.sqrt(V[1, 1]) and sign_ok)
    full_hit = bool((N - F * D) ** 2 <= tc ** 2 * (V[0, 0] - 2 * F * V[0, 1] + F * F * V[1, 1]))
    bounded_hit = bool(iv['bounded'] and iv['ci95'][0] <= F <= iv['ci95'][1])
    return dict(bounded=bool(iv['bounded']), resolved=resolved, full_hit=full_hit, bounded_hit=bounded_hit, resolved_hit=bool(resolved and bounded_hit),
                width=(iv['ci95'][1] - iv['ci95'][0]) if iv['bounded'] else None, psd_clipped=bool((j['between_raw_eigenvalues'] < 0).any()))


def wilson(hit, n):
    if not n:
        return None
    z = float(stats.norm.ppf(0.975)); q = hit / n; d = 1 + z * z / n; mid = (q + z * z / (2 * n)) / d; h = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / d
    return [float(mid - h), float(mid + h)]


def run(reps, seed=20261128, names=None):
    out = {}
    for name in (names or SCEN):
        sc = SCEN[name]; rs = np.random.RandomState(seed); F = true_F_finite_budget(sc); FL = true_F_latent(sc)
        c = dict(n_bounded=0, n_gap_resolved=0, hit_full_set=0, hit_bounded=0, hit_gap_resolved=0, hit_latent_bounded=0, n_psd_clipped=0); widths = []
        for _ in range(reps):
            pts, boots = draw(rs, sc); r = evaluate_rep(pts, boots, F)
            c['n_bounded'] += r['bounded']; c['n_gap_resolved'] += r['resolved']; c['hit_full_set'] += r['full_hit']; c['hit_bounded'] += r['bounded_hit']
            c['hit_gap_resolved'] += r['resolved_hit']; c['n_psd_clipped'] += r['psd_clipped']
            if r['width'] is not None:
                widths.append(r['width'])
                c['hit_latent_bounded'] += bool(FL is not None and evaluate_rep(pts, boots, FL)['bounded_hit'])
        cov = lambda h, n: (h / n if n else None)
        out[name] = dict(scenario=sc, positive_control=name in POSITIVE_CONTROLS, estimand=ESTIMAND, true_F_finite_budget=F, true_F_latent=FL, reps=reps, **c,
                         coverage_full_set=cov(c['hit_full_set'], reps), coverage_full_set_wilson95=wilson(c['hit_full_set'], reps),
                         coverage_bounded=cov(c['hit_bounded'], c['n_bounded']), coverage_bounded_wilson95=wilson(c['hit_bounded'], c['n_bounded']),
                         coverage_gap_resolved=cov(c['hit_gap_resolved'], c['n_gap_resolved']), coverage_gap_resolved_wilson95=wilson(c['hit_gap_resolved'], c['n_gap_resolved']),
                         latent_coverage_bounded=cov(c['hit_latent_bounded'], c['n_bounded']),
                         width_quantiles=[float(np.quantile(widths, q)) for q in (0.1, 0.5, 0.9)] if widths else None)
        print(name, json.dumps({k: v for k, v in out[name].items() if k != 'scenario'}), flush=True)
    return out


def sources():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('crs_fcov.py', 'crs_post.py')}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--out', default=str(HERE / 'crs_fcov.json')); a = ap.parse_args()
    r = run(a.reps); meta = dict(estimand=ESTIMAND, seed=20261128, reps=a.reps, source_sha256=sources(), estimator='crs_post.paired_joint_covariance + fieller_bounded',
                                 note='synthetic design stress test, not a measurement; failures are recorded limits')
    Path(a.out).write_text(json.dumps(dict(meta=meta, scenarios=r), indent=1)); print('written', a.out)
