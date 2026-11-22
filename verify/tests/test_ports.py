"""Ported verification functions against golden outputs of the original study code (tests/fixtures/ports).

Run: python -m unittest verify.tests.test_ports    (or pytest verify/tests)
"""
import json
import math
import unittest
from pathlib import Path

import numpy as np

from verify import extracts
from verify.ports import factorial, family, periodic, periodic_raw, stats, tdgl, xi, zoo

FIX = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'ports'


def load(name):
    with np.load(FIX / f'{name}.npz', allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def plain(o):
    """JSON-comparable form: tuples -> lists, numpy scalars/arrays -> Python."""
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def same(a, b, rel=0.0, path=''):
    """Recursive equality; floats exact (or within rel), NaN equals NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), f'{path}: keys {sorted(set(a) ^ set(b))}'
        for k in a:
            same(a[k], b[k], rel, f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f'{path}: length {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, rel, f'{path}[{i}]')
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            assert a is b, f'{path}: {a} != {b}'
        elif math.isnan(a) or math.isnan(b):
            assert math.isnan(a) and math.isnan(b), f'{path}: {a} != {b}'
        else:
            assert a == b or abs(a - b) <= rel * max(abs(a), abs(b)), f'{path}: {a!r} != {b!r}'
    else:
        assert a == b, f'{path}: {a!r} != {b!r}'


def arr_equal(a, b, rel=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    if rel:
        assert np.all(np.abs(a[m] - b[m]) <= rel * np.maximum(np.abs(a[m]), np.abs(b[m]))), np.max(np.abs(a[m] - b[m]))
    else:
        assert np.array_equal(a[m], b[m]), np.max(np.abs(a[m] - b[m]))


def drop_notes(o):
    if isinstance(o, dict):
        return {k: drop_notes(v) for k, v in o.items() if k != 'note'}
    if isinstance(o, list):
        return [drop_notes(v) for v in o]
    return o


class Resampling(unittest.TestCase):
    def test_strat_resample_halves_paired_ci(self):
        z = load('resampling')
        for n in (12, 10):
            rs = np.random.RandomState(5)
            got = np.array([periodic.strat_resample(rs, n) for _ in range(4)])
            arr_equal(got, z[f'strat_resample_n{n}'])
            a, b = periodic.strat_halves(np.random.RandomState(6), n)
            arr_equal(a, z[f'strat_halves_a_n{n}']); arr_equal(b, z[f'strat_halves_b_n{n}'])
        rs = np.random.RandomState()
        rs.set_state(('MT19937', z['state_keys'], int(z['state_pos']), int(z['state_has_gauss']), float(z['state_cached_gaussian'])))
        arr_equal(periodic.strat_resample(rs, 12), z['replay_strat_resample'])
        self.assertEqual(rs.randn(), float(z['replay_randn']))
        arr_equal(periodic.paired_ci(.31, z['in_paired_ci_boots']), z['paired_ci'])
        self.assertTrue(all(x is None for x in periodic.paired_ci(.3, [np.nan, 1.])) and bool(np.all(z['paired_ci_none'])))

    def test_moments(self):
        z = load('resampling')
        for tag, mabs, idx in (('idx', z['in_mabs'], z['in_idx']), ('full', None, None)):
            got = stats.moments(z['in_m2'], z['in_m4'], mabs, 16, [2.1, 2.3, 2.5], idx)
            for k in ('m2', 'U4', 'chi', 'chic'):
                arr_equal(got[k], z[f'moments_{tag}_{k}'])


class Holm(unittest.TestCase):
    def test_both_variants(self):
        z = load('holm')
        same(plain(stats.holm(json.loads(str(z['in_pvals_json'])))), json.loads(str(z['out_holm_json'])))
        fp = json.loads(str(z['in_family_pvals_json']))
        same(plain(factorial.holm(fp)), json.loads(str(z['out_family_holm_json'])))
        same(plain(factorial.holm(dict(fp, C3=None))), json.loads(str(z['out_family_holm_incomplete_json'])))


class Periodic(unittest.TestCase):
    def setUp(self):
        self.z = z = load('periodic')
        self.p = json.loads(str(z['in_protocol_json'])); self.pcfg = json.loads(str(z['in_periodic_cfg_json']))
        self.W = [int(x) for x in z['in_window']]

    def test_scorer_functions(self):
        z, p, W, pcfg = self.z, self.p, self.W, self.pcfg
        t, T, m, ec = z['in_t'], z['in_T'], z['in_emu_m'], z['in_emu_ec']
        m2c, ecc = (m ** 2).mean(1), ec.mean(1)
        arr_equal(periodic_raw.cycle_of(t, p), z['cycle_of'])
        arr_equal(periodic_raw.cycle_areas(t, T, m2c, p), z['cycle_areas_m'])
        arr_equal(periodic_raw.cycle_areas(t, T, ecc, p), z['cycle_areas_e'])
        arr_equal(periodic_raw.phase_curves(t, m ** 2, p, W[:2]), z['phase_curves_m'])
        same(plain(periodic_raw.periodic_stats(t, T, m2c, ecc, p, W, .005)), json.loads(str(z['periodic_stats_json'])))
        same(plain(periodic_raw.phase_u(t, m2c, m ** 2, p, W)), json.loads(str(z['phase_u_rollout_json'])), 1e-12)
        same(plain(periodic_raw.phase_u(t, z['in_fss_t_m2'], None, p, W)), json.loads(str(z['phase_u_point_json'])))
        rs = np.random.RandomState(99)
        same(plain(periodic_raw.periodic_test(t, T, m, ec, p, W, pcfg, rs)), json.loads(str(z['periodic_test_rollout_json'])), 1e-12)
        st = rs.get_state(); arr_equal(st[1], z['rs_state_after_test_keys']); self.assertEqual(st[2], int(z['rs_state_after_test_pos']))
        same(plain(periodic_raw.periodic_test(t, T, None, None, p, W, pcfg, np.random.RandomState(1),
                                              point=(z['in_relax_m2'], z['in_relax_ecd']))),
             json.loads(str(z['periodic_test_point_json'])), 1e-12)
        tm2, tec = (z['in_truth_m'] ** 2).mean(1), z['in_truth_ec'].mean(1)
        same(plain(periodic_raw.errors(p, T, m2c.astype(float), ecc.astype(float), tm2.astype(float), tec.astype(float), 2.29)),
             json.loads(str(z['errors_json'])))

    def test_cycles_report(self):
        z, p = self.z, self.p
        mk = lambda n: dict(t=z['in_t'], T=z['in_T'], m=z[f'in_{n}_m'], ec=z[f'in_{n}_ec'])
        K = {'emu': mk('emu'), 'kern': mk('kern')}
        Q = {'relax': dict(m2=z['in_relax_m2'], ec=z['in_relax_ecd']), 'fss_t': dict(m2=z['in_fss_t_m2'], ec=z['in_fss_t_ecd'])}
        got = periodic_raw.cycles_report(p, mk('truth'), mk('pilot'), K, Q, np.random.RandomState(20261017), 40, self.pcfg,
                                         dict(protocol='hyst', L=8, metric='A_m_rel', pair=['emu', 'fss_t']),
                                         replication=['emu', 'kern'])
        same(drop_notes(plain(got)), drop_notes(json.loads(str(z['cycles_report_json']))), 1e-12)

    def test_extract_path_matches_scorer(self):
        """The extract-based statistics (per-chain signed areas, phase differences) reproduce the scorer's test with
        the same random stream, and the loop-area comparison with the same draws."""
        z, p, W, pcfg = self.z, self.p, self.W, self.pcfg
        ex = {n: extracts.build_chain_arrays(z['in_t'], z['in_T'], p, W, m=z[f'in_{n}_m'], ec=z[f'in_{n}_ec'])
              for n in ('emu', 'kern', 'truth')}
        for d in ex.values():
            full = np.zeros((d['area_m'].shape[0], p['n_periods'])); full[:, W] = d['area_m']; d['area_m'] = full
            full = np.zeros((d['area_e'].shape[0], p['n_periods'])); full[:, W] = d['area_e']; d['area_e'] = full
        mine = periodic.periodic_test(ex['emu'], W, pcfg, np.random.RandomState(99))
        ref = json.loads(str(z['periodic_test_rollout_json']))
        self.assertEqual(mine['passed'], ref['passed'])
        for k, v in ref['ci'].items():
            for a, b in zip(mine['ci'][k], v):
                self.assertLessEqual(abs(a - b), 1e-5 * max(1.0, abs(b)), k)
        rep = json.loads(str(z['cycles_report_json']))
        rs = np.random.RandomState(20261017)
        # advance the stream past the pilot, truth and method stationarity tests exactly as the scorer does
        periodic_raw.periodic_test(z['in_t'], z['in_T'], z['in_pilot_m'], z['in_pilot_ec'], p, W, pcfg, rs)
        periodic_raw.periodic_test(z['in_t'], z['in_T'], z['in_truth_m'], z['in_truth_ec'], p, W, pcfg, rs)
        meths = {}
        for n in ('emu', 'kern'):
            r = periodic_raw.periodic_test(z['in_t'], z['in_T'], z[f'in_{n}_m'], z[f'in_{n}_ec'], p, W, pcfg, rs)
            if r['passed']:
                meths[n] = (ex[n], True)
        for n, key in (('relax', 'relax'), ('fss_t', 'fss_t')):
            m2 = z[f'in_{key}_m2']; ecd = z[f'in_{key}_ecd']
            areas = (periodic.shoelace_areas(z['in_t'], z['in_T'], m2, p['period'], p['n_periods']),
                     periodic.shoelace_areas(z['in_t'], z['in_T'], ecd, p['period'], p['n_periods']))
            meths[n] = (dict(areas=areas), False)
        res, pt, bs = periodic.area_comparison(ex['truth'], meths, W, rs, 40)
        for n, r in res.items():
            for k in ('rel_A_m', 'rel_A_e'):
                self.assertLessEqual(abs(r[k] - rep['methods'][n][k]), 1e-5, (n, k))
                for a, b in zip(r[f'{k}_ci95'], rep['methods'][n][f'{k}_ci95']):
                    self.assertLessEqual(abs(a - b), 1e-5, (n, k))
        pr = periodic.paired_abs_contrast(pt, bs, 'emu', 'fss_t')
        self.assertLessEqual(abs(pr['point'] - rep['primary']['point']), 1e-5)


class CorrelationLength(unittest.TestCase):
    def test_xi(self):
        z = load('correlation_length'); l = int(z['in_l'])
        arr_equal(xi.xi12(z['in_S1'], z['in_S2'], l), z['xi12'])
        arr_equal(xi.r_half(z['in_Sk'], l), z['r_half'])
        got = dict(ci_pct=xi.ci(.5, z['in_boots']), ci_pc=xi.ci(.5, z['in_boots'], 'pc'),
                   ci_minfrac=xi.ci(.5, z['in_boots'][:10], 'pc', .95))
        same(plain(got), json.loads(str(z['ci_json'])))
        seed = xi.seed_of('xi_boot', 'hyst', 8, 64, 'emu') % 2 ** 32
        self.assertEqual(seed, int(z['boot_seed']))
        rs = np.random.RandomState(seed)
        w = np.array([np.bincount(periodic.strat_resample(rs, 12), minlength=12) / 12 for _ in range(5)])
        arr_equal(w, z['boot_weights'])


class Factorial(unittest.TestCase):
    def test_analysis_and_h5(self):
        z = load('factorial_statistics')
        tab = {(r['struct'], r['arm'], r['seed'], r['L']): {k: r[k] for k in ('P1', 'P2', 'floor', 'nonstationary', 'failed') if k in r}
               for r in json.loads(str(z['in_tab_json']))}
        got = factorial.analyze(tab, json.loads(str(z['in_acfg_json'])),
                                floors={int(k): v for k, v in json.loads(str(z['in_floors_json'])).items()})
        same(drop_notes(plain(got)), drop_notes(json.loads(str(z['out_analysis_json']))))
        rho, lo, hi = factorial.h5_rank(z['in_h5_nll'], z['in_h5_p64'], nboot=400)
        same(dict(rho=rho, p5=lo, p95=hi), json.loads(str(z['out_h5_json'])))


class Family(unittest.TestCase):
    def test_scoring(self):
        z = load('family_scoring')
        jp = family.jackknife(dict(m2=z['in_m2'], m4=z['in_m4'])); jt = family.jackknife(dict(m2=z['in_truth_m2'], m4=z['in_truth_m4']))
        dA = jp['est'][0] - jt['est'][0]; vA = jp['var'][0]; vt = jt['var'][0]; dB = z['in_dB']
        got = dict(excess_A=family.excess_ci(dA, vA + vt), excess_B=family.excess_ci(dB, vt),
                   delta=family.delta_ci(dA, vA, dB, 0, vt, dA - dB), D_U4=float(np.sqrt(np.mean(dA ** 2))),
                   E_noise=float(np.mean(vA + vt)))
        got.update(jk_pred=jp, jk_truth=jt)
        same(plain(got), json.loads(str(z['out_json'])))


class ModelZoo(unittest.TestCase):
    def test_spearman_bootstrap(self):
        z = load('spearman_bootstrap')
        S = {k: z[f'in_S_{k}'] for k in ('S1', 'S2', 'S3', 'S4')}
        ref = json.loads(str(z['out_json']))
        rb = zoo.rank_boot(S, z['in_Eb'], z['in_idx'], np.random.default_rng(20261013), ('S1', 'S2'))
        got = dict(spearman={k: zoo.spearman(S[k], z['in_E']) for k in S}, rank_boot={k: rb[k] for k in ('S1', 'S2')},
                   ci={k: zoo.ci(rb[k], .95) for k in ('S1', 'S2')}, ci90={k: zoo.ci(rb[k], .9) for k in ('S1', 'S2')})
        same(plain(got), ref)


class TDGL(unittest.TestCase):
    def test_residuals(self):
        z = load('tdgl_residuals')
        loss, r = tdgl.static_loss(z['in_val_m'], z['in_se_m'], dict(static=dict(val=z['in_val'], se=z['in_se'], L=z['in_L'], T=z['in_T'])),
                                   json.loads(str(z['in_scales_json'])))
        self.assertEqual(loss, float(z['static_loss'])); arr_equal(r, z['static_resid'])
        q = dict(k=z['in_q_k'], lm2_L8=z['in_q_lm2_L8'], se_L8=z['in_q_se_L8'], lm2_L16=z['in_q_lm2_L16'], se_L16=z['in_q_se_L16'])
        arr_equal(tdgl.quench_resid(.05, {8: (z['in_mq_s'], z['in_mq_lm']), 16: (z['in_mq_s'], z['in_mq_lm'])}, dict(quench=q), [8, 16]),
                  z['quench_resid'])
        arr_equal(tdgl.tau_resid(.05, .3, dict(ltau_s=z['in_mt_ltau_s'], closed=z['in_mt_closed']),
                                 dict(tau=dict(L=z['in_tau_L'], T=z['in_tau_T'], ltau=z['in_tau_ltau'])), [8, 16], 2.269, .2),
                  z['tau_resid'])


if __name__ == '__main__':
    unittest.main()
