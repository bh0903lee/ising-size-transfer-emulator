"""J2-variant config and calibration-rule tests (CPU). The generated configs must differ from the frozen
matched-comparison / driven-protocols configs only where the preregistration says."""
import importlib.util
import json
import unittest

import isingemu

isingemu.use('driven_protocols_j2')
import make_configs as MC  # noqa: E402

spec = importlib.util.spec_from_file_location('pj', isingemu.path('studies/driven_protocols_j2/precal_j2.py'))
PJ = importlib.util.module_from_spec(spec); spec.loader.exec_module(PJ)
R = MC.R
TKEYS = ('T_start', 'T_end', 'T_base', 'T_pulse', 'T_mid', 'amp')
CFG = isingemu.REPO / 'experiments' / 'driven_protocols_j2' / 'configs'
HAVE_TC = MC.TC_SOURCE.exists()
HAVE_CAL = (MC.CALIBRATION / 'decision.json').exists()


@unittest.skipUnless(HAVE_TC, 'needs ${DATA}/diag_tc_precision/RESULTS_table.json')
class TestConfigs(unittest.TestCase):
    def test_contract_cfg_only_allowed_changes(self):
        a = json.loads(MC.BASE_CONFIGS['matched'].read_text()); b = MC.contract_cfg()
        self.assertEqual(a['methods'], b['methods'])
        changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        self.assertEqual(changed, {'frozen', 'target_name', 'lock_note', 'contract', 'targets', 'n7_note', 'selection_decision', 'tc_source'})
        ca, cb = a['contract'], b['contract']
        self.assertEqual({k for k in ca if ca[k] != cb[k]}, {'J2', 'T_wide', 'quench'}); self.assertEqual(cb['J2'], .5)
        for x, y in zip(ca['T_wide'], cb['T_wide']):
            self.assertAlmostEqual(y, x * R, places=5)
        self.assertEqual({k for k in ca['quench'] if ca['quench'][k] != cb['quench'][k]}, {'Tq'}); self.assertAlmostEqual(cb['quench']['Tq'], MC.TC_J050, places=5)

    def test_protocol_cfg_only_allowed_changes(self):
        a = json.loads(MC.BASE_CONFIGS['protocols'].read_text())
        for k in MC.SEEDS:
            b = MC.i9_cfg(k)
            changed = {x for x in set(a) | set(b) if a.get(x) != b.get(x)}
            self.assertEqual(changed, {'contract', 'kernels', 'protocols', 'status', 'lock_note', 'kernel_source', 'periodic_note', 'placeholder', 'tc_source'})
            self.assertEqual(b['contract'], f'${{DATA}}/driven_protocols_j2/contract{k}/training/contract')
            for n in a['kernels']:
                self.assertEqual({x: v for x, v in a['kernels'][n].items() if x != 'net'}, {x: v for x, v in b['kernels'][n].items() if x != 'net'})
                self.assertEqual(b['kernels'][n]['net'], a['kernels'][n]['net'].replace('${DATA}/matched_comparison/contract0/', f'${{DATA}}/driven_protocols_j2/contract{k}/training/'))
            for p, q in zip(a['protocols'], b['protocols']):
                self.assertEqual({x for x in p if p[x] != q[x]}, {x for x in TKEYS if x in p})   # only temperatures change
                for x in TKEYS:
                    if x in p:
                        self.assertAlmostEqual(q[x], p[x] * R, places=5)
            for x in ('eval', 'tierB', 'periodic', 'primary', 'replication_methods', 'nboot', 'gpfss_relative_window'):
                self.assertEqual(a[x], b[x])

    def test_calibration_applied_and_placeholder_removed(self):
        dec = dict(chains=1980, protocols=dict(hyst=dict(n_periods=24, window_start=12), hystslow=dict(n_periods=16, window_start=5)))
        b = MC.i9_cfg(0, dec); self.assertNotIn('placeholder', b); self.assertEqual(b['eval']['chains'], 1980); self.assertEqual(b['tierB']['chains'], 1980)
        ps = {p['name']: p for p in b['protocols']}; self.assertEqual(ps['hyst']['window_start'], 12); self.assertEqual(ps['hystslow']['window_start'], 5)
        self.assertIn('placeholder', MC.i9_cfg(0))

    @unittest.skipUnless(HAVE_CAL, 'needs ${DATA}/driven_protocols_j2/calibration')
    def test_released_configs_are_regenerated(self):
        self.assertEqual(json.loads((CFG / 'contract.json').read_text()), MC.contract_cfg())
        dec = MC.effective_decision()
        for k in MC.SEEDS:
            self.assertEqual(json.loads((CFG / f'protocols_contract{k}.json').read_text()), MC.i9_cfg(k, dec))


@unittest.skipUnless(HAVE_TC, 'needs ${DATA}/diag_tc_precision/RESULTS_table.json')
class TestTcSource(unittest.TestCase):
    def test_tc_source_value_and_role(self):
        t = MC.tc_source(); self.assertEqual(t['file_sha256'], MC.TC_ORIGINAL_SHA256)
        cols = [x.strip() for x in t['row'].strip('|').split('|')]; self.assertEqual(float(cols[3]), MC.TC_J050); self.assertEqual(float(cols[4]), t['sd_16_24'])
        for k in ('training grid', 'quench', 'protocol', 'NOT the exact infinite-volume'):
            self.assertIn(k.lower(), (t['role'] + t['uncertainty']).lower())

    def test_tc_used_in_training_quench_disclosed(self):
        c = MC.contract_cfg(); self.assertEqual(c['contract']['quench']['Tq'], round(MC.TC_J050, 6))
        self.assertTrue(all(m.get('train_on_quench') for m in c['methods'].values())); self.assertIn('train_on_quench', c['tc_source']['role'])
        self.assertEqual(c['tc_source'], MC.i9_cfg(0)['tc_source'])


class TestCalibrationRule(unittest.TestCase):
    def res(self, table):
        return dict(protocols={pn: dict(n_periods=n, candidates={f'{c}_{w}': dict(chains=c, window_start=w, n_sets=s, n_pass=k) for c, w, s, k in rows})
                               for pn, (n, rows) in table.items()})

    def test_smallest_common_chains_then_smallest_window(self):
        t = dict(hyst=(24, [(660, 8, 12, 11), (660, 12, 12, 12), (1320, 8, 6, 6), (1320, 12, 6, 6)]),
                 hystslow=(16, [(660, 5, 12, 10), (660, 8, 12, 11), (1320, 5, 6, 6), (1320, 8, 6, 6)]))
        d = PJ.choose(self.res(t)); self.assertEqual(d['chains'], 1320)
        self.assertEqual(d['protocols']['hyst']['window_start'], 8); self.assertEqual(d['protocols']['hystslow']['window_start'], 5)

    def test_none_if_never_all_sets(self):
        t = dict(hyst=(24, [(c, 8, 4, 3) for c in (660, 1320, 1980)]), hystslow=(16, [(c, 5, 4, 4) for c in (660, 1320, 1980)]))
        self.assertIsNone(PJ.choose(self.res(t)))

    def test_rng_labels_disjoint(self):
        src = isingemu.path('studies/driven_protocols_j2/precal_j2.py').read_text(); self.assertIn("'precal_J050'", src); self.assertNotIn("f'precal|{r}'", src)


if __name__ == '__main__':
    unittest.main()
