"""Named quantities behind numbers typed in the manuscript text (main text, main tables, figure captions).

Each quantity is recomputed from released result files; verify/expected_values.json links every typed number to the
quantity that reproduces it (field 'route'). Window means use the chain-mean curves stored in the score files.
"""
import json
import statistics as st
import sys

import numpy as np

from verify.common import Missing, results_root

PROTOS = ['kz_lin_r400_L128', 'kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'kz_lin_r6000_L128', 'pow3_L128', 'pulse_L128',
          'hyst_L128', 'hystslow_L128', 'slowramp_L64', 'smallpulse_L64']
EMU = ('emu', 'emu_s2', 'emu_s3')
COLS = {'m3': 'm3', 'm3c4': 'm3c4', 'relax': 'relax', 'fss': 'fss_t'}


def J(rel):
    p = results_root() / rel
    if not p.exists():
        raise Missing(rel)
    return json.loads(p.read_text())


def window_mean(entry, curve):
    """Window-mean <m^2> of a chain-mean curve over the scored cycles of a periodic protocol entry."""
    p = entry['protocol']; t = np.asarray(entry['curves']['t'])
    W = list(range(int(p['window_start']), int(p['n_periods'])))
    cyc = ((t - 1) // p['period']).astype(int)
    return float(np.mean(np.asarray(entry['curves'][curve], float)[np.isin(cyc, W)]))


def _sections(level=1):
    """Blocks filling the named quantities; each runs independently so a missing file affects only its own block."""
    Q = {}

    def put(k, v):
        Q[k] = float(v)

    def protocols_table():
        s = J('driven_protocols/contract0/score.json')['protocols']
        tb = J('baseline_tdgl/contract0/score.json')['protocols']
        for p in PROTOS:
            S = s[p]['summary']
            put(f'proto.{p}.floor', s[p]['noise_floor']['E_m2']['rollout'])
            e = [S[m]['E_m2']['point'] for m in EMU]
            put(f'proto.{p}.emu.min', min(e)); put(f'proto.{p}.emu.max', max(e)); put(f'proto.{p}.emu.mean', st.mean(e))
            for c, m in COLS.items():
                put(f'proto.{p}.{c}', S[m]['E_m2']['point'])
            put(f'proto.{p}.tdgl', tb[p]['summary']['tdgl']['E_m2']['point'])
        e128 = [s[p]['summary'][m]['E_m2']['point'] for p in PROTOS if p.endswith('L128') for m in EMU]
        fl128 = [s[p]['noise_floor']['E_m2']['rollout'] for p in PROTOS if p.endswith('L128')]
        e64 = [s[p]['summary'][m]['E_m2']['point'] for p in PROTOS if p.endswith('L64') for m in EMU]
        put('proto.emu128.min', min(e128)); put('proto.emu128.max', max(e128))
        put('proto.floor128.min', min(fl128)); put('proto.floor128.max', max(fl128))
        put('proto.emu64.min', min(e64)); put('proto.emu64.max', max(e64))
        put('proto.floor64', s['slowramp_L64']['noise_floor']['E_m2']['rollout'])
        for g, ms in (('relaxfss', ('relax', 'fss_t')), ('kernels', ('m3', 'm3c4'))):
            r = [s[p]['summary'][m]['E_m2']['point'] / Q[f'proto.{p}.emu.mean'] for p in PROTOS for m in ms]
            put(f'proto.ratio.{g}.min', min(r)); put(f'proto.ratio.{g}.max', max(r))
        r = [Q[f'proto.{p}.tdgl'] / Q[f'proto.{p}.emu.mean'] for p in PROTOS]
        put('proto.ratio.tdgl.min', min(r)); put('proto.ratio.tdgl.max', max(r))
        for p, tag in (('hyst_L128', 'p200'), ('hystslow_L128', 'p400')):
            M = s[p]['cycles']['methods']
            r = [M[m]['rel_A_m'] for m in EMU]
            for i, m in enumerate(EMU, 1):
                put(f'r.{tag}.emu.s{i}', M[m]['rel_A_m'])
            put(f'r.{tag}.emu.min', min(r)); put(f'r.{tag}.emu.max', max(r))
            put(f'r.{tag}.emu.absmin.pct', 100 * min(map(abs, r))); put(f'r.{tag}.emu.absmax.pct', 100 * max(map(abs, r)))
            for c, m in COLS.items():
                put(f'r.{tag}.{c}', M[m]['rel_A_m'])
            put(f'r.{tag}.tdgl', tb[p]['cycles']['methods']['tdgl']['rel_A_m'])
        h = s['hyst_L128']; ht = tb['hyst_L128']
        put('wm2.truth', window_mean(h, 'truth_m2'))
        w = [window_mean(h, f'{m}_m2') for m in EMU]
        put('wm2.emu.min', min(w)); put('wm2.emu.max', max(w))
        put('wm2.fss', window_mean(h, 'fss_t_m2'))
        put('wm2.tdgl', window_mean(ht, 'tdgl_m2'))
        cl = [window_mean(h, f'{m}_m2') for m in ('m3', 'm3c4', 'relax')] + [Q['wm2.tdgl']]
        put('wm2.classical.min', min(cl)); put('wm2.classical.max', max(cl))
        tm = ht['cycles']['methods']['tdgl']
        put('r.p200.tdgl.lo', tm['rel_A_m_ci95'][0]); put('r.p200.tdgl.hi', tm['rel_A_m_ci95'][1])
        pr = ht['cycles']['primary']
        put('tdgl.contrast', -pr['point']); put('tdgl.contrast.lo', -pr['ci95'][1]); put('tdgl.contrast.hi', -pr['ci95'][0])
        pc = J('driven_protocols/contract0/score.json')['primary_result']
        put('proto.c0.contrast', pc['point']); put('proto.c0.contrast.lo', pc['ci95'][0]); put('proto.c0.contrast.hi', pc['ci95'][1])

    def replication():
        for c in (0, 1, 2):
            g = J(f'temperature_gradient/contract{c}/score.json')['geometries']['gentle']['primary']
            u = g['paired_vs_classical']['lea_fair']['emu']
            put(f'rep.grad.c{c}', u['delta']); put(f'rep.grad.c{c}.lo', u['ci95'][0]); put(f'rep.grad.c{c}.hi', u['ci95'][1])
            e = [g['summary'][m]['E_a']['point'] for m in EMU]
            put(f'rep.grad.c{c}.err.min', min(e)); put(f'rep.grad.c{c}.err.max', max(e))
            put(f'rep.grad.c{c}.nseeds', sum(g['paired_vs_classical']['lea_fair'][m]['delta'] > 0 for m in EMU))
            put(f'grad.c{c}.lea', g['summary']['lea_fair']['E_a']['point'])
        e = [Q[f'rep.grad.c{c}.err.{k}'] for c in (0, 1, 2) for k in ('min', 'max')]
        put('grad.emu.min', min(e)); put('grad.emu.max', max(e))
        le = [Q[f'grad.c{c}.lea'] for c in (0, 1, 2)]
        put('grad.lea.min', min(le)); put('grad.lea.max', max(le))
        for name, root in (('nn', 'driven_protocols/contract{c}'), ('j2', 'driven_protocols_j2/contract{c}/protocols')):
            for c in (0, 1, 2):
                s = J(root.format(c=c) + '/score.json')
                pr = s['primary_result']; cy = s['protocols']['hyst_L128']['cycles']; M = cy['methods']
                if 'point' in pr:
                    put(f'rep.{name}.c{c}', pr['point']); put(f'rep.{name}.c{c}.lo', pr['ci95'][0]); put(f'rep.{name}.c{c}.hi', pr['ci95'][1])
                units = pr.get('distribution_over_units', {}).get('units', [])
                put(f'rep.{name}.c{c}.nseeds', sum(1 for u in units if u.get('delta') is not None and u['delta'] < 0))
                r = [abs(M[m]['rel_A_m']) for m in EMU if 'rel_A_m' in M.get(m, {})]
                if r:
                    put(f'rep.{name}.c{c}.err.min', min(r)); put(f'rep.{name}.c{c}.err.max', max(r))
                put(f'rep.{name}.c{c}.fss', M['fss_t']['rel_A_m'] if 'rel_A_m' in M['fss_t'] else np.nan)
                if c == 0:
                    for m in ('m3', 'm3c4', 'relax'):
                        put(f'rep.{name}.c0.{m}', M[m]['rel_A_m'])
        j2r = [Q[f'rep.j2.c{c}.err.{k}'] for c in (0, 1, 2) for k in ('min', 'max')]
        put('rep.j2.err.min', min(j2r)); put('rep.j2.err.max', max(j2r))
        allr = [Q[k] for k in list(Q) if k.startswith(('rep.nn.', 'rep.j2.c')) and k.endswith(('.err.min', '.err.max'))]
        put('rep.periodic.absr.min.pct', 100 * min(allr)); put('rep.periodic.absr.max.pct', 100 * max(allr))
        put('rep.nn.c2.err.mean.pct', 100 * st.mean([Q['rep.nn.c2.err.min'], Q['rep.nn.c2.err.max']]))
        put('rep.periodic.absr.min', min(allr)); put('rep.periodic.absr.max', max(allr))
        cy = J('driven_protocols/contract2/score.json')['protocols']['hyst_L128']['cycles']
        bad = [m for m in EMU if not (cy['methods'][m].get('stationary_test') or {}).get('passed', True)]
        put('rep.nn.c2.nonstationary', len(bad))
        if bad:
            ci = None
            for m in bad:
                pass
            put('rep.nn.c2.nonstationary.n', len(bad))

    def matched_table():
        sc = [J(f'matched_comparison/contract{c}/score.json') for c in (0, 1, 2)]
        cols = [('E_m2_L64', 'equilibrium'), ('E_U4_L64', 'equilibrium'), ('E_m2_L128', 'equilibrium'),
                ('E_U4_L128', 'equilibrium'), ('Eq_L64', 'quench'), ('Eq_L128', 'quench')]
        for m in ('emu_s1', 'emu_s2', 'emu_s3', 'gpfss', 'm3', 'm3c4', 'm4'):
            for col, part in cols:
                x = [d[part]['summary'].get(m, {}).get(col, {}).get('point') for d in sc]
                if any(v is None for v in x):
                    continue
                put(f'h2h.{m}.{col}.mean', st.mean(x)); put(f'h2h.{m}.{col}.sd', st.stdev(x))
            n = [d['equilibrium']['summary'].get(m, {}).get('n_cells_L128', {}).get('point') for d in sc]
            if all(v is not None for v in n):
                put(f'h2h.{m}.cells128', st.mean(n))
            f = [d['equilibrium']['summary'].get(m, {}).get(k, {}).get('point') for d in sc for k in ('n_fail_L64', 'n_fail_L128')]
            if all(v is not None for v in f):
                put(f'h2h.{m}.fail', sum(f))
        n64 = [d['equilibrium']['summary'][m]['n_cells_L64']['point'] for d in sc for m in ('emu_s1', 'emu_s2', 'emu_s3', 'm3', 'm3c4')]
        put('h2h.cells64.min', min(n64)); put('h2h.cells64.max', max(n64))
        g64 = [d['equilibrium']['summary']['gpfss']['n_cells_L64']['point'] for d in sc]
        put('h2h.gp.cells64.min', min(g64)); put('h2h.gp.cells64.max', max(g64))
        for k in ('E_m2_L128', 'E_U4_L128'):
            e = [Q[f'h2h.emu_s{i}.{k}.mean'] for i in (1, 2, 3)]
            put(f'h2h.emu.{k}.min', min(e)); put(f'h2h.emu.{k}.max', max(e))
        for L in (64, 128):
            e = [Q[f'h2h.emu_s{i}.Eq_L{L}.mean'] for i in (1, 2, 3)]
            put(f'h2h.emu.Eq_L{L}.min', min(e)); put(f'h2h.emu.Eq_L{L}.max', max(e))
        k = [Q[f'h2h.{m}.Eq_L128.mean'] for m in ('m3', 'm3c4')]
        put('h2h.kern.Eq_L128.min', min(k)); put('h2h.kern.Eq_L128.max', max(k))
        for col in ('E_m2_L128', 'E_U4_L128', 'E_m2_L64', 'E_U4_L64'):
            d = [-x['equilibrium']['pair_contrasts'][f'emu_s{s}__vs__gpfss'][col]['delta'] for x in sc for s in (1, 2, 3)]
            put(f'h2h.pair.{col}.mean', st.mean(d)); put(f'h2h.pair.{col}.sd', st.stdev(d))
            put(f'h2h.pair.{col}.min', min(d)); put(f'h2h.pair.{col}.max', max(d))
            put(f'h2h.pair.{col}.npos', sum(v > 0 for v in d))
        for c in (0, 1, 2):
            put(f'h2h.gp.common.c{c}', sc[c]['equilibrium']['pair_contrasts']['emu_s1__vs__gpfss']['E_m2_L128']['comparator_err'])

    def dynamics():
        r = J('dynamic_exponents/main/results_main.json')
        put('dz.tau', r['E1']['dz_mean']['point'])
        put('dz.tau.lo', r['E1']['dz_mean']['ci_conditional_on_seeds'][0]); put('dz.tau.hi', r['E1']['dz_mean']['ci_conditional_on_seeds'][1])
        e2 = r['E2']['L128_16-256']['dz_mean']
        put('dz.q', e2['point'])
        ci = e2.get('ci_conditional_on_seeds') or e2.get('ci')
        put('dz.q.lo', ci[0]); put('dz.q.hi', ci[1])
        d = r['D_I5H1']
        put('dz.main.tau', d['E1']['dz_mean']['point']); put('dz.main.q', d['E2']['L128_16-256']['dz_mean']['point'])

    def zoo():
        a = J('diag_model_zoo/primary/results_NN.json')['spearman']; b = J('diag_model_zoo/heldout/results_NN.json')['spearman']
        pb = J('diag_model_zoo/heldout/pooled_NN.json')['pooled']['spearman']; j = J('diag_model_zoo/primary/results_J050.json')['spearman']
        for k, d in (('primary', a), ('heldout', b), ('pooled', pb), ('j050', j)):
            put(f'zoo.{k}.S2', d['S2']); put(f'zoo.{k}.S1', d['S1'])
        s2 = [a['S2'], b['S2'], j['S2']]
        put('zoo.S2.min', min(s2)); put('zoo.S2.max', max(s2)); put('zoo.S1.max', max(a['S1'], b['S1'], j['S1']))
        z = J('diag_model_zoo/recalibration/results_NN.json')['zoos']['a3']
        put('zoo.recal.rhoB', z['rho_B']); put('zoo.recal.rhoB.lo', z['rho_B_ci'][0]); put('zoo.recal.rhoB.hi', z['rho_B_ci'][1])
        sb = z['secondary_E128_B']
        put('zoo.recal.prime', sb['rho_prime_S2A_E128B']); put('zoo.recal.prime.lo', sb['rho_prime_ci'][0])
        put('zoo.recal.prime.hi', sb['rho_prime_ci'][1]); put('zoo.recal.retest', sb['test_retest_E128'])

    def pilots():
        b = J('pilot_output_structure/boot_summary.json')
        put('pilot.F3.D32', b['F3_s1']['D32_U4']); put('pilot.C4r5.D32', b['C4r5_s1']['D32_U4'])
        s = J('pilot_large_size/summary2b.json')
        for i in (1, 2, 3):
            put(f'pilot.L128.Tc.s{i}.pct', 100 * s[f'C4r5_s{i}_L128']['Tc_rel_m2'])

    def compute_cost():
        c = J('cost/compute_comparison_r2.json')['ratio_ranges_by_condition']['C4r5']['B192_B960']
        put('compute.ratio.min', c[0]); put('compute.ratio.max', c[1])

    def headline_extract():
        from verify import extracts as X
        run, key = X.HEADLINE_RUN, 'hyst_L128'
        wt = X.window_mean_m2(run, key, 'truth', level=1)
        put('xt.wm2.truth', wt)
        w = [X.window_mean_m2(run, key, m, level=1) for m in EMU]
        put('xt.wm2.emu.min', min(w)); put('xt.wm2.emu.max', max(w))
        mp = [X.window_mean_m2('learned_backbones/protocols', key, f'mpnn_s{i}', level=1) for i in (1, 2, 3)]
        put('xt.wm2.emu_mpnn.min', min(w + mp)); put('xt.wm2.emu_mpnn.max', max(w + mp))
        reps, prim, sc, cfg = X.headline_values(level=1)
        for k, tag in (('hyst_L128', 'p200'), ('hystslow_L128', 'p400')):
            if k not in reps:
                continue
            M = reps[k]['methods']
            for i, m in enumerate(EMU, 1):
                put(f'xt.r.{tag}.emu.s{i}', M[m]['rel_A_m'])
            r = [abs(M[m]['rel_A_m']) for m in EMU]
            put(f'xt.r.{tag}.emu.absmin.pct', 100 * min(r)); put(f'xt.r.{tag}.emu.absmax.pct', 100 * max(r))
            for c, m in COLS.items():
                put(f'xt.r.{tag}.{c}', M[m]['rel_A_m'])
        pp = prim.get('hyst_L128', {}).get('primary')
        if pp:
            put('xt.contrast', pp['point']); put('xt.contrast.lo', pp['ci95'][0]); put('xt.contrast.hi', pp['ci95'][1])
            units = prim['hyst_L128'].get('units') or {}
            put('xt.contrast.nseeds', sum(1 for u in units.values() if u and u['point'] < 0))

    def small_system():
        from verify import extracts as X
        run, key = X.HEADLINE_RUN, 'hyst_L128'
        wt = X.window_mean_m2(run, key, 'truth', level=2); w24 = X.window_mean_m2(run, key, 'small_L24', level=2)
        put('xt2.wm2.L24', w24); put('xt2.supp', w24 / wt)

    def contract2_phase():
        from verify import extracts as X
        idx = X.Index(2)
        if 'driven_protocols/contract2' not in idx.rng:
            raise Missing('extracts of driven_protocols/contract2')
        rep = X.replay_run(idx, 'driven_protocols/contract2')['hyst_L128']
        bad = [r for m, r in rep['methods'].items() if m in EMU and r['stationary'] is False]
        put('xt2.c2.phase.hi', max(r['test']['ci']['phase_change_m'][1] for r in bad))

    blocks = [protocols_table, replication, matched_table, dynamics, zoo, pilots, compute_cost, headline_extract]
    if level >= 2:
        blocks += [small_system, contract2_phase]
    for f in blocks:
        try:
            f()
        except Missing:
            pass
        except Exception as ex:
            print(f'  typed route block {f.__name__}: {type(ex).__name__}: {ex}', file=sys.stderr)
    return Q


def values(level=1):
    return {f'typed.{k}': dict(v=v) for k, v in _sections(level).items()}
