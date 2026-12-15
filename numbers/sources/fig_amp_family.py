"""Keys for two supplementary figures that have no existing key (prefix afx.):
fig:amplitude (paper/figures/fig_amplitude.py) and fig:family (paper/figures/fig_family.py).

Reads only frozen score outputs (nothing is written):
  studies/driven_short_long/OUT_c0/score.json + studies/driven_addons/out/N12/OUT_c0/eligibility.json
      main drive (A = 0.25, centre 2.27, P = 200, L = 128, NN data set 0; the same run as n15.main.*):
      afx.main.base.E.{min,max}  range of E^log_m2 of the four small-system extrapolations (all four curves eligible)
      afx.main.s<i>.st           model seed i steady-state (1) or finite-window (0) comparison
      afx.main.{absr,E}.{min,max} range of |r| and E^log_m2 over the three model seeds (tab:amplitude main-drive row)
  studies/family/out_main/summary.json (paths and pairing rules as in family.py)
      afx.fam.<arm>.L<L>.med     median over the comparable interpolation family units of the paired contrast
                                 D2ex_U4(GP-FSS version) - D2ex_U4(amortized) (other method minus amortized; positive:
                                 amortized more accurate); arm gpam = fine data, tcam = scan data only, x4am / x16am = ladder
      afx.fam.<sys>.L<L>.<mode>.nh / .nu   valid-and-stationary family units / family units entering a tab:family mean,
                                 only for the cells with nh < nu (asserted to be exactly frames-only J050 and oracle J100 at L = 64)
"""
import json
import statistics as st
from pathlib import Path

import family

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N12S = 'studies/driven_short_long/OUT_c0/score.json'
N12E = 'studies/driven_addons/out/N12/OUT_c0/eligibility.json'
BASES = ('fss_t', 'sa', 'two', 'cross')


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'afx.{k}' not in V, k
        V[f'afx.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ---------------------------------------------------------------- main drive (fig:amplitude reference column)
    p = json.loads((ROOT / N12S).read_text())['P']['200']
    q = json.loads((ROOT / N12E).read_text())['P']['200']
    pr = p['protocol']
    assert (pr['amp'], pr['T_mid'], pr['n_periods'], pr['window_start']) == (0.25, 2.27, 48, 24)
    assert q['reference']['128']['stationary'] and all(q['baselines']['128'][b]['eligible'] for b in BASES)
    B = [p['baselines']['128'][b]['E_m2']['point'] for b in BASES]
    put('main.base.E.min', min(B), '.2f', f'{N12S} P.200 baselines.128: min E^log_m2 of the four extrapolations (all eligible)')
    put('main.base.E.max', max(B), '.2f', 'same, max')
    # ranges over all three model seeds, steady-state and finite-window together (tab:amplitude definition)
    R_ = [abs(p['models'][f'emu_s{s}_L128']['r']['point']) for s in (1, 2, 3)]
    E_ = [p['models'][f'emu_s{s}_L128']['E_m2']['point'] for s in (1, 2, 3)]
    put('main.absr.min', min(R_), '.3f', f'{N12S} P.200 models.emu_s*_L128.r.point: min |r| over the three model seeds')
    put('main.absr.max', max(R_), '.3f', 'same, max')
    put('main.E.min', min(E_), '.3f', f'{N12S} P.200 models.emu_s*_L128.E_m2.point: min over the three model seeds')
    put('main.E.max', max(E_), '.3f', 'same, max')
    for s in (1, 2, 3):
        put(f'main.s{s}.st', int(q['models'][f'emu_s{s}_L128']['eligible']), 'd',
            f'{N12E} P.200 models.emu_s{s}_L128.eligible (1 steady-state, 0 finite-window)')

    # ---------------------------------------------------------------- family model
    d = json.loads((ROOT / family.SUM).read_text())
    systems = json.loads((ROOT / family.O / 'systems.json').read_text())['systems']
    I = [s['name'] for s in systems if s['split'] == 'interp']
    X = [s['name'] for s in systems if s['split'] == 'extrap']
    for arm, key in (('gp_fss', 'gpam'), ('gp_fss_tcscan', 'tcam'), ('gp_fss_x4', 'x4am'), ('gp_fss_x16', 'x16am')):
        for L in (32, 64):
            ok = [x for x in d['pairs'] if x['L'] == L and x['target'] in I and x['b'] == arm
                  and family._parse(x['a'])[0] == family.MODES['am'] and x['status'] == 'ok']
            assert ok
            put(f'fam.{key}.L{L}.med', st.median(-x['delta_D2ex_U4'] for x in ok), 'x1',
                f'{family.SUM} pairs family_amortised vs {arm}, interp, L={L}, ok: median of -delta_D2ex_U4 ({arm} minus amortized)')
    A = d['aggregate']
    low = []
    for t in I + X:
        for L in (32, 64):
            for k, m in family.MODES.items():
                r = A[f'{m}|{t}|{L}']
                if r['n_headline'] < r['n_units']:
                    low.append((t, L, k))
                    put(f'fam.{t.lower()}.L{L}.{k}.nh', r['n_headline'], 'd', f'{family.SUM} aggregate {m}|{t}|{L} n_headline (valid and stationary)')
                    put(f'fam.{t.lower()}.L{L}.{k}.nu', r['n_units'], 'd', f'{family.SUM} aggregate {m}|{t}|{L} n_units')
    assert low == [('J050', 64, 'fo'), ('J100', 64, 'or')], low   # tab:family caption names exactly these two cells
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(k, e['v'], e['fmt'])
