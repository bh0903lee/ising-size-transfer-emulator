"""Numbers added for the v2 revision (2026-12-17; judgement audit/paper_v2_revision_20261217/JUDGEMENT.md,
"new key proposals" of H3-7, the J2 = 0.5 Tc row and H5-6). CPU only, read only: nothing is simulated or written. Every input
is pinned by sha256. (cs.drive.fss.ndatasets of the same judgement is computed in claim_scope.py, next to the FSS range.)

  h2h.q.L128.nt              recorded times of the L = 128 critical quench (head-to-head, NN datasets 1-3)
  h2h.q.L128.emu.nbelow.min  min over the nine NN units (3 datasets x 3 model seeds) of the number of recorded quench
                             times at which the emulator's <m^2>(t) is below the reference's (emu / ref < 1)
      studies/headtohead/MAIN_OUT/s{0,1,2}/truth/quench_L128.npz and pred/emu_s{1,2,3}_quench_L128.npz; the curves are
      read as in paper/figures/fig20_h2h_curves.q_npz (chain mean of m^2, float64) and fig_m6_control.curves (time axes
      of model and reference asserted equal).
  sys.j2.tc, sys.j2.tc.sd    Tc* of J2 = 0.5 used for the drive (and the training grid/quench) and the statistical SD of
                             the (16,24) Binder-cumulant crossing: TC_J050 and TC_ROW of studies/protocol_j2/make_configs.py,
                             string-matched against shared/tc/out_tc/RESULTS.md (as make_configs.tc_source does) and against
                             the tc_source block written into the frozen J2 = 0.5 configs.
  bb.par.j2.emu              parameters of the J2 = 0.5 emulator: n_params / n_params_rel_c4r5 of the nine J2 MPNN manifests;
                             the nine J2 emulator manifests are asserted to be variant C4r5 and bound to their network files
                             (net_sha256). A one-off CPU count of the nine network state dicts gave 46,085 each (docs/146).
  e3.m2r.ar1.min, .max       window-mean m^2 / reference of the natively trained one-stage structures AR1-RF5 and AR1-RF9
                             (six model seeds, periods 200, 400, 1600, L = 128) in the same run as independent colour
                             resampling (studies/colour_resample/OUT/score.json, roles emu_s8xx / emu_s9xx as in
                             e3_colour_resample.py); added 2026-12-17 (audit/manuscript_review_20261217 B-17) so that
                             "comparable to the one-stage models" is asserted against the one-stage models only.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = ROOT / 'studies'
H2H = N / 'headtohead' / 'MAIN_OUT'
PJ = N / 'protocol_j2'
RES = ROOT / 'shared/tc' / 'out_tc' / 'RESULTS.md'
PIN = {   # sha256 of every input (2026-12-17)
    H2H / 's0/truth/quench_L128.npz': '2e5446649741910e33134c905a7ea44d058eda2746dd9c5286d78acbd6941961',
    H2H / 's1/truth/quench_L128.npz': 'd3a1421164857e88e9f64336ede3768c57998aeaaf335ef8eff41fc2a19e5100',
    H2H / 's2/truth/quench_L128.npz': 'dc63a05049920ee948536ea5d57933734f0ecfbffd06d911a6babd44c9c3df45',
    H2H / 's0/pred/emu_s1_quench_L128.npz': 'ef3ca2e89507056b7c285a3654f8fd756d77736fe6621e15c2e1a40d5ad420b0',
    H2H / 's0/pred/emu_s2_quench_L128.npz': '778e79f078b7f304427ee5bf478237c1a108c256552b48bc53901e03a6691d01',
    H2H / 's0/pred/emu_s3_quench_L128.npz': 'af15091804581568af210a725e5a501a92c20ddeb35f094d5d28d8ccfefd788c',
    H2H / 's1/pred/emu_s1_quench_L128.npz': 'f9036dc2b356f2644ee50f7a6a6a74e1284e846846a0d2cabcbdb9db945aa0fb',
    H2H / 's1/pred/emu_s2_quench_L128.npz': 'c05a0a5f24f3d633b8e5c70cc039cd95004fe40cc071274f284238b7176710ac',
    H2H / 's1/pred/emu_s3_quench_L128.npz': 'bb80bf2f2a2c27ee17448a654c7bcff0ac72ff7a1f527962c5877b9cab562c9f',
    H2H / 's2/pred/emu_s1_quench_L128.npz': '9b66747189d9d86e5c1dc0751404d312eae1dd432b55bbc1731eefbd0da55bf9',
    H2H / 's2/pred/emu_s2_quench_L128.npz': 'bc7630aef84125a44a3678917b389a7f1db84ae257355e11d938cca6d6537eb0',
    H2H / 's2/pred/emu_s3_quench_L128.npz': 'ccabc4f052ce793f528fc5446ee1bbe219e3143d147ad934b4df353bf4965cc9',
    PJ / 'make_configs.py': '6c73ff45b7d8a4ceb555b50a7fa6d184d319669951bc0c57a8d46d606f426767',
    RES: 'f36fd8a69ba0c7fdf29d0b633c71791c4bdc116cdd6c7f511bb625eb89a50464',
    PJ / 'cfg_i9_J050_s0.json': '2286b1d04a439931f185364bbd6e5f86eb1d372b130a879937adf64ec3103963',
    PJ / 'cfg_i9_J050_s1.json': '612f3c191302c0f8236c5cacf7433436b3788733b10adbb15f6438c2b132cdab',
    PJ / 'cfg_i9_J050_s2.json': 'b557b856a2aec70d33a1c38972cd48b9d884dc9ffb36e50bd7dc0fd01d1e5c01',
    PJ / 'cfg_contract_J050.json': '2136173fe4be03ef2148d36837d95600148d7700512c7ecb3cfb84ee06e7e8b3',
    PJ / 'C_OUT/s0/pred/net_emu_s1.manifest.json': 'e21b0b889bcb69a976b860da9702aff5adb73c16ee9f14bd1bd36b16c31e4c6c',
    PJ / 'C_OUT/s0/pred/net_emu_s2.manifest.json': '7ae7625c01cf7ba8fc8fea0d707ee1b079c3c9c2d14f76afa55022a54a9220cd',
    PJ / 'C_OUT/s0/pred/net_emu_s3.manifest.json': '1151f729caf0a63ffad5236836a52f842fc119a66511b1f7be3694d1207e71e7',
    PJ / 'C_OUT/s1/pred/net_emu_s1.manifest.json': '965bf84263c326f7b1f732f8d0e8cbed47ef8b422a62a9054fd7c8365778cfb3',
    PJ / 'C_OUT/s1/pred/net_emu_s2.manifest.json': 'd49f62e8988a8cdb61ebbb15236dbca04f32da85dc182a1b78ee81540b1b48c1',
    PJ / 'C_OUT/s1/pred/net_emu_s3.manifest.json': '072e3b97117ed96f3889739218a89abd989c590d3204aaf0b43433beb19ccbc0',
    PJ / 'C_OUT/s2/pred/net_emu_s1.manifest.json': 'b30016e1964ade2989f9f05b40bb03901ed9b15a782ec199083827eaa6e709fb',
    PJ / 'C_OUT/s2/pred/net_emu_s2.manifest.json': '15068256c830456e869d6e4ce36f3cd06ea502644c04eb7788f3d365894531f2',
    PJ / 'C_OUT/s2/pred/net_emu_s3.manifest.json': 'fe38e2a5f406ad50a5f1b215a1184169a51f5c129819dc525e56774ce7c06c5f',
    N / 'backbone_j2_potts/OUT_j2_s0/s0/pred/net_j0mpnn_s1.manifest.json': '9c6b95103167c02a5222af8a6b99b40de98a2205894f6720b5c2f56e3a892300',
    N / 'backbone_j2_potts/OUT_j2_s0/s0/pred/net_j0mpnn_s2.manifest.json': 'cab672e3356792c1613462756ba7defbd5406ae88ecc3587a0e721c59b8948b2',
    N / 'backbone_j2_potts/OUT_j2_s0/s0/pred/net_j0mpnn_s3.manifest.json': '7ba306db3848cf656aaff3924dbcf636c9c5b63d40832453b47afd8f22aa42ab',
    N / 'backbone_j2_potts/OUT_j2_s1/s1/pred/net_j1mpnn_s1.manifest.json': 'efe5f5bd8da0e2d595a7be012fb273a792e6c09d72d4f762b0ebbe7061d2dd11',
    N / 'backbone_j2_potts/OUT_j2_s1/s1/pred/net_j1mpnn_s2.manifest.json': '57f904e7f36401f308836472809a8f92c9ffdc74d6e41b75d6964fbaeafed38e',
    N / 'backbone_j2_potts/OUT_j2_s1/s1/pred/net_j1mpnn_s3.manifest.json': 'f6fafda47f625aa7e1fe544188ecf0d5c90ab2f31d6a79ac40ce4ae8f0841f8a',
    N / 'backbone_j2_potts/OUT_j2_s2/s2/pred/net_j2mpnn_s1.manifest.json': '9c04bf6f29638654a3245b14522c4bd49404e638d63608aea3c8a3f2587a9b1c',
    N / 'backbone_j2_potts/OUT_j2_s2/s2/pred/net_j2mpnn_s2.manifest.json': 'adf1f508b0ab66af5f2103bd9444199c3365c4de20b9b3254b8bb481ee6f88eb',
    N / 'backbone_j2_potts/OUT_j2_s2/s2/pred/net_j2mpnn_s3.manifest.json': '5e2cdfe7044948319824f207ab529ada572b4afef4bfe1fb658c9126d42e7f79',
    N / 'colour_resample/OUT/score.json': '2a6c0964b49e3e49db3faed2d6ea3f17833f2be5e42eb9a31e10abf752b7c746',
}
CONTRACTS = (0, 1, 2)
SEEDS = (1, 2, 3)


def raw(p):
    b = p.read_bytes()
    assert hashlib.sha256(b).hexdigest() == PIN[p], f'{p.relative_to(ROOT)} changed (pinned sha256 {PIN[p][:12]}...)'
    return b


def js(p):
    return json.loads(raw(p))


def q_npz(p):
    """(t, chain-mean m^2) of a quench npz, as fig20_h2h_curves.q_npz."""
    raw(p)
    z = np.load(p)
    return np.asarray(z['t']), (z['m'].astype(float) ** 2).mean(1)


def values():
    V = {}

    def put(k, v, fmt, src):
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)

    # ---- L = 128 quench: recorded times at which the emulator's <m^2>(t) lies below the reference
    nt, nbelow, ratios = set(), [], []
    for c in CONTRACTS:
        tr, ref = q_npz(H2H / f's{c}/truth/quench_L128.npz')
        assert np.all(ref > 0)
        for s in SEEDS:
            te, emu = q_npz(H2H / f's{c}/pred/emu_s{s}_quench_L128.npz')
            assert np.array_equal(te, tr) and emu.shape == ref.shape
            r = emu / ref
            nt.add(len(r)); nbelow.append(int((r < 1).sum())); ratios.extend(r.tolist())
    assert len(nt) == 1 and len(nbelow) == 9
    (n_t,) = nt
    assert n_t == 23 and min(nbelow) == 21 and max(nbelow) == 23   # judgement H3-7: 21-23 of 23 in every unit
    assert 0.74 < min(ratios) < 0.75 and 1.02 < max(ratios) < 1.03   # ratio range 0.75-1.03 (judgement)
    src = 'studies/headtohead/MAIN_OUT/s{0,1,2}: pred/emu_s{1,2,3}_quench_L128.npz vs truth/quench_L128.npz, chain-mean m^2'
    put('h2h.q.L128.nt', n_t, 'd', f'{src}: recorded quench times (t array length, equal for model and reference)')
    put('h2h.q.L128.emu.nbelow.min', min(nbelow), 'd',
        f'{src}: min over the nine NN units of the number of recorded times with emu/ref < 1')

    # ---- J2 = 0.5: Tc* and the SD of the (16,24) crossing
    mc = raw(PJ / 'make_configs.py').decode()
    tc = float(re.search(r'^TC_J050 = ([0-9.]+)\s', mc, re.M).group(1))
    row = re.search(r"^TC_ROW = '([^']+)'", mc, re.M).group(1)
    cols = [x.strip() for x in row.strip('|').split('|')]
    assert cols[0] == 'J050' and float(cols[3]) == tc   # columns: target, Tref, (8,16), (16,24), sd(16,24)
    sd = float(cols[4])
    assert row in raw(RES).decode().splitlines()          # the row of shared/tc/out_tc/RESULTS.md (make_configs.tc_source)
    for f in ('cfg_i9_J050_s0.json', 'cfg_i9_J050_s1.json', 'cfg_i9_J050_s2.json', 'cfg_contract_J050.json'):
        t = js(PJ / f)['tc_source']
        assert t['value'] == tc and t['sd_16_24'] == sd and t['row'] == row and t['file_sha256'] == PIN[RES], f
    assert tc == 3.80766 and sd == 0.00063
    put('sys.j2.tc', tc, '.4f', 'studies/protocol_j2/make_configs.py TC_J050 (J050 (16,24) Binder crossing) = '
        'shared/tc/out_tc/RESULTS.md J050 row; tc_source of cfg_i9_J050_s{0,1,2}.json and cfg_contract_J050.json')
    put('sys.j2.tc.sd', sd, '.4f', 'studies/protocol_j2/make_configs.py TC_ROW sd(16,24) column = RESULTS.md J050 row; '
        'statistical SD of the (16,24) crossing only')

    # ---- J2 = 0.5: literature critical coupling (Bloete, Compagner & Hoogland, Physica A 141, 375 (1987), Table II:
    #      K = 0.262808, L = 0.131404 = K/2 on the ferromagnetic critical line, series result of Oitmaa as tabulated there)
    kc_lit = 0.262808
    assert abs(0.131404 / kc_lit - 0.5) < 1e-6
    tc_lit = 1.0 / kc_lit
    dpct = 100.0 * (tc / tc_lit - 1.0)
    assert abs(tc_lit - 3.80506) < 1e-4 and 0.05 < dpct < 0.08
    put('sys.j2.tc.lit', tc_lit, '.4f', 'Bloete, Compagner & Hoogland 1987, Table II: 1/K_c with K_c = 0.262808 at L/K = 0.5')
    put('sys.j2.tc.litdiff.pct', dpct, '.2f', '100*(sys.j2.tc / sys.j2.tc.lit - 1)')

    # ---- J2 = 0.5 emulator parameter count
    for k in range(3):
        for j in SEEDS:
            p = PJ / f'C_OUT/s{k}/pred/net_emu_s{j}.manifest.json'
            d = js(p)
            assert d['variant'] == 'C4r5' and d['contract_J2'] == 0.5 and d['seed'] == j, p
            assert hashlib.sha256(p.with_name(f'net_emu_s{j}.pt').read_bytes()).hexdigest() == d['net_sha256'], p
    npar = set()
    for k in range(3):
        for j in SEEDS:
            d = js(N / f'backbone_j2_potts/OUT_j2_s{k}/s{k}/pred/net_j{k}mpnn_s{j}.manifest.json')
            e = d['n_params'] / d['n_params_rel_c4r5']
            assert abs(e - round(e)) < 1e-6
            npar.add(round(e))
    assert npar == {46085}, npar
    put('bb.par.j2.emu', npar.pop(), ',d', 'studies/backbone_j2_potts/OUT_j2_s{0,1,2}/s*/pred/net_j*mpnn_s*.manifest.json '
        'n_params / n_params_rel_c4r5 (J2 = 0.5); protocol_j2/C_OUT/s*/pred/net_emu_s*.manifest.json variant C4r5')

    # ---- one-stage structures in the colour-resampling run (codes as e3_colour_resample.ARMS: AR1-RF5 = 8, AR1-RF9 = 9)
    S = js(N / 'colour_resample/OUT/score.json')
    rr = []
    for P in (200, 400, 1600):
        ref = S['P'][str(P)]['truth']['128']['m2w']['point']
        for code in (8, 9):
            for s in range(1, 7):
                rr.append(S['P'][str(P)]['models'][f'emu_s{100 * code + s}_L128']['m2w']['point'] / ref)
    assert len(rr) == 36 and 8.5 < min(rr) and max(rr) < 26   # ordered branch, as e3.m2r.fail (8.92-25.65)
    src = ('studies/colour_resample/OUT/score.json P.{200,400,1600}: models.emu_s{801-806,901-906}_L128.m2w.point / '
           'truth.128.m2w.point (AR1-RF5, AR1-RF9, six model seeds)')
    put('e3.m2r.ar1.min', min(rr), '.2f', f'{src}, min over P and seeds')
    put('e3.m2r.ar1.max', max(rr), '.2f', 'same, max')
    return V
