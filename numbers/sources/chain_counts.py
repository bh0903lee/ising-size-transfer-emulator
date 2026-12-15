"""Chain counts per study for the column "Chains" of supplementary tab:locks (S3_protocol.tex).

A count is the number of independent chains of one run (one temperature, protocol or period, and size). Every value is
read from the configuration that the run used (cfg_effective.json of the output directory where the runner wrote one,
else the frozen cfg) and asserted; where the runner writes per-job records (done records, prediction and reference
sidecars, raw metadata) the chains of the reference jobs and of every rollout are asserted equal to it as well.
The runners take one config entry for both reference and rollouts (headtohead/h2h.py tg['chains'] for eq_curve('emu')
and eq_curve('truth'); protocol/proto.py ev['chains']; driven_xi/dxi.py cfg['chains'] for stage truth, small and emu;
inhomog/inh.py ev['chains']; factorial/run.py ec['chains']; potts/potts_eq.py tg['chains']).

Exceptions found (not in the table numbers):
  * phi6 extension (protocol_baseline3_preproduction_r6, compare24): phi6 model and emulator rolled out at L = 24 with
    eval_chains = 96 against the L = 24 small-system runs of the drive (protocol/MAIN_OUT, tierB 1320 chains):
    keys chains.phi6.pred / chains.phi6.ref.
  * period scan (driven_xi/OUT): the emulator run at L = 256 (emu_big, P = 1600-6400, seed 1) has 660 chains against
    1320 reference chains; the reported L = 256 period-scan values come from driven_xi_long (1320 both).
Small-system checks inside a study (selection rollouts, 48 chains per temperature; drive_structure 'hires', 480;
tau_rf 'dyn', 96 / 768 = the training chains) are not counted here.
"""
import glob
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = 'studies'


def js(p):
    return json.loads((ROOT / p).read_text())


def done_chains(d):
    """chains of every done record (pending attempts excluded) of an output directory that carries the field."""
    out = {}
    for f in sorted(glob.glob(str(ROOT / d / 'done' / '*.json'))):
        if '.pending.' in f:
            continue
        r = json.loads(Path(f).read_text())
        if 'chains' in r:
            out[Path(f).stem] = r['chains']
    return out


def dxi_family(dirs, expect, allow=(), own_ref=True):
    """driven runner (dxi.py and its copies): cfg chains for reference, small-system and emulator jobs; emu_big and mpnn
    blocks (if they hold seeds) and every done record equal to it; allow = done-record stems excepted (asserted);
    own_ref = the directory generates its own reference (truth done records present)."""
    for d in dirs:
        c = js(f'{d}/cfg_effective.json')
        assert c['chains'] == expect, (d, c['chains'])
        eb = c.get('emu_big')
        if eb and eb.get('seeds') and not allow:
            assert eb['chains'] == expect, (d, eb)
        if c.get('mpnn'):
            assert c['mpnn']['chains'] == expect, d
        dc = done_chains(d)
        assert dc and any(k.startswith('truth') for k in dc) == own_ref, d
        bad = {k: v for k, v in dc.items() if v != expect}
        assert set(bad) == set(allow), (d, bad)
    return expect


def values():
    V = {}

    def put(k, v, src):
        V[f'chains.{k}'] = dict(v=int(v), fmt=',d', src=src)

    # ---- temperature protocols (three NN datasets): eval = reference and every rollout at L = 128; tierB = L = 8-24 runs
    P = [f'{N}/protocol/MAIN_OUT', f'{N}/protocol/REP_OUT_s1', f'{N}/protocol/REP_OUT_s2']
    for d in P:
        c = js(f'{d}/cfg_effective.json'); assert c['eval']['chains'] == c['tierB']['chains'] == 1320, d
    put('tp', 1320, 'studies/protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}/cfg_effective.json eval.chains (= tierB.chains)')
    put('closure', js(f'{P[0]}/cfg_effective.json')['tierB']['chains'],
        'studies/protocol/MAIN_OUT/cfg_effective.json tierB.chains (L = 8, 16, 24 runs of the drive the closure is fitted to)')
    # ---- temperature gradient (three NN datasets)
    for d in ('MAIN_OUT', 'REP_OUT_s1', 'REP_OUT_s2'):
        c = js(f'{N}/inhomog/{d}/cfg_effective.json')['eval']; assert c['chains'] == c['hom_chains'] == 192, d
    put('grad', 192, 'studies/inhomog/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}/cfg_effective.json eval.chains (= eval.hom_chains)')
    # ---- J2 = 0.5 transfer (three datasets)
    for s in range(3):
        c = js(f'{N}/protocol_j2/I9_OUT_s{s}/cfg_effective.json'); assert c['eval']['chains'] == c['tierB']['chains'] == 1980, s
    put('j2', 1980, 'studies/protocol_j2/I9_OUT_s{0,1,2}/cfg_effective.json eval.chains (= tierB.chains)')
    # ---- Potts: equilibrium (per temperature, L = 64, 128) and periodic drive
    ce = js(f'{N}/potts/MAIN_OUT_eq/cfg_effective.json'); assert ce['targets']['chains'] == 96 and 'quench' not in ce['targets']
    put('potts.eq', 96, 'studies/potts/MAIN_OUT_eq/cfg_effective.json targets.chains (per temperature)')
    cp = js(f'{N}/potts/MAIN_OUT_proto/cfg_effective.json'); assert cp['eval']['chains'] == cp['tierB']['chains'] == 1320
    put('potts.drive', 1320, 'studies/potts/MAIN_OUT_proto/cfg_effective.json eval.chains (= tierB.chains)')
    # ---- TDGL (L = 128 against the temperature-protocol reference) and phi6 extension (L = 24 comparison)
    assert js(f'{N}/protocol_baseline2/MAIN_OUT/cfg_effective.json')['eval']['chains'] == V['chains.tp']['v']
    put('tdgl', 1320, 'studies/protocol_baseline2/MAIN_OUT/cfg_effective.json eval.chains (reference: protocol/MAIN_OUT, 1320)')
    R6 = f'{N}/protocol_baseline3_preproduction_r6/runs/s0/compare24'
    c6 = js(f'{R6}/cfg_effective.json'); assert c6['eval_chains'] == 96
    assert js(f'{R6}/comparison.json')['tier_binding']['chains'] == 1320 == V['chains.closure']['v']
    for f in sorted(glob.glob(str(ROOT / R6 / 'emu_s*_L24.npz'))):
        assert np.load(f)['m'].shape[1] == 96, f
    assert np.load(ROOT / f'{N}/protocol/MAIN_OUT/pred/small_hyst_L24.npz')['m'].shape[1] == 1320
    put('phi6.pred', 96, f'{R6}/cfg_effective.json eval_chains (phi6 model and emulator at L = 24; emu_s*_L24.npz m.shape[1] = 96)')
    put('phi6.ref', 1320, f'{R6}/comparison.json tier_binding.chains (L = 24 runs of protocol/MAIN_OUT; small_hyst_L24.npz 1320)')
    # ---- likelihood-fitted Ginzburg-Landau model: prediction and fresh reference sidecars
    S = f'{N}/sgle_baseline'
    ev = js(f'{S}/cfg_main.json')['eval']; assert ev['chains'] == ev['truth_chains'] == 1320
    sc = [js(str(Path(f).relative_to(ROOT)))['chains'] for f in sorted(glob.glob(str(ROOT / S / 'MAIN_OUT' / '*' / '*.npz.json')))]
    assert len(sc) == 6 and set(sc) == {1320}, sc
    put('sgle', 1320, 'studies/sgle_baseline/cfg_main.json eval.chains = eval.truth_chains; MAIN_OUT/{pred,truth}/*.npz.json chains (6 records)')
    # ---- driven runner family (reference and every rollout from one cfg entry; done records asserted)
    put('win', dxi_family([f'{N}/driven_short_long/OUT_c{c}' for c in range(3)], 1320),
        'studies/driven_short_long/OUT_c{0,1,2}/cfg_effective.json chains; done records')
    put('sens', dxi_family(sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / N / 'drive_sensitivity' / 'OUT_*'))), 1320),
        'studies/drive_sensitivity/OUT_{Lscan_16_24,Lscan_32_64,amp015,amp035,mid225,mid229}/cfg_effective.json chains; done records')
    dxi_family([f'{N}/driven_xi/OUT'], 1320, allow=[f'emu_s1_P{p}_L256' for p in (1600, 3200, 6400)])
    assert js(f'{N}/driven_xi/OUT/cfg_effective.json')['emu_big']['chains'] == 660
    dxi_family([f'{N}/driven_xi_long/OUT'], 1320)
    put('scan', 1320, 'studies/driven_xi/OUT and driven_xi_long/OUT cfg_effective.json chains; done records '
        '(driven_xi emu_big L = 256: 660 chains, not reported; L = 256 values from driven_xi_long)')
    put('long12', dxi_family([f'{N}/driven_long_c12/OUT_c{c}' for c in (1, 2)], 1320),
        'studies/driven_long_c12/OUT_c{1,2}/cfg_effective.json chains; done records')
    assert V['chains.scan']['v'] == V['chains.long12']['v'] == V['chains.win']['v']
    put('records', 1320, 'period-scan (driven_xi, driven_xi_long, driven_long_c12) and second-half (driven_short_long) records: '
        'chains.scan = chains.long12 = chains.win')
    put('lk', dxi_family([f'{N}/local_kernel/OUT_dxi'], 1320), 'studies/local_kernel/OUT_dxi/cfg_effective.json chains; done records')
    put('pw', dxi_family([f'{N}/prior_work/OUT_dxi_A'], 1320), 'studies/prior_work/OUT_dxi_A/cfg_effective.json chains; done records')
    put('struct', dxi_family([f'{N}/drive_structure/OUT', f'{N}/drive_structure/OUT_c1', f'{N}/drive_structure/OUT_c2'], 1320),
        'studies/drive_structure/OUT{,_c1,_c2}/cfg_effective.json chains; done records')
    put('colour', dxi_family([f'{N}/colour_resample/OUT'], 1320), 'studies/colour_resample/OUT/cfg_effective.json chains; done records')
    # stage order: no own reference; scored against the dataset-1 reference of drive_structure/OUT (asserted above)
    put('order', dxi_family([f'{N}/stage_order/OUT'], V['chains.struct']['v'], own_ref=False),
        'studies/stage_order/OUT/cfg_effective.json chains; done records; reference = drive_structure/OUT (chains.struct)')
    put('clock', dxi_family([f'{N}/clock_rescale/OUT'], 1320), 'studies/clock_rescale/OUT/cfg_effective.json chains; done records')
    put('spatial', dxi_family([f'{N}/failed_spatial/OUT', f'{N}/spatial_groups/OUT'], 1320),
        'studies/failed_spatial/OUT and spatial_groups/OUT cfg_effective.json chains; done records')
    # coarse time step under the drive: one reference per tau (OUT/tau{1,2,4}), cfg at OUT
    ct = js(f'{N}/tau_rf/OUT/cfg_effective.json'); assert ct['chains'] == 1320 and ct['same_chains_required'] is True
    for t in (1, 2, 4):
        dc = done_chains(f'{N}/tau_rf/OUT/tau{t}'); assert dc and set(dc.values()) == {1320}, t
    put('tau.drive', 1320, 'studies/tau_rf/OUT/cfg_effective.json chains; OUT/tau{1,2,4} done records')
    # factorial models under driving: no cfg_effective; done records carry no chains (score checked in n11_factorial_drive.py)
    assert js(f'{N}/factorial_drive/cfg.json')['chains'] == 1320
    put('fdrive', 1320, 'studies/factorial_drive/cfg.json chains (score records: chains 1320, n11_factorial_drive*.py)')
    # ---- J2 = 0.5 receptive radius / parameter count: prediction sidecars (eval.chains, identity.chains)
    rf = []
    for f in sorted(glob.glob(str(ROOT / N / 'rf_match_j2' / 'OUT_*' / 'i9' / 'pred' / '*.sidecar.json'))):
        r = json.loads(Path(f).read_text()); rf += [r['identity']['chains']] + ([r['eval']['chains']] if 'eval' in r else [])
    assert len(rf) >= 27 and set(rf) == {V['chains.j2']['v']}, (len(rf), set(rf))
    put('rfm', 1980, 'studies/rf_match_j2/OUT_*/i9/pred/*.sidecar.json identity.chains (and eval.chains where written; 27 rollouts) = chains.j2')
    # ---- alternative learned backbones: every rollout has the chains of its dataset's reference (no key; asserted)
    def side(pat):
        s = set()
        for f in glob.glob(str(ROOT / N / pat), recursive=True):
            r = json.loads(Path(f).read_text()); s.add(r['identity']['chains'])
            if 'eval' in r:
                s.add(r['eval']['chains'])
        return s
    assert side('ml_baselines/MAIN_OUT/**/*.sidecar.json') == {192, 1024, 1320}
    assert side('backbone_nn_c12/OUT_nc*/i9/pred/*.sidecar.json') == {1320}
    assert side('backbone_j2_potts/OUT_j2_s*/i9/pred/*.sidecar.json') == {1980}
    assert side('backbone_j2_potts/OUT_potts/pred/*.sidecar.json') == {1320}
    # ---- dynamic-exponent measurement: raw metadata of every reference and emulator run (pilot files excluded)
    M = sorted(glob.glob(str(ROOT / N / 'dynamics_z' / 'raw' / 'dz-*.meta.json')))
    eq = {json.loads(Path(f).read_text())['identity']['chains'] for f in M if '/dz-eq_' in f}
    q = {json.loads(Path(f).read_text())['identity']['chains'] for f in M if '/dz-q_' in f}
    kinds = {json.loads(Path(f).read_text())['identity']['kind'] for f in M}
    assert len(M) == 48 and eq == {192} and q == {6144} and kinds == {'truth', 'emu'}, (len(M), eq, q, kinds)
    put('dynz.eq', 192, 'studies/dynamics_z/raw/dz-eq_*.meta.json identity.chains (reference and emulator, L = 32, 64, 128)')
    put('dynz.q', 6144, 'studies/dynamics_z/raw/dz-q_*.meta.json identity.chains (reference and emulator, L = 32, 64, 128)')
    # ---- coarse time step in equilibrium (L = 32): raw records of the reference and of every emulator
    O = ROOT / N / 'observables' / 'raw'
    eqc = {int(np.load(f)['chains']) for f in sorted(glob.glob(str(O / 'eq_*_L32.npz')))}
    qc = {int(np.load(f)['nq']) for f in sorted(glob.glob(str(O / 'q_*_L32.npz')))}
    assert eqc == {192} and qc == {1024}, (eqc, qc)
    put('tau.eq', 192, 'studies/observables/raw/eq_*_L32.npz chains (reference and emulators; run.py eq_run 192)')
    put('tau.q', 1024, 'studies/observables/raw/q_*_L32.npz nq (quenches per temperature; reference and emulators)')
    # ---- factorial (equilibrium evaluation, per temperature; reference and every model)
    fc = js(f'{N}/factorial/out_full/MANIFEST.json')['config']['eval']['chains']
    assert fc == js(f'{N}/factorial/configs/full.json')['eval']['chains'] == 192
    put('fact', 192, 'studies/factorial/out_full/MANIFEST.json config.eval.chains (= configs/full.json eval.chains)')
    # ---- head-to-head comparison (three NN datasets): equilibrium per temperature and critical quench, L = 64, 128
    for s in range(3):
        tg = js(f'{N}/headtohead/MAIN_OUT/s{s}/cfg_effective.json')['targets']
        assert tg['chains'] == 192 and tg['quench']['chains'] == 1024, s
    put('h2h.eq', 192, 'studies/headtohead/MAIN_OUT/s{0,1,2}/cfg_effective.json targets.chains (per temperature)')
    put('h2h.q', 1024, 'studies/headtohead/MAIN_OUT/s{0,1,2}/cfg_effective.json targets.quench.chains')
    return V
