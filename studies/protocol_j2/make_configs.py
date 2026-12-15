"""Builds the N7 (I9 on J2 = 0.5 J1) configs from the FROZEN I5 / I9 configs, changing only what PREREGISTRATION_DRAFT.md
lists. Every temperature of the NN design is multiplied by R = TC_J050 / TC_NN (reduced temperatures T/Tc - 1 preserved);
times, chains, tolerances are unchanged. Tc* = TC_J050 therefore enters the contract TRAINING grid and the training quench
as well as the I9 protocols (Audit N7-01); its source file hash, role and uncertainty are written into every config
('tc_source') and the N7 freeze manifest. The periodic n_periods / window_start / chains come from effective_decision():
the calibration decision, or amendment A1 (AMENDMENT_A1.json, chain levels >= 1980). Re-run is idempotent.
Usage: python make_configs.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent; CN = H.parent
TC_NN = 2.2691853          # exact Onsager value used by the frozen NN designs (I5 Tq/focus, I9 T_mid 2.27)
TC_J050 = 3.80766          # J050 (16,24) Binder crossing, shared/tc/out_tc/RESULTS.md (L <= 24 microscopic data only)
R = TC_J050 / TC_NN
TC_SOURCE = CN.parent / 'shared/tc' / 'out_tc' / 'RESULTS.md'
TC_ROW = '| J050 | 3.80738 | 3.80651 | 3.80766 | 0.00063 | — |'   # columns: Tref, (8,16), (16,24), sd(16,24)


def tc_source():
    """Provenance and role of Tc* (Audit N7-01). Refuses if the source table no longer contains the value used here."""
    import hashlib
    txt = TC_SOURCE.read_text()
    if TC_ROW not in txt:
        raise RuntimeError(f'{TC_SOURCE}: J050 row {TC_ROW!r} not found; Tc* provenance broken')
    return dict(value=TC_J050, sd_16_24=0.00063, crossing_8_16=3.80651, Tref=3.80738,
                file='shared/tc/out_tc/RESULTS.md (relative to the P3 workspace root)', file_sha256=hashlib.sha256(TC_SOURCE.read_bytes()).hexdigest(), row=TC_ROW,
                estimator='J050 (16,24) Binder-cumulant crossing of a separate source calibration (microscopic J050 truth, L = 8, 16, 24 only)',
                role='used IN COMMON for the task design: (i) contract training grid T_wide (x R), (ii) contract training quench Tq = Tc* '
                     '(every learned baseline trains on it, train_on_quench = true), (iii) the I5-style target settings of the contract '
                     'config (not run for N7), (iv) every I9 protocol temperature (x R). Not a model input beyond these data/schedules.',
                information_per_baseline='learned (emu_s1-3, m3, m3c4): Tc* only through the contract training grid and quench data; '
                     'relax: the contract GP-FSS Tc (frozen code), not Tc*; fss_t: small-system micro runs of the same Tc*-based schedule; '
                     'the temperature schedule is identical for all methods.',
                uncertainty='0.00063 is the statistical sd of the (16,24) crossing only. The finite-size shift is not included: (8,16) vs '
                     '(16,24) differ by 0.00115, and the same estimator on NN is -0.067 % from the exact Onsager value (about -0.0026 at '
                     'the J050 scale if it transferred). Tc* is NOT the exact infinite-volume Tc; the sd is not an uncertainty of an '
                     'independent system.')
SEEDS = (0, 1, 2)
sc = lambda x: round(float(x) * R, 6)


def contract_cfg():
    c = json.loads((CN / 'headtohead' / 'cfg_main.json').read_text())
    c.pop('frozen', None); c['target_name'] = 'J050'
    c['lock_note'] = 'N7 J050 contract + (b) rollout_val selection only (PREREGISTRATION_DRAFT.md); I5 target stages (kernels/lock/truth/score) are NOT run'
    k = c['contract']; k['J2'] = 0.5; k['T_wide'] = [sc(t) for t in k['T_wide']]; k['quench']['Tq'] = round(TC_J050, 6)
    t = c['targets']; t['Ts'] = [sc(x) for x in t['Ts']]; t['focus_T'] = round(TC_J050, 6); t['quench']['Tq'] = round(TC_J050, 6)
    c['n7_note'] = (f'temperatures = frozen I5 NN values x R = {TC_J050}/{TC_NN} = {R:.6f}; contract recipe (sizes, chains, burn, '
                    'frames, fine_rel, pilot L16 U4 0.61, quench chains/t_max), methods, selection grids/budgets and rollout_val rule unchanged')
    c['selection_decision'] = 'user decision 2026-10-15 (b) rollout_val for every learned baseline, unchanged from the frozen I5 config'
    c['tc_source'] = tc_source()
    return c


def i9_cfg(k, periodic=None):
    c = json.loads((CN / 'protocol' / 'cfg_main.json').read_text())
    s = json.dumps(c).replace('../headtohead/MAIN_OUT/s0/', f'../protocol_j2/C_OUT/s{k}/'); c = json.loads(s)
    for p in c['protocols']:
        for key in ('T_start', 'T_end', 'T_base', 'T_pulse', 'T_mid', 'amp'):
            if key in p:
                p[key] = sc(p[key])
    if periodic is None:   # n_periods / window_start / chains are fixed by the J050 pre-freeze calibration (precal_j2.py)
        c['placeholder'] = 'periodic n_periods/window_start and eval/tierB chains pending the J050 calibration (PREREGISTRATION_DRAFT.md §4)'
    else:
        for p in c['protocols']:
            if p['name'] in periodic['protocols']:
                p.update(periodic['protocols'][p['name']])
        c['eval']['chains'] = c['tierB']['chains'] = periodic['chains']
    c['status'] = f'N7 DRAFT (not frozen): I9 frozen config on J2 = 0.5 J1, contract seed {k}; temperatures x R = {R:.6f}'
    c['lock_note'] = f'N7 I9-on-J050 contract seed {k} (PREREGISTRATION_DRAFT.md)'
    c['kernel_source'] = dict(contract=f'../protocol_j2/C_OUT/s{k}/contract (J050 contract seed {k})',
                              nets=f'J050 s{k} (b) rollout_val-selected checkpoints (h2h.py select/expand with cfg_contract_J050.json); sha256 recorded at freeze',
                              note='only contract data and selected checkpoints; no target-size truth is used for training or selection')
    c['periodic_note'] = 'J050: delta_phase 0.15 and the window/chain rule of the NN I9; n_periods/window_start/chains from precal_j2 (J050 micro truth only, RNG precal_J050|r)'
    c['tc_source'] = tc_source()
    return c


AMENDMENT = H / 'AMENDMENT_A1.json'   # PREREGISTRATION_DRAFT.md section 4, amendment A1 (2026-10-21)


def restrict(analysis, floor):
    """The calibration analysis with only the candidates at chain levels >= floor (amendment A1)."""
    a = json.loads(json.dumps(analysis))
    for e in a['protocols'].values():
        e['candidates'] = {k: v for k, v in e['candidates'].items() if v['chains'] >= floor}
    return a


def effective_decision(cal=None):
    """The periodic decision the I9 configs use. Without AMENDMENT_A1.json: precal_J050/decision.json (registered rule).
    With it: the same registered rule (precal_j2.choose) on the stored base analysis restricted to chain levels
    >= chain_floor. Refuses (RuntimeError) unless the amendment names the current registered decision (content and
    sha256), the calibration used the base round only, and its recorded effective_decision is what the rule gives."""
    import hashlib
    cal = Path(cal) if cal else H / 'precal_J050'; dp = cal / 'decision.json'
    if not dp.exists():
        return None
    dec = json.loads(dp.read_text())
    if not AMENDMENT.exists():
        return dec
    am = json.loads(AMENDMENT.read_text())
    if am.get('schema') != 'n7_amendment_v1' or am.get('id') != 'A1':
        raise RuntimeError(f'{AMENDMENT.name}: schema/id {am.get("schema")!r}/{am.get("id")!r} not n7_amendment_v1/A1')
    if am.get('registered_decision') != dec or am.get('registered_decision_sha256') != hashlib.sha256(dp.read_bytes()).hexdigest():
        raise RuntimeError(f'{AMENDMENT.name} does not refer to the current {dp.name}')
    if json.loads((cal / 'DECISION_PROVENANCE.json').read_text()).get('ext_used'):
        raise RuntimeError('amendment A1 is defined on the base calibration round only')
    if am.get('chain_floor') not in (660, 1320, 1980):
        raise RuntimeError(f'{AMENDMENT.name}: chain_floor {am.get("chain_floor")!r} is not a registered chain level')
    import precal_j2 as PJ
    eff = PJ.choose(restrict(json.loads((cal / 'analysis.json').read_text()), am['chain_floor']))
    if eff is None or eff != am.get('effective_decision'):
        raise RuntimeError(f'{AMENDMENT.name}: effective_decision is not the registered rule at chain levels >= {am["chain_floor"]} ({eff})')
    return eff


if __name__ == '__main__':
    (H / 'cfg_contract_J050.json').write_text(json.dumps(contract_cfg(), indent=1) + '\n')
    per = effective_decision()
    for k in SEEDS:
        (H / f'cfg_i9_J050_s{k}.json').write_text(json.dumps(i9_cfg(k, per), indent=1) + '\n')
    print('R =', R, 'calibration', 'applied' if per else 'pending')
