"""Builds the J2-variant configs (driven protocols on J2 = 0.5 J1) from the frozen matched-comparison and driven-protocols
configs, changing only what the preregistration lists. Every temperature of the nearest-neighbour (NN) design is multiplied by R = TC_J050 / TC_NN (reduced temperatures T/Tc - 1 preserved);
times, chains, tolerances are unchanged. Tc* = TC_J050 therefore enters the contract TRAINING grid and the training quench
as well as the driven protocols; its source file hash, role and uncertainty are written into every config
('tc_source'). The periodic n_periods / window_start / chains come from effective_decision(): the calibration decision,
or amendment A1 (AMENDMENT_A1.json, chain levels >= 1980). Re-run is idempotent.
Usage: python make_configs.py [--out DIR] [--calibration DIR] [--amendment FILE]
  defaults: --out $ISEMU_WORK/j2_configs, --calibration ${DATA}/driven_protocols_j2/calibration,
  --amendment <calibration>/AMENDMENT_A1.json. The configs are written with ${DATA} path tokens."""
import json
import sys
from pathlib import Path

import isingemu

isingemu.use('driven_protocols_j2')
TC_NN = 2.2691853          # exact Onsager value used by the frozen nearest-neighbour designs (Tq/focus, T_mid 2.27)
TC_J050 = 3.80766          # J050 (16,24) Binder crossing of the Tc precision study (L <= 24 microscopic data only)
R = TC_J050 / TC_NN
# English extract of the Tc table of the Tc precision study. The file_sha256 recorded in the configs refers to the
# original Markdown table, whose J050 row is TC_ROW.
TC_SOURCE = isingemu.data_path('diag_tc_precision/RESULTS_table.json')
TC_ORIGINAL_SHA256 = 'f36fd8a69ba0c7fdf29d0b633c71791c4bdc116cdd6c7f511bb625eb89a50464'
TC_ROW = '| J050 | 3.80738 | 3.80651 | 3.80766 | 0.00063 | — |'   # columns: Tref, (8,16), (16,24), sd(16,24)
BASE_CONFIGS = dict(matched=isingemu.path('../experiments/matched_comparison/configs/main.json'),
                    protocols=isingemu.path('../experiments/driven_protocols/configs/main.json'))


def tc_source():
    """Provenance and role of Tc*. Refuses if the source table no longer contains the J050 values used here."""
    txt = TC_SOURCE.read_text()
    if not all(x in txt for x in ('J050', '3.80738', '3.80651', '3.80766', '0.00063')):
        raise RuntimeError(f'{TC_SOURCE}: J050 row {TC_ROW!r} not found; Tc* provenance broken')
    return dict(value=TC_J050, sd_16_24=0.00063, crossing_8_16=3.80651, Tref=3.80738,
                file='diag_tc_precision RESULTS table (original Markdown file, not released; English extract RESULTS_table.json)',
                file_sha256=TC_ORIGINAL_SHA256, row=TC_ROW,
                estimator='J050 (16,24) Binder-cumulant crossing of a separate source calibration (microscopic J050 truth, L = 8, 16, 24 only)',
                role='used IN COMMON for the task design: (i) contract training grid T_wide (x R), (ii) contract training quench Tq = Tc* '
                     '(every learned baseline trains on it, train_on_quench = true), (iii) the matched-comparison-style target settings of the contract '
                     'config (not run for the J2 variant), (iv) every driven-protocols protocol temperature (x R). Not a model input beyond these data/schedules.',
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
    c = json.loads(BASE_CONFIGS['matched'].read_text())
    c.pop('frozen', None); c['target_name'] = 'J050'
    c['lock_note'] = 'J2-variant J050 contract + (b) rollout_val selection only (preregistration); matched-comparison target stages (kernels/lock/truth/score) are NOT run'
    k = c['contract']; k['J2'] = 0.5; k['T_wide'] = [sc(t) for t in k['T_wide']]; k['quench']['Tq'] = round(TC_J050, 6)
    t = c['targets']; t['Ts'] = [sc(x) for x in t['Ts']]; t['focus_T'] = round(TC_J050, 6); t['quench']['Tq'] = round(TC_J050, 6)
    c['n7_note'] = (f'temperatures = frozen matched-comparison nearest-neighbour values x R = {TC_J050}/{TC_NN} = {R:.6f}; contract recipe (sizes, chains, burn, '
                    'frames, fine_rel, pilot L16 U4 0.61, quench chains/t_max), methods, selection grids/budgets and rollout_val rule unchanged')
    c['selection_decision'] = 'user decision 2026-10-15 (b) rollout_val for every learned baseline, unchanged from the frozen matched-comparison config'
    c['tc_source'] = tc_source()
    return c


def i9_cfg(k, periodic=None):
    c = json.loads(BASE_CONFIGS['protocols'].read_text())
    s = json.dumps(c).replace('${DATA}/matched_comparison/contract0/', f'${{DATA}}/driven_protocols_j2/contract{k}/training/'); c = json.loads(s)
    for p in c['protocols']:
        for key in ('T_start', 'T_end', 'T_base', 'T_pulse', 'T_mid', 'amp'):
            if key in p:
                p[key] = sc(p[key])
    if periodic is None:   # n_periods / window_start / chains are fixed by the J050 pre-freeze calibration (precal_j2.py)
        c['placeholder'] = 'periodic n_periods/window_start and eval/tierB chains pending the J050 calibration (preregistration section 4)'
    else:
        for p in c['protocols']:
            if p['name'] in periodic['protocols']:
                p.update(periodic['protocols'][p['name']])
        c['eval']['chains'] = c['tierB']['chains'] = periodic['chains']
    c['status'] = f'J2-variant DRAFT (not frozen): driven-protocols frozen config on J2 = 0.5 J1, contract seed {k}; temperatures x R = {R:.6f}'
    c['lock_note'] = f'J2-variant driven protocols on J050, contract seed {k} (preregistration)'
    c['kernel_source'] = dict(contract=f'${{DATA}}/driven_protocols_j2/contract{k}/training/contract (J050 contract seed {k})',
                              nets=f'J050 s{k} (b) rollout_val-selected checkpoints (h2h.py select/expand with cfg_contract_J050.json); sha256 recorded at freeze',
                              note='only contract data and selected checkpoints; no target-size truth is used for training or selection')
    c['periodic_note'] = 'J050: delta_phase 0.15 and the window/chain rule of the nearest-neighbour driven-protocols study; n_periods/window_start/chains from precal_j2 (J050 micro truth only, RNG precal_J050|r)'
    c['tc_source'] = tc_source()
    return c


CALIBRATION = isingemu.data_path('driven_protocols_j2/calibration')
AMENDMENT = CALIBRATION / 'AMENDMENT_A1.json'   # preregistration, amendment A1


def restrict(analysis, floor):
    """The calibration analysis with only the candidates at chain levels >= floor (amendment A1)."""
    a = json.loads(json.dumps(analysis))
    for e in a['protocols'].values():
        e['candidates'] = {k: v for k, v in e['candidates'].items() if v['chains'] >= floor}
    return a


def effective_decision(cal=None, amendment=None):
    """The periodic decision the protocol configs use. Without AMENDMENT_A1.json: <calibration>/decision.json (registered rule).
    With it: the same registered rule (precal_j2.choose) on the stored base analysis restricted to chain levels
    >= chain_floor. Refuses (RuntimeError) unless the amendment names the current registered decision (content and
    sha256), the calibration used the base round only, and its recorded effective_decision is what the rule gives."""
    import hashlib
    cal = Path(cal) if cal else CALIBRATION; dp = cal / 'decision.json'
    am_path = Path(amendment) if amendment else cal / 'AMENDMENT_A1.json'
    if not dp.exists():
        return None
    dec = json.loads(dp.read_text())
    if not am_path.exists():
        return dec
    am = json.loads(am_path.read_text())
    if am.get('schema') != 'n7_amendment_v1' or am.get('id') != 'A1':
        raise RuntimeError(f'{am_path.name}: schema/id {am.get("schema")!r}/{am.get("id")!r} not n7_amendment_v1/A1')
    if am.get('registered_decision') != dec or am.get('registered_decision_sha256') != hashlib.sha256(dp.read_bytes()).hexdigest():
        raise RuntimeError(f'{am_path.name} does not refer to the current {dp.name}')
    if json.loads((cal / 'DECISION_PROVENANCE.json').read_text()).get('ext_used'):
        raise RuntimeError('amendment A1 is defined on the base calibration round only')
    if am.get('chain_floor') not in (660, 1320, 1980):
        raise RuntimeError(f'{am_path.name}: chain_floor {am.get("chain_floor")!r} is not a registered chain level')
    import precal_j2 as PJ
    eff = PJ.choose(restrict(json.loads((cal / 'analysis.json').read_text()), am['chain_floor']))
    if eff is None or eff != am.get('effective_decision'):
        raise RuntimeError(f'{am_path.name}: effective_decision is not the registered rule at chain levels >= {am["chain_floor"]} ({eff})')
    return eff


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None); ap.add_argument('--calibration', default=None); ap.add_argument('--amendment', default=None)
    a = ap.parse_args(argv); out = Path(a.out) if a.out else isingemu.work_path('j2_configs'); out.mkdir(parents=True, exist_ok=True)
    (out / 'contract.json').write_text(json.dumps(contract_cfg(), indent=1) + '\n')
    per = effective_decision(a.calibration, a.amendment)
    for k in SEEDS:
        (out / f'protocols_contract{k}.json').write_text(json.dumps(i9_cfg(k, per), indent=1) + '\n')
    print('R =', R, 'calibration', 'applied' if per else 'pending', 'configs in', out)


if __name__ == '__main__':
    main()
