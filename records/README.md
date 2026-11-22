# Lock records

The files in this folder are byte-identical copies of the prediction locks, truth manifests and score bindings written
while the studies ran. Their exact bytes matter: the sha256 of each `LOCK.json` enters the random-stream label of the
reference (truth) simulation and is stored as `lock_sha` in every truth file, and the score files record it as
`lock.lock_sha256`. Editing these files would break those links, so they are released unchanged.

Because they are unchanged, they contain absolute paths of the machine on which the studies ran, old folder and run
names, and a few internal study codes inside `note` strings. The tables below map them to the public names.
`ALLOWLIST.tsv` lists every such span (file, byte offset, length, kind, sha256 of the span); the three `.txt` locks are
listed as whole files by their sha256. `python records/check_allowlist.py` (standard library only) checks that the
listed spans are present and that the lock files contain no path, old folder name or study code outside them.

`freeze_extract/` is not a copy: it holds English extracts of the original freeze manifests (frozen time, hashes of
the registration, configuration and code files), generated from the originals archived in record A (`freeze/`).

## Old folder and run names

The absolute prefix in the records is the root of the original working tree. Below it:

| Old path (relative to that root) | Public data path or code path |
|---|---|
| `claude_next/headtohead/MAIN_OUT/s0`, `s1`, `s2` | `matched_comparison/contract0`, `contract1`, `contract2` |
| `claude_next/headtohead/MAIN_OUT/aggregate` | `matched_comparison/aggregate` |
| `claude_next/protocol/MAIN_OUT`, `REP_OUT_s1`, `REP_OUT_s2` | `driven_protocols/contract0`, `contract1`, `contract2` |
| `claude_next/inhomog/MAIN_OUT`, `REP_OUT_s1`, `REP_OUT_s2` | `temperature_gradient/contract0`, `contract1`, `contract2` |
| `claude_next/protocol_j2/C_OUT/s0`, `s1`, `s2` | `driven_protocols_j2/contract0/training`, ... `contract2/training` |
| `claude_next/protocol_j2/I9_OUT_s0`, `_s1`, `_s2` | `driven_protocols_j2/contract0/protocols`, ... `contract2/protocols` |
| `claude_next/protocol_baseline2/MAIN_OUT` | `baseline_tdgl/contract0` |
| `claude_next/ml_baselines/MAIN_OUT/s0`, `i9` | `learned_backbones/matched`, `learned_backbones/protocols` |
| `claude_next/potts/MAIN_OUT_eq`, `MAIN_OUT_proto` | `potts/equilibrium`, `potts/periodic` |
| `claude_next/driven_xi/OUT`, `OUT_bench` | `driven_correlation_length/main`, `driven_correlation_length/bench` |
| `claude_scale/out_b1` | `diag_quench` |
| `claude_scale/locks` | `diag_single/trust_size/locks` |
| `claude_tc/out_tc/` | `diag_tc_precision/` |
| `audit_experiments/runs/` | `diag_tc_precision/runs/` |
| `audit_experiments/post_tc/` | `diag_tc_precision/post_tc/` |
| `claude_main/out_main` | `diag_calibration` |
| `audit_experiments/*.py` | `isingemu/lib/fsslib/` |
| `claude_main/src/{sim,jobs,calib,analysis}.py` | `isingemu/lib/legacy_core/` |
| `claude_next/pilot2/p2.py` | `isingemu/lib/coarse_emulator.py` |
| `claude_next/headtohead/h2hlib/` | `isingemu/lib/h2hlib/` |
| `claude_next/headtohead/h2h.py` | `isingemu/studies/matched_comparison/h2h.py` |
| `claude_next/inhomog/inh.py` | `isingemu/studies/temperature_gradient/inh.py` |
| `claude_next/protocol/proto.py` | `isingemu/studies/driven_protocols/proto.py` |
| `claude_next/protocol_baseline2/{b2,fit,tdgl}.py` | `isingemu/studies/baseline_tdgl/{tdgl_pipeline,fit,tdgl}.py` |
| `claude_next/ml_baselines/{mlb.py,mlblib/}` | `isingemu/studies/learned_backbones/` |
| `claude_next/potts/` (code) | `isingemu/studies/potts/` |
| `claude_next/driven_xi/dxi.py` | `isingemu/studies/driven_correlation_length/driven_xi.py` |
| `claude_scale/src/b1/` | `isingemu/reference/diag_quench/quench_study/` |
| `claude_scale/src/a1_trust_v1_1.py` | `isingemu/reference/diag_single/trust_size.py` |
| `*/LOCK_LEDGER*.txt`, `claude_next/*/PLAN.md`, `runner.py`, `orchestrator.py`, `a1_trust.py` | not released (task ledgers, internal plans, scheduling code, superseded version) |

## Internal study codes

| Code | Public study |
|---|---|
| I5 | matched (head-to-head) comparison, `matched_comparison` |
| I8 | temperature gradient, `temperature_gradient` |
| I9 | driven (temperature) protocols, `driven_protocols` |
| N7 | next-nearest-neighbour variant J2 = 0.5, `driven_protocols_j2` |
| A1 | trust-size prediction, `diag_single/trust_size` |
| E2 (file name `E2_BLIND_LOCK.txt`) | blind GP-FSS predictions for J2 = 0.25 and 0.75, `diag_tc_precision/runs` |

The hashes in `E2_BLIND_LOCK.txt` and in the two trust-size locks are keyed by old relative paths; map them with the
first table (`audit_experiments/runs/...` is `diag_tc_precision/runs/...`).

## Which hash fields can be checked

| Field | Checkable | Against |
|---|---|---|
| `predictions` (LOCK.json), `files` (TDGL LOCK.json, `PRED_LOCK.json`) | yes | the prediction arrays (record A for the periodic drives of contract 0; the other arrays are not deposited and are available from the author on request) and the locked JSON files (`results/` when byte-identical, otherwise `records/originals/` in record A) |
| `truth/TRUTH_MANIFEST.json` `files` | yes | the truth arrays (record A for the periodic drives of contract 0; the others on request, as above) |
| `lock_sha` (truth manifest) | yes | sha256 of the LOCK.json in this folder |
| `config` | yes | the original `cfg_effective.json` (`results/` when byte-identical, otherwise `records/originals/` in record A) |
| `artifacts` (training contracts) | yes, with record B | the contract files of the main-text studies |
| `score_sha256`, `lock_sha256`, `truth_manifest_sha256`, `cfg_sha256` (Potts score bindings) | yes | the released score file (or its original in record A), this folder and the configuration |
| `code`, `scorer_sha256`, code entries of the freeze extracts | no | the released code is an edited copy of the code that was hashed (import paths, output folders, comments); the hashed originals are not released |
| `ledgers`, plan hashes | no | task ledgers and internal plan documents are not released |
