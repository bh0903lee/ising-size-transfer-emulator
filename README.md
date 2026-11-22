# ising-size-transfer-emulator

Code, result files and verification scripts for the paper

> A learned stochastic simulator trained on small Ising lattices predicts the suppressed large-system response to
> periodic temperature driving.

The repository contains the study code that produced every result in the paper (training, prediction locks,
reference simulations and scoring), the aggregate result files the paper's numbers are computed from, the
byte-identical prediction locks, and a verification package that recomputes the paper's numbers from the released
files. Larger files are in two archive records (see [Data](#data)).

## Install

Python 3.10 with pinned packages:

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # numpy 1.26.4, scipy 1.15.2, torch 2.9.0
pip install -e .                       # makes `isingemu` importable without PYTHONPATH
```

The verification at level 1 needs only numpy and scipy. The phi^6 baseline (reference code) also needs a C++
compiler (`g++`).

## Layout

| Path | Content |
|---|---|
| `isingemu/` | the code. `lib/` shared modules (coarse emulator, simulators, GP-FSS, scoring library); `studies/<study>/` the pipelines of the main-text and follow-up studies; `reference/` diagnostic studies and the phi^6 baseline, released as reference code without a runner |
| `experiments/<study>/` | `run_study.py` (sequential runner), `README.md`, `configs/main.json` (the configuration that was run), `configs/smoke.json` (tiny configuration), `configs/frozen/` (the original effective configuration) |
| `results/<study>/<run>/` | result files: scores, decisions, selections, small checkpoints, aggregate JSON/CSV; `results/extracts/` holds the per-chain extract of the headline comparison |
| `records/` | byte-identical prediction locks, truth manifests and score bindings, and English extracts of the freeze manifests (see `records/README.md` and the note below) |
| `verify/` | the verification package (`python -m verify.verify_all`) and the expected values of every number in the paper |
| `data/` | `MANIFEST.tsv` (path, size, sha256, record of every released file), `SHA256SUMS_A_verification` and `SHA256SUMS_B_training_data` (archive tarballs), `download.py` |
| `docs/REGISTRATION.md` | English summary of the registrations of all studies, with the sha256 of the archived originals |
| `tests/` | unit tests, golden fixtures produced by the original code, import checks |

`records/` holds lock files exactly as they were written during the studies. They therefore contain absolute paths of
the machine on which the studies ran (including an account name), old folder names and a few internal study codes.
`records/README.md` maps these to the public names, and `python records/check_allowlist.py` checks that the lock files
contain nothing of this kind outside the spans listed in `records/ALLOWLIST.tsv`.

## Names used in files and in the paper

Folder names, method names and protocol names inside configurations and result files are kept as they were run,
because they are part of hashed random-stream labels and of result keys. The tables give the paper's name for each.
Result JSON files also keep process notes (status, decision and note strings) and some internal short codes in keys
and file names (for example `score_i5.json`, `AMENDMENT_A1.json`, `e2_*`), because these files or names are bound by
hashes or read by the code.

Studies (`experiments/<study>`, `results/<study>`):

| Folder | Name in the paper |
|---|---|
| `driven_protocols` | temperature-protocol study (the ten temperature protocols; the periodic drives give the headline result) |
| `driven_protocols_j2` | temperature-protocol study on the next-nearest-neighbour variant (J2 = 0.5) |
| `potts` | Potts study (three-state Potts model: head-to-head comparison and periodic driving) |
| `matched_comparison` | head-to-head comparison (equilibrium and critical quench) |
| `temperature_gradient` | temperature-gradient study |
| `driven_correlation_length` | period scan (correlation length under periodic driving) |
| `learned_backbones` | learned-backbone comparison (`matched`: head-to-head tasks; `protocols`: temperature protocols) |
| `baseline_tdgl`, `baseline_phi6` | TDGL model and its phi^6 extension |
| `structure_objective_factorial` | factorial (`main`), weight pilot (`weight_pilot`), estimator check (`estimator_check`) |
| `amortized_family` | amortized family model |
| `dynamic_exponents` | dynamic-exponent measurement |
| `pilot_output_structure`, `pilot_large_size`, `pilot_stationarity_penalty`, `pilot_exact_enumeration`, `pilot_unseen_observables` | pilots |
| `diag_calibration`, `diag_relaxation_modes`, `diag_tc_precision`, `diag_single`, `diag_model_zoo`, `diag_quench` | calibration experiment, dynamics follow-up, precision experiment, trust-size / two-size / interpolation checks, model-zoo studies (primary zoo, held-out zoo, recalibration, natural variation), quench experiment |
| `cost` | measured compute cost |
| run folders `contract0`, `contract1`, `contract2` | contract 0 (the primary contract) and the replication contracts 1 and 2 |

Methods and data sets:

| Key | Name in the paper |
|---|---|
| `emu` or `emu_s1`, `emu_s2`, `emu_s3` | the emulator (AR4-RF5), model seeds 1, 2, 3 |
| `m3`, `m3c4` | parametric kernels: 18-parameter kernel, 22-parameter kernel |
| `fss_t` | time-resolved FSS |
| `relax` | relaxation model |
| `gpfss` (`gp_fss`, `gp_fss_tcscan`, `gp_fss_x<k>` in the family study) | GP-FSS (fine-data, scan-data-only and ladder versions) |
| `m4` | dynamic scaling |
| `tdgl` | TDGL model |
| `dilres_s<k>`, `mpnn_s<k>` | alternative learned backbones: dilated ResNet, MPNN (model seed k) |
| `lea_fair`, `lea_xi` | LEA, smoothed LEA |
| `truth` | microscopic reference |
| `small_<protocol>_L<L>` | microscopic small-system runs of the same protocol (input of time-resolved FSS) |
| `F3`, `F5`, `C2`, `C4`, `C4r5`, suffix `h2` | AR1-RF3 (baseline emulator), AR1-RF5, AR2-RF3, AR4-RF3, AR4-RF5, with two history frames (H2) |
| `nll`, `r1`, `nllm`, `nllm_r1` | training arms NLL, NLL+R, NLL_m, NLL_m+R |
| `NN`, `J015`, `J025`, `J050`, `J075` | nearest-neighbour model; J2 = 0.15, 0.25, 0.5, 0.75 |

Protocols and metrics:

| Key | Name in the paper |
|---|---|
| `hyst`, `hystslow` | periodic drive with period 200 and period 400 |
| `kz_lin_r400`, `kz_lin_r1000`, `kz_lin_r2500`, `kz_lin_r6000` | linear ramps (400, 1000, 2500, 6000 sweeps) |
| `pow3`, `pulse` | cubic ramp, pulse |
| `slowramp`, `smallpulse` | slow ramp control, small pulse control (L = 64) |
| `P<n>` (period scan) | periodic drive with period n |
| `gentle`, `steep`, `clamp_nearTc` | temperature profiles gentle, steep, clamped |
| `A_m`; `rel_A_m`; `A_m_rel` | hysteresis-loop area A; relative loop-area error r (signed); its magnitude |
| `E_m2` in protocol scores | mean absolute log ratio of m^2 along the protocol |
| `E_m2_L<L>`, `E_U4_L<L>`, `Eq_L<L>` in head-to-head scores | mean relative m^2 error, RMS Binder-cumulant error and quench error at size L |
| `E_a` | RMS error of the aligned column-magnetization profile |
| `stationary_test` | periodic stationarity established / not established |

`verify/expected_values.json` lists every number of the paper with its key, its printed form and the sections that use
it; the modules in `verify/studies/` show from which result file and key each number is computed.

## Verification

```
python -m verify.verify_all --level 1                    # this repository only, CPU, numpy/scipy, under a minute
python data/download.py --record verification            # record A into data/archive
python -m verify.verify_all --level 2 [--from-arrays]    # 45 to 55 minutes
```

**Level 1** (this repository only):
1. Consistency. Every number in the paper with a recompute route is recomputed from the released aggregate files
   and compared with the printed value. This shows that the paper agrees with the released aggregates; it does not
   show that the aggregates are correct.
2. Recomputation. From the per-chain extract in `results/extracts/`, the headline statistics of the primary contract
   under periodic driving are recomputed: loop-area errors, the paired contrasts with their intervals (with the
   recorded random states replayed), window means and the stationarity outcomes.

**Level 2** (record A):
1. Integrity. The sha256 of each released `LOCK.json` equals the lock hash stored in the score file and in each
   extract; the source hashes of each prediction extract equal the hashes in that lock; the source hashes of each truth
   extract equal the hashes in the truth manifest; each archived original of a locked JSON file matches its lock entry;
   the archived freeze manifests and registration documents match `records/freeze_extract/`.
2. Recomputation of every main-text interval statistic from all extracts.
3. With `--from-arrays`, the headline extract is rebuilt from the archived prediction and reference arrays of the
   primary contract (whose hashes are checked against the lock) and compared with the released extract. This
   authenticates the headline extract. For the other runs, level 2 checks the extracts' internal consistency and their
   declared source hashes; the arrays behind those extracts are not deposited (see [Data](#data)).

Limits that apply at every level:
- Code hashes in the locks and freeze manifests cannot be checked: the released code is an edited copy of the hashed
  code, and the hashed originals are not released. Data, truth and configuration hashes can be checked.
- Supplementary-only diagnostic numbers are checked at the aggregate level only. Numbers without a recompute route are
  listed in `verify/UNVERIFIED.md` with the reason.
- The result files in `results/` are copies in which machine paths, host names and a few non-English labels were
  replaced; `data/MANIFEST.tsv` lists the sha256 of the released bytes, and the original bytes of every changed file are
  in record A (`records/originals/`), so lock hashes can be checked against them.

## Running a study

Each main-text pipeline has a sequential runner. It expands `${DATA}` in the configuration, then runs every stage
in a fresh process in the registered order:

```
python experiments/<study>/run_study.py <stage|all> --config experiments/<study>/configs/main.json --out OUT \
       [--data-root D] [--device cpu|cuda] [--lock-digest HEX] [--no-code-hash]
```

- `--data-root` (or `ISEMU_DATA`, default `data/store`) is the root that `${DATA}` points to. It holds the artefacts
  that a study reads from other studies, in the layout of `results/` (for example the head-to-head checkpoints read by
  the protocol studies). Create it with `mkdir -p data/store && cp -r results/. data/store/`, and unpack the tar files
  of record B into it when a study needs a training contract.
- A full `main.json` run needs a GPU; `results/cost/` and the per-run `timing.json` files give the measured cost.
- `--no-code-hash` skips the code-hash check of a released prediction lock. It is needed when scoring a released run
  with the released code, which is an edited copy of the hashed code (import paths, output folders, comments).
- `--lock-digest HEX` lets a truth stage use a given lock digest (the sha256 of a `records/.../LOCK.json`) in its
  random-stream label instead of the digest of a freshly written lock (see
  [Bitwise reproduction](#bitwise-reproduction)).

`configs/smoke.json` runs every stage at a tiny size to check an installation. What each smoke needs:

| Smoke | Data needed | Measured time |
|---|---|---|
| `matched_comparison` | none | CPU, about 15 minutes per contract |
| `potts`, `amortized_family`, `dynamic_exponents` | data root with `results/` | CPU, about 15 minutes or less |
| `structure_objective_factorial` | data root with `results/` | needs a GPU, about 30 minutes |
| `driven_protocols`, `temperature_gradient`, `driven_correlation_length` | data root with `results/` and the contract of record B file `matched_comparison_contract0_contract.tar` (4.36 GB) | CPU, 10 to 20 minutes per contract |
| `baseline_tdgl` | as `driven_protocols`, plus a finished `driven_protocols` smoke (`--ref-dir`) | CPU, minutes |
| `driven_protocols_j2` | none (its training stage generates the smoke contracts) | CPU, about 1 hour |
| `learned_backbones` | a matched-comparison smoke and a driven-protocols smoke run on it (see its README) | GPU about 35 minutes; CPU several hours |

Stage orders: head-to-head comparison: `contract`, `classical`, one `select` process per candidate, `expand`, one
`kernels` process per part, `lock`, `truth`, `score`, then `aggregate`; protocol and gradient studies: one `kernels`
process per kernel, `classical`, `lock`, `truth`, `score`, `decision`, then the pooled decision; J2: the head-to-head
contract path for contracts 0–2, `build_nets`, then the protocol path; period scan: `plan`, `small`, `emu`,
`baseline`, `lock`, `truth`, `score` (the locked benchmark `bench.json` is supplied, not rerun); learned backbones,
factorial, dynamic exponents and family model: the job lists of their pipelines, one job at a time. The factorial's
estimator-check scripts (`gate_*.py`, `exact2x2.py`) run as separate commands (see its README). The diagnostic
studies and the phi^6 baseline have no runner; their numbers are verified from the released results.

## Reproducing the headline result

The headline result is the relative loop-area error r of each method at L = 128 under the period-200 drive on the
primary contract, and the paired contrast between the emulator and time-resolved FSS.

Verify route (no download, under a minute):

```
python -m verify.verify_all --level 1
```

The last lines report, for `hyst_L128` and `hystslow_L128`, that the statistics recomputed from the per-chain extract
`results/extracts/contract0_periodic/` agree with the released score file
`results/driven_protocols/contract0/score.json`. In that file:

- `protocols.hyst_L128.cycles.methods.<method>.rel_A_m` is r of a method (`emu`, `emu_s2`, `emu_s3`, `m3`, `m3c4`,
  `relax`, `fss_t`), with `rel_A_m_ci95`; `stationary_test.passed` is the periodic-stationarity outcome;
- `primary_result` is the paired contrast |r_emu| - |r_FSS| with its 95% interval (`point`, `ci95`) and its
  distribution over the three model seeds;
- `protocols.<protocol>.summary.<method>.E_m2.point` is the mean absolute log ratio of m^2 for each of the ten protocols;
- `protocols.hyst_L128.curves` holds the chain-mean m^2(t) of the reference and of every method.

Re-run route (GPU):

```
mkdir -p data/store && cp -r results/. data/store/
tar -xf matched_comparison_contract0_contract.tar -C data/store     # record B, 4.36 GB
python experiments/driven_protocols/run_study.py all --config experiments/driven_protocols/configs/main.json \
       --out OUT --contracts 0 --device cuda
```

This loads the released emulator and kernel checkpoints of contract 0 (`data/store/matched_comparison/contract0/pred/`),
generates their L = 128 predictions and the classical baselines, writes a prediction lock, generates the microscopic
reference and scores. The stage times recorded by the original run add up to about 2 hours on RTX A6000 GPUs
(`results/driven_protocols/contract0/timing.json`). Compare `OUT/contract0/score.json` with the released score file at
the keys above. A fresh run writes a new lock and therefore a new, equally valid reference stream: the statistics
agree within their intervals, not bitwise. Adding `--lock-digest` with the sha256 of
`records/driven_protocols/contract0/LOCK.json` reproduces the released reference stream on the hardware named below.
Retraining the emulators themselves is the `matched_comparison` study (contract 0), which needs no downloaded data.

## Tests

The tests use `unittest` and run on the CPU from a fresh clone, after `pip install -e .`, with no download: without
`ISEMU_DATA` the data root falls back to the released `results/` folder.

```
ISEMU_DEVICE=cpu python tests/run_all.py
```

`tests/run_all.py` runs the import test, the verification unit tests and each study folder in its own process, because
the studies reuse module names (`run`, `analysis`, ...), and prints a per-folder summary. A single folder is run with
`python -m unittest discover -s tests/<study> -t .`.

With the defaults (`ISEMU_DEVICE=cpu`, no downloaded data) the run takes about 10 minutes on a multi-core machine and
skips 60 of 360 tests: those that need CUDA (the structure-objective factorial study is CUDA-only), five slow
learned-backbone tests (set `ISEMU_SLOW_TESTS=1`), and a few that need files from the archive records or a finished
smoke run; each skip prints its reason with `-v`. `tests/pilot_stationarity_penalty` and
`tests/pilot_unseen_observables` hold GPU scripts that are run by hand and collect no unit tests.

## Data

| Record | Content | Size | Needed for |
|---|---|---|---|
| this repository | result files, headline extract, lock records | about 0.12 GB | level 1 |
| A "verification" | original bytes of the edited and of the hash-locked JSON files, original configurations, freeze manifests, registration documents (mostly Korean, with `SHA256SUMS`), per-chain extracts of all runs, prediction and reference arrays of the primary contract under periodic driving (including the TDGL and backbone predictions), supplementary data (J2 checkpoint-selection records, trust-size and two-size predictions, exact-enumeration statistics, estimator-check blocks, training data of the output-structure pilot) | 1.04 GB packed, 1.7 GB unpacked | level 2 |
| B "training data" | the training contracts of the main-text studies: head-to-head contracts 0–2, J2 contracts 0–2, Potts contract (byte-identical; their hashes are in the locks) | 30.5 GB (seven tar files of 4.36 GB) | rerunning those studies, and the smokes listed above, without regenerating the training data |

The DOIs of the two records are assigned at publication and will be given here and in `data/download.py`.
`python data/download.py --record verification|training` downloads a record, checks every tarball and unpacks it. For
files downloaded by hand into one folder, run `sha256sum -c <repo>/data/SHA256SUMS_A_verification` (or
`..._B_training_data`, with `--ignore-missing` for a partial download) in that folder; the same checksum files are
inside the records.

Not deposited: the full prediction, reference and fit arrays of the other runs (about 15 GB) and the training data of
the other studies. The arrays are available from the author on request; the training data are deterministic functions
of code, configuration and random-stream label and are regenerated by the `contract` (or equivalent) stage.

Record A holds files exactly as they were written during the project. Besides the result originals this includes
machine paths, node host names, internal machine addresses, internal working notes and Korean text; the record's own
README says so in more detail.

## Bitwise reproduction

Training, prediction and reference runs are deterministic given the random-stream labels, but bitwise equality of the
outputs with the released hashes additionally needs the same hardware and software: an NVIDIA RTX A6000 GPU,
torch 2.9.0 with CUDA 12.8 (`torch==2.9.0+cu128`), and the frozen execution settings in `configs/main.json` (chunk
sizes, batch splits, checkpoint intervals). Runs on the CPU, on another GPU type or with other chunking give different,
equally valid random streams. A truth stage run without `--lock-digest` writes a new lock and therefore also a
different (equally valid) reference stream; with `--lock-digest` set to the sha256 of the released `LOCK.json` it
reproduces the released reference stream on the hardware above.

## License and citation

Code: MIT (`LICENSE`). Result files, lock records and archive records: CC BY 4.0 (`LICENSE-DATA`). Please cite the
paper; citation metadata are in `CITATION.cff`.
