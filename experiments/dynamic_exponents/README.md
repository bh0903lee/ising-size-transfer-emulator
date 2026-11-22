# Dynamic exponents and memory

Code: `isingemu/studies/dynamic_exponents/dz.py` (runners, estimators, gates, decision rules) and `analyze_main.py`
(the preregistered analysis). Both reuse `isingemu/lib/obs.py` and `isingemu/lib/coarse_emulator.py`.

## Configurations

- `configs/main.json`: the registered job list of the main run (`jobs`, identical to `configs/jobs_main.txt`):
  `train SEED` (the C4r5h2 networks of seeds 2 and 3, trained on the pilot data), `eq NAME SEED L CHAINS BURN NREC`
  (equilibrium series at Tc) and `quench NAME SEED L CHAINS TOTAL` (quench from infinite temperature). `NAME` is `truth`,
  a pilot network (`C4r5`, `C4r5h2`) or `I5H1`, the matched-comparison contract-0 emulators `emu_s1..3` (the name is part
  of the file names and random-stream labels and is kept).
- `configs/smoke.json`: a tiny CPU job list (most analysis units are reported NOT_ASSESSABLE by design).

## Running

```
python experiments/dynamic_exponents/run_study.py all --config experiments/dynamic_exponents/configs/main.json --out OUT
```

Stages: `train`, `eq`, `quench` (the job-list lines of that mode, one process each) and `analyze`. Series go to
`OUT/raw`, networks trained by `train` jobs to `OUT/nets` (without `train` jobs the released networks under
`<data root>/dynamic_exponents/nets` are used), and the analysis to `OUT/analysis` (`results_main.json`,
`RESULT_TABLE.md`, `expected_jobs_used.json`). The main runs used CUDA (`DZ_RUN_DEVICE_TYPE=cuda` enters the expected job
identity); the smoke configuration runs on CPU:

```
python experiments/dynamic_exponents/run_study.py all --config experiments/dynamic_exponents/configs/smoke.json --out OUT_SMOKE --device cpu
```

Single jobs: `python isingemu/studies/dynamic_exponents/dz.py eq truth 0 32 192 6000 72000` (environment `DZ_RAW`,
`DZ_NETS`, `DZ_DEVICE`); check-only verification of a finished job: `dz.py verify <job line>`.

## Tests

```
python -m unittest tests.dynamic_exponents.test_dz
```
