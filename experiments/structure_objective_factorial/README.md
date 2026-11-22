# Structure x objective factorial

Code: `isingemu/studies/structure_objective_factorial/` (`run.py` job runner, `fcore.py`, `fmodel.py`, `train.py`,
`rollout_stats.py` (the r1 rollout objective), `evaluate.py`, `analysis.py`, `summarize.py`).

## Configurations

- `configs/main.json`: the main run (24 + 7 structures, 4 arms, 5 seeds; stage A at L = 16, 32, 64; stage B at L = 128).
- `configs/weight_pilot.json`: the pilot that fixed the r1 weight rho.
- `configs/smoke.json`: a tiny end-to-end configuration that exercises every job type (not a result).
- The main configuration exactly as run (whose values hash to the `config_hash` of the run manifest) is in the
  verification archive (record A, `records/originals/structure_objective_factorial/configs/configs/full.json`); `main.json` differs from it only
  in the output folder and the wording of the note fields.

## Running

All jobs need CUDA.

```
python experiments/structure_objective_factorial/run_study.py all --config experiments/structure_objective_factorial/configs/main.json --out OUT
```

Stages, in dependency order: `data`, `ref`, `truth`, `pre`, `fine`, `val`, `select`, `eval`, `evalsel`, `summarize`.
Each job runs in its own process as `run.py OUT/cfg_input.json run --only <job> --exact --no-claim --root OUT`. The run
store (job folders, `done/` markers, `MANIFEST.json`) is OUT; `summarize` writes `OUT/summary.json`. The truth jobs at
L = 16-128 reuse the pilot truth curves under `<data root>/pilot_output_structure` and `<data root>/pilot_large_size` when
their settings match.

Smoke test:

```
python experiments/structure_objective_factorial/run_study.py all --config experiments/structure_objective_factorial/configs/smoke.json --out OUT_SMOKE
```

## Gate and planning scripts

Run from the repository root with `PYTHONPATH=.`; they read the pilot networks and truth curves from the data root and
write to the given output file (and to `$ISEMU_WORK/gate/` for cached references, mean gradients and estimator blocks).

| Script | Command | Purpose |
|---|---|---|
| `gate_estimator.py` | `gate_estimator.py OUT.jsonl AR C K SHIFT BLOCK [all\|lin]`; `gate_estimator.py combine OUT.jsonl KEY` | gradient-estimator gate on the exact 625-state system (8 blocks x 500 updates per setting); production setting `1 384 82 0.2 0..7` and `4 384 82 0.2 0..7`. `combine` reads `$GATE_BLOCKS_DIR`; the released blocks are in `<data root>/structure_objective_factorial/estimator_check/blocks_r4` |
| `gate_measure_check.py` | `gate_measure_check.py OUT.jsonl AR SHIFT WINDOWS NB` | bias of the selection statistic on the exact system |
| `gate_realnet.py` | `gate_realnet.py OUT.jsonl NET L NREP VARIANT` (NET in F3, C4r5; L in 8, 16; VARIANT in base, K2, C2, reburn) | gradient stability on real pilot networks |
| `gate_tau.py` | `gate_tau.py OUT.jsonl SYSTEM L [NSTEPS]` (SYSTEM in F3, C4r5, micro, gate1, gate4) | integrated autocorrelation times of the r1 observables |
| `gate_margins.py` | `gate_margins.py OUT.json [NSIM]` | noise-floor margins and the power of C4/C5 for an exact emulator (CPU) |
| `gate_margins_v3.py` | `gate_margins_v3.py OUT.json [NSIM]` | planning power with between-seed variance (CPU) |
| `exact2x2.py` | library (no command) | exact kernel, stationary moments and gradients of the 625-state system |

Smallest settings used in the build check: `gate_margins.py m.json 2`, `gate_margins_v3.py m3.json 10`,
`gate_tau.py t.jsonl gate1 4 200`, `gate_tau.py t.jsonl micro 8 200`, `gate_measure_check.py c.jsonl 1 0.2 2 2`,
`gate_realnet.py r.jsonl C4r5 8 2 base`, `gate_estimator.py e.jsonl 1 24 16 0.2 0`.

## Tests

```
python -m unittest tests.structure_objective_factorial.test_analysis      # CPU
python -m unittest discover -s tests/structure_objective_factorial -t .    # the others need CUDA and the data root
```
