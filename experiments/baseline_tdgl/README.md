# TDGL baseline (post hoc, exploratory)

A time-dependent Ginzburg-Landau (model A) baseline on the coarse field, fitted on the matched-comparison contract
only, rolled out through the driven-protocols protocol code and scored next to the reference driven-protocols run with
the same estimators. Code: `isingemu/studies/baseline_tdgl/tdgl_pipeline.py` (`tdgl.py`, `fit.py`).

## Stages

Output `OUT/contract0`: `targets` (contract-only fit targets), `fit` (static and kinetic fit, hard gates), `predict`
(one process per protocol), `lock`, `verify`, `score`. Before the lock a Python audit hook refuses any read of the
reference run, of `truth/` paths and of score files. The score stage reads the reference run `ref_dir`
(`${DATA}/driven_protocols/contract0` in `main.json`).

## Commands

```
python experiments/baseline_tdgl/run_study.py all --config experiments/baseline_tdgl/configs/main.json --out OUT
python experiments/baseline_tdgl/run_study.py all --config experiments/baseline_tdgl/configs/smoke.json --out OUT_SMOKE --device cpu --ref-dir OUT_DP_SMOKE/contract0
```

The smoke needs a finished driven-protocols smoke run as reference (`--ref-dir`); its protocol set must equal the
reference run's. `verify`/`score --no-code-hash` skip the code-file hashes of both locks.
`configs/frozen/cfg_effective.json` is the configuration recorded by the original run.
