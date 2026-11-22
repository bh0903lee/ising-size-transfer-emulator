# Amortized family emulator

One conditional coarse-grained emulator trained across a family of 2D lattice models (Ising with anisotropy and a
diagonal coupling J2), compared with per-target small-system GP/polynomial FSS and same-size microscopic truth.
Code: `isingemu/studies/amortized_family/` (`run.py`, package `fam/`).

Stages, in production order: `design`, `tref`, `tref_gate`, `data`, `train`, `eval`, `fss`, `ctxcurve`, `summary`.
Each stage runs in a fresh process; outputs go to `OUT`.

```
python experiments/amortized_family/run_study.py all --config experiments/amortized_family/configs/main.json --out OUT
python experiments/amortized_family/run_study.py eval --config experiments/amortized_family/configs/main.json --out OUT   # one stage
```

`configs/main.json` is the configuration of the main run. The production run split `train`, `eval`, `fss` and
`ctxcurve` over several GPUs with `FAMILY_SHARD=k/N` (deterministic work split; same outputs); the wrapper runs them
in one process. `tref_gate` fails the run when a system's small-size Tc reference is not refined; it is skipped when
the configuration sets `tref.on_fail = "exclude"`, in which case `run.py` lists the excluded systems in
`excluded.json`.

Smoke test (CPU, about 15 minutes):

```
python experiments/amortized_family/run_study.py all --config experiments/amortized_family/configs/smoke.json --out /tmp/family_smoke --device cpu
```

The decision-rule simulation is a separate command:
`python isingemu/studies/amortized_family/trajectory_rule_check.py [n_trials] --out DIR` (writes `DIR/m6_rule_check.json`).
All commands need the repository root on `PYTHONPATH`.
