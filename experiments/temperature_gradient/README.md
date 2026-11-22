# Temperature gradient

A large system (L = 128) with a spatial temperature gradient across Tc, predicted by kernels trained only on
homogeneous small systems (the matched-comparison checkpoints) and by local-equilibrium baselines, scored against
microscopic site-bath and bond truth generated after the prediction lock. Code:
`isingemu/studies/temperature_gradient/inh.py`.

## Stages

Per contract k (output `OUT/contract<k>`): `kernels` (one process per kernel), `classical` (GP-FSS, local-equilibrium
baselines and their small-system selection), `lock`, `truth`, `score`, `decision` (`contract_decision.py`). Then
`pooled` over contracts 0, 1, 2 (`pooled_decision.py` -> `OUT/pooled_decision.json`).

## Commands

```
python experiments/temperature_gradient/run_study.py all --config experiments/temperature_gradient/configs/main.json --out OUT --contracts 0 1 2
python experiments/temperature_gradient/run_study.py all --config experiments/temperature_gradient/configs/smoke.json --out OUT_SMOKE --device cpu --contracts 0 1 2
```

`main.json` is contract 0; `contract1.json` and `contract2.json` are the replication contracts.
`configs/frozen/contract<k>/cfg_effective.json` holds the configurations recorded by the original runs.
`truth --lock-digest HEX` and `score --no-code-hash` behave as in the driven-protocols study (see its README).
`precal_stationarity.py` is the pre-freeze stationarity calibration of the microscopic reference.
