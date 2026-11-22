# Driven protocols with next-nearest-neighbour coupling (J2 = 0.5 J1)

The driven-protocols study repeated on the J2 = 0.5 J1 model: new training contracts and learned kernels (same recipe,
temperatures scaled by Tc*(J050) / Tc(NN)), then the driven-protocols pipeline per contract and the pooled decision.

## Stages

`configs/main.json` lists the training config (`contract.json`) and the per-contract protocol configs
(`protocols_contract<k>.json`). Per contract seed k:

- training (`OUT/contract<k>/training`): `contract`, `classical_training` (diagnostic GP-FSS), `select` (one process
  per method and candidate), `expand` (one process per method), `nets` (`build_nets.py`: selected nets + manifests);
- protocols (`OUT/contract<k>/protocols`): `kernels` (one process per kernel), `classical`, `lock`, `truth`, `score`,
  `decision`.

Then `pooled` (`pooled_decision.py` -> `OUT/pooled_decision.json`). The protocol configs reference the training
artefacts below the data root (`${DATA}/driven_protocols_j2/contract<k>/training/`); when the training of contract k is
run in the same OUT, these references point to `OUT/contract<k>/training/` instead.

## Commands

```
python experiments/driven_protocols_j2/run_study.py all --config experiments/driven_protocols_j2/configs/main.json --out OUT
python experiments/driven_protocols_j2/run_study.py all --config experiments/driven_protocols_j2/configs/smoke.json --out OUT_SMOKE --device cpu
```

`make_configs.py --out DIR` regenerates `contract.json` and `protocols_contract<k>.json` from the matched-comparison and
driven-protocols main configs, the Tc table `${DATA}/diag_tc_precision/RESULTS_table.json` and the calibration
decision in `${DATA}/driven_protocols_j2/calibration/` (`decision.json`, `analysis.json`, `DECISION_PROVENANCE.json`,
`AMENDMENT_A1.json`). `precal_j2.py run|analyse|verify DIR` is the pre-freeze calibration on microscopic J050 truth
(code hashes recorded in the original calibration refer to the unreleased code). `configs/frozen/` holds the
configurations recorded by the original training and protocol runs.
