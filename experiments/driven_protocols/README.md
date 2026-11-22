# Driven protocols

Response of a large system (L = 128) to time-dependent temperature protocols never seen in training (linear ramps, a
power ramp, a pulse and two periodic drives), predicted by the matched-comparison kernels (emulator seeds 1-3, M3,
M3c4) and two classical baselines (single-time-scale relaxation and per-time finite-size extrapolation), and scored
against a microscopic reference generated after the prediction lock. Code: `isingemu/studies/driven_protocols/proto.py`.

## Stages

Per contract k (output `OUT/contract<k>`), each job in its own process:

1. `kernels`: one process per kernel (`proto.py kernels --only <name>`); kernels are loaded from the matched-comparison
   checkpoints named in the config (`${DATA}/matched_comparison/contract<k>/pred/net_*.pt`).
2. `classical`: GP-FSS on the contract, relaxation baseline, per-time FSS (tier B).
3. `lock`: hash lock of all predictions.
4. `truth`: microscopic reference and the window pilot; the random stream label carries the lock digest.
5. `score`: verifies lock and truth manifest, then scores (`score.json`).
6. `decision`: preregistered per-contract decision (`contract_decision.py` -> `prereg_decision.json`).

Then `pooled`: the pooled decision over contracts 0, 1, 2 (`pooled_decision.py` -> `OUT/pooled_decision.json`).

## Commands

```
python experiments/driven_protocols/run_study.py all --config experiments/driven_protocols/configs/main.json --out OUT --contracts 0 1 2
python experiments/driven_protocols/run_study.py all --config experiments/driven_protocols/configs/smoke.json --out OUT_SMOKE --device cpu --contracts 0 1 2
```

`main.json` is contract 0; `contract1.json` and `contract2.json` are the replication contracts (used automatically for
k = 1, 2). The smoke configuration is reused for all three contract slots. `configs/frozen/contract<k>/cfg_effective.json`
is the configuration recorded by the original runs (paths replaced by `${DATA}` tokens).

- `truth --lock-digest HEX` uses HEX as the lock digest in the truth random stream (for example the sha256 of a released
  `LOCK.json`), skips the lock preflight and records `lock_digest_source: override` in `truth/TRUTH_MANIFEST.json`. It
  reads only `cfg_effective.json` and the contract's `contract.json` (for J2). Bitwise reproduction needs the same GPU
  type (RTX A6000) and torch 2.9.0+cu128; a CPU run gives a different, equally valid stream.
- `score --no-code-hash` (and `decision`, `pooled`) verify the lock without the code-file hashes; the released code is
  not byte-identical to the hashed code.
- The smoke reads the matched-comparison contract 0 and its checkpoints below the data root.

Calibration scripts (not part of the pipeline): `calib_periodic.py` (stationarity test on exact nulls) and
`precal_periodic.py` / `precal_helper_hystslow.py` (pre-freeze L = 128 calibration).
