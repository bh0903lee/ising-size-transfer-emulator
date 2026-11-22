# Matched comparison

Emulator (three model seeds), parametric kernels (M3, M3c4), small-system GP-FSS and dynamic scaling (M4) on the same
small-system information contract of the nearest-neighbour Ising model, scored against microscopic truth at L = 64 and
128 (equilibrium curves and the critical quench). Code: `isingemu/studies/matched_comparison/h2h.py` on
`isingemu/lib/h2hlib`.

## Stages

Per contract seed k (output `OUT/contract<k>`), each job in its own process, in this order:

1. `contract`: small-system microscopic trajectories (L = 8, 16, 24), coarse-grained; the only data the methods see.
2. `classical`: GP-FSS fit, evaluation grid (fixed before the lock), dynamic-scaling fit.
3. `select`: one process per method and `(lr, iters)` candidate (held-out selection).
4. `expand`: one process per method (edge expansion and final choice).
5. `kernels`: one process per method and part (`eq<L>` per target size, `quench`).
6. `lock`: hash lock of all predictions (`LOCK.json`).
7. `truth`: microscopic reference; its random stream label carries the lock digest.
8. `score`: chain-bootstrap scoring after verifying the lock and the truth manifest.

Then `aggregate` over the contract seeds (`OUT/aggregate`).

## Commands

```
python experiments/matched_comparison/run_study.py all --config experiments/matched_comparison/configs/main.json --out OUT
python experiments/matched_comparison/run_study.py all --config experiments/matched_comparison/configs/smoke.json --out OUT_SMOKE --device cpu
```

A single stage runs for all contract seeds with `<stage>` in place of `all`; `--contract-seeds 0` restricts the seeds.

- `truth --lock-digest HEX` reproduces the truth stream of a given lock digest (for example the sha256 of a released
  `LOCK.json`). It needs only `cfg_effective.json` (see `configs/frozen/contract<k>/`) and `pred/eval_grid.json` in the
  run directory, skips the lock preflight and records `lock_digest_source: override` in `truth/TRUTH_MANIFEST.json`.
  Bitwise reproduction needs the same GPU type (RTX A6000) and torch 2.9.0+cu128; CPU runs give a different, equally
  valid stream.
- `score --no-code-hash` verifies the lock without the code-file hashes (the released code is not byte-identical to the
  hashed code).

## Configurations

- `configs/main.json`: the configuration that was run (contract seeds 0, 1, 2).
- `configs/frozen/contract<k>/cfg_effective.json`: the effective configuration of each contract run. Descriptive note
  strings were shortened, so its sha256 differs from the configuration hash recorded in the lock; the original bytes
  are in the verification archive.
- `configs/smoke.json`: tiny CPU configuration (contract seeds 0 and 1, two emulator seeds, small sizes).
