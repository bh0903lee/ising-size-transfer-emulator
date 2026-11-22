# Correlation length under periodic driving

Post hoc exploratory study: correlation length xi = 2 xi_12 and R_half under a periodic temperature drive, over a
period scan, for the microscopic truth, the coarse emulators, the learned-backbone MPNN and small-system baselines.
Code: `isingemu/studies/driven_correlation_length/driven_xi.py`.

Stages: `plan` (job list and the stop-rule / MPNN-inclusion record `pred/DROPPED.json`, decided from the benchmark),
`small` (microscopic L = 8, 16, 24), `emu` (emulator and MPNN rollouts), `baseline`, `lock`, `truth`, `score`.
`small`, `emu` and `truth` run the local worker (one worker, claims under `OUT/jobs`).

    python experiments/driven_correlation_length/run_study.py all --config experiments/driven_correlation_length/configs/main.json --out OUT

The benchmark stage is not rerun: `stop_rule.bench` is the locked benchmark of the original run
(`${DATA}/driven_correlation_length/bench/bench.json`). The nets are `${DATA}/matched_comparison/contract0/pred/net_emu_s*.pt`
and `${DATA}/learned_backbones/matched/pred/net_mpnn_s*.pt`; their sha256 values are fixed in the configuration.
The score stage also reads the driven-protocol contract-0 run and the learned-backbone protocol rollouts (`repro`).

Smoke (CPU, plumbing only, real nets, tiny periods and sizes, no benchmark):

    python experiments/driven_correlation_length/run_study.py all --config experiments/driven_correlation_length/configs/smoke.json --out OUT --device cpu

`--lock-digest HEX` (truth): HEX replaces the digest of `LOCK.json` in the truth RNG label and `lock_sha`, the lock
preflight is skipped. `--no-code-hash` (truth, score): lock verification skips code hashes.
