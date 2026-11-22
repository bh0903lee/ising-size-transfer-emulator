# Three-state Potts model

Second-system replication of the matched comparison (`equilibrium`: contract, GP-FSS, emulator selection, rollouts,
lock, truth with a one-time stationarity extension, score, decision) and of the periodic temperature drive
(`periodic`: relaxation and time-resolved FSS baselines, emulator protocol rollouts, lock, truth, score, decision).
Code: `isingemu/studies/potts/`. Each task runs as one sequential job graph (`potts_run.py`).

    python experiments/potts/run_study.py all --config experiments/potts/configs/main.json --out OUT

`configs/main.json` holds both task configurations (`equilibrium`, `periodic`). The periodic configuration is the
one generated from its draft and the pre-freeze window calibration; it registers the hashes of the selected
equilibrium nets and binds the calibration decision. Its relative paths (`eq_run`, the calibration decision, the
draft) are below `OUT`; the wrapper copies the calibration bundle from `<data root>/potts/periodic_precal` into `OUT`
when present. Rerunning it with fresh nets only passes the binding when the nets are reproduced bit for bit.
`configs/frozen/` holds the original effective configurations (note strings reworded; values unchanged).

Smoke (CPU, plumbing only; the periodic smoke configuration takes the net hashes of the smoke equilibrium run):

    python experiments/potts/run_study.py all --config experiments/potts/configs/smoke.json --out OUT --device cpu

Truth reproduction: `potts_eq.py truth_pass1|truth_decide|truth_extend|truth_finalize --lock-digest HEX` and
`potts_proto.py truth --lock-digest HEX` (or `run_study.py ... --lock-digest EQHEX,PERIODICHEX`) use HEX in the truth
RNG label instead of the digest of `LOCK.json` and skip the lock preflight; the stages then need only the frozen
configuration and `pred/eval_grid.json` (equilibrium). `--no-code-hash` makes lock verification skip code hashes.
