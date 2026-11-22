# Learned backbones

Two learned coarse emulators with other backbones (dilated ResNet `dilres`, message-passing network `mpnn`) under the
same information contract, training budget, selection rule and staged categorical output as the coarse emulator. They
are evaluated on the matched-comparison task (`i5`: equilibrium extrapolation and quench, contract 0) and on the
temperature-protocol task (`i9`: protocols of driven-protocol contract 0). Code: `isingemu/studies/learned_backbones/`.

Stages (job kinds of `mlb.plan_jobs`, run in dependency order, one process per job):
`select` (one selection candidate), `build` (selection over the noise axis, net + manifest), `i5roll`, `i9roll`
(resumable rollouts), `lock` (prediction lock), `score` (scored against the upstream runs' locked truth), `decide`
(fixed four-test Holm family).

    python experiments/learned_backbones/run_study.py all --config experiments/learned_backbones/configs/main.json --out OUT

`configs/main.json` is the configuration that was run; the upstream runs are `${DATA}/matched_comparison/contract{k}`
and `${DATA}/driven_protocols/contract0` (their `cfg_effective.json`, contract, eval grid, lock, truth manifest and
truth files are read). `configs/frozen/cfg_effective.json` is the original effective configuration. The main
configuration expects CUDA (`exec.device`).

Smoke (plumbing only). Both upstream runs must share one contract, so the driven-protocols smoke runs on the contract
and kernels of the matched-comparison smoke: put the matched smoke at `SMOKE_DATA/matched_comparison`, where
`SMOKE_DATA` is a data root that otherwise links to the regular data root, then

    python experiments/matched_comparison/run_study.py all --config experiments/matched_comparison/configs/smoke.json \
        --out SMOKE_DATA/matched_comparison --device cpu
    python experiments/driven_protocols/run_study.py all --config experiments/learned_backbones/configs/smoke_upstream_driven_protocols.json \
        --out OUT_DP --data-root SMOKE_DATA --device cpu
    python experiments/learned_backbones/run_study.py all --config experiments/learned_backbones/configs/smoke.json --out OUT \
        --device cpu --matched-run SMOKE_DATA/matched_comparison/contract0 --protocols-run OUT_DP/contract0

`smoke_upstream_driven_protocols.json` is the driven-protocols smoke configuration without the kernels that the matched
smoke does not train (emu_s3, m3). On CPU the learned-backbone smoke takes several hours; on one GPU it takes about 35 minutes
(`--config experiments/learned_backbones/configs/smoke_gpu.json --device cuda`; the configuration's `exec.device` must
match the device).

`--no-code-hash` makes the lock, score and decide stages skip the code-file hashes of the locks they verify.
This study has no truth of its own; it scores against the upstream truth.
