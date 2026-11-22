# Output-structure pilot

Emulator output families (factorised `F*`, staged `C*`, with receptive-field and history variants) at L = 16, 32.
Code: `isingemu/lib/coarse_emulator.py` (model, simulator, training, rollouts) and
`isingemu/studies/pilot_output_structure/boot.py` (chain-bootstrap summary). The scripts read `cfg.json` from the
working directory and write there. A GPU is required (the emulator module runs on CUDA).

```
mkdir RUN && cp experiments/pilot_output_structure/configs/main.json RUN/cfg.json && cd RUN
python $REPO/isingemu/lib/coarse_emulator.py data          # training / validation frames
python $REPO/isingemu/lib/coarse_emulator.py truth         # microscopic reference curves
python $REPO/isingemu/lib/coarse_emulator.py run C4r5 1    # train one variant (name, seed) and roll it out
python $REPO/isingemu/studies/pilot_output_structure/boot.py   # boot_summary.json from the curves in RUN
```

Variants and seeds of the paper: F3 1, C4 1, C2 1, F5 1, F3h2 1, C4r5 1, C4h2 1, C4r5h2 1, F3 2, C4 2.
Released curves: `python $REPO/isingemu/studies/pilot_output_structure/boot.py $ISEMU_DATA/pilot_output_structure`
reproduces the released `boot_summary.json` (written to the working directory).
Smallest setting: the same commands with `configs/smoke.json` as `cfg.json` and `NTR=40` in the environment.
`$REPO` is the repository root; it must also be on `PYTHONPATH`.
