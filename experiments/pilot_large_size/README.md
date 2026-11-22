# Large-size pilot

Rollouts of the output-structure pilot's emulators at L = 64, 128 and two more C4r5 seeds.
Code: `isingemu/studies/pilot_large_size/{run2b.py, analyze2b.py}`. `run2b.py` reads `cfg2b.json` from the working
directory and writes there; nets not trained there are read from `$ISEMU_DATA/pilot_output_structure`. GPU required.

```
mkdir RUN && cp experiments/pilot_large_size/configs/main.json RUN/cfg2b.json && cd RUN
python $REPO/isingemu/studies/pilot_large_size/run2b.py truth 64          # truth L | train NAME SEED | roll NAME SEED L
python $REPO/isingemu/studies/pilot_large_size/run2b.py train C4r5 2       # needs data_train.pt / data_val.pt in RUN
python $REPO/isingemu/studies/pilot_large_size/run2b.py roll C4r5 1 64
python $REPO/isingemu/studies/pilot_large_size/analyze2b.py                # summary2b.json from the released curves
```

`analyze2b.py` reads the curves of both pilots from the data root and reproduces the released `summary2b.json`.
Smallest setting: `configs/smoke.json` as `cfg2b.json`, then `run2b.py truth 64` and `run2b.py roll C4r5 1 64`.
