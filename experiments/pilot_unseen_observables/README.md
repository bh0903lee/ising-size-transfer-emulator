# Unseen-observables pilot

Observables not used in training (cluster sizes, structure factor, autocorrelation times, two-time correlations after a
quench) for the output-structure pilot's emulators and emulators retrained with frame spacing tau = 1, 4.
Code: `isingemu/lib/obs.py` and `isingemu/studies/pilot_unseen_observables/{run.py, analyze.py}`. Released nets come
from `$ISEMU_DATA/pilot_output_structure`, `$ISEMU_DATA/pilot_large_size` and `$ISEMU_DATA/pilot_unseen_observables/nets`.
Every command takes `--out DIR` (default `$ISEMU_WORK/pilot_unseen_observables`). GPU required.

```
python $REPO/isingemu/studies/pilot_unseen_observables/run.py eq NAME SEED TAU L --out DIR   # NAME = truth or a net
python $REPO/isingemu/studies/pilot_unseen_observables/run.py eq64 NAME SEED --out DIR
python $REPO/isingemu/studies/pilot_unseen_observables/run.py quench NAME SEED TAU L --out DIR
python $REPO/isingemu/studies/pilot_unseen_observables/run.py data TAU --out DIR             # frames with spacing TAU
python $REPO/isingemu/studies/pilot_unseen_observables/run.py train NAME SEED TAU --out DIR  # retrain on that data
python $REPO/isingemu/studies/pilot_unseen_observables/analyze.py --out DIR [--raw RAWDIR]   # DIR/results.json, curves.npz
```

Smallest setting: `run.py eq truth 0 2 16 --out DIR`, `run.py eq C4r5 1 2 16 --out DIR`, then `analyze.py --out DIR`.
