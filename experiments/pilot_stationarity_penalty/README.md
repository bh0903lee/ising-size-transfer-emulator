# Stationarity-penalty pilot

Question 1: one-step stationarity drift of the trained pilot nets; question 2: training with a stationarity penalty.
Code: `isingemu/studies/pilot_stationarity_penalty/`. Configuration: the output-structure pilot's
`experiments/pilot_output_structure/configs/main.json` (read by `s2d.py`). Inputs (nets, `data_train.pt`,
`data_val.pt`, curves) come from `$ISEMU_DATA/pilot_output_structure` and `$ISEMU_DATA/pilot_large_size`. Every script
takes `--out DIR` (default `$ISEMU_WORK/pilot_stationarity_penalty`). GPU required.

```
python $REPO/isingemu/studies/pilot_stationarity_penalty/run_drift.py [NET ...] --out DIR    # DIR/drift/drift_<net>.npz
python $REPO/isingemu/studies/pilot_stationarity_penalty/run_train.py MODEL LAMBDA SEED [warm] --out DIR
python $REPO/isingemu/studies/pilot_stationarity_penalty/run_train.py ref NAME --out DIR      # NAME = truth | pilot net
python $REPO/isingemu/studies/pilot_stationarity_penalty/analyze_drift.py --out DIR          # DIR/drift_summary.json
python $REPO/isingemu/studies/pilot_stationarity_penalty/analyze_train.py --out DIR          # DIR/train_summary.json
```

Runs of the paper: `run_drift.py` for all 12 nets; `run_train.py` for MODEL in F3, C4, LAMBDA in 0, 1, 10, 100 and
seeds 1, 2 (plus `warm` fine-tunes); `ref truth`, `ref F3_s1`, `ref C4_s1`, `ref C4r5_s1`. The analysis scripts
reproduce the released summaries when DIR holds the released `drift/`, `info/`, `curves/` and `train_stats.npz`.
Smallest setting: `run_drift.py F3_s1 --out DIR`.
