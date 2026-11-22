# Exact-enumeration pilot

Exact coarse dynamics of the microscopic heat-bath sampler on 4 x 4 (S44) and 4 x 6 (S46) lattices, and KL projections
onto the emulator output families. Code: `isingemu/studies/pilot_exact_enumeration/`. CPU only. Every script takes
`--out DIR` (default `$ISEMU_WORK/exact_enumeration`).

```
python $REPO/isingemu/studies/pilot_exact_enumeration/run_exact.py 44 --out DIR     # all temperatures; 46 for S46
python $REPO/isingemu/studies/pilot_exact_enumeration/mechanism.py --out DIR
python $REPO/isingemu/studies/pilot_exact_enumeration/mc_check.py --out DIR         # sampler vs exact (statistical)
python $REPO/isingemu/studies/pilot_exact_enumeration/analyze.py --out DIR          # DIR/summary.json and tables
```

Smallest setting: `run_exact.py 44 2.2691853 --out DIR` (one temperature).
