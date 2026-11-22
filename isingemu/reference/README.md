# Reference code

The folders below hold the code of the diagnostic studies and of the phi6 baseline. They have no runner; their numbers
are verified from the released results (`verify/`). The modules import and their core functions run, as checked by
`tests/reference/`.

Import a folder through the bootstrap, which puts the folder and its dependencies on `sys.path`:

```python
import isingemu
isingemu.use('diag_tc_precision')
import tc
```

Relative data paths in the configurations are resolved below the data root (`$ISEMU_DATA`, default `data/store`);
outputs go to the directory given on the command line or below `$ISEMU_WORK`.

| Folder | `use()` key | Content |
|---|---|---|
| `diag_calibration/` | `diag_calibration` | Calibration experiment. The code is `isingemu/lib/legacy_core/` (simulator, jobs, calibration numerics, analysis); this folder holds its configuration. |
| `diag_relaxation_modes/` | `diag_relaxation_modes` | `dyn.py`: structure factor and mode-resolved relaxation times of the calibrated emulator. |
| `diag_tc_precision/` | `diag_tc_precision` | `tc.py`: precision of the critical-point alignment; `post_tc_supplement.py`, `item4_eext_diff.py`: supplementary analyses of its results. |
| `diag_single/` | `diag_single` | `trust_size.py` (trust-size predictor), `two_size.py` (two-size calibration), `interpolation_check.py` (interpolated vs direct prediction curves); all build on `tc.py`. |
| `diag_model_zoo/` | `diag_model_zoo` | Model-zoo studies (`zoo_primary`, `zoo_heldout`, `zoo_recal`, `zoo_natural`) and the power analysis (`power/`). |
| `diag_quench/` | `diag_quench` | `quench_study/`: quench experiment with macroscopic observations. |
| `baseline_phi6/` | `baseline_phi6` | phi6 field-theory baseline: model, fitting, scoring, convergence (`phi6*.py`, `pre_fit.py`, `pre_convergence.py`) and the native sampler `cpp_phi6.cpp`. Build it with `g++ -std=c++17 -O3 -fPIC -shared cpp_phi6.cpp -o $ISEMU_WORK/phi6/libphi6.so` (or set `PHI6_LIB`). |
