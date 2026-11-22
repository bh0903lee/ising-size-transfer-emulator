# Per-chain extracts: file schema

The extracts hold the per-chain quantities that the released score files were computed from, together with the exact
random-number-generator states at which the original scorers drew their bootstrap resamples. With them, every interval
statistic of a score file can be recomputed without the full prediction and reference arrays, and the recomputation
reproduces the released numbers (point values and interval end points within 1e-5 relative; most agree to rounding).

Where the files are:

- `results/extracts/contract0_periodic/` (in git): driven protocols, contract 0, the two periodic drives (`hyst_L128`,
  `hystslow_L128`), every method that the main-text contrasts use.
- `extracts/` in archive record A: all extracts, laid out as `extracts/<study>/<run>/`, plus an identical copy of
  `contract0_periodic/` (with the pilot runs, which are not in git).

How they were made: each extract run executed the original scorer of a run on a scratch copy of the run directory
(arrays and lock record linked read-only), recorded `RandomState.get_state()` immediately before every consuming call,
and checked that the score file it wrote equals the released one (byte content of the JSON values; see
`index.json` → `scorers[].score_compare`). The per-chain arrays were then derived from the same locked input arrays.

## Common header (every npz)

Every extract is an `npz` (compressed, `allow_pickle=False` loads it). Strings are 0-d or 1-d unicode arrays; JSON
objects are stored as a 0-d string holding JSON.

| Key | Type | Meaning |
|---|---|---|
| `schema` | str | file type, e.g. `periodic_chain_v1`, `periodic_rng_v1` (sections below) |
| `schema_version` | str | `isingemu-extract-v1` |
| `source_run` | str | public run name `<study>/<run>` whose locked files were read (`driven_protocols/contract0`, ...) |
| `source_files` | str[n] | the files read, relative to that run directory (`pred/emu_hyst_L128.npz`, `truth/truth_hyst_L128.npz`) |
| `source_sha256` | str[n] | sha256 of each file read. Predictions: equals the hash in the run's `LOCK.json` → `predictions`. Truth / reference: equals the hash in `truth/TRUTH_MANIFEST.json` → `files`. Both were asserted when the extract was built. |
| `lock_sha` | str | sha256 of the `LOCK.json` that binds the source file (the run's own lock; for truth files, the lock the truth was generated after) |
| `truth_lock_sha` | str | (periodic files) the `lock_sha` field stored inside the reference npz of that drive |

Level-2 integrity: `lock_sha` = sha256 of `records/<study>/<run>/LOCK.json` = `lock.lock_sha256` in the released score
file; `source_sha256` = the hash declared in that lock or truth manifest.

## `index.json` (one per extract folder)

```
{ "schema_version": "isingemu-extract-v1",
  "set": "<folder name>",
  "scorers": [ { "scorer": "<public module path>:<function>",
                 "source_run": "<study>/<run>",
                 "score_file": "results/<study>/<run>/<score file>",
                 "score_sha256_original": "<sha256 of the original score file>",
                 "score_compare": { "equal": true, "n_diffs": 0, "max_rel_diff": 0.0, "bytes_identical": ... },
                 "rng_file": "rng/<run>.npz", "rng_sha256": "...", "n_rng_events": N } ],
  "files": [ { "file": "<path in folder>", "sha256": "...", "bytes": n, "key": "hyst_L128", "method": "emu",
               "kind": "truth|pilot|prediction", "source_run": "...", "source_file": "...", "source_sha256": "...",
               "lock_sha": "...", "self_check": { "A_m": 1.0e-07, "A_e": 2.1e-07 } } ] }
```

`score_sha256_original` is the hash of the score file as the scorer wrote it. The copy under `results/` is sanitized
(paths), so its hash differs; its numbers are unchanged. `self_check` is the largest relative deviation between the
per-cycle loop areas rebuilt from the extract and the per-cycle areas in the score file (float32 averaging, about 1e-7).

## Periodic drives (driven protocols contracts 0–2, J2 contracts 0–2, TDGL, learned backbones, headline)

Folders:

| Folder | Scorer runs (rng files) | Chain files |
|---|---|---|
| `contract0_periodic/` (git and record A) | `rng/driven_protocols__contract0.npz` (driven-protocols score stage), `rng/baseline_tdgl__contract0.npz` (TDGL score stage), `rng/learned_backbones__protocols.npz` (backbones protocol score stage) | `<key>/<method>.npz` for `truth`, `emu`, `emu_s2`, `emu_s3`, `m3`, `m3c4`, `relax`, `fss_t`, `tdgl`, `dilres_s{1,2,3}`, `mpnn_s{1,2,3}`; record A also `pilot` and `small_L24` (the L=24 small-system run, input of `fss_t`; no scorer statistic uses it) |
| `driven_protocols/contract{1,2}/` | `rng/driven_protocols__contract{k}.npz` | as contract 0 without the TDGL and backbone methods |
| `driven_protocols_j2/contract{0,1,2}/` | `rng/driven_protocols_j2__contract{k}__protocols.npz` | as contract 0 without the TDGL and backbone methods |

`<key>` is `hyst_L128` or `hystslow_L128`. The TDGL and backbone score stages re-score the contract-0 reference and
kernel predictions together with their own method; their chain files therefore exist once, under the run that owns the
array (`source_run` in the header): `truth`, `pilot`, kernels, `relax`, `fss_t`, `small_L24` →
`driven_protocols/contract0`; `tdgl` → `baseline_tdgl/contract0`; `dilres_*`, `mpnn_*` → `learned_backbones/protocols`.
A replay of a scorer run takes each method's chain file from this folder by `(key, method)`, whatever its `source_run`.

### Chain file (`schema = "periodic_chain_v1"`), one per (key, method)

Extra header: `key` (str), `method` (str), `kind` (`truth` | `pilot` | `prediction`), `protocol` (JSON: `name`, `kind`,
`T_mid`, `amp`, `period`, `n_periods`, `rec_every`, `window_start`, ...).

Notation: nrec = records (1200), C = `n_periods`, W = window cycles (`window`, = `window_start .. C-1`; 16 cycles for
`hyst`, 11 for `hystslow`), h = len(W) // 2, F = records per cycle (period / (2 rec_every); 50 for `hyst`, 75 for
`hystslow`), B = chains (1320 for driven protocols, 1980 for J2). Cycle of record r: `c = (t[r] - 1) // period`.

| Key | Shape, dtype | Meaning (exact definition) |
|---|---|---|
| `t` | [nrec] int64 | record times (sweeps) |
| `T` | [nrec] float64 | applied temperature of each record's block |
| `window` | [len W] int64 | the prespecified cycle window W |
| `area_cycles` | [len W] int64 | cycles of the columns of `area_m`, `area_e` (= `window`) |
| `area_m` | [B, len W] float64 | rollout methods only. Signed shoelace area of chain i in cycle c: `a = (x·roll(v,-1) - v·roll(x,-1)) / 2` with x = `T` and v = float64(m_i²) over the records of cycle c (m_i² squared in float32 as the scorer does) |
| `area_e` | [B, len W] float64 | the same for the coarse energy `ec` |
| `wm2`, `wec` | [B] float64 | per-chain mean of m² (ec) over all records of the window cycles |
| `D_m`, `D_e` | [F, B] float32 | `phase_curves(t, m², W[-h:]) - phase_curves(t, m², W[:h])` per chain, computed exactly as the scorer (float32): input of the phase U-statistic |
| `curve_m2`, `curve_ec` | [nrec] | chain-mean curves exactly as the scorer computes them: rollout `(m**2).mean(1)`, `ec.mean(1)` (float32); deterministic methods `relax`, `fss_t` their `m2`, `ec` (float64). Deterministic files hold only these curves (no per-chain arrays). |
| `phase_a_m`, `phase_b_m`, `phase_a_e`, `phase_b_e` | [F], dtype of the curve | phase curves of `curve_m2` / `curve_ec` over the first (`W[:h]`) and last (`W[-h:]`) half of the window (the scale of the phase statistic) |

Identities (cycle area is linear in y before the absolute value):
- scorer cycle area of the chain mean, cycle `W[j]`: `A = |mean_i area_m[i, j]|`; for a resample `idx`:
  `|mean(area_m[idx, j])|`. Agreement with the score file's per-cycle `A_m`: about 1e-7 relative (`self_check`).
- window mean of an area: `mean_j |mean_i area_m[i, j]|`.
- window-mean m² (TDGL score field `window_mean_m2`): `float(curve_m2[np.isin(c, W)].mean())` reproduces it exactly;
  `mean(wm2)` agrees to about 1e-7.
- deterministic methods: cycle areas = shoelace of `curve_m2` / `curve_ec` vs `T` per cycle (no resampling).

### RNG file (`schema = "periodic_rng_v1"`), one per scorer run

Extra header: `scorer` (str), `calls` (JSON list, one entry per call of the cycles report, in call order). Each call:
`index`, `protocol` (name; with one size per periodic protocol the key is `<protocol>_L128`), `nb` (area-bootstrap
replicates, 1000), `pcfg` (stationarity settings: `min_cycles`, `delta_cycle`, `delta_window`, `delta_phase`,
`area_floor`, `nb` = 200 replicates of the stationarity bootstrap), `primary` (prespecified pair spec or null),
`replication` (unit list or null), `method_order` (all methods in the order the scorer iterates them: kernels, then
`relax`, `fss_t`), `rollout` ({method: true if per-chain}), `B` ({method: chains}), `B_truth`, `B_pilot`,
`first_event`, `n_events`.

Arrays: `rng_keys` [N, 624] uint32, `rng_pos` [N] int64, `rng_has_gauss` [N] int64, `rng_cached_gaussian` [N] float64
(restore event e with `rs.set_state(('MT19937', rng_keys[e], rng_pos[e], rng_has_gauss[e], rng_cached_gaussian[e]))`);
`event_call` [N] int64 (index into `calls`), `event_protocol` [N] str, `event_kind` [N] str, `event_target` [N] str.

Events of one call, in order (each state is the state immediately before the draws it labels, so every part can be
replayed on its own):
1. `cycles_report_entry` (target empty): state when the cycles report starts.
2. `periodic_test` / `pilot`: before the stationarity bootstrap of the pilot run (diagnostic; window is prespecified).
3. `periodic_test` / `truth`: before the stationarity bootstrap of the scored reference.
4. `periodic_test` / `<method>`: before each rollout method's stationarity bootstrap, in `method_order` (deterministic
   methods draw nothing and have no event). Only present when the reference passed.
5. `area_bootstrap`: before the paired loop-area bootstrap (present when the reference passed and at least one method
   is stationary).

The learned-backbones scorer calls the cycles report several times for `hyst_L128` (one call per prespecified primary
spec, each from the same starting state; `calls[].primary` names the pair); the first call's methods section is the one
stored in the score file's `protocols.hyst_L128.cycles`, the others give `primaries.<name>`.

### Replay (identical to the scorer)

`strat_resample(rs, n)`: if n % 3 == 0, for k = 0, 1, 2: `s = arange(k, n, 3)`, `idx[k::3] = s[rs.randint(0, len(s), len(s))]`;
otherwise `rs.randint(0, n, n)`.

Stationarity test of a rollout method (from its event state; `pcfg['nb']` replicates):
- statistics on window areas `A_j` (chain-mean, j over W, c = 0..len(W)-1): `den = max(|mean A|, area_floor)`;
  `slope = polyfit(c, A, 1)[0] / den`; `half_change = (mean A[-h:] - mean A[:h]) / den`; for m and e; plus `A_m`, `A_e`
  (window means). Point values on all chains; per replicate `j = strat_resample(rs, B)` and the same statistics on
  `|mean(area[j, :], 0)|`. CI = `np.percentile(reps, [2.5, 97.5])`. Pass: both CI ends within ±`delta_cycle` (slopes)
  and ±`delta_window` (half changes).
- phase statistic (no resampling): `S = D.sum(1)`, `Q = (D**2).sum(1)` (float32 as in the scorer),
  `U = mean((S² - Q) / (B (B-1)))`; jackknife `Uj = mean(((S[:,None]-D)² - (Q[:,None]-D²)) / ((B-1)(B-2)), 0)`,
  `se = sqrt((B-1)/B · Σ (Uj - mean Uj)²)`; `scale = sqrt(mean((r - mean r)²)) + 1e-12`, r = concat(`phase_a`, `phase_b`).
  Pass: `U + 1.96 se <= (delta_phase · scale)²`. Reported value `sqrt(max(U,0)) / scale`; CI from `U ∓ 1.96 se`.
- deterministic methods: point statistics only (CI = point), phase `U = mean((b - a)²)`, se 0.
- `passed` = all six checks. The pilot and the reference use the same test (state from their events).

Paired loop-area bootstrap (from `area_bootstrap`; stationary methods `S` in `method_order`): point
`pt[n] = (Am - At, Am/At - 1, Ae - Et, Ae/Et - 1)` with window-mean areas on all chains. Per replicate:
`i = strat_resample(rs, B_truth)` (shared reference resample), then for each n in S that is a rollout,
`j = strat_resample(rs, B_n)`; deterministic methods keep their point areas. Interval for each component:
`paired_ci(point, reps) = point ± 1.96 · std(reps, ddof=1)` over finite replicates. Score fields: `dA_m`, `rel_A_m`,
`dA_e`, `rel_A_e` and `*_ci95`; `A_m_rel = |rel_A_m|`. Primary statistic (`calls[].primary.pair = [a, b]`, metric
`A_m_rel` → column 1): `d0 = |rel_a| - |rel_b|`, replicates `|rel_a,r| - |rel_b,r|`, same `paired_ci`; the replication
distribution applies this to each unit in `calls[].replication` against b. TDGL `d` (post-hoc interpretation) is the
primary point of the TDGL scorer run with pair `[emu, tdgl]`.

### Agreement and tolerance

Replaying every cycles report of the eight scorer runs from these files with the ported functions (`verify/`)
reproduces every stationarity decision (`passed`, all six checks) of the reference and of every method exactly. Every
number agrees within 1e-5 relative or within 1e-5 of its natural scale (scaled worst case 3.5e-6), where the scale is
1 for dimensionless statistics normalised by an area (`slope_*`, `half_change_*`, `rel_*`, `A_*_rel`, phase change,
primary contrasts) and the reference window-mean area (`truth_test.point.A_m` / `A_e`) for area-valued ones (`A_*`,
`dA_*`). The reason is that the scorer averages m² over chains in float32 before the shoelace sum, while the extract
averages per-chain float64 areas: the difference is about 1e-7 of an area, which is large *relative* to near-zero
differences such as the energy-loop `dA_e`, `slope_e` or `half_change_e` (up to 1e-3 relative there). All
magnetisation-loop statistics (`rel_A_m`, `dA_m`, their intervals, the primary contrasts, the replication units, TDGL
`d`) agree within 1e-5 relative. A verifier should therefore compare with `|got - ref| <= 1e-5 * max(|ref|, scale)`.

## amortized_family/main (archive `extracts/amortized_family/main/`)

Source run: `amortized_family/main` (no prediction lock; stage fingerprints and the FREEZE manifest; `lock_sha` empty).
The original summary stage was rerun with its output directory redirected to scratch (inputs symlinked); the
regenerated `summary.json` equals the released original byte for byte. The scorer is deterministic (delete-one-chain
jackknife; no random numbers anywhere). The per-temperature estimates below were captured inside `fam.score.Scorer`
(its `jackknife` / `stationarity` results), so they are the scorer's own arrays.

`source_files` / `source_sha256` (in both jackknife files): the 1,221 prediction files read (`pred/*.json` and their
per-chain `*.npz`), hashed at extraction (no lock declares them; the stage fingerprints in `summary.json` bind the
configuration, not file bytes).

### `truth_jackknife.npz` (schema `family_truth_v1`, one row per hold-out system x L; 33 rows)

`target` str, `L` int64, `nT` int64 (scored temperatures; arrays are padded to 5 with NaN / False), `n_chains`,
`T` [33, 5], `U4_est`, `U4_var`, `logm2_est`, `logm2_var` [33, 5] float64 (jackknife bias-corrected estimate and
jackknife variance of U4 and log m2), `stat_ok`, `frozen` [33, 5] bool (per-T stationarity of the truth).

### `pred_jackknife.npz` (schema `family_pred_v1`, one row per (target, L, scored key); 944 rows)

`target`, `L`, `key` (unit key as scored: `family_<mode>_s<seed>_r<rep>`, `gp_fss`, `gp_fss_tcscan`, `gp_fss_x<k>`),
`point_predictor` (bool: GP-FSS arms, variance 0, no stationarity), `nT`, `T`, `ok` (the prediction's requested-point
status mask), `U4_est`, `U4_var`, `logm2_est`, `logm2_var`, `stat_ok`, `frozen` (as above; for point predictors
`stat_ok` = True, `frozen` = False, variances 0).

### `unit_scores.npz` (schema `family_units_v1`, 944 rows = `summary.json` `method_scores`)

`method`, `seed` (-1 for GP-FSS), `rep` (-1), `target`, `L`, `split` (`interp` / `extrap`), `status`,
`stationarity_ok`, `coverage`, `D_U4`, `D2ex_U4`, `D_debiased_U4`, `Dnoise_U4`, and the same four for `logm2`.

### `context_curve.npz` (schema `family_ctxcurve_v1`, 75 rows of `ctxcurve.json`)

`mode`, `seed`, `target`, `split`, `n_ctx`, `rep`, `in_training_range`, `dJy`, `dJ2`, `z` [75, 4] (inferred code),
`U4_L128`, `m2_L128`, `roll_T` [75, 1]; header `fingerprint`.

### Recomputation (`fam/score.py`)

Per (target, L) and unit, with d = (est - truth_est)[ok], v = (var + truth_var)[ok]:
`D_U4 = sqrt(mean d^2)`, `Dnoise = sqrt(mean v)`, `D2ex, ci = excess_ci(d, v)`, `D_debiased = sqrt(max(D2ex, 0))`;
`degenerate` = any ok T with `frozen` or `var_U4 < 0.01 truth_var_U4` (per-chain units only); `stationarity_ok` =
truth `stat_ok` on all ok T and method `stat_ok` (or point predictor) and not degenerate. Pairs (`Scorer.pair`) use the
common mask `ok_a & ok_b` (at least `MIN_COMMON_FRAC` of the points) and `delta_ci` on (est - truth) differences.
`aggregate` (means / SDs over units per (method, target, L), all and headline = stationarity-passing) and
`m6_decision(pairs, split_of, M6_RULES)` then reproduce `summary.json` `aggregate` and `m6_decision`.
Verified at extraction: D_U4 recomputed from the two jackknife files equals `unit_scores.D_U4` for all 909 ok units
(max relative difference 0).

## driven_correlation_length (archive `extracts/driven_correlation_length/`)

Source run: `driven_correlation_length` (prediction lock `LOCK.json`, truth manifest `truth/TRUTH_MANIFEST.json`).
The extract was written from inside the original scorer (`dxi.Run`), so every stored array is the scorer's own
array (bitwise), not a recomputation. The regenerated `score.json` equals the released original byte for byte when
run with the default OpenBLAS thread count; with `OMP_NUM_THREADS=4` the chain-weighted matrix products (`ph @ w.T`)
and the baseline least squares sum in a different order and 3,941 floats differ by at most 6.4e-12 relative (all
floating-point; no label, state or count changed). Verifiers comparing with `score.json` must use a relative
tolerance (1e-9 is ample), not bitwise equality.

Note on the plan schema. §4.3 of the plan foresaw per-chain *time-averaged* `S1[B]`, `S2[B]`, `m2[B]` and a per-chain
shell spectrum `Sk[B, J]`. That is not what the estimators consume: every correlation-length statistic is computed per
phase of the drive cycle from per-chain phase curves (bootstrap weights act on the chain axis), and `r_half` uses the
chain-mean spectrum only. The extract therefore stores per-chain phase curves `[n_phase, B]` and the chain-mean
phase spectra. This makes the extract about 0.4 GB instead of about 20 MB (archive only; nothing of it goes to git).

### Files

One run = one (role, P, L); role in `truth`, `small`, `emu_s1..3`, `mpnn_s1..3` (`emu_s1` also at L = 256 for
P = 1600, 3200, 6400). Layout `P<P>/<role>_L<L>.npz`, plus
- `P<P>/<role>_L<L>_Sk.npz` for every role except `small` (spectra for `r_half`);
- `P<P>/small_L<L>_mwin.npz`, `P<P>/small_L<L>_ecwin.npz` for the small systems (per-chain window records for the
  tier-B baselines).
`index.json` lists every file with sha256, bytes, role, P, L, source file and its source sha256.

### Header (all files)

`schema` (`xi_run_v1`, `xi_spectrum_v1`, `xi_small_window_v1`), `schema_version`, `source_run`, `source_files`
(run-relative npz read, e.g. `truth/truth_P200_L128.npz`), `source_sha256` (asserted equal to `LOCK.json`
`predictions[...]` for predictions and to `TRUTH_MANIFEST.json` `files[...]` for truth), `lock_sha` (sha256 of the run's
`LOCK.json`), `truth_lock_sha` (the truth npz `lock_sha`; empty for predictions), `role`, `P`, `L`, `B` (chains),
`key` (JSON `[role, P, L]`), `boot_label` (`driven_xi_boot`), `nboot` (400), `seeds` (JSON, see below),
`protocol` (JSON: `name, kind, T_mid, amp, period, n_periods, rec_every, burn, window_start`).

### `xi_run_v1` arrays

| name | shape, dtype | meaning |
|---|---|---|
| `t` | [nrec] int64 | record time (sweeps) |
| `T` | [nrec] float64 | applied block temperature |
| `window` | [n_W] int64 | cycle window W = window_start .. n_periods-1 |
| `ph_m2`, `ph_m4` | [n_phase, B] float64 | `phase_curves(t, m^2 (m^4), p, W)` with m cast to float64 (= `Run.ph['m2']`, `['m4']`) |
| `ph_S10`, `ph_S20` | [n_phase, B] float64 | phase curves of the lowest two non-zero axial structure-factor modes (`Run.ph['S10']`, `['S20']`) |
| `m_bar` | [B] float64 | `Run.ph['m'].mean(0)`: per-chain window mean of m (enters only `mw`, linearly) |
| `area_m2` | [B, n_W] float64 | signed shoelace area per chain and window cycle of y = float64(m)^2 against `T` (cycles listed in `area_cycles`) |
| `area_cycles` | [n_W] int64 | = `window` |
| `stat_*` | periodic schema | `periodic.chain_arrays` of the raw float32 `m`, `ec` (inputs of the diagnostic `proto.periodic_test` stationarity): `stat_area_m`, `stat_area_e` [B, n_W], `stat_wm2`, `stat_wec` [B], `stat_D_m`, `stat_D_e` [n_phase, B] float32, `stat_curve_m2`, `stat_curve_ec` [nrec] float32, `stat_phase_a_m/b_m/a_e/b_e` [n_phase] |
| `win_rec` (small only) | [n_wrec] int64 | record indices inside the window |

`n_phase = period / (2 rec_every)`. Not stored: `s0`, `s1` phase curves (they feed only the diagnostic `R_B1_range`),
the `S11/S30/S40` modes (not used by the scorer).

### `xi_spectrum_v1` arrays

`Sk_ph`, `SkA_ph` [n_phase, l, l/2+1] float64 (l = L/2): `phase_curves` of the stored chain-mean `Sk` and of the
group-A mean `SkA`; `nA` int (chains with `(c // 3) % 2 == 0`); `R_half`, `R_half_A`, `R_half_B` [n_phase] float64 =
`r_half(Sk_ph, l)`, `r_half(SkA_ph, l)`, `r_half((B Sk_ph - nA SkA_ph) / (B - nA), l)` (asserted equal to the scorer).

### `xi_small_window_v1` arrays

`m_win` or `ec_win` [n_wrec, B] float32: the stored per-chain `m` / `ec` at the window records (exact copies);
`win_rec` [n_wrec] int64.

### RNG (no shared stream)

Every random draw is from its own `RandomState(seed)`; `seeds` holds the integers already reduced mod 2^32:
- `boot`: `seed_of('driven_xi_boot', role, P, L) % 2**32`; the run's bootstrap weights are
  `w[b] = bincount(strat_resample(rs, B), minlength=B) / B` for b = 0..nboot-1 (400 draws, in order, from one stream).
  The same `w` is used for every statistic of the run.
- `periodic`: `seed_of('driven_xi_boot', 'periodic', role, P, L) % 2**32`, the stream of `proto.periodic_test`
  (stationarity diagnostic; `cfg['periodic']`, nb = 200).
- `halves` (truth only): `seed_of('driven_xi_boot', 'halves', 'floor', P, L) % 2**32`: `n_halfsplit` = 100
  `strat_halves(rs, B)` draws in order (noise floor).
`seed_of(*lab)` = first 8 bytes (little endian) of sha256(repr(lab)) mod 2^62.

### Recomputation (dxi `quant`, weights w [n, B] rows summing to 1; point estimate w0 = 1/B)

- `m2 = ph_m2 @ w.T`, `m4 = ph_m4 @ w.T`, `m2w = m2.mean(0)`, `mw = m_bar @ w.T`, `U4 = 1 - m4 / (3 m2^2)`.
- `A = mean over W of |area_m2 @ w.T|` (per replicate; linear identity, agrees with the scorer to rounding).
- `S1 = ph_S10 @ w.T`, `S2 = ph_S20 @ w.T`, `xi = xi12(S1, S2, l)`, `rho = S1 / S2`, l = L/2;
  `xi2 = sqrt(l^2 m2 / S1 - 1) / sin(pi / l)` where `U4 < 0.1` and positive.
- Phase states, `xi_valid_max` (pointwise interval at the selected phase, percentile), simultaneous band
  (`sim_band`), ratios to 24 / 128 / 10, s exponents `-(log m2_b - log m2_a) / log(L_b / L_a)` on independent runs,
  model errors `E_m2`, `r = A_model / A_truth - 1`, `m2_ratio`, `E_xi`, `xi_ratio`, noise floors and paired contrasts
  follow `dxi.py` (`truth_block`, `model_block`, `noise_half`, `floor_of`, `paired`, `err_ci`); errors and paired
  contrasts use point +- 1.96 SD, descriptive quantities percentile intervals.
- Tier-B baselines: per replicate, the chain-weighted small-system curves `float64(m_win)^2 @ w.T` and
  `float64(ec_win) @ w.T` (window records only; the baselines are pointwise in time and the scorer only uses window
  phases and window cycles) go through `base_curves` (FSS_t, sa, two, cross); the truth replicate j is paired with the
  small-system replicate j.
- Not recomputable from the extract: `reproducibility_I9` rows (they re-run the estimators on the driven-protocols and
  backbone runs; level 1 checks their aggregate counts), `R_B1_range` (diagnostic).

## Test fixtures (`tests/fixtures/`)

Golden fixtures produced by the original study code on CPU. They let the tests check that the released code and the
re-implemented verification functions (`verify/`) reproduce the original computations.

### Layout

```
tests/fixtures/
  MANIFEST.json         schema 'isingemu-fixtures-v1'; one entry per file
  models/*.npz          model fixtures: the released code must reproduce every output array bitwise
  ports/*.npz           port goldens: inputs and outputs of the original functions that verify/ re-implements
```

### File format

Every fixture is a plain `.npz` (load with `np.load(path)`; no pickles). Keys:

- `in_*`: inputs of the call. Scalars are 0-d arrays. JSON-valued inputs end in `_json` and are 0-d unicode arrays;
  decode with `json.loads(str(z[key]))`.
- output keys: listed in the entry's `outputs`. Outputs ending in `_json` are JSON strings of the original return value
  (tuples written as lists, NaN as `NaN`, numpy scalars as Python numbers). Compare them after `json.loads`.
- `meta_json`: the same metadata as the MANIFEST entry, without the hash.
- Model fixtures also carry the network weights they use (`w.<param>`, `m3.w.<param>`, `m3c4.w.<param>`, `p.<param>`), so no
  data download is needed.

MANIFEST entry fields: `file`, `sha256`, `bytes`, `original` (released module path and functions, layout of the release
tree), `port` (the re-implemented verify function(s), `null` for model fixtures), `call` (the exact call that produced the
outputs, in terms of the npz keys), `inputs`, `outputs`, `tolerance`, `device` (`cpu`), `torch_threads` (1), `notes`.

### How the fixtures were made

- `CUDA_VISIBLE_DEVICES` empty, `H2H_DEVICE=cpu`, the coarse emulator module's `DEV` set to `cpu`,
  `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, BLAS thread count 1.
- Random streams are the named streams of the code itself (`gen(*label)` / `seed_of(*label)`, `make_gen(*label)`) or
  `numpy.random.RandomState(seed)` with the seed stated in `call`.
- Two runs of the generator produce byte-identical files except `models/gpfss_fit.npz` (see its tolerance).

### Tolerances

- Model fixtures: bitwise equality of every output array (same dtype and shape), run on CPU with one torch thread.
- `models/gpfss_fit.npz`: relative 1e-5 on the model status, parameters, scaled-coordinate support and every prediction;
  the optimiser diagnostics and the GP state are not compared (the multistart optimiser is not bitwise reproducible
  between processes).
- Port goldens: exact float equality after `json.loads`; a port that reorders a floating-point sum may use 1e-12 relative.
  NaN positions must match.

### Model fixtures

| File | Original code | What is checked |
|---|---|---|
| `models/micro_ising_steps.npz` | `lib/h2hlib/sim.py` `Micro`, `coarse`, `coarse_energy`, `micro_energy`, `gen`, `seed_of` | heat-bath sweeps (two-colour, four-colour with J2 = 0.5, bond mode with a temperature field), coarse field and energies |
| `models/legacy_ising_steps.npz` | `lib/legacy_core/sim.py` `IsingSim`, `make_gen`, `coarse` | sweeps of the older simulator (J2 = 0 and 0.15) |
| `models/emulator_sample.npz` | `lib/coarse_emulator.py` `Emu`; `lib/h2hlib/kernels.py` `FieldEmu`, `ParamKernel`; `lib/h2hlib/rollout.py` `kernel_init_eq`, `eq_curve` | emulator samples, logits and NLL with the released contract-0 checkpoint (weights embedded), the two parametric kernels, equilibrium curves of emulator and microscopic reference |
| `models/quench_meter.npz` | `lib/quench_meter.py` `shell_map`, `Q2Meter`, `R_from_sums` | shell structure factor and the R sums |
| `models/gpfss_fit.npz` | `lib/fsslib/fss.py` `fit_model`, `predict` | one polynomial and two GP fits on synthetic rows and their predictions |
| `models/tdgl_step.npz` | `studies/baseline_tdgl/tdgl.py` `TDGLKernel`, `init_thirds`, `static_sample` | two TDGL kernel steps with the released fit parameters; Metropolis statics |
| `models/potts_step.npz` | `studies/potts/pottslib/sim.py` `PottsMicro` and the coarse observables | Potts heat-bath sweeps, block codes, order parameter, energies |
| `models/factorial_estimator.npz` | `studies/structure_objective_factorial/exact2x2.py`, `fcore.py`, `rollout_stats.py` `R1Objective`, `gate_estimator.py` `metrics` | the estimator check on the exact 625-state system: exact kernel moments, exact gradient, three stochastic estimator updates and their metrics (reduced settings, see notes) |
| `models/family_forward.npz` | `studies/amortized_family/fam/model.py` `FamilyModel` | set-encoder system code, conditioning, logits, per-sample NLL and one sampled step (seeded parameters embedded) |

### Port goldens

| File | Original functions | Port |
|---|---|---|
| `ports/periodic.npz` | `studies/driven_protocols/proto.py` `schedule`, `cycle_of`, `cycle_areas`, `phase_curves`, `periodic_stats`, `phase_u`, `periodic_test` (rollout and point mode), `errors`, `cycles_report` | shoelace cycle area, cycle index, phase U-statistic with jackknife, periodic-stationarity decision, paired window contrasts with the primary statistic and the replication distribution, RNG state after a test |
| `ports/resampling.npz` | `lib/h2hlib/score.py` `strat_resample`, `strat_halves`, `paired_ci`, `moments` | stratified resampling (n divisible and not divisible by 3), halves, point-centred interval, `RandomState.set_state` replay, chain-bootstrap means |
| `ports/holm.npz` | `studies/learned_backbones/mlb.py` `holm`; `studies/structure_objective_factorial/analysis.py` `holm` | Holm adjusted p-values (both variants, including an incomplete family) |
| `ports/spearman_bootstrap.npz` | `reference/diag_model_zoo/zoo_primary/analysis.py` `spearman`, `rank_boot`, `ci` | Spearman with non-finite entries ranked worst; model-resampling bootstrap (`np.random.default_rng`); quantile intervals |
| `ports/correlation_length.npz` | `studies/driven_correlation_length/driven_xi.py` `xi12`, `r_half`, `ci`; per-key seeded bootstrap weights as in `Run.__init__` | second-moment correlation length, half-height radius, percentile and point-centred intervals |
| `ports/tdgl_residuals.npz` | `studies/baseline_tdgl/fit.py` `static_loss`, `quench_resid`, `tau_resid` | standardized TDGL residuals |
| `ports/factorial_statistics.npz` | `studies/structure_objective_factorial/analysis.py` `analyze` (C1–C5, H3, Holm); H5 rank correlation with a joint seed bootstrap | factorial confirmatory statistics on a synthetic table of the registered design; H5 with 400 replicates |
| `ports/family_scoring.npz` | `studies/amortized_family/fam/score.py` `jackknife`, `excess_ci`, `delta_ci` | bias-corrected jackknife, D(U4), excess interval, paired delta interval |

The exact call for each file, with argument names mapped to npz keys, is in its MANIFEST entry (`call`).

## Chain-array extracts: matched comparison, learned backbones (matched run), temperature gradient, Potts equilibrium

Runs and folders (archive record A, `extracts/<study>/<run>/`):

| Folder | Scorer that produced the released score file | Released score file |
|---|---|---|
| `matched_comparison/contract{0,1,2}` | matched-comparison score stage (`score_eq`, `score_quench`) | `score.json` |
| `learned_backbones/matched` | backbones matched-run score stage (`score_eq`, `score_quench` over the contract-0 methods plus the backbone units) | `score_i5.json` |
| `temperature_gradient/contract{0,1,2}` | gradient score stage (`score_geometry` per geometry and truth mode) | `score.json` |
| `potts/equilibrium` | Potts equilibrium score stage (`score_eq`) | `score.json` |
| `potts/periodic` | Potts periodic score stage; same layout as the driven-protocol periodic extracts (see that section) | `score.json` |

Each folder holds `index.json`, `rng.npz`, `prediction/<name>.npz` and `truth/<name>.npz`.

### Array files (`schema = "chain_arrays_v1"`)

One npz per locked input array file that the scorer read, named after the source file (`pred/emu_s1_eq_L128.npz` ->
`prediction/emu_s1_eq_L128.npz`; `truth/eq_L64.npz` -> `truth/eq_L64.npz`). Every array of the source npz is copied
verbatim: same key, shape, dtype (float32 stays float32) and chain order (chains are stratified on `c % 3` by the
bootstrap, so the order matters). The only array not copied is the source's `lock_sha` string, which moves into the
header field `truth_lock_sha`.

Header fields (0-d or 1-d string arrays): `schema`, `schema_version`, `source_run`, `source_files` [1], `source_sha256` [1]
(equals the LOCK.json `predictions` hash for predictions, the TRUTH_MANIFEST `files` hash for truth; asserted at build
time), `lock_sha` (sha256 of the run's LOCK.json), `kind` (`prediction` | `truth`), `arrays` (list of the array keys),
and for truth `truth_lock_sha` (the `lock_sha` stored in the truth npz; equals `lock_sha`).

Array keys by source type (nT = temperatures of the size grid, B = chains, nt = quench record times, X = columns):

| Source | Arrays |
|---|---|
| equilibrium, matched / backbones (`*_eq_L{L}`, `truth/eq_L{L}`) | `Ts[nT]` f64; `m2`, `m4`, `mabs`, `ec` [nT, B] f32 (per-chain time means of m^2, m^4, |m|, coarse energy); `m2_h1`, `m2_h2`, `m4_h1`, `m4_h2` [nT, B] f32 (first/second half of each chain's record, input of the stationarity diagnostic); `half[nT]` f32 |
| equilibrium, Potts (`*_L{L}`, `truth/eq_L{L}`) | the same keys in f64; truth also `nrec_cell[nT]` i64, `extended[nT]`, `unavailable[nT]` bool |
| quench (`*_quench_L{L}`, `truth/quench_L{L}`) | `t[nt]` i64; `m[nt, B]` f32 (per-chain magnetisation; the scorer uses `log mean_B m^2`); `ec[nt, B]` f32 |
| GP-FSS points (`gpfss_points`) | per L: `T_L{L}`, `U4_L{L}`, `m2_L{L}`, `sdU4_L{L}`, `sdlogm2_L{L}` f64, `status_L{L}` i64, `promised_L{L}` bool |
| dynamic-scaling quench baseline (`m4`, from the locked `pred/m4.json`) | `t[nt]`, `logm2_L{L}[nt]` f64 |
| gradient profiles (`<method>_<geometry>`, `truth/truth_{site,bond}_<geometry>`) | `a[B, X]`, `q[B, X]` f32 (per-chain column profiles: the array `k['a']` of `score_geometry`, and its second-moment analogue `q`); `m2[B]` f32; `a_h1`, `a_h2`, `q_h1`, `q_h2` [B, X] f32 (half-record profiles for the stationarity diagnostic) |
| gradient classical point predictions (`lea_fair_*`, `lea_xi_*`, `lea_selected_*`) | `a[X]` f64; `lea_fair` also `fallback[X]` bool |
| gradient homogeneous reference (`truth/hom_<geometry>`) | equilibrium keys above for the homogeneous runs (`Ts[nT]`, `m2`, `mabs`, ... [nT, B] f32) |

`learned_backbones/matched` contains only the backbone units' arrays (`dilres_s{1,2,3}`, `mpnn_s{1,2,3}`); its truth,
emulator/kernel predictions, GP-FSS points and `m4` are those of `matched_comparison/contract0` (`index.json` field
`external_inputs`).

### RNG file (`rng.npz`, `schema = "rng_events_v1"`)

States are `RandomState.get_state()` tuples stored as `rng_keys[N, 624]` uint32, `rng_pos[N]`, `rng_has_gauss[N]` i64,
`rng_cached_gaussian[N]` f64; restore event i with
`rs.set_state(('MT19937', rng_keys[i], rng_pos[i], rng_has_gauss[i], rng_cached_gaussian[i]))`.
Per event: `event_label` (context), `event_method` (`construct`: the generator was created with `event_seed`;
`randint`: state immediately before the first `randint` draw in that context = start of the chain bootstrap;
`permutation`: state immediately before the first `permutation` draw in that context = start of the half-split noise
floor). `index.json` repeats the event list.

Replay order inside each context (identical to the scorer):

- `score_eq` (labels `score_eq`; seed 20261014): for each of `nb` (= 1000) replicates, first the truth resample of every
  size L in increasing order (`strat_resample(rs, B_truth[L])`), then for every rollout method in the method order of the
  score file's `equilibrium.summary` (point methods such as `gpfss` are skipped) and every L, `strat_resample(rs, B)`.
  `strat_resample`: when B % 3 == 0, for k = 0, 1, 2 the stratum `s = arange(k, B, 3)` is resampled with
  `s[rs.randint(0, len(s), len(s))]` and written to positions `k::3`; otherwise `rs.randint(0, B, B)`. Then the noise floor:
  for every method and every L whose own mask is non-empty, 200 half splits `strat_halves(rs, B_truth[L])` (per stratum
  `rs.permutation(arange(k, B, 3))`, first half to a, second half to b). The truth-stationarity statuses that mask cells
  come from a separate generator (seed 20261018, one per call of the diagnostic) and are copied from the released score
  file (`per_T.L{L}.truth_status`); they can also be recomputed from the `*_h1/_h2` arrays.
- `score_quench` (label `score_quench`; seed 20261015): per replicate, for every L in increasing order
  `rs.randint(0, B_truth, B_truth)`, then for every rollout method (order of `quench.summary`) and every L
  `rs.randint(0, B, B)` (unstratified); then per L, 200 `rs.permutation(B_truth)` half splits.
- Gradient (one shared generator, seed 20261016, label `stage_score` for its construction): `score_geometry` is called
  for every geometry in the config order and, within it, every truth mode (`site`, `bond`); `index.json` field
  `score_geometry_call_order` gives the order and the event labels `score_geometry:<geometry>:<n>` number the calls.
  Inside a call: `nb` (= 1000) replicates, each `strat_resample(rs, B_truth)`, then one `strat_resample` per kernel method
  in the config `kernels` order, then `strat_resample(rs, B_hom)` for the homogeneous reference; then 100
  `strat_halves(rs, B_truth)`. The recorded `randint` state of each call is the state at its bootstrap start, so each
  (geometry, mode) can be replayed independently.

### What the released statistics are recomputed from

- Matched / backbones / Potts equilibrium: per-cell `m2 = mean_B m2`, `U4 = 1 - mean_B m4 / (3 (mean_B m2)^2)`,
  `chic = L^2 (mean_B m2 - (mean_B mabs)^2) / T`; errors `E_m2` (mean |m2_p/m2_t - 1| over the masked cells), `E_U4`
  (RMS of U4 differences), paired deltas and `pair_contrasts` (point +- 1.96 bootstrap SD of the paired replicate
  differences), noise floors; quench `Eq_L = mean_t |log mean_B m_p^2 - log mean_B m_t^2|`.
- Gradient: half profiles of `mean_B a` and `mean_B q` per method and truth mode, the metrics `E_a`, `E_q`, `dX50`,
  `dW1090_rel`, `dX0_tanh`, `dW_tanh_rel`, deltas vs `emu`, `paired_vs_classical` (classical minus method on the same truth
  resample), rank stability and noise floors.

## structure_objective_factorial/main (archive `extracts/structure_objective_factorial/main/`)

Source run: `structure_objective_factorial/main` (no prediction lock; the design is registered and frozen by the
FREEZE manifest, so `lock_sha` is empty). The original `summarize.py` (which calls `analysis.analyze`) was rerun on a
scratch copy of the run directory; the regenerated `summary.json` equals the released original byte for byte. The
evaluation table is captured from the argument `analysis.analyze` received.

### `eval_units.npz` (schema `factorial_units_v1`, 1,625 rows: every stage-A and stage-B evaluation)

| name | shape, dtype | meaning |
|---|---|---|
| `struct` | [N] str | structure, e.g. `rf5_ar4_h2` (receptive field, autoregressive order, history) and the control variants |
| `arm` | [N] str | `nll`, `nllm`, `r1`, `nllm_r1` |
| `seed` | [N] int64 | training seed (random block) |
| `L` | [N] int64 | evaluation size (16, 32, 64; 128 for stage B) |
| `P1` | [N] float64 | D_L(U4) (`metrics.D_U4`); NaN for failed models |
| `P2` | [N] float64 | 100 |Tc_rel_m2| (percentage points) |
| `floor` | [N] float64 | equal-sample truth floor of D(U4) at L |
| `nonstationary`, `failed` | [N] bool | flags as used by `cell_pass` |
| `Tc_rel_m2` | [N] float64 | signed |
| `D_U4_ci` | [N, 2] float64 | stored interval of D(U4) |
| `selected_series` | [5, 4, 3] float64 | per seed, the selected cell's (L, P1, floor) at L = 16, 32, 64, 128 (input of the descriptive selected-cell slope) |

Header extras: `analysis_cfg` (JSON: the analysis block of the config with `floor0` filled in, exactly as passed to
`analyze`; `delta_*` margins are resolved from `floors` inside `analyze`), `selected` (JSON, `selection.chosen`),
`floors` (JSON, L -> truth floor), `seeds`, `source_files` = the 1,625 `done/eval_*.json` markers with their sha256.

Recomputation: build `tab[(struct, arm, seed, L)] = dict(P1, P2, floor, nonstationary, failed)` and apply
`analysis.analyze(tab, analysis_cfg, selected, selected_series-as-dict, floors)`: C1/C2 (`c_contrast`: per-seed mean
over the 8 stage-B structures of P(nllm_r1) - P(nllm) at L = 128, one-sample t, df = 4), C3 (`c3_interaction`:
y = log(P1 + floor0) over rf x ar x hist x seed at L = 64, ar:rf against seed x ar:rf), C4 (TOST, hist 2 vs 1,
ar = 4, rf >= 5, L = 64), C5 (per-seed mean slope over the stage-B structures, sizes 16, 32, 64, 128, one-sided t),
H3 (non-inferiority on the six good structures), Holm over C1-C5, `cell_pass` (U4 < 0.03 and Tc < 5 pp in every seed).
No random numbers: all tests are closed-form t / F tests. `analysis.common_truth_bootstrap` (seed 0, line 367-372) is
not called by the production summary, so no bootstrap stream exists.

### `fine_units.npz` (schema `factorial_fine_v1`, 515 rows: every fine-tuning run)

`job`, `struct`, `arm` (str), `seed` (int64), `val_nll`, `val_nll_se`, `val_nll_Tc`, `val_nll_Tc_se`,
`mean_grad_ratio`, `ema_grad_ratio_final` (float64; NaN where the marker has none, i.e. runs without R), `r1` (bool).
Source: `done/fine_*.json` markers (sha256 listed). Used by the H5 rank correlation (Spearman of seed-mean `val_nll`
vs L = 64 P1) and the gradient-ratio diagnostics.

### `fine_trainlog.npz` (schema `factorial_trainlog_v1`, 240 runs with the R objective)

`job` [240] str; `cos`, `R_unbiased`, `ratio` [240, 1000] float64: per-iteration gradient cosine, unbiased R estimate
and per-iteration gradient-norm ratio from `<job>/trainlog.json` (each file's sha256 asserted equal to the one recorded
in its done marker `outputs`). Replaces the 112 MB of trainlogs. The diagnostics are run means (`cos`), means of the
first / last 50 iterations of `R_unbiased`, `R_unbiased[0]`, `max R_unbiased[1:21]`, and medians / percentiles over runs.
