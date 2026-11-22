# Numbers without a recompute route

Manuscript snapshot `e34a1f19`. `python -m verify.verify_all --level 1|2` checks every other
number listed in `verify/expected_values.json`. This file lists, with the reason, every manuscript number that
is not recomputed from released files. It is generated with the expected values; regenerate both after any
manuscript change.

## Summary

| Category | Count |
|---|---|
| Script-generated values used in the manuscript | 1126 |
| ... recomputed at level 1 from released aggregates | 1053 |
| ... recomputed at level 2 from per-chain extracts (record A) | 25 |
| ... values quoted from planning documents written before the runs (not results) | 3 |
| ... without route (listed below) | 45 |
| Typed result numbers: abstract, main text, main-text tables, all figure captions | 179 |
| ... with a recompute route | 170 |
| ... without route (listed below) | 9 |
| Typed numbers in supplementary text and tables (not parameters) | 1591 |
| ... with a recompute route | 84 |
| ... checked at the aggregate level only (listed below by line) | 1507 |

Typed numbers were classified automatically as parameter or result (design values such as sizes, periods,
seeds and counts of the design are parameters) and the classification of the main text was reviewed by hand.
Supplementary numbers are classified automatically only, so the supplementary list below may include some
design values.

## Script-generated values without route

| Key | Reason |
|---|---|
| `cost.backbones` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.backbones.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.backbones.nresumed` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.backbones.resumed` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.cal.ext` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.cpu` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.dynexp` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.dynexp.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.dynexp.noom` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.dynexp.oom` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.a` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.dup` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.dup.h` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.extra` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.failed` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.failed.h` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.open` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.stopped` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.att.stopped.h` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.b` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.est.a` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.est.b` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.est.b.sel` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.ratio` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.f.ratio.b.l128` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.family` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.gradient.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.j2.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.matched.ratio` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.matched.s0` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.matched.s1` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.matched.s2` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.matched.tot` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts.failed.min` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts.other.min` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts.other.n` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.potts.seg` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.replication.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.tdgl.est.hi` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.tdgl.est.lo` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `cost.wp.est` | job-hours from scheduler logs, queue state or planning documents that are not released |
| `matched.pilot.other` | quoted from an internal note that is not released |
| `pilots.l128.h` | wall time read from pilot run logs (not released) |

## Typed numbers in the main text and figure captions without route

| File:line | Number | Reason | Context |
|---|---|---|---|
| m3_drive.tex:19 | 12 | autocorrelation-time bias of the emulator at the critical temperature (per-size ratios are in the released dynamic-exponent results; the quoted range has no route) | ter a critical quench. Its autocorrelation time at $\Tc$ is 12--15\% too long (supplementary section~\ |
| m3_drive.tex:19 | 15 | autocorrelation-time bias of the emulator at the critical temperature (per-size ratios are in the released dynamic-exponent results; the quoted range has no route) | a critical quench. Its autocorrelation time at $\Tc$ is 12--15\% too long (supplementary section~[ref] |
| m3_drive.tex:133 | 0.14 | upper bound stated in words for the emulator loop-area error over the period scan; the per-period values are script-generated and checked | are thus larger than at period 200, but $/r/$ stays below $0.14$ while the period grows to \nv{cs.scan. |
| m5_mechanism.tex:27 | 0.3 | relative held-out NLL difference of two pilot structures (pilot information files; no route) | ,$\ge5$. In the pilots, AR4-RF3 and AR4-RF5 differ by only $0.3\%$ in held-out NLL at $\Tc$ but by a fa |
| m5_mechanism.tex:27 | 47 | ratio of the rollout errors of the same two pilot structures (pilot bootstrap summary; no route) | by only $0.3\%$ in held-out NLL at $\Tc$ but by a factor of 47 in rollout error. Accordingly, the lear |
| S4_diagnostic.tex:154 | 1.0343 | axis-break position of the figure (plotting detail between two model scores) | {0.5} (c, primary zoo); the $\Sone$ axis is broken between $1.0343$ and $1.0344$ (no model lies between $1 |
| S4_diagnostic.tex:154 | 1.0344 | axis-break position of the figure | mary zoo); the $\Sone$ axis is broken between $1.0343$ and $1.0344$ (no model lies between $1.0342$ and $1 |
| S4_diagnostic.tex:154 | 1.0342 | axis-break position of the figure | roken between $1.0343$ and $1.0344$ (no model lies between $1.0342$ and $1.0345$). \textbf{d} Errors of th |
| S4_diagnostic.tex:154 | 1.0345 | axis-break position of the figure | $1.0343$ and $1.0344$ (no model lies between $1.0342$ and $1.0345$). \textbf{d} Errors of the 16 held-out |

## Supplementary numbers checked at the aggregate level only

Reason for all: supplementary diagnostic numbers; the aggregate files they are read from are released and
their values can be looked up there, but no recompute route is written.

| File:line | Numbers |
|---|---|
| S1_related.tex:8 | 64, 512 |
| S1_related.tex:16 | 0.86, 0.91, 0.98, 0.635 |
| S1_related.tex:20 | 512, 8, 20, 32, 64 |
| S1_related.tex:27 | 10 |
| S1_related.tex:46 | 125, 96, -0.144, 0.341, 0.448 |
| S2_system.tex:7 | 2 |
| S2_system.tex:9 | 0.5, 1.25, 0, 0.6 |
| S2_system.tex:14 | 0, 1 |
| S2_system.tex:16 | 1, 2 |
| S2_system.tex:24 | 64, 1.6, 3.6, 8000, 3, 1, 1, 8 |
| S2_system.tex:45 | 16, 16, 16, 16 |
| S2_system.tex:46 | 16, 16 |
| S2_system.tex:49 | 16, 16, 16, 16 |
| S2_system.tex:57 | 12, 6.6, 7.6 |
| S2_system.tex:63 | 24, 16 |
| S2_system.tex:67 | 2, 2.26951, 0.982, 2, 0.256 |
| S2_system.tex:69 | 2, 1, 0.5, 2 |
| S3_protocol.tex:5 | 32 |
| S3_protocol.tex:14 | 32 |
| S3_protocol.tex:22 | 4, 2, 2, 2 |
| S3_protocol.tex:27 | 16, 16 |
| S3_protocol.tex:29 | 16, 16 |
| S3_protocol.tex:63 | 5, 2, 1 |
| S3_protocol.tex:80 | 2 |
| S3_protocol.tex:82 | 2 |
| S3_protocol.tex:103 | 4, 7 |
| S3_protocol.tex:107 | 1, 2 |
| S3_protocol.tex:117 | 95, 39 |
| S4_diagnostic.tex:7 | 15 |
| S4_diagnostic.tex:9 | 15, 2.545, 2.552, 2.269, 0.019 |
| S4_diagnostic.tex:13 | 16 |
| S4_diagnostic.tex:21 | 32, 0.0262, 0.0382, 0.0078, 0.0009, 0.0024, 0.0002 |
| S4_diagnostic.tex:22 | 9.32, 16.48, 1.88, 0.79, 0.73, 0.04 |
| S4_diagnostic.tex:23 | 64, 0.0602, 0.0750, 0.0138, 0.0043, 0.0049, 0.0005 |
| S4_diagnostic.tex:24 | 32.00, 49.54, 5.70, 2.99, 2.09, 0.15 |
| S4_diagnostic.tex:25 | 128, 0.0886, 0.0937, 0.0222, 0.0097, 0.0096, 0.0009 |
| S4_diagnostic.tex:26 | 74.09, 96.49, 10.45, 4.77, 4.65, 0.33 |
| S4_diagnostic.tex:32 | 15, 0.09, 0.18, 15, 15, 2.1, 5.6, 9.6, 0.057, 0.075 |
| S4_diagnostic.tex:34 | 10.45, 4.65, 4.77 |
| S4_diagnostic.tex:36 | 5, 95, 20, 38, 64, 128, 90, 88.75 |
| S4_diagnostic.tex:50 | 0.057, 0.185, 0.044, 0.060, 0.119, 29, 18, 128, 48 |
| S4_diagnostic.tex:64 | 35, 14 |
| S4_diagnostic.tex:66 | 35, 10.49, 7.63, 12.80, 8.10, 0.0216, 0.0160 |
| S4_diagnostic.tex:68 | 11.91, 17.34, 7.21, 6.48, 6.14, 1.76, 0.68, 0.20 |
| S4_diagnostic.tex:70 | 11.30, 8.00, 5.50, 2.02, 2.22, 1.22, 0.26, 0.4, 2.1, 1.2, 3.5, 1.3, 3.3, 6.1, 8.7, 2.4, 20.4, 0.13, 0.43 |
| S4_diagnostic.tex:72 | 0.96, 0.42, 7.52, 6.72, 8.68, 2.04, 32, 2.14, 64, 2.21, 2.26 |
| S4_diagnostic.tex:84 | 103, 5, 0, 0.0030, 0.0101, 0.14, 104, 4 |
| S4_diagnostic.tex:86 | 14, 26.9, 22.5, 80, 97, 5, 64, 14, 32, 14 |
| S4_diagnostic.tex:88 | 0.205, 35, 0.023, 0.11, 7.94, 5.74, 93, 105, 12 |
| S4_diagnostic.tex:108 | 39, 24, 64, 8000, 8, 1.1, 1.3, 24, 16, 32, 64, 8000, 8, 63, 63 |
| S4_diagnostic.tex:112 | 2.88, 2.1, 1.85 |
| S4_diagnostic.tex:115 | -0.28, 0.16, -0.04, 0.54 |
| S4_diagnostic.tex:118 | 1, 95, 1 |
| S4_diagnostic.tex:121 | 1.05 |
| S4_diagnostic.tex:122 | 2, 1, 2 |
| S4_diagnostic.tex:126 | 1 |
| S4_diagnostic.tex:129 | 39, 0.297, 0.063, 0.610, 0.851, 0.655, 0.934, 0.554, 0.221, 0.906, 1.23, 1.08, 1.21 |
| S4_diagnostic.tex:130 | 24, 0.025, 0.412, 0.489, 0.843, 0.603, 0.924, 0.817, 0.272, 1.241, 1.15, 1.06, 1.12 |
| S4_diagnostic.tex:131 | 39, 0.135, 0.238, 0.453, 0.742, 0.391, 0.878, 0.607, 0.226, 0.920, 1.23, 1.00, 1.25 |
| S4_diagnostic.tex:132 | 63, 0.191, 0.066, 0.429, 0.839, 0.729, 0.903, 0.648, 0.385, 0.909, 1.25, 1.08, 1.21 |
| S4_diagnostic.tex:133 | 39, 0.297, 0.042, 0.588, 0.711, 0.452, 0.834, 0.414, 0.028, 0.776, 1.23, 1.08, 1.21 |
| S4_diagnostic.tex:134 | 39, 0.386, 0.612, 0.312, 0.804, 0.227, 0.137, 0.630, 1.11, 1.00, 1.17 |
| S4_diagnostic.tex:135 | 39, 0.386, 0.836, 0.607, 0.920, 0.451, 1.11, 1.00, 1.17 |
| S4_diagnostic.tex:143 | -0.45, -0.17, -0.38, 0.88, 0.91, 0.79, 31, 0.70, 0.59, -0.02, 0.35, -0.02, 0.34, -0.86, 16, -0.01, 0.77, 0.16, 1.29 |
| S4_diagnostic.tex:147 | 0.9, 1.1, 72, 6, 71, 0, 52 |
| S4_diagnostic.tex:149 | 39, 0.452, 0.834, 0.612, 0.312, 0.804, 0.851, 0.836, +0.414, 0.028, 0.776, 0.009, 0.013, +0.227, -0.137, 0.630, 0.809, 0.511, 0.58, 0.92, 0.19, 0.73, 2\,000, 31, -0.04, -0.28, 0.16 |
| S4_diagnostic.tex:156 | 0.511 |
| S4_diagnostic.tex:161 | 1, 2, 16, 48, 80, 16, 0.000, -0.664, 0.576, -0.082, -0.17, 94, 0.564, 0.033, 0.531, 0.765, 0.806, -0.153, -0.685, 0.535, 0.194, -0.518, 0.626, 0.021, 95, -0.543, 0.490 |
| S4_diagnostic.tex:165 | 0.855, 0.851, 0.808, 0.782, 0.801 |
| S4_diagnostic.tex:167 | -1.54, -0.04, 0.81, 1 |
| S4_diagnostic.tex:169 | 63, 12.05, 13.03, 6.61, 0.03 |
| S4_diagnostic.tex:173 | 0.85, 39, 0.71 |
| S4_diagnostic.tex:178 | 24, 2, 20\,000, 0.9, 14, 0.060, 0.362 |
| S4_diagnostic.tex:180 | 0.166, 0.010, 0.148, 0.008, 0.192, 0.045, 0.039, 0.015, 0.233, 0.115, 0.134, 0.001, 0.415, 0.439, 0.464, 0.274, 0.005 |
| S4_diagnostic.tex:182 | 0.647, 0.166, 0.148, 0.9, 25.9, 0.086, 0.120, 0.045 |
| S5_pilots.tex:3 | 128 |
| S5_pilots.tex:8 | 32, 2.20, 2.60 |
| S5_pilots.tex:12 | 95 |
| S5_pilots.tex:14 | 2, 1, 2 |
| S5_pilots.tex:16 | 2 |
| S5_pilots.tex:20 | 0.2966, 0.295, 0.298, 1.171, 0.161, 2.558, 0.8383 |
| S5_pilots.tex:21 | 0.2936, 0.292, 0.295, 1.153, 0.160, 2.556, 0.8382 |
| S5_pilots.tex:22 | 0.2807, 1.100, 0.153, 2.535, 0.8380 |
| S5_pilots.tex:23 | 0.2744, 1.069, 0.149, 2.529, 0.8380 |
| S5_pilots.tex:24 | 2, 0.2138, 0.887, 0.120, 2.439, 0.8095 |
| S5_pilots.tex:25 | 4, 0.2020, 0.200, 0.203, 0.861, 0.119, 2.417, 0.8075 |
| S5_pilots.tex:26 | 0.1984, 0.197, 0.200, 0.845, 0.116, 2.414, 0.8074 |
| S5_pilots.tex:27 | 4, 0.1354, 0.598, 0.089, 2.334, 0.8071 |
| S5_pilots.tex:28 | 4, 0.0043, 0.0032, 0.0064, 0.018, 0.016, 0.022, 0.0012, 2.265, 0.8049 |
| S5_pilots.tex:29 | 4, 0.0069, 0.0056, 0.0087, 0.026, 0.0038, 2.264, 0.8048 |
| S5_pilots.tex:30 | 0.0029, 0.0068, 0.0018, 2.271 |
| S5_pilots.tex:36 | 98.6, 1.5, 32, 8, 5, 33, 0.3, 47 |
| S5_pilots.tex:43 | 128, 40\,000, 64\,000 |
| S5_pilots.tex:47 | 95 |
| S5_pilots.tex:50 | 2, 1, 2 |
| S5_pilots.tex:56 | 16, 0.0018, 0.0012, 0.0057, 0.0022 |
| S5_pilots.tex:57 | 0.29, -0.1, +0.8, +0.5 |
| S5_pilots.tex:58 | 32, 0.0029, 0.0043, 0.0069, 0.0044 |
| S5_pilots.tex:59 | 0.39, -1.4, +1.5, +0.8 |
| S5_pilots.tex:60 | 64, 0.0038, 0.0060, 0.0129, 0.0065 |
| S5_pilots.tex:61 | 0.65, -2.4, -3.5, -1.3, +5.0, 3.9, 6.1, +2.6, 1.5, 3.7 |
| S5_pilots.tex:62 | 128, 0.0046, 0.0101, 0.0067, 0.0145, 0.0184, 0.0151, 0.0220, 0.0117, 0.0086, 0.0156 |
| S5_pilots.tex:63 | 0.87, -5.0, -6.7, -3.3, +13.6, 12.0, 15.1, +9.3, 7.7, 10.8 |
| S5_pilots.tex:68 | 5, -5.03, +13.6, +9.3, 0.426, +111, 0.286, +90, 3.5, 11 |
| S5_pilots.tex:70 | 1.22 |
| S5_pilots.tex:82 | 0.88, 0.79, -0.60, 30, -11, 0.203, 0.198, 10, +0.004, 3.7, 6.9 |
| S5_pilots.tex:84 | +26, -5.3, -0.7 |
| S5_pilots.tex:91 | 4, 5, 0.028, 0.029, 0.02, 0.014, 0.024, 1.14, 1.138, 1.42, 1.18, 1.73 |
| S5_pilots.tex:93 | 1, 4, 16, 64 |
| S5_pilots.tex:98 | 16, 256, 1, 95, 0.10, -0.025, -0.068, 0.010, 2.19, 2.13, 2.19, +0.002, -0.046, 0.050, 95, -0.065, -0.007, -0.045, 0.029, +0.027, -0.019, 0.074, 12, 15, -0.10 |
| S5_pilots.tex:100 | 10, +0.094, 0.056, 0.127, +0.097, 2, +0.016, -0.019, 0.048, +0.004, -0.052, 0.057, +0.078, 0.040, 0.099 |
| S6_followup.tex:13 | 16, 2 |
| S6_followup.tex:17 | 24, 64, 480, 35, 515, 4 |
| S6_followup.tex:19 | 4\,000, 1\,000 |
| S6_followup.tex:23 | 2.1, 2.2, 2.35, 2.5, 2.7 |
| S6_followup.tex:25 | 1, 8 |
| S6_followup.tex:28 | 1, 4, 16, 64, 144, 6.3, 20\,000, 0.005 |
| S6_followup.tex:32 | 625, 32, 1, 4, 16, 82, 1, 500 |
| S6_followup.tex:35 | 625 |
| S6_followup.tex:38 | 3 |
| S6_followup.tex:42 | 1, 1.0, 0.001, 0.010, 1.02, 0.04 |
| S6_followup.tex:43 | 4, 1.0, 0.002, 0.032, 0.96, 0.02 |
| S6_followup.tex:44 | 1, 0.2, -0.047, 0.070, 0.129, 0.020 |
| S6_followup.tex:45 | 4, 0.2, -0.22, 0.09 |
| S6_followup.tex:46 | 1, 1.0, -0.059, 0.027, 3.97 |
| S6_followup.tex:50 | 0.078, 3.97, 4 |
| S6_followup.tex:54 | 2.20, 2.60, 8\,000, 64\,000, 2\,000, 40\,000 |
| S6_followup.tex:62 | 0.0039, 0.00223, 0.00086 |
| S6_followup.tex:65 | 0, 3, 4, 3, 3 |
| S6_followup.tex:69 | 8, 4, 0, 0.24, 0.5 |
| S6_followup.tex:70 | 0 |
| S6_followup.tex:72 | 4, 4, 0.34, 0 |
| S6_followup.tex:73 | 4, 128, 0.73, 0, 0.00, 0.0028 |
| S6_followup.tex:74 | 95, 0.37, 0 |
| S6_followup.tex:81 | 24, 4, 0.03, 5 |
| S6_followup.tex:85 | 0 |
| S6_followup.tex:87 | 1.0, 0.416, 0.236, 0.200, 0.189, 0.1, 0.3, 1.0, 0.005, 1.0 |
| S6_followup.tex:90 | 4\,191, 2\,343 |
| S6_followup.tex:94 | 5, 7, 9, 3, 24, 4 |
| S6_followup.tex:96 | 4, 102, 3 |
| S6_followup.tex:98 | 4, 1, 3, 5, 7, 3, 5, 9, 3 |
| S6_followup.tex:100 | 90, 32, 24, 4, 24 |
| S6_followup.tex:102 | 4, 2 |
| S6_followup.tex:109 | 3, 7, 5, 9, 1, 2, 9, 2 |
| S6_followup.tex:111 | 128, 95, 3, 9, 1, 2 |
| S6_followup.tex:113 | 5, 2, 7, 1 |
| S6_followup.tex:117 | 4, 50, 20, 0.2, 1.0, 0.2, 9 |
| S6_followup.tex:121 | 4, 90 |
| S6_followup.tex:128 | 90, 90 |
| S6_followup.tex:155 | 1.6, 3.6, 21, 0.61, 3.5, 20\,000 |
| S6_followup.tex:159 | 0.25, 0.08, 0.25, 0.197, 396 |
| S6_followup.tex:163 | 1, 2, 4, 8, 4, 2, 1, 2 |
| S6_followup.tex:167 | 128, 2.20, 2.60, 16\,000, 9, 9, 1, 95, 1.96, 0.05, 0.02, 0.06, 2 |
| S6_followup.tex:175 | 944 |
| S6_followup.tex:182 | 18, 128, 24, 27, 18, 18, 21, 10 |
| S6_followup.tex:200 | 18 |
| S6_followup.tex:201 | 18 |
| S6_followup.tex:202 | 18 |
| S6_followup.tex:205 | 10, 21, 10 |
| S6_followup.tex:208 | +0.014, 0.048, -0.069, +0.085, +0.008, 0.014, +0.0001, 0.021, +0.002, 0.007, 0.10, 0.008, 0.066, 0.091 |
| S6_followup.tex:210 | 18, 10, 0.029, 0.035, 0.008, 0.011, 10, 0.055, 0.019, 10, 11.1, 4.0, 0.03 |
| S6_followup.tex:212 | 0.059, 0.085, 0.128, 0.043, 0.061, 0.088, 0.43, 0.50 |
| S6_followup.tex:215 | 0, 0.02 |
| S6_followup.tex:221 | 32, 0.5, 1.25, 0, 0.6 |
| S6_followup.tex:225 | 55 |
| S6_followup.tex:233 | 11, 0, 0, 1 |
| S6_followup.tex:237 | 95, 93, 97.5, 90, 92, 64 |
| S6_followup.tex:241 | 64, 21, 0, 0.01, 97.5, 0.93, 1.00, 105, 21 |
| S6_followup.tex:245 | 32, 512, 10 |
| S6_followup.tex:249 | 30 |
| S6_followup.tex:254 | 64, 1 |
| S6_followup.tex:267 | 0.7 |
| S6_followup.tex:268 | 0.6 |
| S6_followup.tex:269 | 0.85 |
| S6_followup.tex:270 | 1.15 |
| S6_followup.tex:274 | 0.35 |
| S6_followup.tex:275 | 0.4 |
| S6_followup.tex:289 | 0.7 |
| S6_followup.tex:290 | 0.6 |
| S6_followup.tex:291 | 0.85 |
| S6_followup.tex:292 | 1.15 |
| S6_followup.tex:296 | 0.35 |
| S6_followup.tex:297 | 0.4 |
| S6_followup.tex:306 | 4, 16 |
| S6_followup.tex:308 | 0.6, 1, 128, 0.6 |
| S6_followup.tex:310 | 32, 512 |
| S6_followup.tex:318 | 10, 0.08, 0.82 |
| S6_followup.tex:319 | +1, 30 |
| S6_followup.tex:323 | 0.002, 0.008, 0.063, 0.100, +0.060, 0.057, 0.062, +0.095, 0.093, 0.097, +0.061, 0.060, 0.062, +0.048, 0.046, 0.050, +0.059, +0.076, +0.088, 0.005, 0.008, 0.14, 0.44, +0.058, +0.060, 0.100, 0.063, 0.068 |
| S6_followup.tex:327 | 95, 0.15, 200 |
| S6_followup.tex:332 | 23, 0.024, 0.37, 15, 0.023, 0.025, -0.030, -0.054, -0.083 |
| S6_followup.tex:334 | +12.6, +23.6, +2.8, +8.4, 0.52, -0.64, -0.65, -0.63, +0.61, 0.58, 0.64 |
| S6_followup.tex:347 | 3.664 |
| S6_followup.tex:348 | 3.529 |
| S6_followup.tex:349 | 3.121 |
| S6_followup.tex:350 | 2.751 |
| S6_followup.tex:351 | 4.066 |
| S6_followup.tex:352 | 1.659 |
| S6_followup.tex:353 | 3.032 |
| S6_followup.tex:354 | 3.131 |
| S6_followup.tex:355 | 3.641 |
| S6_followup.tex:356 | 3.684 |
| S6_followup.tex:358 | -0.64 |
| S6_followup.tex:359 | -0.87 |
| S6_followup.tex:365 | 16, 0.21, 1.89, 0.02, 0.12, 24, 10, 20, 16, 2.4, 7.3 |
| S6_followup.tex:369 | 0.05, 0.15, 0.033, 0.042, 0.04, 0.05, 0.043, 4, 37, 1.4, 42, 19, 88, 13.6, 12.17, 12.97 |
| S6_followup.tex:372 | 3 |
| S6_followup.tex:374 | 1000, 2500 |
| S6_followup.tex:380 | 95, 1\,980, 95, 12.4, +12.8, +21.3, +4.2, +7.5, 1\,320, 23, 200, 400, 23 |
| S6_followup.tex:383 | 95 |
| S6_followup.tex:389 | 95 |
| S6_followup.tex:391 | 0, 3 |
| S6_followup.tex:392 | 1, 3 |
| S6_followup.tex:393 | 2, 3 |
| S6_followup.tex:395 | 0, 3 |
| S6_followup.tex:396 | 1 |
| S6_followup.tex:397 | 2, 2 |
| S6_followup.tex:399 | 0, 3 |
| S6_followup.tex:400 | 1, 3 |
| S6_followup.tex:401 | 2, 3 |
| S6_followup.tex:403 | 0, 3 |
| S6_followup.tex:411 | 1, 5, 2, 1, 1, 2 |
| S6_followup.tex:413 | 23, 95, 0.005 |
| S6_followup.tex:419 | 95, 23, 23 |
| S6_followup.tex:426 | 95 |
| S6_followup.tex:442 | 95, 200, 128, 256, 200 |
| S6_followup.tex:444 | 95, 128, 24 |
| S6_followup.tex:446 | 24, 24, 24, 100 |
| S6_followup.tex:448 | 1 |
| S6_followup.tex:450 | 95, 200, 200 |
| S6_followup.tex:454 | 200, 24, 200 |
| S6_followup.tex:462 | 100 |
| S6_followup.tex:463 | 200 |
| S6_followup.tex:464 | 400 |
| S6_followup.tex:465 | 800 |
| S6_followup.tex:466 | 1600 |
| S6_followup.tex:467 | 3200 |
| S6_followup.tex:468 | 6400 |
| S7_discussion.tex:4 | 12.1, 13.0, 6.6 |
| S8_cost.tex:3 | 429.3, 32.0 |
| S8_cost.tex:6 | 26.6, 33.8, 192, 960, 32 |
| S8_cost.tex:44 | 20 |
| S8_cost.tex:68 | 48, 10.1, 2.8, 3.0 |
| S8_cost.tex:79 | 55.2 |
| S8_cost.tex:80 | 9.6 |
| S8_cost.tex:81 | 111.3 |
| S8_cost.tex:82 | 1.9 |
| S8_cost.tex:83 | 95.6 |
| S8_cost.tex:84 | 48.8 |
| S8_cost.tex:85 | 9.2 |
| S8_cost.tex:86 | 71.9 |
| S8_cost.tex:87 | 25.9 |
| S8_cost.tex:89 | 429.3 |
| S8_cost.tex:90 | 32.0 |
| S8_cost.tex:95 | 216, 2.3 |
| S9_a3tables.tex:8 | 3, 2, 7 |
| S9_a3tables.tex:9 | 95, -0.30, 0.17, -0.28, 0.16, 0.16, 1.29, 0.03, 0.37 |
| S9_a3tables.tex:19 | 0.644, 0.778, 24, 0.05, 0.33 |
| S9_a3tables.tex:20 | 0.857, 0.964 |
| S9_a3tables.tex:21 | 0.696, 0.837, 31, 0.02, 0.35 |
| S9_a3tables.tex:22 | 0.452, 0.881 |
| S9_a3tables.tex:24 | 0.012, 0.765, 16 |
| S9_a3tables.tex:27 | 0.167, 0.905 |
| S9_a3tables.tex:29 | 0.699, 0.885, 24 |
| S9_a3tables.tex:30 | 0.036, 0.143 |
| S9_a3tables.tex:31 | 0.592, 0.740, 31, 0.02, 0.34 |
| S9_a3tables.tex:32 | 0.381, 0.786 |
| S9_a3tables.tex:34 | 0.481, 0.795, 40, 0.10, 0.57 |
| S9_a3tables.tex:35 | 0.857, 0.964 |
| S9_a3tables.tex:36 | 0.495, 0.827, 47, 0.13, 0.57 |
| S9_a3tables.tex:37 | 0.276, 0.871 |
| S9_a3tables.tex:39 | 0.644, 0.652, 0.23, 0.20 |
| S9_a3tables.tex:40 | 0.857, 0.036 |
| S9_a3tables.tex:41 | 0.696, 0.653, 0.30, 0.17 |
| S9_a3tables.tex:42 | 0.452, 0.857 |
| S9_a3tables.tex:44 | 0.700, 0.693, 0.19, 0.17 |
| S9_a3tables.tex:45 | 0.143, 0.036 |
| S9_a3tables.tex:46 | 0.599, 0.596, 0.17, 0.14 |
| S9_a3tables.tex:47 | 0.238, 0.500 |
| S9_a3tables.tex:54 | 0.976 |
| S9_a3tables.tex:62 | 0.297, 0.025, 0.135, 0.297, 0.386 |
| S9_a3tables.tex:63 | 0.851, 0.843, 0.742, 0.711, 0.612 |
| S9_a3tables.tex:64 | 0.855, 0.826, 0.739, 0.676, 0.622 |
| S9_a3tables.tex:65 | 0.808, 0.807, 0.680, 0.694, 0.517 |
| S9_a3tables.tex:66 | 0.782, 0.800, 0.668, 0.632, 0.490 |
| S9_a3tables.tex:67 | 0.801, 0.446, 0.656, 0.553, 0.428 |
| S9_a3tables.tex:74 | 0.81, 1, 95, -1.54, +0.85 |
| S9_a3tables.tex:82 | -1.54, -1.28, -1.02, -2.01, -1.28, -0.65 |
| S9_a3tables.tex:83 | -1.54, -0.28, -0.11, -0.04, -0.08, +0.28 |
| S9_a3tables.tex:90 | 95 |
| S9_a3tables.tex:97 | 0.734, 0.569, 0.879, 0.962, 0.886, 1.000 |
| S9_a3tables.tex:98 | 0.913, 0.788, 1.000, 0.967, 0.902, 1.000 |
| S9_a3tables.tex:99 | 0.657, 0.389, 0.880, 0.889, 0.722, 1.000 |
| S9_a3tables.tex:100 | 0.542, 0.167, 0.875, 0.833, 0.583, 1.000 |
| S9_a3tables.tex:101 | 0.662, 0.472, 0.848, 0.869, 0.686, 0.993 |
| S9_a3tables.tex:102 | 0.940, 0.837, 1.000, 0.967, 0.897, 1.000 |
| S9_a3tables.tex:103 | 0.702, 0.568, 0.832, 0.911, 0.822, 0.977 |
| S9_a3tables.tex:104 | 0.881, 0.726, 0.986, 0.929, 0.817, 0.998 |
| S9_a3tables.tex:105 | 0.734, 0.566, 0.879, 0.921, 0.793, 1.000 |
| S9_a3tables.tex:106 | 0.913, 0.804, 1.000, 0.902, 0.761, 1.000 |
| S9_a3tables.tex:119 | 1.23, 1.08, 1.21, 1.13, 1.06, 1.21, 1.13, 1.06, 1.21 |
| S9_a3tables.tex:120 | 1.23, 1.00, 1.22, 1.13, 1.03, 1.22, 1.13, 1.09, 1.22 |
| S9_a3tables.tex:121 | 1.15, 1.06, 1.12, 1.12, 1.03, 1.12, 1.14, 1.05, 1.12 |
| S9_a3tables.tex:122 | 1.15, 1.08, 1.11, 1.12, 1.05, 1.11, 1.14, 1.08, 1.11 |
| S9_a3tables.tex:123 | 1.23, 1.00, 1.25, 1.22, 1.14, 1.25, 1.23, 1.18, 1.25 |
| S9_a3tables.tex:124 | 1.11, 1.14, 1.15, 1.10, 1.13, 1.15, 1.11, 1.09, 1.15 |
| S9_a3tables.tex:125 | 1.23, 1.08, 1.21, 1.13, 1.09, 1.21, 1.13, 1.12, 1.21 |
| S9_a3tables.tex:126 | 1.23, 1.14, 1.22, 1.13, 1.14, 1.22, 1.13, 1.18, 1.22 |
| S9_a3tables.tex:132 | 0.01, 0.02 |
| S9_a3tables.tex:140 | 0.19, 0.26, 0.90, 0.42, 0.73, 0.60, 0.84 |
| S9_a3tables.tex:141 | 0.09, 0.06, 0.54, 0.76, 0.31, 0.71, 0.93 |
| S9_a3tables.tex:142 | 0.03, 0.10, 0.82, 0.87, 0.23, 0.12, 0.71, 0.83 |
| S9_a3tables.tex:143 | 0.19, 0.26, 0.56, 0.79, 0.42, 0.73, 0.37, 0.79 |
| S9_a3tables.tex:149 | 0.75, 0.75, 0.913, 0.902 |
