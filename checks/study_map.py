"""Studies of the supplementary study table, in its order, with their folders under studies/ (code) and results/studies/
(processed results)."""
STUDIES = [
    ('Periodic drive on three spin models; other temperature histories; further baselines', [
        ('Temperature-history and temperature-gradient studies', ['protocol', 'inhomog', 'driven_addons']),
        ('Transfer to J2 = 0.5', ['protocol_j2']),
        ('Potts study (equilibrium, periodic drive)', ['potts', 'potts_c12']),
        ('TDGL model and phi^6 extension', ['protocol_baseline2', 'protocol_baseline3_preproduction_r6', 'protocol_baseline3_preproduction_r3']),
        ('Likelihood-fitted Ginzburg-Landau model', ['sgle_baseline']),
        ('Crossover closure', ['closure_baseline']),
    ]),
    ('Lattice size', [
        ('Second half of 48 and 32 cycles, L = 128 and 256', ['driven_short_long']),
        ('Size scan L = 16-64; drive amplitude and centre', ['drive_sensitivity']),
    ]),
    ('Period', [
        ('Period scan P = 100-6400', ['driven_xi']),
        ('Period scan P = 1600-6400 and L = 256 (NN 2, 3)', ['driven_long_c12', 'driven_xi_long']),
        ('Long-wavelength structure factor (period-scan records)', ['driven_xi_long', 'driven_long_c12']),
    ]),
    ('Equilibrium and critical quench', [
        ('Comparison with equilibrium FSS and dynamic scaling', ['headtohead']),
    ]),
    ('Other transition models', [
        ('Alternative learned backbones', ['ml_baselines', 'backbone_nn_c12', 'backbone_j2_potts', 'potts_c12']),
        ('Receptive radius and parameter count on J2 = 0.5', ['rf_match_j2']),
        ('Logistic models', ['local_kernel']),
        ('Transition models of prior work', ['prior_work', 'prior_work_v3']),
    ]),
    ('Network structure', [
        ('Network structures', ['drive_structure']),
        ('Altered sampling of trained emulators', ['colour_resample', 'colour_resample_small']),
        ('Order of the stages', ['stage_order']),
        ('Dynamic-exponent measurement', ['dynamics_z', 'observables']),
        ('Time-scale correction', ['clock_rescale']),
        ('Coarse time step (equilibrium; periodic drive)', ['tau_rf', 'observables']),
        ('Factorial models under driving', ['factorial_drive']),
        ('Factorial', ['factorial']),
        ('Spatial decomposition (period-scan and second-half records)', ['why_spatial']),
        ('Chain groups; local transition models against one shared reference', ['failed_spatial', 'spatial_groups']),
    ]),
]
