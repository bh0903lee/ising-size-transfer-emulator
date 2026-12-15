"""PLAN §4: truth-only sizing pilot + sample-size formula -> sizing.json, cost_estimate.md.
  sizing.py run   : truth pilot runs (labels 'dz-pilot*')
  sizing.py size  : compute c_L, quench SE, required lengths/chains and cost (bench from smoke_bench.json)"""
import os, sys, json, math, numpy as np
import dz
P = dict(eq={32: (64, 4000, 40000), 64: (64, 16000, 100000), 128: (64, 64000, 200000)}, q={64: (512, 1024), 128: (512, 1024)})
TAU_GUESS = {32: 116., 64: 498., 128: 2200.}
EMU_TAU_FACTOR = 1.5; CH = 192; BUDGET_H = 60.0; ZCRIT = 1.96; TARGET = 0.05
W_OLS = {32: -0.7213, 64: 0.0, 128: 0.7213}

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'run':
        for L, (C, b, n) in P['eq'].items():
            dz.eq_run('truth', None, L, C, b, n, 'truth', os.path.join(dz.RAW, f'dz-pilot_truth_L{L}.npz'), prefix='dz-pilot')
        for L, (C, tot) in P['q'].items():
            dz.quench_run('truth', None, L, C, tot, 'truth', os.path.join(dz.RAW, f'dz-pilotq_truth_L{L}.npz'), prefix='dz-pilotq')
        print('pilot done')
    else:
        res = dict(eq={}, q={}); bench = json.load(open(os.path.join(dz.HERE, 'smoke_bench.json')))
        for L, (C, b, n) in P['eq'].items():
            A = np.load(os.path.join(dz.RAW, f'dz-pilot_truth_L{L}.npz'))['A']; tp, tb, ok = dz.tau_m2(A, L)
            se = tb.std() / tp; c = se * math.sqrt(C * n / tp)
            res['eq'][L] = dict(tau=tp, tau_ci=dz.ci(tb), window_closed=bool(ok), se_rel=se, c=c)
        for L, (C, tot) in P['q'].items():
            A = np.load(os.path.join(dz.RAW, f'dz-pilotq_truth_L{L}.npz'))['A']; zp, zb = dz.z_quench(A, L, (16, 256), W=dz.wmat(C))
            res['q'][L] = dict(z=zp, se=float(zb.std()), chains=C)
        # ---- E1 sizing: chains fixed 192; choose record length per L for truth (n_t) and each emulator seed (n_e)
        # sigma^2(ln tau) = c^2 tau / (CH n). Var(dz) = sum_L w^2 (s_t^2 + s_e^2/3). Equal variance contribution truth vs emulator-mean.
        need = {}
        for L in (32, 128):
            c = res['eq'][L]['c']; tt = res['eq'][L]['tau']; te = EMU_TAU_FACTOR * tt
            # each of the two L terms gets half of the budget var; within it truth and emulator-mean get half each
            v = (TARGET / ZCRIT) ** 2 / 2 / 2 / W_OLS[L] ** 2
            n_t = c ** 2 * tt / (CH * v); n_e = c ** 2 * te / (CH * 3 * v)
            need[L] = dict(nrec_truth_sw=int(math.ceil(n_t / 1000) * 1000), nrec_emu_sw=int(math.ceil(n_e / 1000) * 1000))
        need[64] = dict(nrec_truth_sw=int(math.ceil(60 * TAU_GUESS[64] * 4 / 1000) * 1000), nrec_emu_sw=int(math.ceil(60 * TAU_GUESS[64] * 4 / 1000) * 1000))  # w=0: only for the fit (no variance weight); >=240 tau
        # ---- E2 sizing
        se512 = res['q'][128]['se']; n = 512
        while math.sqrt((se512 * math.sqrt(512 / n)) ** 2 * (1 + 1 / 3)) * ZCRIT > TARGET: n += 256
        # ---- E3 sizing (L32, ln r SE <= 0.02 per seed): s^2(ln r) = s_t^2 + s_e^2
        c = res['eq'][32]['c']; tt = res['eq'][32]['tau']; n3 = 32000
        while math.sqrt(c ** 2 * tt / (CH * n3) + c ** 2 * EMU_TAU_FACTOR * tt / (CH * n3)) > 0.02: n3 += 8000
        # ---- cost (shared-GPU measured rates, seconds per record of 2 sweeps at 192 chains)
        sec = {32: bench['eq C4r5 L32 192ch 100rec']['sec'] / 100, 64: bench['eq C4r5 L64 192ch 100rec']['sec'] / 100, 128: bench['eq C4r5 L128 192ch 100rec']['sec'] / 100}
        sect = {32: bench['eq truth L32 192ch 400rec']['sec'] / 400, 64: bench['eq truth L64 192ch 400rec']['sec'] / 400, 128: bench['eq truth L128 192ch 400rec']['sec'] / 400}
        burn = {32: 4000, 64: 16000, 128: 64000}; cost = {}
        cost['E1_emu_C4r5x3'] = sum(3 * (burn[L] * EMU_TAU_FACTOR + need[L]['nrec_emu_sw']) / 2 * sec[L] for L in (32, 64, 128)) / 3600
        cost['E1_truth'] = sum((burn[L] + need[L]['nrec_truth_sw']) / 2 * sect[L] for L in (32, 64, 128)) / 3600
        qsec = bench['quench C4r5 L128 512ch 64rec']['sec'] / 64 / 512; qsect = bench['quench truth L128 512ch 64rec']['sec'] / 64 / 512
        cost['E2_quench_L128_C4r5x3_plus_truth'] = (3 * qsec + qsect) * n * 1024 / 2 / 3600
        cost['E2_quench_L32_L64_aux'] = cost['E2_quench_L128_C4r5x3_plus_truth'] * (1 / 16 + 1 / 4)
        cost['E3_L32_6models_plus_truth'] = (6 * (4000 + n3) / 2 * sec[32] + (4000 + n3) / 2 * sect[32]) / 3600
        cost['E3_L64_aux_6models'] = 6 * (16000 + 120000) / 2 * sec[64] / 3600
        cost['train_C4r5h2_s2_s3'] = 2 * 0.15
        cost['total_shared_gpu_h'] = sum(cost.values())
        out = dict(pilot=res, E1_lengths=need, E2_chains=n, E3_nrec_sw=n3, cost_h=cost, budget_h=BUDGET_H, rates_s_per_record=dict(emu=sec, truth=sect))
        json.dump(out, open(os.path.join(dz.HERE, 'sizing.json'), 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
