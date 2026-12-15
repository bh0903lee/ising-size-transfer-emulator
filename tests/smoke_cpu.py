#!/usr/bin/env python
"""CPU smoke test (a few minutes, no GPU, no downloaded data): reference Monte Carlo, emulator training steps and a rollout,
one classical baseline (the 18-parameter kernel), the head-to-head checksum and scorer unit tests, and a rollout of the released checkpoints.

  python tests/smoke_cpu.py            (sets H2H_DEVICE=cpu; use OMP_NUM_THREADS to limit threads)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ['H2H_DEVICE'] = 'cpu'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
REPO = Path(__file__).resolve().parents[1]
H2H = REPO / 'studies' / 'headtohead'
sys.path.insert(0, str(H2H))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from h2hlib import kernels as K  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run  # noqa: E402
from h2hlib.sim import DEV, Micro, coarse, gen  # noqa: E402

assert DEV == 'cpu', DEV
TC = 2 / np.log(1 + np.sqrt(2))


def simulate(L=16, chains=24, frames=40, tau=2, seed='smoke'):
    """Reference Monte Carlo (checkerboard heat bath) at three temperatures around Tc; coarse 2x2 frames every tau sweeps."""
    T = np.repeat([2.1, TC, 2.6], chains // 3)
    sm = Micro(L, T, gen(seed, 'micro', L)); x = sm.init(len(T))
    out = []
    for f in range(frames):
        for _ in range(tau):
            x = sm.step(x)
        out.append((coarse(x) * 2 + 2).round().to(torch.int8).cpu())
    m2 = (x.mean((1, 2)) ** 2).cpu().numpy()
    return torch.stack(out), T, m2


def main():
    t0 = time.time()
    fr, T, m2 = simulate()
    print(f'[1] reference Monte Carlo L=16: frames {tuple(fr.shape)}, <m^2> at T=2.1/Tc/2.6: '
          + ' '.join(f'{m2[T == t].mean():.3f}' for t in np.unique(T)))
    assert fr.min() >= 0 and fr.max() <= 4 and m2[T == 2.1].mean() > m2[T == 2.6].mean()

    p2 = K.import_p2(); p2.DEV = 'cpu'   # p2.py defaults to CUDA; its functions read the module global at call time
    torch.manual_seed(1)
    emu = K.FieldEmu(K.new_p2_emu('C4r5'))   # AR4-RF5: four colour stages, two 3x3 convolutions
    loss = K.train_kernel(emu, [(fr, T)], iters=30, seed=1)
    print(f'[2] emulator AR4-RF5: {sum(p.numel() for p in emu.parameters())} parameters, 30 training steps, '
          f'NLL first5 {np.mean(loss[:5]):.3f} -> last5 {np.mean(loss[-5:]):.3f}')
    assert all(np.isfinite(loss)) and np.mean(loss[-5:]) < np.mean(loss[:5])
    g = gen('smoke', 'roll', 32); B = 6
    Tt = torch.full((B,), TC); y = kernel_init_eq(B, 16, g)
    rec = []
    kernel_run(emu, y, 20, lambda k: Tt, g, lambda k, yn: rec.append(float((yn.mean((1, 2)) ** 2).mean())))
    print(f'    rollout L=32 (coarse 16x16), 20 steps, 6 chains: <m^2> last step {rec[-1]:.3f}')
    assert len(rec) == 20 and np.isfinite(rec).all()

    torch.manual_seed(2)
    pk = K.ParamKernel(ar=1)
    lp = K.train_kernel(pk, [(fr, T)], iters=200, seed=2, lr=5e-2)
    print(f'[3] baseline: 18-parameter kernel ({pk.n_params} parameters), 200 steps, NLL {lp[0]:.3f} -> {np.mean(lp[-10:]):.3f}')
    assert np.mean(lp[-10:]) < lp[0]

    print('[4] checksum and scorer unit tests (studies/headtohead/tests/test_classical_lock_score.py)')
    r = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'tests.test_classical_lock_score'], cwd=H2H, capture_output=True, text=True)
    print('    ' + r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, r.stderr[-2000:]
    print('[5] released checkpoints (checkpoints/): sha256, load, rollout')
    r = subprocess.run([sys.executable, '-B', str(REPO / 'checkpoints' / 'install.py'), '--check'], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    print('    ' + r.stdout.strip())
    ck = REPO / 'checkpoints' / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred'
    emu = K.FieldEmu(K.new_p2_emu('C4r5'))
    emu.emu.load_state_dict(torch.load(ck / 'net_emu_s1.pt', map_location='cpu', weights_only=True)); emu.eval()
    pk = K.ParamKernel(ar=1); pk.load_state_dict(torch.load(ck / 'net_m3.pt', map_location='cpu', weights_only=True))
    g = gen('smoke', 'ckpt', 64); B = 16
    out = {}
    for name, k in (('emulator NN 1, seed 1', emu), ('18-parameter kernel NN 1', pk)):
        rec = []
        with torch.no_grad():
            kernel_run(k, kernel_init_eq(B, 32, g), 100, lambda i: torch.full((B,), 2.1), g,
                       lambda i, yn: rec.append(float((yn.mean((1, 2)) ** 2).mean())))
        out[name] = np.mean(rec[-20:])
        print(f'    {name}: rollout L=64 at T=2.1 (ordered phase), 100 steps, 16 chains: <m^2> last 20 steps {out[name]:.3f}')
        assert np.isfinite(rec).all()
    assert out['emulator NN 1, seed 1'] > 0.3, 'trained emulator should order below Tc'
    print('[6] result check of the periodic drive (checks/check_driven_overview.py, reads results/ only)')
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, '-B', str(REPO / 'checks' / 'check_driven_overview.py')], capture_output=True, text=True,
                           env=dict(os.environ, ISEMU_CHECK_OUT=td, MPLBACKEND='Agg'))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        pngs = sorted(Path(td).glob('driven_overview_*.png'))
        assert len(pngs) == 3, pngs
    line = next(l for l in r.stdout.splitlines() if l.startswith('r[emu] NN 1 '))
    assert 'in paper:' in line and '-0.030' in line, 'emulator r on NN dataset 1 should match the printed value -0.030'
    print(f'    3 plots written; {r.stdout.count("in paper:")} values marked as printed in the paper')
    print(f'smoke test passed in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
