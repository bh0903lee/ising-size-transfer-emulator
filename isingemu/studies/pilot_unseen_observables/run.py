"""Driver. Usage (outputs below DIR, default $ISEMU_WORK/pilot_unseen_observables; add --out DIR to any mode):
  run.py eq NAME SEED TAU L        NAME=truth for the microscopic reference (SEED/TAU ignored)
  run.py eq64 NAME SEED            L64, 3 temperatures (C4r5_s1 + truth)
  run.py quench NAME SEED TAU L
  run.py data TAU                  training/validation data with frame spacing TAU
  run.py train NAME SEED TAU       coarse_emulator.train (imported as p2) on the TAU data (cwd switched to DIR/data_tau{TAU}/)
Nets with TAU != 2 are read from DIR/nets if retrained there, else from the released nets.
"""
import sys, os, time, json
import numpy as np, torch
import isingemu
isingemu.use('pilot_unseen_observables')
import obs
import coarse_emulator as p2
if '--out' in sys.argv:
    _i = sys.argv.index('--out'); obs.set_work(sys.argv[_i + 1]); del sys.argv[_i:_i + 2]
H = obs.WORK; R = obs.OUT
EQ = {16: (4000, 16000), 32: (8000, 32000)}  # (burn, record) in sweeps = output-structure pilot (2000/8000 and 4000/16000 units of 2 sweeps)
TS3 = np.array([2.24, obs.TC, 2.35]); QLEN = {32: 8192, 64: 16384}


def wait_for(f):
    while not os.path.exists(f): time.sleep(30)


def tag(name, seed, tau): return f'{name}_s{seed}' if tau == 2 else f'{name}_tau{tau}_s{seed}'


def net_for(name, seed, tau):
    if tau != 2: wait_for(obs.net_file(name, seed, tau))
    return obs.load_net(name, seed, tau)


def make_data_tau(tau, tg, chains, nframes, f):
    """Same as p2.make_data except frame spacing tau and the generator label ('data', f'{tag}_tau{tau}')."""
    if os.path.exists(f): return
    g = p2.gen('data', f'{tg}_tau{tau}'); T = np.repeat(p2.TG, chains); sm = p2.Micro(16, T, g); x = sm.init(len(T))
    for _ in range(4000): x = sm.step(x)
    fr = []
    for _ in range(nframes):
        fr.append((p2.coarse(x) * 2 + 2).to(torch.int8).cpu())
        for _ in range(tau): x = sm.step(x)
    torch.save((torch.stack(fr), torch.as_tensor(T, dtype=torch.float32)), f + '.tmp'); os.replace(f + '.tmp', f)


if __name__ == '__main__':
    a = sys.argv[1:]; mode = a[0]; t0 = time.time()
    if mode in ('eq', 'eq64', 'quench'): os.makedirs(R, exist_ok=True)
    if mode == 'eq':
        name, seed, tau, L = a[1], int(a[2]), int(a[3]), int(a[4]); b, n = EQ[L]
        if name == 'truth': obs.eq_run('truth', None, L, obs.TS9, 192, b, n, 1, ('roll', 'truth', L), os.path.join(R, f'eq_truth_L{L}.npz'))
        else:
            tg = tag(name, seed, tau); obs.eq_run('emu', net_for(name, seed, tau), L, obs.TS9, 192, b, n, tau, ('roll', tg, L), os.path.join(R, f'eq_{tg}_L{L}.npz'))
    elif mode == 'eq64':
        name, seed = a[1], int(a[2]); tg = 'truth' if name == 'truth' else tag(name, seed, 2)
        obs.eq_run('truth' if name == 'truth' else 'emu', None if name == 'truth' else net_for(name, seed, 2), 64, TS3, 192, 32000, 64000, 2,
                   ('obs-eq64', tg), os.path.join(R, f'eq_{tg}_L64.npz'))
    elif mode == 'quench':
        name, seed, tau, L = a[1], int(a[2]), int(a[3]), int(a[4])
        if name == 'truth': obs.quench_run('truth', None, L, QLEN[L], 1, 'truth', os.path.join(R, f'q_truth_L{L}.npz'))
        else:
            tg = tag(name, seed, tau); obs.quench_run('emu', net_for(name, seed, tau), L, QLEN[L], tau, tg, os.path.join(R, f'q_{tg}_L{L}.npz'))
    elif mode == 'data':
        tau = int(a[1]); d = os.path.join(H, f'data_tau{tau}'); os.makedirs(d, exist_ok=True)
        make_data_tau(tau, 'train', 128, p2.NTR, os.path.join(d, 'data_train.pt')); make_data_tau(tau, 'val', 64, 300, os.path.join(d, 'data_val.pt'))
    elif mode == 'train':
        name, seed, tau = a[1], int(a[2]), int(a[3]); d = os.path.join(H, f'data_tau{tau}'); os.makedirs(os.path.join(H, 'nets'), exist_ok=True)
        out = os.path.join(H, 'nets', f'net_{name}_tau{tau}_s{seed}.pt')
        if not os.path.exists(out):
            wait_for(os.path.join(d, 'data_val.pt')); os.chdir(d)  # p2.train loads data_train.pt / data_val.pt from cwd (never writes: files exist)
            net, info = p2.train(name, seed, 4000); info['train_s'] = time.time() - t0
            torch.save(net.state_dict(), out + '.tmp'); os.replace(out + '.tmp', out)
            json.dump(info, open(os.path.join(H, 'nets', f'info_{name}_tau{tau}_s{seed}.json'), 'w')); print(info)
    print('DONE', *a, f'{time.time() - t0:.0f}s', flush=True)
