"""Large-size pilot. Reuses lib/coarse_emulator.py (model, micro simulator, training, generator labels) unchanged; adds
larger sizes with progress logs. Run in an output directory that holds cfg2b.json:
  run2b.py truth L | train NAME SEED | roll NAME SEED L
Nets not trained in the working directory are read from the output-structure pilot data.
"2b" in file names is the label of this pilot; p2 = import alias of coarse_emulator."""
import sys, os, json, time
import isingemu
isingemu.use('pilot_large_size')
import numpy as np, torch
import coarse_emulator as p2
P2 = str(isingemu.data_path('pilot_output_structure')); DEV = p2.DEV
cfg = json.load(open('cfg2b.json')); Ts = np.array(cfg['Ts']); CH = cfg['chains']

@torch.no_grad()
def curve(kind, net, L, tag, burn, nrec, log):
    """Same computation as p2.curve (same generator label and initial states); only adds progress output."""
    g = p2.gen('roll', tag, L); T = np.repeat(Ts, CH); B = len(T); z = lambda: torch.zeros(B, device=DEV); m2, m4, h1, h2 = z(), z(), z(), z(); t0 = time.time()
    if kind == 'truth': sm = p2.Micro(L, T, g); x = sm.init(B)
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); l = L // 2
        y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
        k = torch.arange(B, device=DEV) % 3; y[k == 0] = 1.; y[k == 1] = -1.; ys = y[:, None].repeat(1, net.hist, 1, 1)
    for i in range(burn + nrec):
        if kind == 'truth':
            for _ in range(p2.TAU): x = sm.step(x)
            m = x.mean((1, 2))
        else:
            yn = net.step(ys, Tt, g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1); m = yn.mean((1, 2))
        if i >= burn:
            m2 += m ** 2; m4 += m ** 4
            if i < burn + nrec // 2: h1 += m ** 2
            else: h2 += m ** 2
        if (i + 1) % max((burn + nrec) // 20, 1) == 0: print(f'{tag} L{L} {i + 1}/{burn + nrec} {time.time() - t0:.0f}s', file=log, flush=True)
    sh = (len(Ts), CH)
    return dict(m2=(m2 / nrec).view(sh).cpu().numpy(), m4=(m4 / nrec).view(sh).cpu().numpy(), half=((h1 - h2) / (nrec / 2)).view(sh).mean(1).cpu().numpy(),
                burn=burn, nrec=nrec, seconds=time.time() - t0)

def load(name, seed):
    f = f'net_{name}_s{seed}.pt'; f = f if os.path.exists(f) else os.path.join(P2, f)
    net = p2.Emu(**p2.VARS[name]).to(DEV); net.load_state_dict(torch.load(f)); return net.eval()

if __name__ == '__main__':
    mode = sys.argv[1]; log = sys.stdout
    if mode == 'truth':
        L = int(sys.argv[2]); out = f'curve_truth_L{L}.npz'
        if not os.path.exists(out): np.savez(out, **curve('truth', None, L, 'truth', cfg['burn'][str(L)], cfg['nrec'][str(L)], log))
    elif mode == 'train':  # identical call to the output-structure pilot (p2.train + p2.curve at L16, L32 with its lengths)
        name, seed = sys.argv[2], int(sys.argv[3]); c2 = json.load(open(isingemu.path('../experiments/pilot_output_structure/configs/main.json')))
        if not os.path.exists(f'info_{name}_s{seed}.json'):
            t0 = time.time(); net, info = p2.train(name, seed, c2['iters']); info['train_s'] = time.time() - t0; torch.save(net.state_dict(), f'net_{name}_s{seed}.pt'); print(name, seed, info, flush=True)
            for L in c2['sizes']: np.savez(f'curve_{name}_s{seed}_L{L}.npz', **p2.curve('emu', net, L, np.array(c2['Ts']), c2['chains'], c2['burn'][str(L)], c2['nrec'][str(L)], f'{name}_s{seed}'))
            json.dump(info, open(f'info_{name}_s{seed}.json', 'w'))
    else:
        name, seed, L = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); out = f'curve_{name}_s{seed}_L{L}.npz'
        if not os.path.exists(out): np.savez(out, **curve('emu', load(name, seed), L, f'{name}_s{seed}', cfg['burn'][str(L)], cfg['nrec'][str(L)], log))
    print('DONE', *sys.argv[1:], flush=True)
