"""Question 2 of this pilot: one stationarity-penalised training run + evaluation (val NLL, val drift, L16/L32 rollout with L32 autocorrelation).
usage: run_train.py MODEL LAMBDA SEED      or     run_train.py ref NAME   (NAME = truth | output-structure pilot net name, L32 dynamics only)"""
import os, sys, time, json
import numpy as np, torch
import s2d

CFG = s2d.CFG; Ts = np.array(CFG['Ts']); TMAX = 2000
OUT = s2d.OUT; [os.makedirs(os.path.join(OUT, d), exist_ok=True) for d in ('nets', 'curves', 'info', 'logs')]


def rollouts(kind, net, tag, sizes, info):
    for L in sizes:
        t0 = time.time()
        c = s2d.curve_ts(kind, net, L, Ts, CFG['chains'], CFG['burn'][str(L)], CFG['nrec'][str(L)], tag, tmax=TMAX if L == 32 else None)
        np.savez(os.path.join(OUT, 'curves', f'curve_{tag}_L{L}.npz'), **c); info[f'roll_s_L{L}'] = time.time() - t0


if sys.argv[1] == 'ref':
    name = sys.argv[2]; info = {}
    if name == 'truth': rollouts('truth', None, 'truth', [32], info)
    else: rollouts('emu', s2d.load_net(name), name, [32], info)
    json.dump(info, open(os.path.join(OUT, 'info', f'ref_{name}.json'), 'w')); sys.exit()

model, lam, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); tag = f'S_{model}_l{lam:g}_s{seed}'
warm = len(sys.argv) > 4 and sys.argv[4] == 'warm'  # documented deviation: fine-tune from the same-seed lam=0 net, 2000 iters, lr 5e-4
init = None; iters = CFG['iters']; lr = 2e-3
if warm:
    tag = 'W' + tag; iters = 2000; lr = 5e-4
    init = torch.load(os.path.join(OUT, 'nets', f'net_S_{model}_l0_s{seed}.pt'), map_location=s2d.DEV)
logf = open(os.path.join(OUT, 'logs', f'train_{tag}.log'), 'w'); t0 = time.time()
net, hist = s2d.train(model, seed, iters, lam, logf=logf, init=init, lr=lr)
info = dict(model=model, lam=lam, seed=seed, warm=warm, iters=iters, lr=lr, train_s=time.time() - t0, hist=hist)
torch.save(net.state_dict(), os.path.join(OUT, 'nets', f'net_{tag}.pt'))
info.update(s2d.val_nll(net))
main, aux = s2d.drift_diag(net, K=8, seed=0)
np.savez(os.path.join(OUT, 'info', f'drift_{tag}.npz'), main=main, aux=aux)
_, sd = s2d.train_stats(); sm = s2d.summarise_drift(main, sd, nboot=0); info.update(P_val=sm['P'], W_m2=sm['W_m2'], W_e1=sm['W_e1'])
print(tag, {k: v for k, v in info.items() if k != 'hist'}, file=logf, flush=True)
json.dump(info, open(os.path.join(OUT, 'info', f'info_{tag}.json'), 'w'))
rollouts('emu', net, tag, [16, 32], info)
json.dump(info, open(os.path.join(OUT, 'info', f'info_{tag}.json'), 'w')); print('done', tag, file=logf, flush=True)
