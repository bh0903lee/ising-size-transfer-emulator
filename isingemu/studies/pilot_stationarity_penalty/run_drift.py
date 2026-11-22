"""Question 1 of this pilot: one-step stationarity drift of the trained output-structure / large-size pilot nets on data_val (raw
per-chain outputs to OUT/drift/)."""
import os, sys, time, json
import numpy as np
import s2d

NETS = ['F3_s1', 'F3_s2', 'F3h2_s1', 'F5_s1', 'C2_s1', 'C4_s1', 'C4_s2', 'C4h2_s1', 'C4r5_s1', 'C4r5h2_s1', 'C4r5_s2', 'C4r5_s3']
od = os.path.join(s2d.OUT, 'drift'); os.makedirs(od, exist_ok=True)
names = sys.argv[1:] or NETS
for n in names:
    fp = os.path.join(od, f'drift_{n}.npz')
    if os.path.exists(fp): continue
    path = os.path.join(s2d.P2BDIR, f'net_{n}.pt') if n in ('C4r5_s2', 'C4r5_s3') else None
    net = s2d.load_net(n, path); t0 = time.time()
    main, aux = s2d.drift_diag(net, K=8, seed=0)
    np.savez(fp, main=main, aux=aux, K=8 if net.ar > 1 else 0, secs=time.time() - t0); print(n, 'done', round(time.time() - t0, 1), 's', flush=True)
