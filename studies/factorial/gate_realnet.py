"""R1 stability gate on real pilot networks under PRODUCTION settings (F04 item 2, M1, M2).

  python gate_realnet.py OUT.jsonl NET L nrep variant
     NET      pilot-2 variant name (F3, C4r5; read-only checkpoints studies/pilot2/net_<NET>_s1.pt)
     L        8 or 16 (training sizes)
     variant  base   production r1 block (configs/full.json), persistent chains
              K2     credit window 2K
              C2     2x chains per temperature
              reburn fresh chains with 4x burn-in before every update (no persistence)
Parameters are held fixed; nrep successive gradient estimates are summarised by: |mean|, total variance, single-update SNR
(plug-in |mean| / sd and the noise-debiased version sqrt(max(0, |mean|^2 - tr(Sigma)/n)) / sd), cosine to the NLL minibatch
gradient, raw ||g_R|| / ||g_NLL|| (what M1 is about), R_unbiased / R_plugin, seconds per update and peak memory.
Reference statistics: production training-pool settings (fcore.make_refstats, role 'train'), cached in gate/refs/.
The mean gradient of each variant is saved (gate/realnet_<NET>_L<L>_<variant>.pt) so variants can be compared (cosine).
"""
import os, sys, json, math, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcore, train  # noqa: E402
from fmodel import from_p2  # noqa: E402
from r1 import R1Objective  # noqa: E402

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    out, name, L, nrep, variant = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    train.setup_determinism()
    cfg = json.load(open(os.path.join(HERE, 'configs', 'full.json')))
    rc = json.loads(json.dumps(cfg['train']['r1']))
    rc['sizes'] = [L]
    rr = cfg['ref']['train']
    os.makedirs(os.path.join(HERE, 'gate', 'refs'), exist_ok=True)
    lagtag = '-'.join(str(d) for d in rc['lags'])
    rp = os.path.join(HERE, 'gate', 'refs', f'ref_train_L{L}_lags{lagtag}.npz')     # lag set is part of the reference identity (A05)
    meta = fcore.ref_meta('train', L, rc['temps'], rr['chains'], rr['burn'][str(L)], rr['nrec'][str(L)], rc['lags'], False)
    if not os.path.exists(rp):
        fcore.make_refstats(rp, L, rc['temps'], rr['chains'], rr['burn'][str(L)], rr['nrec'][str(L)], rc['lags'], role='train')
    refs = {L: fcore.load_ref(rp, meta)}
    if variant == 'K2':
        rc['K'][str(L)] = 2 * int(rc['K'][str(L)])
    if variant == 'C2':
        rc['chains'] = 2 * int(rc['chains'])
    net = from_p2(name, torch.load(os.path.join(fcore.P2DIR, f'net_{name}_s1.pt'), map_location=DEV), DEV)
    data = torch.load(os.path.join(fcore.P2DIR, 'data_train.pt'))
    pool = train.Pool('pilot', data[0], data[1].numpy())
    if DEV == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for p in net.parameters():
        p.grad = None
    train.nll_loss_backward(net, [pool], [100], DEV, None)
    gN = train.flat_grad(net).double()
    obj = R1Objective(net, refs, rc, f'gate-real|{name}|{variant}', DEV)
    ests, Ru, Rp, ts = [], [], [], []
    for r in range(nrep):
        if variant == 'reburn' or r == 0:
            obj = R1Objective(net, refs, rc, f'gate-real|{name}|{variant}|{r if variant == "reburn" else 0}', DEV)
            if variant == 'reburn':
                obj.cfg = dict(obj.cfg, burn={str(L): 4 * int(rc['burn'][str(L)])})
        for p in net.parameters():
            p.grad = None
        t0 = time.time()
        d = obj.step(net, 1.0)
        if DEV == 'cuda':
            torch.cuda.synchronize()
        ts.append(time.time() - t0)
        ests.append(train.flat_grad(net).double())
        Ru.append(d['R_unbiased'])
        Rp.append(d['R_plugin'])
    E = torch.stack(ests)
    mu = E.mean(0)
    tr = float(((E - mu) ** 2).sum(1).mean()) * nrep / max(nrep - 1, 1)
    sd = math.sqrt(tr)
    sig2 = max(0.0, float(mu.norm()) ** 2 - tr / nrep)
    torch.save(mu.cpu(), os.path.join(HERE, 'gate', f'realnet_{name}_L{L}_{variant}.pt'))
    res = dict(net=name, L=L, variant=variant, nrep=nrep, chains=rc['chains'], K=rc['K'][str(L)],
               mean_norm=float(mu.norm()), sd_single=sd, snr_plugin=float(mu.norm()) / sd, snr_debiased=math.sqrt(sig2) / sd,
               grad_nll_norm=float(gN.norm()), raw_ratio_R_over_NLL=float(E.norm(dim=1).mean()) / float(gN.norm()),
               cos_mean_vs_nll=float(torch.nn.functional.cosine_similarity(mu, gN, 0)),
               R_unbiased=float(np.mean(Ru)), R_unbiased_se=float(np.std(Ru, ddof=1) / math.sqrt(nrep)), R_plugin=float(np.mean(Rp)),
               s_per_update=float(np.median(ts)), peak_GB=(torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == 'cuda' else None))
    base = os.path.join(HERE, 'gate', f'realnet_{name}_L{L}_base.pt')
    if variant != 'base' and os.path.exists(base):
        b = torch.load(base).double()
        res['cos_vs_base'] = float(torch.nn.functional.cosine_similarity(mu.cpu(), b, 0))
        res['relnorm_vs_base'] = float((mu.cpu() - b).norm() / b.norm())
    print(json.dumps(res), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
