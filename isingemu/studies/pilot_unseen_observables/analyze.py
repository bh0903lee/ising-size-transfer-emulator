"""Analysis of raw/ outputs (preregistered metrics and decision rules).
python analyze.py [--out DIR] [--raw RAWDIR] -> DIR/results.json, DIR/curves.npz
(defaults: DIR = $ISEMU_WORK/pilot_unseen_observables, RAWDIR = DIR/raw)"""
import os, json, math, sys
import numpy as np
import isingemu
isingemu.use('pilot_unseen_observables')
import obs


def _opt(name):
    if name in sys.argv:
        i = sys.argv.index(name); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v


_o, _r = _opt('--out'), _opt('--raw')
if _o: obs.set_work(_o)
R = _r or obs.OUT; H = obs.WORK; NB = 1000; NSPLIT = 20
rs = np.random.RandomState(20261014)
# decision thresholds (preregistered)
SCAL = {'static': (0.02, 0.25), 'tau': (0.05, 0.5), 'z': (0.02, 0.15)}
DIST = {'W1n': (0.02, 0.25), 'KS': (0.02, 0.25), 'TV_block': (0.01, 0.1), 'Sk_logrms': (0.02, 0.25), 'q_m2_logrms': (0.02, 0.25),
        'q_C20_rms': (0.01, 0.1), 'q_C200_rms': (0.01, 0.1), 'q_e_rms': (0.005, 0.05)}
MAXLAG = {16: 4000, 32: 8000, 64: 16000}  # 1/4 of the record length (sweeps)


def wmat(C, nb=NB):
    return rs.multinomial(C, np.full(C, 1. / C), size=nb).astype(np.float64) / C


def classify_scalar(rel, z, kind, valid=None):
    d1, d2 = SCAL[kind]; rel = np.asarray(rel); z = np.asarray(z); v = np.ones_like(rel, bool) if valid is None else np.asarray(valid)
    if not v.any(): return 'n/a'
    rel, z = rel[v], z[v]
    if np.any(np.abs(rel) > d2): return 'wrong'
    if np.all((np.abs(z) <= 3) | (np.abs(rel) <= d1)): return 'matches'
    return 'biased'


def classify_dist(D, F, name):
    e1, e2 = DIST[name]; D = np.asarray(D); F = np.asarray(F)
    if np.any(D > e2): return 'wrong'
    if np.all((D <= 2 * F) | (D <= e1)): return 'matches'
    return 'biased'


# ---------------- equilibrium ----------------
def symh(h): return .5 * (h + h[:, ::-1])


class Eq:
    """Per-chain quantities of one equilibrium file, sampled at interval tau (sweeps)."""
    def __init__(s, f, tau):
        d = np.load(f); s.L = int(d['L']); s.Ts = d['Ts']; s.C = int(d['chains']); tr = int(d['tau_rec']); s.l = s.L // 2; s.Nc = s.l * s.l
        A, E = d['A'], d['E']
        if tr == 1 and tau > 1: A, E = A[tau - 1::tau], E[tau - 1::tau]
        assert tr in (1, tau); s.tau = tau
        s.A = A; s.m = 2 * A.astype(np.float64) / s.L ** 2; s.e = -E.astype(np.float64) / (4 * s.Nc)
        for k in ('Sk', 'c1', 'cd', 'c2', 'y2', 'pv', 'cl'): setattr(s, k, d[k])
        s.ncl = int(d['ncl']); s.m2p = d['m2']; s.m4p = d['m4']; s.ylast = d['y_last']
        s.nbins = s.L ** 2 + 1

    def blk(s, i): return slice(i * s.C, (i + 1) * s.C)

    def chain_feats(s, i):
        b = s.blk(i); m = s.m[:, b]; e = s.e[:, b]; cl = s.cl[b]; sz = np.arange(cl.shape[1])
        return dict(absm=np.abs(m).mean(0), m2=(m ** 2).mean(0), m4=(m ** 4).mean(0), e=e.mean(0), e2=(e ** 2).mean(0),
                    c1=s.c1[b], cd=s.cd[b], c2=s.c2[b], y2=s.y2[b], pv=.5 * (s.pv[b] + s.pv[b][:, ::-1]), Sk=s.Sk[b].reshape(s.C, -1),
                    cl1=(cl * sz).sum(1), cl2=(cl * sz ** 2).sum(1), cln=cl.sum(1), H=symh(obs.chain_hist(s.A[:, b], s.nbins)))  # Z2-symmetrised (both models are exactly symmetric)


def scalars(F, w, Nc, ncl):
    """Weighted (w: [nb, C] or [C]) per-T statistics from chain features."""
    mean = lambda k: w @ F[k]
    m2, m4 = mean('m2'), mean('m4'); e, e2 = mean('e'), mean('e2')
    return dict(absm=mean('absm'), m2=m2, U4=1 - m4 / (3 * m2 ** 2), e=e, cv=Nc * (e2 - e ** 2), c1=mean('c1'), cd=mean('cd'), c2=mean('c2'),
                y2=mean('y2'), clsize=mean('cl2') / mean('cl1'), clnum=mean('cln') / (ncl * Nc))


def dists(Fe, we, Ft, wt, sig, dx):
    He, Ht = we @ Fe['H'], wt @ Ft['H']; pe, pt = we @ Fe['pv'], wt @ Ft['pv']; Se, St = we @ Fe['Sk'], wt @ Ft['Sk']
    single = He.ndim == 1
    if single: He, Ht, pe, pt, Se, St = He[None], Ht[None], pe[None], pt[None], Se[None], St[None]
    out = dict(W1n=[], KS=[], TV_block=[], Sk_logrms=[])
    for j in range(He.shape[0]):
        w1, ks = obs.cdf_dist(He[j], Ht[j], dx); out['W1n'].append(w1 / sig); out['KS'].append(ks)
        out['TV_block'].append(0.5 * np.abs(pe[j] - pt[j]).sum()); out['Sk_logrms'].append(np.sqrt(np.mean(np.log(Se[j, 1:] / St[j, 1:]) ** 2)))
    return {k: np.array(v) if not single else v[0] for k, v in out.items()}


def compare_eq(emu, tru, label):
    """All preregistered equilibrium metrics, per temperature, emulator vs truth (same L, truth subsampled at emu tau)."""
    assert emu.L == tru.L and np.allclose(emu.Ts, tru.Ts)
    res = dict(label=label, L=emu.L, tau=emu.tau, Ts=emu.Ts.tolist(), scal={}, dist={}, tauint={}); dx = 2.0 / emu.L ** 2
    nT = len(emu.Ts); C = emu.C
    sc_e, sc_t, sc_eb, sc_tb, ds, dsb, fl = [], [], [], [], [], [], []
    acf_curves = {}
    for i in range(nT):
        Fe, Ft = emu.chain_feats(i), tru.chain_feats(i); u = np.full(C, 1. / C); We, Wt = wmat(C), wmat(C)
        sc_e.append(scalars(Fe, u, emu.Nc, emu.ncl)); sc_t.append(scalars(Ft, u, tru.Nc, tru.ncl))
        sc_eb.append(scalars(Fe, We, emu.Nc, emu.ncl)); sc_tb.append(scalars(Ft, Wt, tru.Nc, tru.ncl))
        sig = math.sqrt(sc_t[-1]['m2'])
        d0 = dists(Fe, u, Ft, u, sig, dx); db = dists(Fe, We, Ft, Wt, sig, dx)
        ds.append(d0); dsb.append(db)
        # truth half-split floor
        fs = {k: [] for k in d0}
        for _ in range(NSPLIT):
            p = rs.permutation(C); w1 = np.zeros(C); w2 = np.zeros(C); w1[p[:C // 2]] = 2. / C; w2[p[C // 2:]] = 2. / C
            dd = dists(Ft, w1, Ft, w2, sig, dx)
            for k in fs: fs[k].append(dd[k])
        fl.append({k: float(np.mean(v)) / math.sqrt(2) for k, v in fs.items()})
        # autocorrelations
        b = emu.blk(i); bt = tru.blk(i); ml = MAXLAG[emu.L] // emu.tau
        for ob in ('m', 'absm', 'm2', 'e'):
            def ser(o):
                x = o.m if ob in ('m', 'absm', 'm2') else o.e
                return {'m': x, 'absm': np.abs(x), 'm2': x ** 2, 'e': x}[ob]
            xe, xt = ser(emu)[:, b], ser(tru)[:, bt]
            mue = 0. if ob == 'm' else xe.mean(); mut = 0. if ob == 'm' else xt.mean()
            ge = obs.acov_chains(xe, ml, np.full(C, mue)); gt = obs.acov_chains(xt, ml, np.full(C, mut))
            te, We_, oke = obs.tau_int(ge.mean(0)); tt, Wt_, okt = obs.tau_int(gt.mean(0))
            be = np.array([obs.tau_int(g)[0] for g in We @ ge]); bt_ = np.array([obs.tau_int(g)[0] for g in Wt @ gt])
            r = res['tauint'].setdefault(ob, dict(emu=[], truth=[], se_e=[], se_t=[], ok=[], ci=[]))
            r['emu'].append(te * emu.tau); r['truth'].append(tt * emu.tau); r['se_e'].append(be.std() * emu.tau); r['se_t'].append(bt_.std() * emu.tau)
            r['ok'].append(bool(oke and okt)); r['ci'].append(np.percentile((be / bt_), [2.5, 97.5]).tolist())
            acf_curves[(ob, i)] = (ge.mean(0) / ge.mean(0)[0], gt.mean(0) / gt.mean(0)[0])
    for k in sc_e[0]:
        e = np.array([d[k] for d in sc_e]); t = np.array([d[k] for d in sc_t]); se = np.array([d[k].std() for d in sc_eb]); st = np.array([d[k].std() for d in sc_tb])
        rel = e / t - 1; z = (e - t) / np.sqrt(se ** 2 + st ** 2)
        relb = np.array([sc_eb[i][k] / sc_tb[i][k] - 1 for i in range(nT)])
        res['scal'][k] = dict(emu=e.tolist(), truth=t.tolist(), se_e=se.tolist(), se_t=st.tolist(), rel=rel.tolist(), z=z.tolist(),
                              rel_ci=np.percentile(relb, [2.5, 97.5], 1).T.tolist(), cls=classify_scalar(rel, z, 'static'))
    for k in ds[0]:
        D = np.array([d[k] for d in ds]); F = np.array([f[k] for f in fl]); ci = np.array([np.percentile(d[k], [2.5, 97.5]) for d in dsb])
        res['dist'][k] = dict(D=D.tolist(), floor=F.tolist(), ci=ci.tolist(), cls=classify_dist(D, F, k))
    for ob, r in res['tauint'].items():
        e, t, se, st = map(np.array, (r['emu'], r['truth'], r['se_e'], r['se_t'])); rel = e / t - 1; z = (e - t) / np.sqrt(se ** 2 + st ** 2)
        r['rel'] = rel.tolist(); r['z'] = z.tolist(); r['cls'] = classify_scalar(rel, z, 'tau', r['ok'])
    # pilot-style aggregate statics
    u_e, u_t = np.array(res['scal']['U4']['emu']), np.array(res['scal']['U4']['truth']); m_e, m_t = np.array(res['scal']['m2']['emu']), np.array(res['scal']['m2']['truth'])
    res['D_U4'] = float(np.sqrt(((u_e - u_t) ** 2).mean())); res['D_logm2'] = float(np.sqrt((np.log(m_e / m_t) ** 2).mean()))
    return res, acf_curves


# ---------------- quench ----------------
def qgrid(total):
    base = []; p = 1
    while 4 * p <= total:
        base += [4 * p] + ([6 * p] if 6 * p <= total else []); p *= 2
    return np.array(sorted(set(base)))


class Q:
    def __init__(s, f):
        d = np.load(f); s.L = int(d['L']); s.tr = int(d['tau_rec']); s.nq = int(d['nq']); s.temps = d['temps']; s.tws = d['tws']; s.total = int(d['total_sw'])
        s.Nc = (s.L // 2) ** 2; s.A, s.E, s.O = d['A'], d['E'], d['O']

    def at(s, t_sw):
        k = np.asarray(t_sw) // s.tr
        m = 2 * s.A[k].astype(np.float64) / s.L ** 2; e = -s.E[k].astype(np.float64) / (4 * s.Nc); O = s.O[:, k].astype(np.float64) / (4 * s.Nc)
        return m ** 2, e, O


def qstats(m2, e, O, w, tg, tws):
    """w: [nb, C] weights; returns dict of curves [nb, len(tg)]."""
    out = dict(m2=w @ m2.T, e=w @ e.T)
    for k, tw in enumerate(tws):
        j = int(np.where(tg == tw)[0][0]); C = w @ O[k].T; out[f'C{tw}'] = C / C[:, j:j + 1]
    return out


def zeff(tg, m2c, lo, hi):
    sel = (tg >= lo) & (tg <= hi); x = np.log(tg[sel]); X = np.c_[np.ones(sel.sum()), x]
    beta = np.linalg.lstsq(X, np.log(m2c[..., sel]).T, rcond=None)[0][1]; return 1.75 / beta


def compare_q(emu, tru, label):
    assert emu.L == tru.L and emu.total == tru.total; tg = qgrid(emu.total); tws = [int(w) for w in tru.tws]
    tg = np.array(sorted(set(tg.tolist()) | set(tws)))
    res = dict(label=label, L=emu.L, tau=emu.tr, temps=emu.temps.tolist(), tgrid=tg.tolist(), dist={}, z={}, curves={})
    Me, Ee, Oe = emu.at(tg); Mt, Et, Ot = tru.at(tg); nq = emu.nq; windows = [(16, 256)] + ([(64, 1024)] if emu.L >= 64 else [])
    per = {k: dict(D=[], floor=[], ci=[]) for k in ('q_m2_logrms', 'q_C20_rms', 'q_C200_rms', 'q_e_rms')}
    def D(se, st):
        post = {tw: tg > tw for tw in tws}
        return dict(q_m2_logrms=np.sqrt(np.mean(np.log(se['m2'] / st['m2']) ** 2, -1)), q_e_rms=np.sqrt(np.mean((se['e'] - st['e']) ** 2, -1)),
                    q_C20_rms=np.sqrt(np.mean((se['C20'] - st['C20'])[..., post[20]] ** 2, -1)), q_C200_rms=np.sqrt(np.mean((se['C200'] - st['C200'])[..., post[200]] ** 2, -1)))
    for i, T in enumerate(emu.temps):
        b = slice(i * nq, (i + 1) * nq); u = np.full((1, nq), 1. / nq); W = wmat(nq)  # paired: same W for emu and truth
        args_e = (Me[:, b], Ee[:, b], Oe[:, :, b]); args_t = (Mt[:, b], Et[:, b], Ot[:, :, b])
        se0, st0 = qstats(*args_e, u, tg, tws), qstats(*args_t, u, tg, tws); seb, stb = qstats(*args_e, W, tg, tws), qstats(*args_t, W, tg, tws)
        d0, db = D(se0, st0), D(seb, stb)
        fs = {k: [] for k in d0}
        for _ in range(NSPLIT):
            p = rs.permutation(nq); w1 = np.zeros((1, nq)); w2 = np.zeros((1, nq)); w1[0, p[:nq // 2]] = 2. / nq; w2[0, p[nq // 2:]] = 2. / nq
            dd = D(qstats(*args_t, w1, tg, tws), qstats(*args_t, w2, tg, tws))
            for k in fs: fs[k].append(float(dd[k][0]))
        for k in per:
            per[k]['D'].append(float(d0[k][0])); per[k]['floor'].append(float(np.mean(fs[k])) / math.sqrt(2)); per[k]['ci'].append(np.percentile(db[k], [2.5, 97.5]).tolist())
        res['curves'][f'{T:.4f}'] = {k: dict(emu=se0[k][0].tolist(), truth=st0[k][0].tolist()) for k in se0}
        if abs(T - obs.TC) < 1e-6:
            for lo, hi in windows:
                ze, zt = zeff(tg, se0['m2'], lo, hi)[0], zeff(tg, st0['m2'], lo, hi)[0]; zeb, ztb = zeff(tg, seb['m2'], lo, hi), zeff(tg, stb['m2'], lo, hi)
                dz = zeb - ztb; rel = ze / zt - 1; z = (ze - zt) / dz.std()
                res['z'][f'{lo}-{hi}'] = dict(emu=float(ze), truth=float(zt), dz=float(ze - zt), dz_ci=np.percentile(dz, [2.5, 97.5]).tolist(),
                                              se_dz=float(dz.std()), ci_e=np.percentile(zeb, [2.5, 97.5]).tolist(), ci_t=np.percentile(ztb, [2.5, 97.5]).tolist(),
                                              cls=classify_scalar([rel], [z], 'z'))
    for k, v in per.items(): v['cls'] = classify_dist(v['D'], v['floor'], k); res['dist'][k] = v
    return res


def pilot_repro(tag, L, e):
    f = os.path.join(obs.P2, f'curve_{tag}_L{L}.npz')
    if not os.path.exists(f): f = os.path.join(obs.P2B, f'curve_{tag}_L{L}.npz')
    if not os.path.exists(f): return None
    c = np.load(f); return float(max(np.abs(c['m2'] - e.m2p).max(), np.abs(c['m4'] - e.m4p).max()))


if __name__ == '__main__':
    out = dict(eq={}, q={}, repro={}); curves = {}
    truth = {}
    def T(L, tau):
        k = (L, tau)
        if k not in truth: truth[k] = Eq(os.path.join(R, f'eq_truth_L{L}.npz'), tau)
        return truth[k]
    for f in sorted(os.listdir(R)):
        if not f.startswith('eq_') or 'truth' in f: continue
        tag, L = f[3:-4].rsplit('_L', 1); L = int(L); tau = int(tag.split('tau')[1].split('_')[0]) if 'tau' in tag else 2
        tf = os.path.join(R, f'eq_truth_L{L}.npz')
        if not os.path.exists(tf): continue
        print('eq', tag, L, flush=True); e = Eq(os.path.join(R, f), tau)
        r, ac = compare_eq(e, T(L, tau), tag); out['eq'][f'{tag}_L{L}'] = r
        for (ob, i), (ce, ct) in ac.items(): curves[f'acf|{tag}|{L}|{ob}|{i}|emu'] = ce; curves[f'acf|{tag}|{L}|{ob}|{i}|truth'] = ct
        for i in range(len(e.Ts)):
            Fe, Ft = e.chain_feats(i), T(L, tau).chain_feats(i)
            curves[f'Pm|{tag}|{L}|{i}|emu'] = Fe['H'].sum(0); curves[f'Pm|{tag}|{L}|{i}|truth'] = Ft['H'].sum(0)
            curves[f'Sk|{tag}|{L}|{i}|emu'] = Fe['Sk'].mean(0); curves[f'Sk|{tag}|{L}|{i}|truth'] = Ft['Sk'].mean(0)
            curves[f'cl|{tag}|{L}|{i}|emu'] = e.cl[e.blk(i)].sum(0); curves[f'cl|{tag}|{L}|{i}|truth'] = T(L, tau).cl[T(L, tau).blk(i)].sum(0)
        curves[f'ylast|{tag}|{L}'] = e.ylast; curves[f'ylast|truth|{L}'] = T(L, tau).ylast
        if L in (16, 32): out['repro'][f'{tag}_L{L}'] = pilot_repro(tag, L, e)
    for L in (16, 32):
        if os.path.exists(os.path.join(R, f'eq_truth_L{L}.npz')): out['repro'][f'truth_L{L}'] = pilot_repro('truth', L, T(L, 2))
    qt = {}
    for f in sorted(os.listdir(R)):
        if not f.startswith('q_') or 'truth' in f: continue
        tag, L = f[2:-4].rsplit('_L', 1); L = int(L); tf = os.path.join(R, f'q_truth_L{L}.npz')
        if not os.path.exists(tf): continue
        if L not in qt: qt[L] = Q(tf)
        print('q', tag, L, flush=True); out['q'][f'{tag}_L{L}'] = compare_q(Q(os.path.join(R, f)), qt[L], tag)
    os.makedirs(H, exist_ok=True)
    json.dump(out, open(os.path.join(H, 'results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(H, 'curves.npz'), **curves); print('written results.json, curves.npz')
