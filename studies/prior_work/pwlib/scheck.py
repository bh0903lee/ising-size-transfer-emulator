"""D-family sampler check (PLAN.md s5; coordinator decision 2026-12-05). Contract validation chains only.

For ONE trained D net (the check seed) and ONE sampler, `run` produces the rollout arrays of every small-system gate
statistic with EXACTLY the frozen gate's rollouts (same functions, RNG labels, chains, burn, records, temperatures):
  eq     per contract size L: h2hlib.rollout.eq_curve('emu', m, L, grid, rollout.chains, rollout.burn, rollout.nrec,
         'selroll|<seed>|<e>', label='selroll') (= h2hlib.kernels.rollout_val_score, i.e. V_eq): per-chain time means
         m2c, m4c [nT, chains];
  quench quench_curve('emu', m, L, Tq, gate.quench_chains, t_quench, 'lkgate|<seed>|<e>', label='lkgate_quench') (=
         lklib.gate.quench_gate): m [nt, chains];
  tau    lklib.gate.rollout_series(m, L, Ts, gate.tau_chains, gate.tau_burn, n_val_frames, ('lkgate_tau', seed, L)) (=
         lklib.gate.tau_gate): m [n_frames, len(Ts) * chains];
and the validation-side quantities of the gate (identical for every sampler). `components(arrays, pick)` recomputes the
gate values E_U4, E_m2 (per L), E_q, E_tau from the arrays for a chain selection `pick` (None = all chains: the
gate's own values, bitwise - tests_pw 16).
Comparison of a candidate sampler with the reference (EM 2000), fixed before any check (r5, Audit N18-04 option A):
a direct EQUIVALENCE check of signed differences of the rollout observables themselves (not of error scores), point by
point on the same validation units (same temperatures / quench times / chains):
  m2   per L and eq temperature T: d = (<m^2>_cand(T) - <m^2>_EM(T)) / <m^2>_val(T)   (signed relative difference)
  U4   per L and eq temperature T: d = U4_cand(T) - U4_EM(T)
  q    per L and quench time t:    d = log <m^2>_cand(t) - log <m^2>_EM(t)
  tau  per L and tau temperature T: d = log(tau_cand(T) / tau_EM(T))   (tau_int of the rollout m^2 series)
  PAIRED: both rollouts use the same RNG labels, hence the same start states chain by chain; SE = SD of d over n_boot
  bootstrap replicates resampling the chains (per temperature for eq / tau, all chains for quench) with the SAME indices
  for both samplers; CI = d -/+ z SE (z = cfg samplercheck.z). A point PASSES iff its CI lies inside [-margin, +margin]
  (|d| + z SE <= margin), margin = margin_frac x the gate tolerance of the matching gate component (E_m2, E_U4, E_q,
  E_tau; margin_frac 0.5 -> 0.025, 0.01, 0.05, log(1.2)/2): a fixed practical tolerance; a larger SE never loosens it.
  Non-finite values: any non-finite raw array -> ValueError (validate(); also on saving a part); any non-finite m2 / U4 /
  q point -> ValueError. tau: if the EM rollout's tail closure fails at T (tau_int not closed), the point is recorded as
  'not_verifiable' (the tau metric cannot test that point; NOT agreement and NOT evidence of convergence); if EM closes
  but the candidate does not -> 'fail'; a point whose bootstrap leaves fewer than 90 % closed replicates -> 'not_verifiable'.
  A candidate agrees iff no point fails (not_verifiable tau points are reported). Gate verdicts are reported, not used.
Decision: the candidate list (cfg samplercheck.candidates, increasing NFE) is fixed; the chosen sampler is the FIRST
(smallest NFE) candidate that agrees. If none agrees: decision 'none' - no run B; the D family is reported with its
small-system gate only, computed with the reference sampler.
Scope of a pass (wording limit): agreement with EM-2000 within fixed tolerances on the small-system gate observables of
the check seed. Not distributional equivalence, not numerical convergence, and not extended to the other training seeds.
"""
import math

import numpy as np
import torch

from . import frozen  # noqa: F401
from h2hlib.rollout import eq_curve, quench_curve  # noqa: E402
from h2hlib.sim import TAU  # noqa: E402
from h2hlib.stats import tau_int  # noqa: E402
from lklib.gate import DEFAULT, rollout_series, mags  # noqa: E402

COMPS = ('E_U4', 'E_m2', 'E_q', 'E_tau')


PARTS = ('eq', 'tau', 'quench')          # one selection-stage job per (sampler, part); run(parts=...) = their union


@torch.no_grad()
def run(model, va, T_fine, Tq, t_quench, rcfg, seed, gcfg=None, parts=PARTS):
    """Arrays (numpy) of the gate rollouts of `parts` + validation quantities: {f'L{L}': {part: {...}}}."""
    c = dict(DEFAULT, **(gcfg or {})); res = {}
    for e, (fr, T, kind) in enumerate(va):
        L = 2 * fr.shape[-1]; Tn = np.asarray(T, float)
        if kind == 'eq':
            if fr.shape[1] == 0 or not ({'eq', 'tau'} & set(parts)):
                continue
            d = res.setdefault(f'L{L}', {})
        elif 'quench' in parts:
            d = res.setdefault(f'L{L}', {})
        else:
            continue
        if kind == 'eq' and 'eq' in parts:
            grid = np.unique(np.round(Tn, 7)); m = ((fr.float() - 2) / 2).mean((2, 3)).numpy()     # as rollout_val_score (float32)
            m2v = np.array([(m[:, np.isclose(Tn, t)] ** 2).mean() for t in grid]); m4v = np.array([(m[:, np.isclose(Tn, t)] ** 4).mean() for t in grid])
            cur = eq_curve('emu', model, L, grid, rcfg['chains'], rcfg['burn'], rcfg['nrec'], f'selroll|{seed}|{e}', label='selroll')
            d['eq'] = dict(grid=grid, m2v=m2v, m4v=m4v, m2c=np.asarray(cur['m2']), m4c=np.asarray(cur['m4']))
        if kind == 'eq' and 'tau' in parts:
            frv = fr[:int(c['tau_frames'])] if c.get('tau_frames') else fr
            mv = mags(frv); nf = mv.shape[0]; Ts = [t for t in T_fine if np.isclose(Tn, t, atol=1e-5).any()]
            mr, _, _ = rollout_series(model, L, Ts, c['tau_chains'], c['tau_burn'], nf, ('lkgate_tau', seed, L))
            tv = [tau_int(mv[:, np.flatnonzero(np.isclose(Tn, t, atol=1e-5))] ** 2) for t in Ts]
            d['tau'] = dict(Ts=np.asarray(Ts, float), m=mr, chains=int(c['tau_chains']), tau_val=np.array([x[0] for x in tv]), closed_val=np.array([x[1] for x in tv]))
        if kind != 'eq':
            ks = np.asarray(t_quench, int) // TAU; mv = mags(fr[torch.as_tensor(ks)])
            roll = quench_curve('emu', model, L, Tq, c['quench_chains'], t_quench, f'lkgate|{seed}|{e}', label='lkgate_quench')
            d['quench'] = dict(m=np.asarray(roll['m'], np.float64), lm2v=np.log((mv ** 2).mean(1)))
    return res


def _boot_pick(arr, rs):
    """Chain resampling (with replacement) of one sampler's arrays: dict of index arrays."""
    p = {}
    for Lk, d in arr.items():
        if 'eq' in d:
            n = d['eq']['m2c'].shape[1]; p[(Lk, 'eq')] = rs.randint(0, n, size=(d['eq']['m2c'].shape[0], n))
        if 'tau' in d:
            ch = d['tau']['chains']; p[(Lk, 'tau')] = rs.randint(0, ch, size=(len(d['tau']['Ts']), ch))
        if 'quench' in d:
            n = d['quench']['m'].shape[1]; p[(Lk, 'quench')] = rs.randint(0, n, size=n)
    return p


def components(arr, pick=None):
    """{Lk: dict(E_U4, E_m2, E_q, E_tau, n_roll_unclosed_at_closed_val)} from the arrays (pick: chain indices or None)."""
    out = {}
    for Lk, d in arr.items():
        o = {}
        if 'eq' in d:
            q = d['eq']; ix = None if pick is None else pick[(Lk, 'eq')]
            m2 = q['m2c'] if ix is None else np.take_along_axis(q['m2c'], ix, 1); m4 = q['m4c'] if ix is None else np.take_along_axis(q['m4c'], ix, 1)
            m2r, m4r = m2.mean(1), m4.mean(1); U4r = 1 - m4r / (3 * m2r ** 2); U4v = 1 - q['m4v'] / (3 * q['m2v'] ** 2)
            o['E_U4'] = float(np.sqrt(np.mean((U4r - U4v) ** 2))); o['E_m2'] = float(np.mean(np.abs(m2r / q['m2v'] - 1)))
        if 'tau' in d:
            q = d['tau']; ch = q['chains']; lr = []; un = 0
            for i in range(len(q['Ts'])):
                x = q['m'][:, i * ch:(i + 1) * ch] ** 2
                if pick is not None:
                    x = x[:, pick[(Lk, 'tau')][i]]
                tr, cr = tau_int(x); tv, cv = q['tau_val'][i], bool(q['closed_val'][i])
                un += int(cv and not cr)
                if cv and cr and tr > 0 and tv > 0:
                    lr.append(abs(math.log(tr / tv)))
            o['E_tau'] = float(np.mean(lr)) if lr else float('nan'); o['n_roll_unclosed_at_closed_val'] = un
        if 'quench' in d:
            q = d['quench']; m = q['m'] if pick is None else q['m'][:, pick[(Lk, 'quench')]]
            o['E_q'] = float(np.mean(np.abs(np.log((m ** 2).mean(1)) - q['lm2v'])))
        out[Lk] = o
    return out


def merge(*arrs):
    out = {}
    for a in arrs:
        for Lk, d in a.items():
            for part, q in d.items():
                if part in out.setdefault(Lk, {}):
                    raise ValueError(f'part {Lk}/{part} twice')
                out[Lk][part] = q
    return out


def same_layout(ref, cand):
    """Paired comparison needs identical chain layouts (same temperatures, chains, records)."""
    if sorted(ref) != sorted(cand):
        return False
    for Lk in ref:
        if sorted(ref[Lk]) != sorted(cand[Lk]):
            return False
        for part, q in ref[Lk].items():
            for k, v in q.items():
                w = cand[Lk][part][k]
                if np.shape(v) != np.shape(w) or (k in ('grid', 'Ts', 'm2v', 'm4v', 'tau_val', 'closed_val', 'lm2v', 'chains') and not np.array_equal(v, w)):
                    return False
    return True


RAW = dict(eq=('m2c', 'm4c', 'm2v', 'm4v'), tau=('m',), quench=('m', 'lm2v'))
NV_MIN = 0.9            # fraction of bootstrap replicates with closed tau needed for a verifiable tau point


def validate(arr, where='sampler check'):
    """ValueError if any raw rollout / validation array is non-finite (Audit N18-03)."""
    for Lk, d in arr.items():
        for part, q in d.items():
            for k in RAW.get(part, ()):
                if k in q and not np.all(np.isfinite(np.asarray(q[k], float))):
                    raise ValueError(f'{where}: non-finite values in {Lk}/{part}/{k} (GPU fault policy: failure)')


def observables(arr, pick=None):
    """{(Lk, comp, i): value} with comp in m2 (relative to validation), U4, q (log m2), tau ((tau, closed))."""
    o = {}
    for Lk, d in arr.items():
        if 'eq' in d:
            q = d['eq']; ix = None if pick is None else pick[(Lk, 'eq')]
            m2 = q['m2c'] if ix is None else np.take_along_axis(q['m2c'], ix, 1); m4 = q['m4c'] if ix is None else np.take_along_axis(q['m4c'], ix, 1)
            m2r, m4r = m2.mean(1), m4.mean(1)
            for i in range(len(m2r)):
                o[(Lk, 'm2', i)] = m2r[i] / q['m2v'][i]; o[(Lk, 'U4', i)] = 1 - m4r[i] / (3 * m2r[i] ** 2)
        if 'quench' in d:
            q = d['quench']; m = q['m'] if pick is None else q['m'][:, pick[(Lk, 'quench')]]; lm = np.log((m ** 2).mean(1))
            for i in range(len(lm)):
                o[(Lk, 'q', i)] = lm[i]
        if 'tau' in d:
            q = d['tau']; ch = q['chains']
            for i in range(len(q['Ts'])):
                x = q['m'][:, i * ch:(i + 1) * ch] ** 2
                if pick is not None:
                    x = x[:, pick[(Lk, 'tau')][i]]
                tr, cr = tau_int(x); o[(Lk, 'tau', i)] = (float(tr), bool(cr and tr > 0))
    return o


MARGIN_OF = dict(m2='E_m2', U4='E_U4', q='E_q', tau='E_tau')


def _x_of(arr, Lk, comp, i):
    d = arr[Lk]
    return float(d['eq']['grid'][i]) if comp in ('m2', 'U4') else float(d['tau']['Ts'][i]) if comp == 'tau' else int(i)


def _diff(a, b, comp):
    if comp == 'tau':
        return math.log(a[0] / b[0]) if (a[1] and b[1]) else float('nan')
    return float(a - b)


def compare(ref, cand, sc, gcfg=None):
    """Rule of the module docstring. ref / cand: arrays of run(). sc: cfg samplercheck. Returns dict(agree, rows, ...)."""
    if not same_layout(ref, cand):
        raise ValueError('sampler check: reference and candidate rollouts differ in layout (not paired)')
    validate(ref, 'sampler check (reference)'); validate(cand, 'sampler check (candidate)')
    c = dict(DEFAULT, **(gcfg or {})); po_r, po_c = observables(ref), observables(cand); rs = np.random.RandomState(int(sc['boot_seed']))
    for k in po_r:
        if k[1] != 'tau' and not (np.isfinite(po_r[k]) and np.isfinite(po_c[k])):
            raise ValueError(f'sampler check: non-finite {k[1]} at {k[0]} point {k[2]} (GPU fault policy: failure)')
    nb = int(sc['n_boot']); boot = {k: [] for k in po_r}
    for _ in range(nb):
        pk = _boot_pick(ref, rs); br, bc = observables(ref, pk), observables(cand, pk)
        for k in po_r:
            boot[k].append(_diff(bc[k], br[k], k[1]))
    rows = []; z = float(sc['z'])
    for k in sorted(po_r, key=lambda k: (k[0], ('m2', 'U4', 'q', 'tau').index(k[1]), k[2])):
        Lk, comp, i = k; margin = float(sc['margin_frac']) * float(c[MARGIN_OF[comp]]); bs = np.asarray(boot[k], float); fin = bs[np.isfinite(bs)]
        d = _diff(po_c[k], po_r[k], comp); se = float(fin.std(ddof=1)) if len(fin) > 2 else float('nan')
        r = dict(size=Lk, component=comp, x=_x_of(ref, Lk, comp, i), cand=po_c[k][0] if comp == 'tau' else po_c[k], ref=po_r[k][0] if comp == 'tau' else po_r[k],
                 diff=d, se=se, z=z, ci95=[d - z * se, d + z * se] if np.isfinite(d) and np.isfinite(se) else None, margin=margin, n_boot_finite=int(len(fin)))
        if comp == 'tau' and not po_r[k][1]:
            r.update(status='not_verifiable', reason='EM-2000 rollout tau not closed (tail closure fails): this metric cannot test this point')
        elif comp == 'tau' and not po_c[k][1]:
            r.update(status='fail', reason='candidate tau not closed where EM-2000 closes')
        elif comp == 'tau' and len(fin) < NV_MIN * nb:
            r.update(status='not_verifiable', reason=f'only {len(fin)}/{nb} bootstrap replicates with closed tau')
        else:
            r.update(status='pass' if (np.isfinite(se) and abs(d) + z * se <= margin) else 'fail')
        rows.append(r)
    comps = {}
    for r in rows:
        comps.setdefault(f"{r['size']}/{r['component']}", []).append(r['status'])
    summary = {k: ('fail' if 'fail' in v else 'pass' if 'pass' in v else 'not_verifiable') for k, v in comps.items()}
    return dict(agree=not any(r['status'] == 'fail' for r in rows), rows=rows, components=summary,
                not_verifiable=[k for k, v in summary.items() if v == 'not_verifiable'], gate_points=dict(ref=components(ref), cand=components(cand)))


def decide(results, candidates):
    """First candidate (list order = increasing NFE) whose comparison agrees, else None."""
    for s in candidates:
        if results[s]['agree']:
            return s
    return None


def save(path, arr, meta):
    """Arrays -> one npz (flat keys '<L>/<part>/<name>') + meta json string. Refuses non-finite raw arrays (N18-03)."""
    import json
    validate(arr, f'sampler-check part {path}')
    flat = {f'{Lk}/{part}/{k}': np.asarray(v) for Lk, d in arr.items() for part, q in d.items() for k, v in q.items()}
    flat['meta'] = np.array(json.dumps(meta, sort_keys=True, default=float))
    tmp = str(path) + '.tmp.npz'; np.savez(tmp, **flat)
    import os
    os.replace(tmp, path)


def load(path):
    import json
    z = np.load(path, allow_pickle=False); arr = {}
    for k in z.files:
        if k == 'meta':
            continue
        Lk, part, name = k.split('/'); v = z[k]
        arr.setdefault(Lk, {}).setdefault(part, {})[name] = int(v) if name == 'chains' else v
    return arr, json.loads(str(z['meta']))
