"""N18 post-processor of the frozen dxi scorer's output: N16's lk_post (role -> family renaming, seed_range removal,
two-sided stationarity eligibility, separate steady-state / finite-window tables) and lk_pair (model-vs-model paired
contrasts on shared truth replicates), imported unchanged.

  python -B pw_post.py --out OUT_dxi_A        -> OUT_dxi_A/score_families.json, OUT_dxi_A/score_families.md

Adaptations made HERE (the N16 code is not edited):
  * lk_post marks a model as 'reference_model' when its cfg type is not an N16 kernel type; for that flag only, the pw
    kernel types (pw_gao, pw_diff) are presented to lk_post as 'lk' (a copy of the cfg; the main-model roles (type n13) stay the
    reference). Every number is copied unchanged from score.json.
  * the paired model-vs-model contrasts use cfg 'pw_pairs' (passed to lk_pair as its 'n16_pairs'); a pair side naming a
    cfg 'pw_groups' entry (the main model <key> of cfg_pw main_model = its seed roles <key>_s1..s3) is expanded to one pair per
    member (per seed, lk_pair unchanged) and one POOLED contrast (`pooled`, below), stored under
    '<a>_vs_<group> (pooled)';
  * pooled contrast (as lk_pair, same reconstruction and cross-check against score.json): the group's error is the
    member mean E_m2(group) = mean_s E_m2(s) (point and replicate-wise; the members' chains are independent and
    resampled independently, the truth replicates are shared), d = E_m2(a) - E_m2(group) and |r_a| - mean_s |r_s|;
    interval and label by dxi.paired; steady_state only if the truth, a and EVERY member are stationary;
  * the output key 'n16' is renamed 'n18' and the table title says N18;
  * lk_pair.compute calls lk_dxi.install() (it reads only npz files and LOCK.json hashes, no kernel); afterwards the
    N18 hooks are re-installed (pw_dxi.install) so that dxi in the same process keeps loading pw kernels.
dxi's own score.md and figures are not used.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pwlib import frozen  # noqa: E402,F401
import lk_post  # noqa: E402  (frozen N16 post-processor)

PW_TYPES = ('pw_gao', 'pw_diff')


def view(cfg):
    v = copy.deepcopy(cfg)
    for mc in v['kernels'].values():
        if mc.get('type') in PW_TYPES:
            mc['type'] = 'lk'
    return v


def convert(sc, cfg):
    res = lk_post.convert(sc, view(cfg)); res['n18'] = res.pop('n16'); return res


CONDITIONAL = ('Intervals are conditional on the fixed training seeds: the bootstrap resamples chains and truth replicates, not training '
               'seeds. They do not measure training-seed variability (the main model rows are given per seed as well as pooled; each prior-work '
               'family is the net chosen by the selection rule among its seeds). A narrow interval does not mean that training is stable.')


def table(res, main='the main model'):
    t = lk_post.table(res).replace('# N16 driven response by kernel family', f'# N18 driven response by family (prior-work methods and the main model {main})', 1)
    a, b = (t.split('\n', 1) + [''])[:2]
    return a + '\n\n' + CONDITIONAL + '\n' + b


def expand(cfg):
    """(per-member pairs for lk_pair, pooled pairs [(a, group)]) of cfg pw_pairs / pw_groups."""
    G = cfg.get('pw_groups') or {}; per, pooled = [], []
    for a, b in cfg.get('pw_pairs', []):
        if a in G:
            raise ValueError(f'pw_pairs: group {a} must be the second side')
        if b in G:
            per += [[a, m] for m in G[b]]; pooled.append((a, b))
        else:
            per.append([a, b])
    return per, pooled


def pooled(out, cfg, score, pairs):
    """{P: {'<a>_vs_<group> (pooled)': ...}} (module docstring). Same integrity checks and reconstruction as lk_pair.compute."""
    import numpy as np
    import lk_pair
    import pw_dxi
    dxi = pw_dxi.install(); lock = dxi.lock; out = Path(out); G = cfg['pw_groups']
    v = lock.verify(out / 'LOCK.json', out); tm = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tm['ok']:
        raise RuntimeError('integrity check failed (lock or truth manifest)')
    Lk = lock.Locked(out / 'LOCK.json', out); drop = Lk.json('pred/DROPPED.json')
    inv = {fam: role for role, fam in cfg['role_map'].items()}; Lt = cfg['target_L']; res = {}
    need = sorted({a for a, _ in pairs} | {m for _, g in pairs for m in G[g]})
    for r in cfg['periods']:
        P = r['P']
        if P in drop['P']:
            continue
        p = dxi.proto_of(cfg, P); sc = score['P'][str(P)]
        RT = dxi.Run(dict(np.load(out / 'truth' / f'truth_P{P}_L{Lt}.npz')), p, Lt, ('truth', P, Lt), cfg)
        qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w)
        t_st = bool((sc['truth'][str(Lt)].get('stationarity') or {}).get('passed') is True); E = {}
        for fam in need:
            role = inv[fam]; R = dxi.Run(Lk.npz(f'pred/{role}_P{P}_L{Lt}.npz'), p, Lt, (role, P, Lt), cfg)
            q, b = dxi.quant(R, R.w0), dxi.quant(R, R.w); pt, bs = dxi.errs(q, qt), dxi.errs(b, bt)
            ref = sc['models'][f'{role}_L{Lt}']
            for k in ('r', 'E_m2'):
                if abs(float(pt[k][0]) - ref[k]['point']) > 1e-9 * max(1., abs(ref[k]['point'])):
                    raise RuntimeError(f'{role} P{P}: recomputed {k} {pt[k][0]} differs from score.json {ref[k]["point"]}')
            E[fam] = dict(E_m2=(float(pt['E_m2'][0]), np.asarray(bs['E_m2'], float)), r=(abs(float(pt['r'][0])), np.abs(np.asarray(bs['r'], float))), n=R.B, role=role,
                          stationary=bool((ref.get('stationarity') or {}).get('passed') is True))
        out_P = {}
        for a, g in pairs:
            M = [E[m] for m in G[g]]; A = E[a]
            grp = {k: (float(np.mean([m[k][0] for m in M])), np.mean([m[k][1] for m in M], axis=0)) for k in ('E_m2', 'r')}
            dE = lk_pair.relabel(dxi.paired(A['E_m2'], grp['E_m2'], None, RT.B, M[0]['n']), a)
            dr = lk_pair.relabel(dxi.paired(A['r'], grp['r'], None, RT.B, M[0]['n']), a)
            el = dict(truth_stationary=t_st, a_stationary=A['stationary'], members_stationary={m: E[m]['stationary'] for m in G[g]})
            el['b_stationary'] = all(el['members_stationary'].values())        # lk_post.table reads it
            el['stationary_all'] = bool(t_st and A['stationary'] and all(el['members_stationary'].values())); el['scope'] = 'steady_state' if el['stationary_all'] else 'finite_window'
            if not el['stationary_all']:
                for c in (dE, dr):
                    c['label_finite_window'] = c['label']; c['label'] = lk_pair.NOT_SS
            out_P[f'{a}_vs_{g} (pooled)'] = dict(a=a, b=f'{g} (pooled: mean of {len(M)} seeds)', group=g, members=G[g], roles=[A['role']] + [m['role'] for m in M], L=Lt, dE_m2=dE, d_abs_r=dr, eligibility=el, pooled=True,
                                                 definition='dE_m2 = E_m2(a) - mean_s E_m2(s); d_abs_r = |r_a| - mean_s |r_s|; members = seeds of the group; shared truth replicates; negative favours a')
        res[str(P)] = out_P
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True); a = ap.parse_args(argv); out = Path(a.out)
    raw = (out / 'score.json').read_bytes(); cfg = json.loads((out / 'cfg_effective.json').read_text())
    res = convert(json.loads(raw), cfg); res['n18']['score_json_sha256'] = hashlib.sha256(raw).hexdigest()
    if cfg.get('pw_pairs'):
        import lk_pair
        import pw_dxi
        per, pool = expand(cfg)
        try:
            for P, v in lk_pair.compute(out, dict(cfg, n16_pairs=per), json.loads(raw)).items():
                res['P'][P]['model_pairs'] = v
            if pool:
                for P, v in pooled(out, cfg, json.loads(raw), pool).items():
                    res['P'][P]['model_pairs'].update(v)
        finally:
            pw_dxi.install()     # lk_pair.compute installs N16's lk_dxi into dxi; restore the N18 hooks for this process
    res['intervals_note'] = CONDITIONAL; (out / 'score_families.json').write_text(json.dumps(res, indent=1)); mk = ' + '.join((cfg.get('pw_groups') or {}).keys()) or 'the main model'
    (out / 'score_families.md').write_text(table(res, mk))
    print(table(res, mk))


if __name__ == '__main__':
    main()
