"""Measured cost (supplementary cost section): GPU job-hours recomputed from the released timing records.

Rows whose inputs are scheduler logs or planning documents that are not released are not recomputed here (listed in
verify/UNVERIFIED.md). Ratios and totals are additionally checked arithmetically against the printed values
(consistency of the table, marked route='arithmetic').
"""
import json
import re

from verify.common import VERIFY, Missing, results_root

H = 3600.0
ARITH = 'arithmetic'


def J(rel):
    p = results_root() / rel
    if not p.exists():
        raise Missing(rel)
    return json.loads(p.read_text())


def kernel_dir_hours(d):
    """Per-kernel rollout seconds of a protocol/gradient run plus its non-kernel stages (classical, lock, reference, score)."""
    root = results_root() / d
    infos = [p for p in sorted(root.glob('pred/*_info.json')) if p.name != 'classical_info.json']
    if not infos:
        raise Missing(f'{d}/pred/*_info.json')
    kern = sum(v for p in infos for k, v in json.loads(p.read_text()).items() if k.startswith('roll_s_'))
    t = J(f'{d}/timing.json')
    return (kern + sum(t[k] for k in ('classical', 'lock', 'truth', 'score'))) / H, len(infos)


def _blocks(put):
    def gradient():
        h, n = kernel_dir_hours('temperature_gradient/contract0'); assert n == 7
        put('cost.gradient', h)

    def protocols():
        h, n = kernel_dir_hours('driven_protocols/contract0'); assert n == 5
        put('cost.protocols', h)
        put('cost.protocols.est', J('driven_protocols/cost_manifest_main.json')['total_gpu_h'])

    def replication():
        put('cost.replication', sum(kernel_dir_hours(f'{s}/contract{c}')[0] for s in ('temperature_gradient', 'driven_protocols')
                                    for c in (1, 2)))

    def j2():
        h = sum(J('driven_protocols_j2/precal_J050/run_timing.json').values()) / H
        for c in (0, 1, 2):
            t = J(f'driven_protocols_j2/contract{c}/training/timing.json')
            h += sum(v for k, v in t.items() if k.startswith('stage_')) / H
            h += kernel_dir_hours(f'driven_protocols_j2/contract{c}/protocols')[0]
        put('cost.j2', h)

    def tdgl():
        root = results_root() / 'baseline_tdgl/contract0/timing'
        T2 = [json.loads(p.read_text()) for p in sorted(root.glob('*.json'))]
        if not T2:
            raise Missing('baseline_tdgl/contract0/timing')
        cpu = {'lock', 'verify', 'score'}
        assert {d['stage'] for d in T2} == cpu | {'targets', 'fit', 'predict'}
        put('cost.tdgl', sum(d['seconds'] for d in T2 if d['stage'] not in cpu) / H)

    def xi():
        root = results_root() / 'driven_correlation_length/main/done'
        dn = [json.loads(p.read_text()) for p in sorted(root.glob('*.json')) if '.pending.' not in p.name]
        if not dn:
            raise Missing('driven_correlation_length/main/done')
        assert len(dn) == 87
        put('cost.xi', sum(d['seconds_this_attempt'] for d in dn) / H)
        b = J('driven_correlation_length/bench/bench.json')
        put('cost.xi.est', b['total_gpu_h'] + b['group_gpu_h']['mpnn_all_periods_x_seeds'])

    def weight_pilot():
        root = results_root() / 'structure_objective_factorial/weight_pilot/done'
        recs = [json.loads(p.read_text()) for p in sorted(root.glob('*.json'))]
        if not recs:
            raise Missing('structure_objective_factorial/weight_pilot/done')
        assert len(recs) == 41
        put('cost.wp', sum(d['wall_s'] for d in recs) / H)

    def matched_estimate():
        man = J('matched_comparison/cost_manifest_main_draft.json')
        for c in (0, 1, 2):
            put(f'cost.matched.est.s{c}', sum(j['gpu_h'] for j in man['jobs'] if j['contract_seed'] == c))

    return [gradient, protocols, replication, j2, tdgl, xi, weight_pilot, matched_estimate]


RATIOS = {  # key: (numerator, denominator)
    'cost.f.ratio': ('cost.f.tot', 'cost.f.est.tot'), 'cost.f.ratio.a': ('cost.f.a', 'cost.f.est.a'),
    'cost.f.ratio.b': ('cost.f.b', 'cost.f.est.b'), 'cost.wp.ratio': ('cost.wp', 'cost.wp.est'),
    'cost.matched.ratio': ('cost.matched.tot', 'cost.matched.est'),
    'cost.matched.ratio.s0': ('cost.matched.s0', 'cost.matched.est.s0'),
    'cost.matched.ratio.s1': ('cost.matched.s1', 'cost.matched.est.s1'),
    'cost.matched.ratio.s2': ('cost.matched.s2', 'cost.matched.est.s2'),
    'cost.family.ratio': ('cost.family', 'family.x.cost.est'), 'cost.gradient.ratio': ('cost.gradient', 'cost.gradient.est'),
    'cost.protocols.ratio': ('cost.protocols', 'cost.protocols.est'), 'cost.backbones.ratio': ('cost.backbones', 'cost.backbones.est'),
    'cost.potts.ratio': ('cost.potts', 'cost.potts.est'), 'cost.dynexp.ratio': ('cost.dynexp', 'cost.dynexp.est'),
    'cost.replication.ratio': ('cost.replication', 'cost.replication.est'), 'cost.j2.ratio': ('cost.j2', 'cost.j2.est'),
    'cost.xi.ratio': ('cost.xi', 'cost.xi.est'),
}
TOTAL = ['cost.f.a', 'cost.f.b', 'cost.wp', 'cost.matched.tot', 'cost.family', 'cost.gradient', 'cost.protocols', 'cost.cal.ext',
         'cost.tdgl', 'cost.backbones', 'cost.potts', 'cost.dynexp', 'cost.replication', 'cost.j2', 'cost.xi']


def values():
    V = {}
    exp = json.loads((VERIFY / 'expected_values.json').read_text())['script']

    def put(k, v, route=None):
        e = dict(v=float(v))
        if k in exp:
            e['fmt'] = exp[k]['fmt']
        if route:
            e['route'] = route
        V[k] = e
    for b in _blocks(put):
        try:
            b()
        except Missing:
            pass
    val = lambda k: V[k]['v'] if k in V else exp[k]['value'] if k in exp else None
    for k, (a, b) in RATIOS.items():
        if k in exp and val(a) is not None and val(b) is not None:
            put(k, val(a) / val(b), ARITH)
    put('cost.f.tot', val('cost.f.a') + val('cost.f.b'), ARITH)
    tot = sum(val(k) for k in TOTAL)
    put('cost.tot', tot, ARITH)
    put('cost.tot.fshare', 100 * val('cost.f.tot') / tot, ARITH)
    put('cost.f.att.excl.h', val('cost.f.att.failed.h') + val('cost.f.att.stopped.h') + val('cost.f.att.dup.h'), ARITH)
    return V
