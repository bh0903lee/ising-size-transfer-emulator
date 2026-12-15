"""G2: writes cfg_c1.json, cfg_c2.json (r4: contracts 1 and 2 only; contract 0 = N9, PLAN.md 16.1) from the N9 config (studies/driven_xi_long/cfg.json, frozen) and
the checkpoint set models.json (PLAN.md r2 section 3).  python -B make_cfgs.py [--check]

While models.json has "final": false the configs are NOT written here: they go to SCRATCH_plan/cfg_c<k>.provisional.json
(dry runs and tests only), so no dxi stage can be pointed at a provisional checkpoint set by mistake (internal audit g1).
stop_rule.max_gpu_h = ESTIMATED BUDGET (operator stop; r4 name) = 1.5 x the per-contract estimate 2.6 + 62.5 x n_seed x c GPU-h (c = models.json
rollout_cost_ratio, the final model's rollout step cost relative to AR4-RF5). It covers emulator, truth, small systems and
retries. dxi's stop rule is inert while stop_rule.bench is null (as in N9), so this is NOT an automatic kill switch: the
operator writes OUT_c<k>/STOP when the actual GPU-h (g2_ops.py gpuh) exceed it (audit g2; Audit final audit 12-05 section 8).

Every key of the N9 config is kept except: name, rng_root, contract, contract_id, kernels, kernels_note, emu.seeds,
emu_big.seeds, stop_rule.note, plan (asserted). Contract ids and checkpoint sha256 are checked against the files now.
--check: exit 0 iff the configs on disk are exactly what this script would write (used by run_g2.sh and the tests).
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent; CN = H.parent; DXI = CN / 'driven_xi'
PLAN = 'studies/driven_long_c12/PLAN.md r4'
CONTRACTS = {'1', '2'}   # r4 (Audit final audit G2-02, PLAN.md 16.1): contract 0 = N9 (same nets, same design), not re-run
CHANGED = {'name', 'rng_root', 'contract', 'contract_id', 'kernels', 'kernels_note', 'emu', 'emu_big', 'stop_rule', 'plan'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    base = json.loads((CN / 'driven_xi_long' / 'cfg.json').read_text()); M = json.loads((H / 'models.json').read_text()); out = {}
    if set(M['contracts']) != CONTRACTS:
        raise SystemExit(f"models.json contracts {sorted(M['contracts'])} != {sorted(CONTRACTS)} (PLAN.md 16.1: contract 0 is N9)")
    for k, c in sorted(M['contracts'].items()):
        if sha(DXI / c['contract'] / 'contract.json') != c['contract_id']:
            raise SystemExit(f'contract {k}: contract id differs from the file now')
        units = {}
        for u, e in c['units'].items():
            if not u.startswith('emu_s') or not u[5:].isdigit():
                raise SystemExit(f'unit name {u}: must be emu_s<seed> (dxi roles)')
            if sha(DXI / e['net']) != e['sha256']:
                raise SystemExit(f'contract {k} {u}: sha256 differs from the file now')
            units[u] = dict(type=M['type'], variant=M['variant'], net=e['net'], sha256=e['sha256'])
        seeds = sorted(int(u[5:]) for u in units)
        g = copy.deepcopy(base)
        g.update(name=f'G2 driven_long_c12 contract {k} ({PLAN}): N9 design (P = 1600-6400, doubled runs, emulator seeds {seeds} at L = 128 and 256) on NN contract {k}'
                      + ('' if M['final'] else ' [PROVISIONAL checkpoint set]'),
                 rng_root=f'driven_long_c{k}', contract=c['contract'], contract_id=c['contract_id'], kernels=units,
                 kernels_note=f"checkpoint set from driven_long_c12/models.json (final = {M['final']}): {M['status']}", plan=PLAN)
        g['emu'] = dict(base['emu'], seeds=seeds); g['emu_big'] = dict(base['emu_big'], seeds=seeds)
        c = float(M.get('rollout_cost_ratio', 1.0)); est = 2.6 + 62.5 * len(seeds) * c
        g['stop_rule'] = dict(base['stop_rule'], max_gpu_h=round(1.5 * est),
                              note=f'G2: max_gpu_h = ESTIMATED BUDGET (operator stop), 1.5 x the estimate {est:.0f} GPU-h per contract (PLAN.md 8, 16.3); '
                                   'it covers all GPU work of this contract run (emulator, truth, small systems, retries and re-runs on other cards). '
                                   'NOT an automatic kill switch (no benchmark, dxi stop rule inert as in N9): the operator writes OUT_c<k>/STOP when the '
                                   'actual GPU-h (g2_ops.py gpuh) exceed it.')
        assert set(g) == set(base) and all(g[x] == base[x] for x in set(base) - CHANGED)
        for key, allowed in (('emu', {'seeds'}), ('emu_big', {'seeds'}), ('stop_rule', {'note', 'max_gpu_h'})):   # audit g4
            assert set(g[key]) == set(base[key]) and {x for x in base[key] if g[key][x] != base[key][x]} <= allowed, key
        out[f'cfg_c{k}.json'] = json.dumps(g, indent=1) + '\n'
    return out


def main():
    out = build(); final = json.loads((H / 'models.json').read_text())['final'] is True
    if not final:   # provisional: dry-run copies only (audit g1)
        d = H / 'SCRATCH_plan'; out = {n.replace('.json', '.provisional.json'): t for n, t in out.items()}
        stale = [n for n in ('cfg_c0.json', 'cfg_c1.json', 'cfg_c2.json') if (H / n).exists()]   # cfg_c0.json: any leftover from r3
        if '--check' in sys.argv:   # READ-ONLY (Audit r2-A G2-m01): reports, never creates or removes anything
            bad = [n for n, t in out.items() if not (d / n).exists() or (d / n).read_text() != t]
            bad += [f'{n} exists while models.json is provisional (remove it with make_cfgs.py without --check)' for n in stale]
            print('provisional configs up to date' if not bad else f'provisional configs differ: {bad}'); return 1 if bad else 0
        d.mkdir(exist_ok=True)
        for n in stale:
            (H / n).unlink()   # a provisional config must not stay where run_g2.sh / dxi would find it (explicit write mode only)
        for n, t in out.items():
            (d / n).write_text(t); print('wrote (provisional)', d / n)
        return 0
    if '--check' in sys.argv:
        bad = [n for n, t in out.items() if not (H / n).exists() or (H / n).read_text() != t]
        bad += [f'{n} exists but contract {n[5]} is not run (PLAN.md 16.1)' for n in ('cfg_c0.json',) if (H / n).exists()]
        print('configs up to date' if not bad else f'configs differ from make_cfgs.py output: {bad}'); return 1 if bad else 0
    for n, t in out.items():
        (H / n).write_text(t); print('wrote', n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
