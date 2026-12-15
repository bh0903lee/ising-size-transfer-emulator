"""N18 prior_work driver (PLAN.md). Contract data only; nothing here opens a truth file.

Usage:  python -B pw.py <cmd> --cfg cfg_pw.json [--out OUT] [...]
  jobs                      every job of the selection stage in run order, one per line '<kind> <a> <b> <status>', last line
                            'end <n>' (printed only if the list is complete). Kinds: ref (reference gates of the main
                            model's checkpoints = cfg main_model (C4r5 net_emu_s1..s3 of contract 0) seeds 1-3, FIRST), cand (G family: train + gate), dtrain (D family: train), dpart (D sampler
                            check parts, after dtrain of the check seed), dcheck (decision, after all parts), dgate (D gate, after dcheck). Status: todo | partial |
                            trained | corrupt | done (final). --visible: only the jobs whose prerequisites are final
                            (what pw_worker.py may run now)
  ref_gate --name N         gate + validation NLL of a reference checkpoint (cmd_ref_gate: loader of cfg ref_spec (C4r5: h2h.load_trained as lk), the same
                            gate and NLL functions and record as N16's lk.cmd_ref_gate)  -> OUT/ref/<N>.gate.json
  train --family F --seed S train one candidate on the TRAIN chains -> OUT/sel/<F>_s<S>.{pt,json}; D resumes from
                            OUT/work/<F>_s<S>.ckpt.pt
  gate  --family F --seed S small-system gate (lklib.gate.run_gate, import) -> OUT/sel/<F>_s<S>.gate.json; D uses the
                            sampler fixed by the sampler check (OUT/sel/<F>_samplercheck.json)
  cand  --family F --seed S train then gate (G family; one job)
  dpart --family D --part SMP:PART  one part (eq | tau | quench) of the sampler check: the gate rollouts of the check seed with
                            sampler SMP (reference EM-2000 or a declared candidate) -> OUT/check/<F>_s<seed>.<SMP>.<PART>.npz
  dcheck --family D         sampler decision (PLAN s5, pwlib/scheck.py; pre-declared paired rule): smallest-NFE candidate
                            agreeing with the reference, else 'none' (no run B) -> OUT/sel/D_samplercheck.json
  select                    selection rule (PLAN s6) -> OUT/SELECTION.json, OUT/GATE_TABLE.md, OUT/nets/net_<F>.pt +
                            manifest. Exit 2 missing records
  bench --what ...          timing only (random weights or random data; no result): see cmd_bench
  dxicfg --run A|B          fill cfg_dxi_<run>_template.json with the selected nets -> cfg_dxi_<run>.json
  wbce                      WBCE table statistics of the pool (deterministic)
Worker use: --claim DIR --token T (lk.py / lklib.claims semantics: checked before every publish; exit 6 lost, 7 I/O).
Environment: H2H_DEVICE=cpu|cuda.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pwlib import frozen  # noqa: E402,F401
from pwlib import data as PD  # noqa: E402
from pwlib import models as PM  # noqa: E402
from pwlib import train as PT  # noqa: E402
from pwlib import scheck  # noqa: E402,F401  (sampler check; imported here so the freeze scan sees it)
from pwlib import mainmodel  # noqa: E402  (the main model's identity: one cfg entry)
import h2h  # noqa: E402  (frozen headtohead driver: load_trained for the C4r5 reference nets)
import lk  # noqa: E402  (N16 driver, frozen; import only: Ctx, ref gate, choose, reference rule, gap SE, guards)
from lklib import aio, claims  # noqa: E402
from lklib.gate import run_gate  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.sim import DEV, gen  # noqa: E402

TRAIN_KEYS = ('name', 'family', 'type', 'seed', 'arch', 'n_params', 'net_sha256', 'contract_id', 'pool_sha256')
GATE_KEYS = ('V_eq', 'checks', 'passed', 'net_sha256')
CHECK_KEYS = ('family', 'seed', 'net_sha256', 'decision', 'sampler')
FINAL = ('done',)
say = lk.say


def guard():
    lk.guard()


def resolve(p):
    p = Path(p); return p if p.is_absolute() else HERE / p


def cname(fam, seed):
    return f'{fam}_s{int(seed)}'


def out_dir(a, cfg):
    return resolve(a.out or cfg.get('out', 'OUT'))


def fams(cfg, kind=None):
    return [f for f, c in cfg['families'].items() if kind is None or c['type'] == kind]


# ------------------------------------------------------------------------------------------------ context

class Ctx(lk.Ctx):
    """lk.Ctx (contract, frozen chain split) + the pair pools of PLAN s4."""

    def pool(s):
        if getattr(s, '_pool', None) is None:
            p = s.cfg['pool']; s._pool = PD.draw_pairs(s.tr, p['n_pairs'], s.cfg['train']['quench_fraction'], p['pool_seed'])
        return s._pool

    def vpool(s):
        if getattr(s, '_vpool', None) is None:
            p = s.cfg['pool']; s._vpool = PD.draw_pairs(s.va, p['n_val_pairs'], s.cfg['train']['quench_fraction'], p['pool_seed'] + 1)
        return s._vpool

    def wbce(s):
        if getattr(s, '_wb', None) is None:
            s._wb = PD.wbce_table(s.pool())
        return s._wb


# ------------------------------------------------------------------------------------------------ status

def train_status(out, fam, seed):
    """todo | partial (D checkpoint only) | corrupt | trained."""
    n = cname(fam, seed); f, err = aio.read_json(out / 'sel' / f'{n}.json', TRAIN_KEYS); pt = out / 'sel' / f'{n}.pt'
    if err == 'missing':
        return 'partial' if (out / 'work' / f'{n}.ckpt.pt').exists() else 'todo'
    if f is None or not pt.exists() or lock.sha256(pt) != f['net_sha256']:
        return 'corrupt'
    return 'trained'


def gate_status(out, fam, seed):
    st = train_status(out, fam, seed)
    if st != 'trained':
        return st
    n = cname(fam, seed); f, _ = aio.read_json(out / 'sel' / f'{n}.json', TRAIN_KEYS); g, err = aio.read_json(out / 'sel' / f'{n}.gate.json', GATE_KEYS)
    if err == 'missing':
        return 'trained'
    if g is None:
        return 'corrupt'
    return 'done' if g['net_sha256'] == f['net_sha256'] else 'trained'


def samplers_of(fc):
    """(reference sampler, candidate list in increasing NFE) of a D family (pre-declared in cfg)."""
    return fc['sampler_ref'], list(fc['sampler_candidates'])


def part_file(out, fam, seed, smp, part):
    return out / 'check' / f'{cname(fam, seed)}.{smp}.{part}.npz'


def part_status(out, fam, seed, smp, part):
    if train_status(out, fam, seed) != 'trained':
        return 'todo'
    f = part_file(out, fam, seed, smp, part)
    if not f.exists():
        return 'todo'
    from pwlib import scheck
    try:
        _, meta = scheck.load(f)
    except Exception:
        return 'corrupt'
    t, _ = aio.read_json(out / 'sel' / f'{cname(fam, seed)}.json', TRAIN_KEYS)
    return 'done' if (meta.get('net_sha256') == t['net_sha256'] and meta.get('sampler') == smp and meta.get('part') == part) else 'corrupt'


def check_status(cfg, out, fam):
    fc = cfg['families'][fam]; s = fc['check_seed']
    if train_status(out, fam, s) != 'trained':
        return 'todo'
    c, err = aio.read_json(out / 'sel' / f'{fam}_samplercheck.json', CHECK_KEYS)
    if err == 'missing':
        return 'todo'
    f, _ = aio.read_json(out / 'sel' / f'{cname(fam, s)}.json', TRAIN_KEYS); ref, cands = samplers_of(fc)
    ok = c is not None and c['net_sha256'] == f['net_sha256'] and c.get('sampler_ref') == ref and c.get('candidates') == cands
    return 'done' if ok else 'corrupt'


def check_decision(cfg, out, fam):
    """The sampler-check record. c['decision'] = chosen candidate or 'none'; c['sampler'] = the sampler of the gates
    (chosen candidate, or the reference sampler when none agrees); c['run_B'] = whether run B may use this family."""
    c, _ = aio.read_json(out / 'sel' / f'{fam}_samplercheck.json', CHECK_KEYS)
    if c is None or check_status(cfg, out, fam) != 'done':
        raise RuntimeError(f'{fam}: no valid sampler-check record (run dcheck first; PLAN s5)')
    return c


def job_list(cfg, out, visible=False):
    """[dict(id, kind, a, b, lam, status)] of every job, in run order (references first). With visible=True only the jobs
    whose prerequisites are final. Raises (never returns a partial list) on error."""
    J = [dict(id=f'ref_{n}', kind='ref', a=n, b='-', lam=None, status=lk.ref_status(cfg, out, n), pre=[]) for n in cfg.get('refs', {})]
    for fam, fc in cfg['families'].items():
        if fc['type'] == 'gao':
            J += [dict(id=f'cand_{cname(fam, s)}', kind='cand', a=fam, b=str(s), lam=None, status=gate_status(out, fam, s), pre=[]) for s in fc['seeds']]
        else:
            st = {s: train_status(out, fam, s) for s in fc['seeds']}
            J += [dict(id=f'dtrain_{cname(fam, s)}', kind='dtrain', a=fam, b=str(s), lam=None, status='done' if st[s] == 'trained' else st[s], pre=[]) for s in fc['seeds']]
            cs = fc['check_seed']; ref, cands = samplers_of(fc); from pwlib.scheck import PARTS
            parts = [dict(id=f'dpart_{cname(fam, cs)}_{smp}_{pt}', kind='dpart', a=fam, b=f'{smp}:{pt}', lam=None, status=part_status(out, fam, cs, smp, pt),
                          pre=[f'dtrain_{cname(fam, cs)}']) for smp in [ref] + cands for pt in PARTS]
            J += parts
            J.append(dict(id=f'dcheck_{fam}', kind='dcheck', a=fam, b=str(cs), lam=None, status=check_status(cfg, out, fam), pre=[q['id'] for q in parts]))
            J += [dict(id=f'dgate_{cname(fam, s)}', kind='dgate', a=fam, b=str(s), lam=None, status=gate_status(out, fam, s) if st[s] == 'trained' else 'todo',
                       pre=[f'dtrain_{cname(fam, s)}', f'dcheck_{fam}']) for s in fc['seeds']]
    if len({j['id'] for j in J}) != len(J):
        raise RuntimeError('duplicate job ids')
    if visible:
        fin = {j['id'] for j in J if j['status'] in FINAL}
        J = [j for j in J if all(p in fin for p in j['pre'])]
    return J


def cmd_jobs(cfg, out, visible=False):
    J = job_list(cfg, out, visible)
    print('\n'.join([f"{j['kind']} {j['a']} {j['b']} {j['status']}" for j in J] + [f'end {len(J)}']))
    return 0


# ------------------------------------------------------------------------------------------------ train / gate

def card():
    return lk.card()


def val_dsm_of(m, ctx, cfg):
    return PT.val_dsm(m, ctx.vpool(), DEV, seed=cfg['pool']['val_noise_seed'])


def cmd_train(ctx, cfg, out, fam, seed):
    d = out / 'sel'; d.mkdir(parents=True, exist_ok=True); (out / 'work').mkdir(exist_ok=True); n = cname(fam, seed); fc = cfg['families'][fam]
    if train_status(out, fam, seed) == 'trained':
        say('cached', n); return
    torch.manual_seed(int(seed)); m = PM.build(fc).to(DEV); pool = ctx.pool(); t0 = time.time()
    rec = dict(name=n, family=fam, type=fc['type'], seed=int(seed), arch=PM.arch_of(m), n_params=m.n_params, describe=m.describe(),
               contract_id=ctx.cid, train_sizes=cfg['train']['sizes'], train_on_quench=cfg['train']['on_quench'], quench_fraction=cfg['train']['quench_fraction'],
               split=ctx.split, pool=dict(cfg['pool'], entries=[dict(entry=p['entry'], kind=p['kind'], l=p['l'], n=p['n'], weight=p['weight'], idx_sha256=p['idx_sha256']) for p in pool]),
               pool_sha256=PD.pool_digest(pool), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', torch=torch.__version__)
    if fc['type'] == 'gao':
        wt = None
        if fc['loss'] == 'wbce':
            wt, ws = ctx.wbce(); rec['wbce'] = ws
        rec['train'] = PT.train_gao(m, pool, cfg['gao_train'], int(seed), DEV, wt, log=lambda s: say(n, s))
        v, per, chains, counts = lk.val_nll_of(m, ctx, cfg)        # frozen validation_nll; cfg val_nll False only in smoke tests
        rec.update(val_nll=v, val_nll_per_entry=per, val_nll_per_chain=chains, val_nll_chain_counts=counts)
        lk.finite_or_fail(f'train {n}', rec['train']['train_loss_best'], *([v] if cfg.get('val_nll', True) else []), *[p.detach().cpu().numpy() for p in m.parameters()])
    else:
        r = PT.train_diff(m, pool, cfg['diff_train'], int(seed), DEV, ckpt=out / 'work' / f'{n}.ckpt.pt', log=lambda s: say(n, s), guard=guard)
        rec['train'] = r
        if not r['finished']:
            raise RuntimeError(f'{n}: training stopped before {r["iters"]} iterations')
        v, per = val_dsm_of(m, ctx, cfg); rec.update(val_dsm=v, val_dsm_per_entry=per)
        lk.finite_or_fail(f'train {n}', v, *[p.detach().cpu().numpy() for p in m.parameters()])
    rec.update(card=card(), wall_s=time.time() - t0)
    guard(); aio.save_torch(d / f'{n}.pt', m.state_dict()); rec['net_sha256'] = lock.sha256(d / f'{n}.pt')
    guard(); aio.put_json(d / f'{n}.json', rec, indent=1, default=float)
    ck = out / 'work' / f'{n}.ckpt.pt'
    if ck.exists():
        ck.unlink()
    say(f"{n}: trained ({rec['n_params']} params) val {'NLL ' + format(rec['val_nll'], '.6f') if 'val_nll' in rec else 'DSM ' + format(rec['val_dsm'], '.5f')} {rec['wall_s']:.0f} s")


def load_cand(out, fam, seed, sampler=None):
    n = cname(fam, seed); rec = json.loads((out / 'sel' / f'{n}.json').read_text())
    return PM.load(out / 'sel' / f'{n}.pt', rec, DEV, sampler), rec


def gate_values(g):
    return [g['V_eq'], *[d['eq'][q] for d in g['per_size'].values() for q in ('E_U4', 'E_m2')], *[d['quench']['E_q'] for d in g['per_size'].values() if 'quench' in d]]


def cmd_gate(ctx, cfg, out, fam, seed, sampler=None, dest=None, gcfg_over=None):
    """Gate one trained candidate. D: sampler = the sampler-check decision unless given (dcheck passes both explicitly)."""
    n = cname(fam, seed); fc = cfg['families'][fam]
    if train_status(out, fam, seed) != 'trained':
        raise RuntimeError(f'{n}: not trained')
    f = dest or (out / 'sel' / f'{n}.gate.json'); sha = lock.sha256(out / 'sel' / f'{n}.pt')
    if fc['type'] == 'diffusion' and sampler is None:
        sampler = check_decision(cfg, out, fam)['sampler']
    g, _ = aio.read_json(f, GATE_KEYS)
    if g is not None and g['net_sha256'] == sha and g.get('sampler') == sampler:
        say('cached', f.name); return g
    m, rec = load_cand(out, fam, seed, sampler); t0 = time.time()
    ga = lk.gate_args(ctx, cfg)
    if gcfg_over:
        ga['gcfg'] = dict(ga['gcfg'] or {}, **gcfg_over.get('gate', {})); ga['rcfg'] = dict(ga['rcfg'], **gcfg_over.get('rollout', {}))
        ga['t_quench'] = [t for t in ga['t_quench'] if t <= gcfg_over.get('t_quench_max', 10 ** 9)]
    g = run_gate(m, ctx.va, **ga)
    g.update(name=n, family=fam, seed=int(seed), net_sha256=sha, sampler=sampler, gate_s=time.time() - t0, card=card(), nfe=getattr(m, 'nfe', None))
    lk.finite_or_fail(f'gate {n}', *gate_values(g))
    guard(); aio.put_json(f, g, indent=1, default=float)
    say(f'{n}: V_eq {g["V_eq"]:.4f} passed(all components) {g["passed"]} sampler {sampler} {lk._gate_line(g)} ({g["gate_s"]:.0f} s)')
    return g


def gate_over(ga, over):
    """Smoke-only reductions of the gate arguments (cfg samplercheck.overrides; null in production)."""
    if over:
        ga = dict(ga); ga['gcfg'] = dict(ga['gcfg'] or {}, **over.get('gate', {})); ga['rcfg'] = dict(ga['rcfg'], **over.get('rollout', {}))
        ga['t_quench'] = [t for t in ga['t_quench'] if t <= over.get('t_quench_max', 10 ** 9)]
    return ga


def cmd_dpart(ctx, cfg, out, fam, smp, part):
    """One part ('eq' | 'tau' | 'quench') of the sampler check: the gate's rollouts of the check seed with sampler smp
    (pwlib/scheck.run) -> OUT/check/<F>_s<seed>.<smp>.<part>.npz."""
    from pwlib import scheck
    fc = cfg['families'][fam]; s = fc['check_seed']; ref, cands = samplers_of(fc)
    if smp not in [ref] + cands or part not in scheck.PARTS:
        raise SystemExit(f'sampler {smp} / part {part} not declared in cfg')
    if part_status(out, fam, s, smp, part) == 'done':
        say('cached', part_file(out, fam, s, smp, part).name); return
    if train_status(out, fam, s) != 'trained':
        raise RuntimeError(f'{cname(fam, s)}: not trained')
    m, rec = load_cand(out, fam, s, smp); ga = gate_over(lk.gate_args(ctx, cfg), cfg['samplercheck'].get('overrides')); t0 = time.time()
    arr = scheck.run(m, ctx.va, parts=(part,), **ga)
    meta = dict(family=fam, seed=int(s), net_sha256=rec['net_sha256'], sampler=smp, part=part, wall_s=time.time() - t0, card=card(), nfe=getattr(m, 'nfe', None),
                gate_args=dict(rcfg=ga['rcfg'], gcfg=ga['gcfg'], t_quench=list(ga['t_quench']), seed=ga['seed']))
    (out / 'check').mkdir(parents=True, exist_ok=True); guard(); scheck.save(part_file(out, fam, s, smp, part), arr, meta)
    say(f'{cname(fam, s)} {smp} {part}: {meta["wall_s"]:.0f} s')


def cmd_dcheck(ctx, cfg, out, fam):
    """Sampler decision (PLAN s5, pwlib/scheck.py): every candidate vs the reference sampler, paired; the smallest-NFE
    candidate that agrees, else 'none' (no run B). CPU only (reads the part files)."""
    from pwlib import scheck
    fc = cfg['families'][fam]; s = fc['check_seed']; n = cname(fam, s); sc = cfg['samplercheck']; ref, cands = samplers_of(fc)
    if check_status(cfg, out, fam) == 'done':
        say('cached sampler check', fam); return
    f, _ = aio.read_json(out / 'sel' / f'{n}.json', TRAIN_KEYS); arrs, files, metas = {}, {}, {}
    for smp in [ref] + cands:
        if any(part_status(out, fam, s, smp, pt) != 'done' for pt in scheck.PARTS):
            raise RuntimeError(f'{n} {smp}: sampler-check parts missing')
        ld = [scheck.load(part_file(out, fam, s, smp, pt)) for pt in scheck.PARTS]
        arrs[smp] = scheck.merge(*[a for a, _ in ld]); metas[smp] = {pt: m for pt, (_, m) in zip(scheck.PARTS, ld)}
        files[smp] = {pt: dict(file=str(part_file(out, fam, s, smp, pt).relative_to(out)), sha256=lock.sha256(part_file(out, fam, s, smp, pt))) for pt in scheck.PARTS}
    gc = dict(lk.gate_args(ctx, cfg)['gcfg'] or {}); t0 = time.time()
    res = {c: scheck.compare(arrs[ref], arrs[c], sc, gc) for c in cands}; ch = scheck.decide(res, cands)
    rec = dict(family=fam, seed=int(s), net_sha256=f['net_sha256'], sampler_ref=ref, candidates=cands, rule=sc['rule'], n_boot=sc['n_boot'], boot_seed=sc['boot_seed'],
               z=sc['z'], margin_frac=sc['margin_frac'], overrides=sc.get('overrides'), comparisons=res, decision=ch or 'none', sampler=ch or ref, run_B=ch is not None,
               reference_points=scheck.components(arrs[ref]), part_files=files, part_wall_s={k: {pt: m['wall_s'] for pt, m in v.items()} for k, v in metas.items()},
               compare_s=time.time() - t0, card=card())
    guard(); aio.put_json(out / 'sel' / f'{fam}_samplercheck.json', rec, indent=1, default=float)
    say(f"{fam}: sampler check " + ', '.join(f"{c} agree {res[c]['agree']}" for c in cands) + f" -> decision {rec['decision']} (gate sampler {rec['sampler']}, run B {rec['run_B']})")


def refs_missing(cfg, out):
    return lk.refs_missing(cfg, out)


def load_ref(ctx, cfg, name):
    """(kernel, provenance) of a reference checkpoint = a seed of cfg main_model, by cfg ref_spec[name]: loader 'h2h' (C4r5,
    DESIGN_BRIEF s1): h2h.load_trained exactly as lk.cmd_ref_gate (provenance manifest verified against the contract);
    loader 'n13': N13's own loader (pwlib/n13.py). The net must be the file of cfg refs[name] (what lk.ref_status hashes)."""
    from pwlib import n13
    sp = cfg['ref_spec'][name]
    if sp.get('loader') == 'h2h':
        net = lk.resolve(cfg['refs'][name])
        if lock.sha256(net) != sp['sha256']:
            raise RuntimeError(f'{name}: sha256 of {net} differs from ref_spec')
        if not net.with_name(net.stem + '.manifest.json').is_file():
            raise RuntimeError(f'{name}: no provenance manifest next to {net}')
        k, prov = h2h.load_trained(dict(type='p2', variant=sp['variant']), net, ctx.C)
        return k, dict(loader='h2h', key=sp['key'], seed=sp['seed'], net_sha256=sp['sha256'], h2h=prov)
    if sp.get('loader') != 'n13':
        raise RuntimeError(f'{name}: unknown reference loader {sp.get("loader")}')
    if lk.resolve(cfg['refs'][name]).resolve() != n13.net_path(sp, lk.HERE).resolve():
        raise RuntimeError(f'{name}: refs path and ref_spec disagree')
    k, sha = n13.load(sp, ctx.cid, ctx.C.cfg['J2'], lk.HERE)
    return k, dict(loader='n13', key=sp['key'], seed=sp['seed'], struct=sp['struct'], net_sha256=sha)


def cmd_ref_gate(ctx, cfg, out, name):
    """lk.cmd_ref_gate with the reference loader of load_ref (lk's is fixed to C4r5): same run_gate, gate_args, val_nll_of,
    record keys and finiteness check, so lk.ref_status / active_components / the gap SE read it unchanged."""
    net = lk.resolve(cfg['refs'][name]); d = out / 'ref'; d.mkdir(parents=True, exist_ok=True)
    if lk.ref_status(cfg, out, name) == 'done':
        say('cached', name); return
    k, prov = load_ref(ctx, cfg, name)
    t0 = time.time(); g = run_gate(k, ctx.va, **lk.gate_args(ctx, cfg)); v, per, chains, counts = lk.val_nll_of(k, ctx, cfg)
    g.update(name=name, net=str(cfg['refs'][name]), net_sha256=lock.sha256(net), provenance=prov, hist=int(k.hist), val_nll=v, val_nll_per_entry=per,
             val_nll_per_chain=chains, val_nll_chain_counts=counts, n_params=int(sum(p.numel() for p in k.parameters())), gate_s=time.time() - t0, card=card())
    lk.finite_or_fail(f'reference gate {name}', g['V_eq'], *[d_['eq'][q] for d_ in g['per_size'].values() for q in ('E_U4', 'E_m2')],
                      *[d_['quench']['E_q'] for d_ in g['per_size'].values() if 'quench' in d_], *([v] if cfg.get('val_nll', True) else []))
    guard(); aio.put_json(d / f'{name}.gate.json', g, indent=1, default=float)
    say(f'{name}: V_eq {g["V_eq"]:.4f} val NLL {v} passed {g["passed"]} {lk._gate_line(g)} ({g["gate_s"]:.0f} s)')


# ------------------------------------------------------------------------------------------------ selection

def gate_table(sel, refs):
    f4 = lambda x: '—' if x is None or not np.isfinite(x) else f'{x:.4f}'
    comps = lk.COMPONENTS; sizes = sorted(sel['active_components'] or {})
    cols = '| name | params | sampler | train loss | val NLL | gap to main model (SE) | val DSM | V_eq | ' + ' | '.join(f'{c} {L}' for L in sizes for c in comps) + ' | gate |'
    o = ['# N18 gate table (contract validation chains only)', '', f"Active pass criteria (every reference checkpoint passes them): {json.dumps(sel['active_components'])}", '',
         'val NLL: frozen h2hlib validation_nll (exact likelihood; G family and references). D family has no likelihood: val DSM = DSM loss on the validation pool '
         '(fixed noise; reported only). gap to main model: candidate minus the mean of the reference checkpoints (main-model seeds), as N16 (equal-weight entry mean, SE paired on the same validation chains, stratified by entry).', '',
         cols, '|' + '---|' * (cols.count('|') - 1)]

    def row(name, npar, smp, tr, va, gap, se, dsm, veq, checks, verdict):
        cells = [(f"{f4(checks[L]['values'].get(c))}{'' if checks[L]['passed'].get(c) else ' ✗'}" if L in checks else '—') for L in sizes for c in comps]
        return f"| {name} | {npar} | {smp or ''} | {f4(tr)} | {f4(va)} | {f4(gap)}{'' if se is None else f' ({se:.4f})'} | {f4(dsm)} | {f4(veq)} | " + ' | '.join(cells) + f' | {verdict} |'
    for n, g in refs.items():
        o.append(row(n + ' (main model)', g.get('n_params', ''), '', None, g.get('val_nll'), None, None, None, g['V_eq'], g['checks'], 'reference'))
    for fam, v in sel['families'].items():
        for r in v['table']:
            o.append(row(r['name'] + (' **chosen**' if r['name'] == v['chosen']['name'] else ''), r['n_params'], r.get('sampler'), r.get('train_loss'), r.get('val_nll'), r.get('val_nll_gap'),
                         r.get('val_nll_gap_se'), r.get('val_dsm'), r['V_eq'], r['checks_full'], 'pass' if r['passed'] else 'fail'))
    sc = sel.get('samplercheck') or {}
    for fam, c in sc.items():
        o += ['', f"## Sampler check {fam} (seed {c['seed']}): reference {c['sampler_ref']}, candidates {', '.join(c['candidates'])} -> decision {c['decision']} "
                  f"(gate sampler {c['sampler']}; run B {'yes' if c['run_B'] else 'no: D reported with its small-system gate only'})", '',
              f"Rule (fixed before the check): {c['rule']}", '',
              'Scope: agreement with EM-2000 within fixed tolerances on small-system observables of the check seed; not distributional equivalence or convergence; not extended to other seeds.', '',
              '| candidate | size | observable | T or t | candidate | EM-2000 | signed diff | SE (paired bootstrap) | CI | margin | status |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for cand in c['candidates']:
            ci = lambda r: '—' if not r.get('ci95') else f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
            o += [f"| {cand} | {r['size']} | {r['component']} | {r['x']} | {f4(r['cand'])} | {f4(r['ref'])} | {f4(r['diff'])} | {f4(r['se'])} | {ci(r)} | {f4(r['margin'])} | {r['status']} |" for r in c['comparisons'][cand]['rows']]
            nv = c['comparisons'][cand].get('not_verifiable') or []
            if nv:
                o.append(f"| {cand} | not verifiable on the tau metric: {', '.join(nv)} | | | | | | | | | |")
    return '\n'.join(o) + '\n'


def cmd_select(cfg, out):
    miss = refs_missing(cfg, out)
    if miss:
        say('missing reference gates (run them first):', miss); return 2
    refs = {n: aio.read_json(out / 'ref' / f'{n}.gate.json', GATE_KEYS)[0] for n in cfg.get('refs', {})}
    active = lk.active_components(refs) if refs else None
    ref_nll = [g['val_nll'] for g in refs.values() if g.get('val_nll') is not None and np.isfinite(g['val_nll'])]
    ref_mean = float(np.mean(ref_nll)) if ref_nll else None; ref_chains = [g.get('val_nll_per_chain', []) for g in refs.values()]
    missing = [j['id'] for j in job_list(cfg, out) if j['kind'] != 'ref' and j['status'] not in FINAL]
    if missing:
        say('missing jobs:', missing); return 2
    sel = dict(rule='per family: among gate-passing candidates (model seeds) min V_eq, else min V_eq flagged best_attempted; ties -> name; '
                    'gate = the components every reference checkpoint passes (N16 rule, lk.choose / lk.active_components)',
               active_components=active, reference=dict(names=list(refs), val_nll={n: g.get('val_nll') for n, g in refs.items()}, val_nll_mean=ref_mean,
                                                        V_eq={n: g['V_eq'] for n, g in refs.items()}, gate_sha256={n: lock.sha256(out / 'ref' / f'{n}.gate.json') for n in refs}),
               families={}, samplercheck={}, nets={})
    for fam, fc in cfg['families'].items():
        rows = []
        for s in fc['seeds']:
            n = cname(fam, s); fj, gj = out / 'sel' / f'{n}.json', out / 'sel' / f'{n}.gate.json'
            f, _ = aio.read_json(fj, TRAIN_KEYS); g, _ = aio.read_json(gj, GATE_KEYS)
            if g['net_sha256'] != f['net_sha256']:
                say(f'{n}: gate/net hashes disagree'); return 2
            gap = None if ref_mean is None or 'val_nll' not in f else float(f['val_nll'] - ref_mean)
            gap2, se = lk.nll_gap(f.get('val_nll_per_chain', []), f.get('val_nll_chain_counts', []), ref_chains)
            if gap is not None and gap2 is not None and abs(gap - gap2) > 1e-6:
                raise RuntimeError(f'{n}: gap {gap} != per-chain gap {gap2}')
            rows.append(dict(name=n, family=fam, seed=int(s), lam=0.0, V_eq=g['V_eq'], passed=lk.passed_active(g, active), passed_all_components=g['passed'], converged=True,
                             n_params=f['n_params'], train_loss=(f['train'].get('train_loss_best') if fc['type'] == 'gao' else (f['train']['dsm_history'][-1][1] if f['train']['dsm_history'] else None)),
                             val_nll=f.get('val_nll'), val_nll_gap=gap, val_nll_gap_se=se, val_dsm=f.get('val_dsm'), sampler=g.get('sampler'),
                             checks={k: v['values'] for k, v in g['checks'].items()}, checks_full={k: dict(values=v['values'], passed=v['passed'], thresholds=v['thresholds']) for k, v in g['checks'].items()},
                             fit_sha256=lock.sha256(fj), gate_sha256=lock.sha256(gj), net_sha256=f['net_sha256']))
        best, anyp = lk.choose(rows)
        sel['families'][fam] = dict(chosen=best, best_attempted=not anyp, table=rows)
        if fc['type'] == 'diffusion':
            c = check_decision(cfg, out, fam); sel['samplercheck'][fam] = c
            if best['sampler'] != c['sampler']:
                raise RuntimeError(f'{fam}: chosen gate sampler {best["sampler"]} != check decision {c["sampler"]}')
    nd = out / 'nets'; nd.mkdir(parents=True, exist_ok=True)
    for fam, v in sel['families'].items():
        n = v['chosen']['name']; rec = json.loads((out / 'sel' / f'{n}.json').read_text()); dst = nd / f'net_{fam}.pt'
        aio.write_bytes(dst, (out / 'sel' / f'{n}.pt').read_bytes())
        man = dict(type='pw_gao' if rec['type'] == 'gao' else 'pw_diff', family=fam, model_type=rec['type'], arch=rec['arch'], seed=rec['seed'], candidate=n,
                   sampler=v['chosen'].get('sampler'), n_params=rec['n_params'], net_sha256=lock.sha256(dst), contract_id=rec['contract_id'], contract_J2=0.0,
                   train_sizes=rec['train_sizes'], train_on_quench=rec['train_on_quench'], quench_fraction=rec['quench_fraction'],
                   info_tier='contract equilibrium + quench frames (train chains of the frozen split)', fit_record=f'sel/{n}.json', fit_sha256=v['chosen']['fit_sha256'],
                   gate_record=f'sel/{n}.gate.json', gate_sha256=v['chosen']['gate_sha256'])
        aio.put_json(nd / f'net_{fam}.manifest.json', man, indent=1); sel['nets'][fam] = dict(net=str(dst), sha256=man['net_sha256'])
    aio.put_json(out / 'SELECTION.json', sel, indent=1, default=float)
    aio.write_text(out / 'GATE_TABLE.md', gate_table(sel, refs))
    for fam, v in sel['families'].items():
        c = v['chosen']; say(f"{fam}: {c['name']} V_eq {c['V_eq']:.4f} passed {c['passed']} best_attempted {v['best_attempted']} sampler {c.get('sampler')}")
    return 0


# ------------------------------------------------------------------------------------------------ dxi cfg

def cmd_dxicfg(cfg, out, template, dest):
    """Fill a dxi cfg template with the nets chosen by select (path relative to studies/driven_xi, sha256, sampler)."""
    sel = json.loads((out / 'SELECTION.json').read_text()); t = json.loads(Path(template).read_text())
    rel = lambda p: str(Path('..') / Path(p).resolve().relative_to(frozen.NEXT)) if frozen.NEXT in Path(p).resolve().parents else str(Path(p).resolve())
    for role, fam in t['role_map'].items():
        if fam not in sel['nets']:
            raise SystemExit(f'{fam} not selected')
        if cfg['families'][fam]['type'] == 'diffusion' and not sel['samplercheck'][fam]['run_B']:
            raise SystemExit(f"{fam}: no candidate sampler agrees with {sel['samplercheck'][fam]['sampler_ref']} (decision none): run B is not done (PLAN s5)")
        ch = sel['families'][fam]['chosen']; typ = 'pw_gao' if cfg['families'][fam]['type'] == 'gao' else 'pw_diff'
        t['kernels'][role] = dict(type=typ, family=fam, net=rel(sel['nets'][fam]['net']), sha256=sel['nets'][fam]['sha256'], candidate=ch['name'],
                                  gate_passed=ch['passed'], best_attempted=sel['families'][fam]['best_attempted'], **({'sampler': ch['sampler']} if typ == 'pw_diff' else {}))
    bad = [b for b in mainmodel.check(cfg, {Path(template).name: t}) if Path(template).name in b] if t.get('emulators') else []
    if bad:
        raise SystemExit('main model / template inconsistent (pw_main.py sync): ' + '; '.join(bad))
    if 'emulator' in t:
        raise SystemExit("template: 'emulator' (single) is superseded by the list 'emulators' (main model seeds 1-3)")
    for em in t.get('emulators', []):
        if em['role'] in t['role_map']:
            raise SystemExit(f"emulator role {em['role']} already used")
        if em['family'] in t['role_map'].values():
            raise SystemExit(f"family name {em['family']} used twice (lk_post renames roles to families)")
        net = (frozen.DXI / em['net']).resolve() if not Path(em['net']).is_absolute() else Path(em['net'])
        if lock.sha256(net) != em['sha256']:
            raise SystemExit(f'emulator net {net}: sha256 differs from the template')
        sp = cfg['ref_spec'].get(em['family'])
        if sp is None or sp['sha256'] != em['sha256']:
            raise SystemExit(f"emulator {em['role']}: not one of the reference checkpoints of cfg_pw ({sorted(cfg['ref_spec'])})")
        if em['type'] == 'n13':
            from pwlib import n13
            if n13.net_path(em, frozen.DXI).resolve() != net.resolve():
                raise SystemExit(f'emulator net {net} is not N13 OUT/pred/models/<key>_s<seed>/net.pt of its spec')
            sp = cfg['ref_spec'].get(f"{em['key']}_s{em['seed']}")
            if sp is None or sp['sha256'] != em['sha256']:
                raise SystemExit(f"emulator {em['role']}: not one of the reference checkpoints of cfg_pw (seeds {sorted(v['seed'] for v in cfg['ref_spec'].values())})")
        t['role_map'][em['role']] = em['family']
        t['kernels'][em['role']] = {k: v for k, v in em.items() if k not in ('role', 'note')}
        seed = int(em['role'].split('_s')[1])
        if seed not in t['emu']['seeds']:
            t['emu']['seeds'] = sorted(t['emu']['seeds'] + [seed])
    for g, mem in (t.get('pw_groups') or {}).items():
        if g in t['role_map'].values() or any(m not in t['role_map'].values() for m in mem):
            raise SystemExit(f'pw_groups {g}: name clashes with a family or names a family without a role')
    if sorted(int(r.split('_s')[1]) for r in t['role_map']) != sorted(t['emu']['seeds']):
        raise SystemExit('role_map and emu.seeds disagree')
    bud = t.get('estimated_budget_operator_stop') or {}
    if bud.get('by_sampler'):                    # run B: the operator-stop budget of the decided sampler (PLAN s9)
        smp = [k['sampler'] for k in t['kernels'].values() if k.get('type') == 'pw_diff']
        if len(set(smp)) != 1 or smp[0] not in bud['by_sampler']:
            raise SystemExit(f'run B budget: no estimated budget for sampler(s) {smp}')
        bud['gpu_h'] = bud['by_sampler'][smp[0]]; t['stop_rule']['max_gpu_h'] = bud['gpu_h']
    t['selection_dir'] = rel(out); t['selection_sha256'] = lock.sha256(out / 'SELECTION.json')
    aio.put_json(dest, t, indent=1); say('wrote', dest)


# ------------------------------------------------------------------------------------------------ bench

def _sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def cmd_bench(cfg, a):
    """Timing only. --what step: seconds per kernel step at L x B for each family with random weights (D: both samplers;
    the reference sampler EM-n is timed over --em_probe steps and scaled linearly to n, since every EM step is one network
    evaluation plus one Gaussian draw); peak GPU memory. --what dtrain: DSM iterations per second on random pairs of the
    contract sizes (no contract read). --what c4r5: s per step of the frozen C4r5 net (headtohead MAIN_OUT/s0 emu_s1; the
    card-speed reference against N9's A6000 record). --what main: s per step of the first reference checkpoint (the main
    model of cfg main_model, N13 loader)."""
    res = dict(device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', torch=torch.__version__, what=a.what, step={}, dtrain={}, c4r5={})
    sizes = [tuple(int(v) for v in x.split('x')) for x in a.sizes.split(',')]
    if a.what == 'step':
        for fam in (a.families.split(',') if a.families else cfg['families']):
            fc = dict(cfg['families'][fam], **({'nf': a.nf} if a.nf and cfg['families'][fam]['type'] == 'diffusion' else {}))
            torch.manual_seed(0); m = PM.build(fc).to(DEV).eval()
            smps = [None] if fc['type'] == 'gao' else [*fc['sampler_candidates'], fc['sampler_ref']]
            for L, B in sizes:
                for smp in smps:
                    g = gen('pw_bench', fam, L); T = torch.full((B,), 2.27, device=DEV)
                    y = ((torch.randint(0, 5, (B, L // 2, L // 2), device=DEV, generator=g).float() - 2) / 2)[:, None]
                    scale = 1.
                    if smp is not None:
                        k, nn_ = PM.parse_sampler(smp)
                        if k == 'em' and nn_ > a.em_probe:
                            m.sampler = PM.sampler_name('em', a.em_probe); scale = nn_ / a.em_probe
                        else:
                            m.sampler = smp
                    if DEV == 'cuda':
                        torch.cuda.reset_peak_memory_stats()
                    m.step(y, T, g); _sync(); t0 = time.time()
                    for _ in range(a.reps):
                        m.step(y, T, g)
                    _sync(); dt = (time.time() - t0) / a.reps * scale
                    key = f'{fam}_L{L}_B{B}' + (f'_{smp}' if smp else '')
                    res['step'][key] = dict(s_per_step=dt, n_params=m.n_params, scaled_from=m.sampler if scale != 1 else None, scale=scale,
                                            peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else None, nf=fc.get('nf'))
                    say(f'{key}: {dt:.4f} s per step' + (f' (timed {m.sampler} x {scale:g})' if scale != 1 else '') + (f"; peak {res['step'][key]['peak_mem_gb']:.2f} GB" if DEV == 'cuda' else ''))
    elif a.what == 'dtrain':
        for fam in fams(cfg, 'diffusion'):
            fc = dict(cfg['families'][fam], **({'nf': a.nf} if a.nf else {})); tc = cfg['diff_train']
            torch.manual_seed(0); m = PM.build(fc).to(DEV).train(); opt = torch.optim.Adam(m.net.parameters(), lr=tc['lr']); gg = torch.Generator(device=DEV); gg.manual_seed(1)
            for l in (8, 12):
                y = ((torch.randint(0, 5, (tc['batch'], l, l), device=DEV, generator=gg).float() - 2) / 2); tg = torch.randint(0, 5, (tc['batch'], l, l), device=DEV, generator=gg)
                T = torch.full((tc['batch'],), 2.3, device=DEV)
                for i in range(a.reps + 10):
                    if i == 10:
                        _sync(); t0 = time.time()
                    psi, phi, tf = PT.diff_inputs(m, y, tg, T); loss = m.dsm(psi, phi, tf, gg).mean(); opt.zero_grad(); loss.backward(); opt.step()
                _sync(); res['dtrain'][f'{fam}_l{l}_batch{tc["batch"]}'] = dict(it_per_s=a.reps / (time.time() - t0), nf=fc['nf'])
                say(f'{fam} DSM training l={l} batch {tc["batch"]} pairs (x2 sign flip): {a.reps / (time.time() - t0):.1f} it/s')
    elif a.what in ('c4r5', 'main'):
        import h2h
        from h2hlib.contract import Contract
        C = Contract(lk.resolve(cfg['contract']), verify=False)
        if a.what == 'c4r5':
            k, prov = h2h.load_trained(dict(type='p2', variant='C4r5'), frozen.H2H / 'MAIN_OUT' / 's0' / 'pred' / 'net_emu_s1.pt', C)
        else:
            n = next(iter(cfg['refs'])); sp = cfg['ref_spec'][n]
            if sp['loader'] == 'h2h':
                k, _ = h2h.load_trained(dict(type='p2', variant=sp['variant']), lk.resolve(cfg['refs'][n]), C)
            else:
                from pwlib import n13
                k, _ = n13.load(sp, cfg['contract_id'], C.cfg['J2'], lk.HERE)
        for L, B in sizes:
            g = gen('pw_bench', a.what, L); T = torch.full((B,), 2.27, device=DEV)
            y = ((torch.randint(0, 5, (B, L // 2, L // 2), device=DEV, generator=g).float() - 2) / 2)[:, None].repeat(1, k.hist, 1, 1)
            k.step(y, T, g); _sync(); t0 = time.time()
            for _ in range(a.reps):
                k.step(y, T, g)
            _sync(); res['c4r5'][f'{a.what}_L{L}_B{B}'] = (time.time() - t0) / a.reps; say(f'{a.what} L{L} B{B}: {res["c4r5"][f"{a.what}_L{L}_B{B}"]:.4f} s per step')
    return res


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['jobs', 'ref_gate', 'train', 'gate', 'cand', 'dpart', 'dcheck', 'select', 'bench', 'dxicfg', 'wbce'])
    ap.add_argument('--cfg', default=str(HERE / 'cfg_pw.json')); ap.add_argument('--out'); ap.add_argument('--family'); ap.add_argument('--seed', type=int)
    ap.add_argument('--name'); ap.add_argument('--visible', action='store_true'); ap.add_argument('--run', choices=['A', 'B'])
    ap.add_argument('--template'); ap.add_argument('--dest'); ap.add_argument('--part', help='dpart: <sampler>:<part>')
    ap.add_argument('--what', default='step', choices=['step', 'dtrain', 'c4r5', 'main']); ap.add_argument('--sizes', default='128x1320'); ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--families'); ap.add_argument('--nf', type=int); ap.add_argument('--em_probe', type=int, default=50); ap.add_argument('--bench_out')
    ap.add_argument('--claim'); ap.add_argument('--token')
    a = ap.parse_args(argv); cfg = json.loads(Path(a.cfg).read_text()); out = out_dir(a, cfg); out.mkdir(parents=True, exist_ok=True)
    bad = mainmodel.check(cfg)
    if bad:
        raise SystemExit('main model entry inconsistent (pw_main.py sync): ' + '; '.join(bad))
    if a.cmd == 'jobs':
        return cmd_jobs(cfg, out, a.visible)
    if a.claim or a.token:
        if not (a.claim and a.token):
            raise SystemExit('--claim and --token go together')
        lk.GUARD[0] = (a.claim, a.token); guard()
    say(f'device {DEV} {torch.cuda.get_device_name() if DEV == "cuda" else ""}; cmd {a.cmd}; out {out}')
    if a.cmd == 'select':
        return cmd_select(cfg, out)
    if a.cmd == 'bench':
        r = cmd_bench(cfg, a); aio.put_json(Path(a.bench_out or out / f'bench_{a.what}.json'), r, indent=1); return 0
    if a.cmd == 'dxicfg':
        return cmd_dxicfg(cfg, out, a.template or HERE / f'cfg_dxi_{a.run}_template.json', a.dest or HERE / f'cfg_dxi_{a.run}.json')
    if a.cmd == 'ref_gate':
        if a.name not in cfg.get('refs', {}):
            raise SystemExit(f'--name must be one of {list(cfg.get("refs", {}))}')
        return cmd_ref_gate(Ctx(cfg), cfg, out, a.name) or 0
    if a.cmd == 'wbce':
        _, ws = Ctx(cfg).wbce(); print(json.dumps(ws, indent=1)); return 0
    if a.family not in cfg['families']:
        raise SystemExit(f'--family must be one of {list(cfg["families"])}')
    fc = cfg['families'][a.family]
    if a.cmd in ('dcheck', 'dpart') and fc['type'] != 'diffusion':
        raise SystemExit(f'{a.cmd} is for the diffusion family')
    if a.cmd == 'dpart':
        smp, part = a.part.split(':'); return cmd_dpart(Ctx(cfg), cfg, out, a.family, smp, part) or 0
    if a.cmd == 'dcheck':
        return cmd_dcheck(Ctx(cfg), cfg, out, a.family) or 0
    if a.seed not in fc['seeds']:
        raise SystemExit(f'--seed must be one of {fc["seeds"]}')
    if a.cmd in ('gate', 'cand') and refs_missing(cfg, out):
        raise SystemExit(f'reference gates first: missing {refs_missing(cfg, out)}')
    if a.cmd == 'cand' and fc['type'] != 'gao':
        raise SystemExit('cand = train + gate is the G-family job; the D family runs train, dcheck, gate')
    ctx = Ctx(cfg)
    if a.cmd in ('train', 'cand'):
        cmd_train(ctx, cfg, out, a.family, a.seed)
    if a.cmd in ('gate', 'cand'):
        cmd_gate(ctx, cfg, out, a.family, a.seed)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main() or 0)
    except claims.ClaimLost as e:
        say('CLAIM LOST, nothing published:', e); sys.exit(6)
    except claims.ClaimIOError as e:
        say('CLAIM OWNERSHIP UNREADABLE (I/O), nothing published:', e); sys.exit(7)
