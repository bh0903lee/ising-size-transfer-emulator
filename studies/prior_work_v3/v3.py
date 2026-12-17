"""N18 prior_work_v3 driver (PLAN.md): the prior-work diffusion method as published - the selected D net (D_s2) sampled
with DPM-Solver-v3 at NFE 32. Stage A convergence check, stage B small-system gate, stage C driven runs (v3_dxi.py) and
their scoring (v3_score.py). Stages A and B use contract data only and open no truth file. Frozen code
(studies/prior_work, headtohead, local_kernel, driven_xi) is imported, never edited.

Usage:  python -B v3.py <cmd> [--cfg cfg_v3.json] [--out OUT]
  verify                 input hashes (net, record, manifest, SELECTION.json, cfg_pw.json) against cfg_v3.json
  jobs                   job list in run order '<id> <status> <prerequisites>' (+ 'end <n>')
  pick --host H --uuid U the single worker's next job (v3_worker.sh): claims and prints it (exit 0); exit 10 when nothing
                         is left for a GPU host; exit 4 with the reasons when remaining jobs are blocked (stale claim,
                         failed / stale / corrupt / partial output, prerequisite not done) - one worker, so nothing waits
  run --job ID           one job: ems | drive_<k> | part_<smp>_<part>_L<L> | gate | convergence | lock | score
  ems                    EMS of the net on the L <= 24 training pool -> OUT/ems/ems_D_s2.npz (+ .json record)
  part --sampler S --part P --size L
                         gate rollouts of one (sampler, part, lattice size) with the v3 rng root
                         -> OUT/check/D_s2.<S>.<P>.L<L>.npz (pwlib.scheck.save format, meta in the file)
  convergence            stage A report (pwlib.scheck.compare, frozen; no decision) -> OUT/V3_CONVERGENCE.json, .md
  gate                   stage B: the frozen small-system gate (lklib.gate.run_gate, cfg_pw gate seed and thresholds,
                         as every other model) with cfg gate.sampler -> OUT/gate/D_s2.<S>.gate.json; regardless of stage A
  bench [--sizes ...]    timing only (no result): per-kernel-step time of em / dpmpp2m32 / dpmv3_32 / dpmv3_64, EMS time
Stage C jobs: drive_1..3 = one frozen dxi 'emu' worker each (v3_dxi.py; the dxi worker claims the (role, P, L) jobs
itself, longest first); lock = frozen dxi lock of OUT/dxi after all driven predictions exist; score = v3_score.py
(after the lock; first opening of run A's truth by this study).
Environment: H2H_DEVICE=cpu|cuda (frozen h2hlib.sim.DEV). Claims: OUT/claim/<job> (mkdir, atomic).
Completion (Audit r1 V5) is judged by content, never by file existence: 'done' needs the complete output set, parsable,
with the net / EMS / cfg digests of this run (EMS: npz + sidecar with the npz sha256; parts: meta; gate and convergence:
net, EMS and part-file digests; drive: every planned job's dxi done record whose sha256 = its prediction; lock: the
frozen lock.preflight; score: SCORE_DONE.json whose digests = the published files and our LOCK.json). Other states:
todo (nothing there), partial (some of the set), stale (other digests), corrupt (unreadable); only todo is ever run.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v3lib import frozen  # noqa: E402,F401
from v3lib import ems as EMS  # noqa: E402
from v3lib import kernel as VK  # noqa: E402
from pwlib import scheck  # noqa: E402  (frozen)
from pwlib import data as PD  # noqa: E402  (frozen)
import pw  # noqa: E402  (frozen prior_work driver: Ctx (contract + pool), card)
import lk  # noqa: E402  (frozen N16 driver: gate_args)
from lklib.gate import run_gate  # noqa: E402  (frozen)
from h2hlib.sim import DEV  # noqa: E402

PARTS = scheck.PARTS


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def say(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def rel(p):
    p = Path(p); return p if p.is_absolute() else HERE / p


def load_cfg(path):
    cfg = json.loads(Path(path).read_text()); pwc = json.loads(rel(cfg['pw_cfg']).read_text()); return cfg, pwc


def verify(cfg):
    """Refuse unless every bound input has its recorded sha256 and the selection record names this net. SELECTION.json
    is bound by CONTENT (families.D.chosen.name and nets.D.sha256), not by file hash: the nodeC mirror's copy differs
    from the NAS file only in the absolute net paths (prior_work OUT/RESELECT_CHECK_20261211.md)."""
    n = cfg['net']; bad = []
    for k, hk in (('path', 'sha256'), ('record', 'record_sha256'), ('manifest', 'manifest_sha256')):
        if sha256(rel(n[k])) != n[hk]:
            bad.append(n[k])
    if sha256(rel(cfg['pw_cfg'])) != cfg['pw_cfg_sha256']:
        bad.append(cfg['pw_cfg'])
    if bad:
        raise SystemExit(f'input hash mismatch: {bad}')
    sel = json.loads(rel(n['selection']).read_text())
    if sel['nets'][n['family']]['sha256'] != n['sha256'] or sel['families'][n['family']]['chosen']['name'] != n['name']:
        raise SystemExit('SELECTION.json does not name this net as the chosen D net')
    rec = json.loads(rel(n['record']).read_text())
    if rec['net_sha256'] != n['sha256'] or rec['type'] != 'diffusion':
        raise SystemExit('net record does not match the net')
    return rec


# ------------------------------------------------------------------------------------------------ outputs / status

def ems_file(out):
    return out / 'ems' / 'ems_D_s2.npz'


def part_file(out, smp, part, L):
    return out / 'check' / f'D_s2.{smp}.{part}.L{L}.npz'


def samplers(cfg):
    sc = cfg['convergence']; return [sc['reference']] + list(sc['candidates'])


def ems_side(out):
    return out / 'ems' / 'ems_D_s2.json'


def put(path, data):
    """Atomic publish of one file (tmp in the same directory + os.replace): a reader sees the old state or all bytes."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode()); os.replace(tmp, path)


def read_json(f):
    try:
        x = json.loads(Path(f).read_text()); return x if isinstance(x, dict) else None
    except Exception:
        return None


def ems_status(cfg, out):
    """done = npz AND sidecar, sidecar sha256 = npz, meta net / EMS cfg = cfg; npz or sidecar alone = partial."""
    f, s = ems_file(out), ems_side(out)
    if not f.exists() and not s.exists():
        return 'todo'
    if not (f.exists() and s.exists()):
        return 'partial'
    try:
        _, meta = EMS.load(f)
    except Exception:
        return 'corrupt'
    side = read_json(s)
    if side is None or side.get('sha256') != sha256(f):
        return 'corrupt'
    ok = all(x.get('net_sha256') == cfg['net']['sha256'] and x.get('ems_cfg') == cfg['ems'] for x in (meta, side))
    return 'done' if ok else 'stale'


def part_status(cfg, out, smp, part, L):
    f = part_file(out, smp, part, L)
    if not f.exists():
        return 'todo'
    try:
        _, meta = scheck.load(f)
    except Exception:
        return 'corrupt'
    ok = (meta.get('net_sha256') == cfg['net']['sha256'] and meta.get('sampler') == smp and meta.get('part') == part and meta.get('size') == L
          and meta.get('rng_root') == cfg['convergence']['rng_root'])
    if ok and VK.parse(smp)[0] == 'dpmv3':
        ok = ems_status(cfg, out) == 'done' and meta.get('ems_sha256') == sha256(ems_file(out)) and meta.get('solver') == cfg['solver']
    return 'done' if ok else 'stale'


N_DRIVE_SLOTS = 3   # three job-list slots of the SAME dxi emu worker. If a slot's dxi worker ends with rc 0 but jobs unfinished
                    # (dxi STOP, dxi-internal card failures below its retry limit), the next slot starts it again and dxi resumes
                    # from its checkpoints: at most 2 restarts of the driven stage. A slot with rc != 0 is a failure: claim kept,
                    # the v3 worker stops (no retry). Pre-freeze audit N2.


def drive_out(cfg, out):
    return out / 'dxi'


def planned_drive(cfg):
    """{job id: (role, P, L)} of the run cfg: one v3 role at emu.L for every period (no drop: run A dropped none)."""
    c = json.loads((HERE / cfg['drive']['cfg']).read_text()); role = cfg['drive']['role']; L = c['emu']['L']
    return {f'{role}_P{r["P"]}_L{L}': (role, r['P'], L) for r in c['periods']}, c


def drive_status(cfg, out):
    """'done' iff the dxi job set of the run cfg is exactly the planned one (non-empty; DROPPED.P = run A's) and every job
    has a parsable dxi done record whose sha256 equals its prediction file (Audit r1 V5, V7). Never filtered by period:
    a host split does not exist any more (single card)."""
    import v3_dxi
    o = drive_out(cfg, out); want, c = planned_drive(cfg)
    if not want:
        raise SystemExit('drive: the run cfg plans no job (refused: an empty set is never done)')
    if not (o / 'cfg_effective.json').exists() and not (o / 'pred' / 'DROPPED.json').exists():
        return 'todo'
    drop = read_json(o / 'pred' / 'DROPPED.json')
    if drop is None:
        return 'todo' if not (o / 'pred' / 'DROPPED.json').exists() else 'corrupt'
    if drop.get('P') != [] or drop.get('emu_big') not in (False, None):
        return 'stale'                                   # run A dropped nothing; a drop here is not the plan
    J = v3_dxi.dxi.jobs(c, drop)
    if sorted(j['id'] for j in J) != sorted(want):
        raise SystemExit(f'drive: dxi job set {sorted(j["id"] for j in J)} != planned {sorted(want)}')
    st = []
    for j in J:
        rec = v3_dxi.dxi.done_rec(o, j); f = o / j['file']
        st.append('todo' if rec is None and not f.exists() else 'done' if rec is not None and f.exists() and rec.get('sha256') == sha256(f) else
                  'todo' if rec is None else 'corrupt')
    return 'done' if all(x == 'done' for x in st) else 'corrupt' if 'corrupt' in st else 'todo'


def gate_file(cfg, out):
    return out / 'gate' / f"D_s2.{cfg['gate']['sampler']}.gate.json"


def gate_status(cfg, out):
    f = gate_file(cfg, out)
    if not f.exists():
        return 'todo'
    g = read_json(f)
    if g is None or any(k not in g for k in ('V_eq', 'passed', 'card')):
        return 'corrupt'
    ok = (g.get('net_sha256') == cfg['net']['sha256'] and g.get('sampler') == cfg['gate']['sampler'] and ems_status(cfg, out) == 'done'
          and g.get('ems_sha256') == sha256(ems_file(out)) and g.get('solver') == cfg['solver'])
    return 'done' if ok else 'stale'


def convergence_status(cfg, out):
    f, md = out / 'V3_CONVERGENCE.json', out / 'V3_CONVERGENCE.md'
    if not f.exists() and not md.exists():
        return 'todo'
    if not f.exists():
        return 'partial'
    r = read_json(f)
    if r is None or 'summaries' not in r or not md.exists():
        return 'corrupt'
    ok = (r.get('net_sha256') == cfg['net']['sha256'] and ems_status(cfg, out) == 'done' and r.get('ems_sha256') == sha256(ems_file(out))
          and all((out / x['file']).exists() and sha256(out / x['file']) == x['sha256'] for fs in r.get('part_files', {}).values() for x in fs.values())
          and sorted(r.get('part_files', {})) == sorted(samplers(cfg)))
    return 'done' if ok else 'stale'


def lock_status(cfg, out):
    """done = our LOCK.json passes the frozen lock.preflight (predictions, cfg, code, ledgers unchanged); 'corrupt' else."""
    f = drive_out(cfg, out) / 'LOCK.json'
    if not f.exists():
        return 'todo'
    from h2hlib import lock
    try:
        lock.preflight(f, drive_out(cfg, out)); return 'done'
    except Exception:
        return 'corrupt'


SCORE_FILES = ('score_v3.json', 'score_families_v3.json', 'score_families_v3.md')


def score_status(cfg, out, o=None):
    """done = SCORE_DONE.json (written last) names the sha256 of every published score file and of our LOCK.json, all
    equal now, and score_families_v3.json's n18.score_json_sha256 = sha256 of score_v3.json on disk (Audit r1 V2, V5)."""
    o = Path(o) if o is not None else drive_out(cfg, out); m = o / 'SCORE_DONE.json'
    if not m.exists():
        return 'partial' if any((o / f).exists() for f in SCORE_FILES) else 'todo'
    r = read_json(m)
    if r is None or any(not (o / f).exists() for f in SCORE_FILES):
        return 'corrupt'
    fam = read_json(o / 'score_families_v3.json') or {}
    ok = (all(r.get('files', {}).get(f) == sha256(o / f) for f in SCORE_FILES) and (fam.get('n18') or {}).get('score_json_sha256') == sha256(o / 'score_v3.json')
          and (o / 'LOCK.json').exists() and r.get('lock_v3_sha256') == sha256(o / 'LOCK.json'))
    return 'done' if ok else 'corrupt'


def job_list(cfg, out):
    """EMS; the driven slots (longest work, started first); the stage A parts (L24 before L16; reference first); the gate;
    the stage A report; the lock of the driven predictions; the scoring."""
    J = [dict(id='ems', status=ems_status(cfg, out), pre=[])]
    ds = drive_status(cfg, out)
    J += [dict(id=f'drive_{k}', status=ds, pre=['ems']) for k in range(1, N_DRIVE_SLOTS + 1)]
    sizes = sorted(cfg['convergence']['sizes'], reverse=True); parts = []
    for smp in samplers(cfg):
        for L in sizes:
            for pt in ('quench', 'eq', 'tau'):
                parts.append(dict(id=f'part_{smp}_{pt}_L{L}', status=part_status(cfg, out, smp, pt, L), pre=['ems'] if VK.parse(smp)[0] == 'dpmv3' else []))
    J += parts
    J.append(dict(id='gate', status=gate_status(cfg, out), pre=['ems']))
    J.append(dict(id='convergence', status=convergence_status(cfg, out), pre=[j['id'] for j in parts]))
    J.append(dict(id='lock', status=lock_status(cfg, out), pre=[f'drive_{k}' for k in range(1, N_DRIVE_SLOTS + 1)]))
    J.append(dict(id='score', status=score_status(cfg, out), pre=['lock']))      # gate NOT a prerequisite (audit B1): its state is recorded in the table
    return J


NAS_ONLY = ('lock', 'score')


class Blocked(Exception):
    pass


def pick(cfg, out, host, uuid):
    """Next job of the single worker (v3_worker.sh), claimed (mkdir OUT/claim/<job> + 'by'). Returns the job id, or None
    when every GPU-host job is done. Raises Blocked with the reasons when jobs remain but none can run: with one worker
    a claimed job that is not done is a stale claim of an earlier run or a failed job, so waiting would never end (V7)."""
    J = [j for j in job_list(cfg, out) if j['id'] not in NAS_ONLY]; st = {j['id']: j['status'] for j in J}; (out / 'claim').mkdir(parents=True, exist_ok=True)
    for j in J:
        if st[j['id']] == 'todo' and all(st.get(p) == 'done' for p in j['pre']) and not (out / 'claim' / j['id']).exists():
            try:
                os.mkdir(out / 'claim' / j['id'])
            except FileExistsError:
                continue
            (out / 'claim' / j['id'] / 'by').write_text(f"{host} {uuid} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"); return j['id']
    why = []
    for j in J:
        if st[j['id']] == 'done':
            continue
        c = out / 'claim' / j['id']; fl = sorted((out / 'fail').glob(f"{j['id']}.*.log")) if (out / 'fail').exists() else []
        if c.exists():
            by = (c / 'by').read_text().strip() if (c / 'by').exists() else '?'
            why.append(f"{j['id']}: {st[j['id']]}, claimed ({by}) but not done" + (f'; failure log {fl[-1].name}' if fl else '; stale claim of an earlier run'))
        elif st[j['id']] != 'todo':
            why.append(f"{j['id']}: output is {st[j['id']]} (operator decision; never overwritten)")
        else:
            why.append(f"{j['id']}: waits for " + ', '.join(f'{p} ({st.get(p)})' for p in j['pre'] if st.get(p) != 'done'))
    if why:
        raise Blocked('\n  '.join(why))
    return None


def require_pre(cfg, out, jid):
    """run_job refuses a job whose prerequisites are not done (the NAS steps are started by hand)."""
    J = {j['id']: j for j in job_list(cfg, out)}
    if jid not in J:
        raise SystemExit(f'unknown job {jid}')
    bad = [f'{p} ({J[p]["status"]})' for p in J[jid]['pre'] if J[p]['status'] != 'done']
    if bad:
        raise SystemExit(f'{jid}: prerequisites not done: {bad}')
    return J[jid]['status']


# ------------------------------------------------------------------------------------------------ model / context

def load_net(cfg, rec, sampler, out=None):
    ems = None
    if VK.parse(sampler)[0] == 'dpmv3':
        if ems_status(cfg, out) != 'done':
            raise RuntimeError('EMS missing or stale (run the ems job first)')
        ems, _ = EMS.load(ems_file(out))
    return VK.load(rel(cfg['net']['path']), rec, DEV, sampler, ems=ems, solver_opts={k: v for k, v in cfg['solver'].items() if k != 'note'})


def mask_va(va, L):
    """The validation entries with every entry of another lattice size replaced by an EMPTY eq placeholder (0 chains),
    which pwlib.scheck.run skips: the entry index e (part of every RNG label) is unchanged, so the size-split part
    equals the corresponding slice of the unsplit run (tests_v3: bitwise)."""
    out = []
    for fr, T, kind in va:
        if 2 * fr.shape[-1] == int(L):
            out.append((fr, T, kind))
        else:
            out.append((fr[:, :0], T[:0] if hasattr(T, '__getitem__') else T, 'eq'))
    return out


def gate_args_v3(ctx, pwc, cfg):
    """Frozen gate arguments of prior_work (lk.gate_args) with the v3 rng root in place of the gate seed (stage A)."""
    ga = lk.gate_args(ctx, pwc); ga['seed'] = cfg['convergence']['rng_root']
    ov = cfg['convergence'].get('overrides')
    if ov:                                               # tests / smoke only (null in production)
        ga = pw.gate_over(ga, ov)
    return ga


# ------------------------------------------------------------------------------------------------ commands

def guard():
    """Freeze check before every publish (production only; tests set V3_NO_FREEZE=1)."""
    if os.environ.get('V3_NO_FREEZE') == '1':
        return
    import v3_freeze
    v3_freeze.check_or_die()


def cmd_ems(cfg, pwc, rec, out, ctx=None):
    st = ems_status(cfg, out)
    if st == 'done':
        say('cached EMS'); return
    if st != 'todo':
        raise SystemExit(f'EMS file exists but is {st}: refused (operator decision; outputs are never overwritten)')
    e = cfg['ems']; ctx = ctx or pw.Ctx(pwc); pool = ctx.pool(); t0 = time.time()
    m = load_net(cfg, rec, 'em2000')
    tot = sum(d['n'] for d in pool); rs = np.random.RandomState(int(e['draw_seed']))
    pick = np.sort(rs.choice(tot, size=int(e['n_pairs']), replace=False)); off = np.cumsum([0] + [d['n'] for d in pool])
    batches, conds, info = [], {}, []
    for i, d in enumerate(pool):
        ix = pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]
        if len(ix) == 0:
            continue
        y = (d['prev'][torch.as_tensor(ix)].float() - 2) / 2; yn = (d['tgt'][torch.as_tensor(ix)].float() - 2) / 2; T = d['T'][torch.as_tensor(ix)]
        if e['flip']:
            y, yn, T = PD.flip_augment(y, yn, T)
        psi = ((yn - y) / m.A_res)[:, None].to(DEV); phi, tf = m.cond(y[:, None].to(DEV), T.to(DEV))
        key = f'e{i}_l{d["l"]}_{d["kind"]}'; batches.append((key, psi)); conds[key] = (phi, tf); info.append(dict(key=key, entry=i, l=d['l'], kind=d['kind'], n=int(len(ix)), samples=int(psi.shape[0])))
    bs = int(e['batch'])

    def eps_of(key):
        phi, tf = conds[key]; f = m.eps_fn(phi, tf)

        def g(x, lam):                                  # chunked over samples (memory), same values
            n = x.shape[0]
            if n <= bs:
                return f(x, lam)
            return torch.cat([m.eps_fn(phi[i:i + bs], tf[i:i + bs])(x[i:i + bs], lam[i:i + bs]) for i in range(0, n, bs)])
        return g
    lT, l0 = VK.lam_range(m.sigma, m.s_eps); lam = EMS.lam_grid(lT, l0, e['grid'])
    res = EMS.compute(eps_of, batches, lam, seed=e['seed'], reduce=e['reduce'], window=e['window'], log=say)
    meta = dict(net=cfg['net']['name'], net_sha256=cfg['net']['sha256'], ems_cfg=e, entries=info, pool_sha256=PD.pool_digest(pool), contract_id=ctx.cid,
                lam_range=[lT, l0], n_var_guard=res['n_var_guard'], wall_s=time.time() - t0, card=pw.card(), torch=torch.__version__)
    (out / 'ems').mkdir(parents=True, exist_ok=True); guard(); EMS.save(ems_file(out), res, meta)        # atomic (tmp + replace)
    put(ems_side(out), json.dumps(dict(meta, sha256=sha256(ems_file(out))), indent=1, default=float))   # sidecar last: 'done' needs both
    say(f'EMS done ({meta["wall_s"]:.0f} s), var guards {res["n_var_guard"]}')


def cmd_part(cfg, pwc, rec, out, smp, part, L, ctx=None):
    if smp not in samplers(cfg) or part not in PARTS or int(L) not in cfg['convergence']['sizes']:
        raise SystemExit(f'{smp}/{part}/L{L} not declared in cfg')
    st = part_status(cfg, out, smp, part, L)
    if st == 'done':
        say('cached', part_file(out, smp, part, L).name); return
    if st != 'todo':
        raise SystemExit(f'{part_file(out, smp, part, L).name} exists but is {st}: refused (operator decision; outputs are never overwritten)')
    ctx = ctx or pw.Ctx(pwc); m = load_net(cfg, rec, smp, out); ga = gate_args_v3(ctx, pwc, cfg); t0 = time.time()
    arr = scheck.run(m, mask_va(ctx.va, L), parts=(part,), **ga)
    if list(arr) != [f'L{L}']:
        raise RuntimeError(f'part {smp}/{part}/L{L}: unexpected sizes {list(arr)}')
    meta = dict(family='D', name=cfg['net']['name'], net_sha256=cfg['net']['sha256'], sampler=smp, part=part, size=int(L), rng_root=cfg['convergence']['rng_root'],
                wall_s=time.time() - t0, card=pw.card(), nfe=getattr(m, 'nfe', None), torch=torch.__version__,
                gate_args=dict(rcfg=ga['rcfg'], gcfg=ga['gcfg'], t_quench=list(ga['t_quench']), seed=ga['seed']))
    if VK.parse(smp)[0] == 'dpmv3':
        meta.update(ems_sha256=sha256(ems_file(out)), solver=cfg['solver'])
    (out / 'check').mkdir(parents=True, exist_ok=True); guard(); scheck.save(part_file(out, smp, part, L), arr, meta)
    say(f'{smp} {part} L{L}: {meta["wall_s"]:.0f} s')


def load_sampler(cfg, out, smp):
    ld = []
    for L in cfg['convergence']['sizes']:
        for pt in PARTS:
            if part_status(cfg, out, smp, pt, L) != 'done':
                raise RuntimeError(f'{smp} {pt} L{L}: part missing or stale')
            ld.append((pt, L, *scheck.load(part_file(out, smp, pt, L))))
    files = {f'{pt}.L{L}': dict(file=str(part_file(out, smp, pt, L).relative_to(out)), sha256=sha256(part_file(out, smp, pt, L))) for pt, L, _, _ in ld}
    return scheck.merge(*[a for _, _, a, _ in ld]), files, {f'{pt}.L{L}': m['wall_s'] for pt, L, _, m in ld}


def summarize(r):
    """Per size/component of one frozen scheck.compare result: counts and effect sizes (no verdict). Kept apart (V8):
    n_absd_gt_margin = points whose |d| alone exceeds the margin; n_beyond = the frozen rule's 'fail' status, i.e.
    |d| + z SE > margin OR candidate tau not closed where the reference closes (n_tau_open_candidate of them);
    n_not_verifiable = reference tau not closed or too few closed replicates."""
    by = {}
    for x in r['rows']:
        by.setdefault(f"{x['size']}/{x['component']}", []).append(x)
    out = {}
    for k, v in by.items():
        d = np.array([x['diff'] for x in v], float); se = np.array([x['se'] for x in v], float); fin = np.isfinite(d); mg = v[0]['margin']
        out[k] = dict(n=len(v), n_beyond=sum(x['status'] == 'fail' for x in v), n_absd_gt_margin=int(np.sum(np.abs(d[fin]) > mg)),
                      n_not_verifiable=sum(x['status'] == 'not_verifiable' for x in v), n_tau_open_candidate=sum('candidate tau not closed' in x.get('reason', '') for x in v),
                      median_d=float(np.median(d[fin])) if fin.any() else None, mean_d=float(np.mean(d[fin])) if fin.any() else None,
                      median_abs_d=float(np.median(np.abs(d[fin]))) if fin.any() else None, max_abs_d=float(np.max(np.abs(d[fin]))) if fin.any() else None,
                      median_se=float(np.nanmedian(se)) if np.isfinite(se).any() else None, margin=mg)
    tot = dict(n=len(r['rows']), n_beyond=sum(x['status'] == 'fail' for x in r['rows']), n_not_verifiable=sum(x['status'] == 'not_verifiable' for x in r['rows']))
    return dict(total=tot, components=out)


def odelimit(cfg, pwc):
    """Descriptive context (cfg convergence.odelimit_reference): the frozen compare on the existing D_s1 arrays of the
    prior_work sampler check (read only; every file's sha256 recorded)."""
    o = cfg['convergence']['odelimit_reference']; d = rel(o['dir']); gc = dict(pwc.get('gate') or {}); res, files = {}, {}

    def ld(smp):
        fs = [d / f"{o['net']}.{smp}.{pt}.npz" for pt in PARTS]
        for f in fs:
            files[f.name] = sha256(f)
        return scheck.merge(*[scheck.load(f)[0] for f in fs])
    A = {}
    for ref, cand in o['pairs']:
        for smp in (ref, cand):
            if smp not in A:
                A[smp] = ld(smp)
        r = scheck.compare(A[ref], A[cand], cfg['convergence'], gc); res[f'{cand}_vs_{ref}'] = summarize(r)
    return dict(net=o['net'], note=o['note'], files=files, summaries=res)


def cmd_convergence(cfg, pwc, out, ctx=None):
    st = convergence_status(cfg, out)
    if st == 'done':
        say('cached convergence report'); return
    if st != 'todo':
        raise SystemExit(f'V3_CONVERGENCE exists but is {st}: refused (operator decision; outputs are never overwritten)')
    sc = cfg['convergence']; gc = dict(pwc.get('gate') or {}); t0 = time.time(); arrs, files, walls = {}, {}, {}
    for smp in samplers(cfg):
        arrs[smp], files[smp], walls[smp] = load_sampler(cfg, out, smp)
    comps = {f'{c}_vs_{r}': scheck.compare(arrs[r], arrs[c], sc, gc) for r, c in sc['pairs']}
    for k, v in comps.items():                           # V8: the frozen reason strings say 'EM-2000'; name the actual reference
        ref = k.rsplit('_vs_', 1)[1]
        for x in v['rows']:
            if x.get('reason'):
                x['reason_frozen'] = x['reason']; x['reason'] = x['reason'].replace('EM-2000', ref)
    rec = dict(net=cfg['net']['name'], net_sha256=cfg['net']['sha256'], reference=sc['reference'], candidates=sc['candidates'], pairs=sc['pairs'],
               rule=sc['rule'], rng_root=sc['rng_root'], n_boot=sc['n_boot'], boot_seed=sc['boot_seed'], z=sc['z'], margin_frac=sc['margin_frac'], overrides=sc.get('overrides'),
               summaries={k: summarize(v) for k, v in comps.items()}, comparisons={k: dict(rows=v['rows']) for k, v in comps.items()},
               points={smp: scheck.components(arrs[smp]) for smp in arrs}, odelimit_D_s1=odelimit(cfg, pwc),
               reason_wording='reason = the frozen scheck reason with "EM-2000" replaced by the reference of the pair (the frozen string is kept as reason_frozen)',
               reference_wording='the reference DPM-Solver++(2M) NFE 128 is a finite-resolution reference, not the probability-flow ODE limit',
               ems_sha256=sha256(ems_file(out)), part_files=files, part_wall_s=walls, compare_s=time.time() - t0)
    guard(); put(out / 'V3_CONVERGENCE.md', table_md(rec))
    put(out / 'V3_CONVERGENCE.json', json.dumps(rec, indent=1, default=float))      # the JSON (with all digests) is published last
    say('convergence: ' + ', '.join(f"{k} beyond {v['total']['n_beyond']}/{v['total']['n']}" for k, v in rec['summaries'].items()))


def table_md(rec):
    L = [f"# v3 convergence check ({rec['net']}, rng root {rec['rng_root']})", '',
         'No decision. d = candidate - reference (paired chains, same start states and initial noise). The reference DPM-Solver++(2M) NFE 128 '
         'is a finite-resolution reference, not the probability-flow ODE limit. margin = 0.5 x gate tolerance. Counts kept apart: '
         '|d| > margin (point difference alone); |d| + 2 SE > margin or tau open (the frozen rule\'s fail status, uncertainty added; '
         'tau open = candidate tau not closed where the reference closes, also counted alone); not verifiable (reference tau not closed).', '',
         '| pair | size/component | points | abs d > margin | abs d + 2 SE > margin or tau open | of which tau open | not verifiable | median d | mean d | median abs d | max abs d | median SE | margin |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']

    def f(x):
        return '-' if x is None else f'{x:.4f}'
    for title, summ in [(k, v) for k, v in rec['summaries'].items()] + [(f'{k} (D_s1, existing arrays)', v) for k, v in rec['odelimit_D_s1']['summaries'].items()]:
        for k, c in summ['components'].items():
            L.append(f"| {title} | {k} | {c['n']} | {c['n_absd_gt_margin']} | {c['n_beyond']} | {c['n_tau_open_candidate']} | {c['n_not_verifiable']} | {f(c['median_d'])} | {f(c['mean_d'])} | {f(c['median_abs_d'])} | {f(c['max_abs_d'])} | {f(c['median_se'])} | {c['margin']:.4f} |")
    return '\n'.join(L) + '\n'


def em2000_gate(cfg):
    """The existing gate record of the same net with EM-2000 (prior_work OUT/sel/D_s2.gate.json), descriptive, sha256 recorded."""
    f = rel(cfg['gate']['em2000_record']); g = json.loads(f.read_text())
    if g.get('net_sha256') != cfg['net']['sha256'] or g.get('sampler') != 'em2000':
        raise RuntimeError(f'{f}: not the EM-2000 gate of this net')
    return dict(file=cfg['gate']['em2000_record'], sha256=sha256(f), V_eq=g['V_eq'], passed=g['passed'], checks=g.get('checks'))


def cmd_gate(cfg, pwc, rec, out, ctx=None):
    """Stage B small-system check of the net with cfg gate.sampler: the frozen run_gate with prior_work's gate arguments
    (gate seed of cfg_pw, the labels, thresholds and tolerances of every other model). Runs regardless of stage A."""
    smp = cfg['gate']['sampler']; f = gate_file(cfg, out); st = gate_status(cfg, out)
    if st == 'done':
        say('cached', f.name); return
    if st != 'todo':
        raise SystemExit(f'{f.name} exists but is {st}: refused (operator decision; outputs are never overwritten)')
    ctx = ctx or pw.Ctx(pwc); m = load_net(cfg, rec, smp, out); ga = lk.gate_args(ctx, pwc)
    ov = cfg['convergence'].get('overrides')
    if ov:                                               # tests / smoke only (null in production)
        ga = pw.gate_over(ga, ov)
    t0 = time.time(); g = run_gate(m, ctx.va, **ga)
    g.update(name=cfg['net']['name'], net_sha256=cfg['net']['sha256'], sampler=smp, ems_sha256=sha256(ems_file(out)), solver=cfg['solver'], gate_s=time.time() - t0, card=pw.card(), nfe=m.nfe,
             comparison_em2000=em2000_gate(cfg))
    lk.finite_or_fail('gate D_s2 ' + smp, *pw.gate_values(g))
    guard(); put(f, json.dumps(g, indent=1, default=float))
    say(f'gate {smp}: V_eq {g["V_eq"]:.4f} passed {g["passed"]} ({g["gate_s"]:.0f} s)')


def cmd_bench(cfg, pwc, rec, out, sizes, chains, reps, ems_points):
    """Timing only: random conditioning frames at the given lattice sizes; v3 uses a synthetic EMS (l = 1, s = b = 0
    on the production grid: same cost as real EMS). No result is produced."""
    lT, l0 = VK.lam_range(250., 1e-5); lam = EMS.lam_grid(lT, l0, cfg['ems']['grid']); z = np.zeros_like(lam)
    ems_syn = dict(lam=lam, l=np.ones_like(lam), s=z, b=z)
    sync = (torch.cuda.synchronize if DEV == 'cuda' else (lambda: None)); res = dict(device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', torch=torch.__version__, rows=[])
    for L, B in zip(sizes, chains):
        l = L // 2; g = torch.Generator(device=DEV).manual_seed(0)
        ys = ((torch.randint(0, 5, (B, 1, l, l), generator=g, device=DEV) - 2) / 2).float(); T = torch.full((B,), 2.27, device=DEV)
        for smp in ('em50', 'dpmpp2m32', 'dpmv3_32', 'dpmv3_64'):
            m = VK.load(rel(cfg['net']['path']), rec, DEV, smp if not smp.startswith('dpmv3') else 'em2000')
            if smp.startswith('dpmv3'):
                m.set_v3(smp, ems_syn); m.opts = dict(VK.SOLVER_DEFAULTS)
            m.step(ys, T, g); sync()
            if DEV == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(reps):
                m.step(ys, T, g)
            sync(); dt = (time.time() - t0) / reps
            res['rows'].append(dict(L=L, chains=B, sampler=smp, s_per_step=dt, em2000_equiv=dt * 40 if smp == 'em50' else None,
                                    peak_gb=torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else None))
            say(json.dumps(res['rows'][-1]))
    # EMS cost: ems_points lambda points of both passes on n_pairs x 2 samples at L = 24 (the larger training size)
    m = VK.load(rel(cfg['net']['path']), rec, DEV, 'em2000'); n = 2 * cfg['ems']['n_pairs']; bs = cfg['ems']['batch']
    for L in (16, 24):
        l = L // 2; g = torch.Generator(device=DEV).manual_seed(1)
        y = ((torch.randint(0, 5, (n, 1, l, l), generator=g, device=DEV) - 2) / 2).float(); phi, tf = m.cond(y, torch.full((n,), 2.27, device=DEV))
        x0 = torch.zeros_like(y)

        def eps_of(_):
            def f(x, lm):
                return torch.cat([m.eps_fn(phi[i:i + bs], tf[i:i + bs])(x[i:i + bs], lm[i:i + bs]) for i in range(0, n, bs)])
            return f
        sync(); t0 = time.time(); EMS.compute(eps_of, [('b', x0)], lam[:ems_points], seed=0, reduce='sites'); sync()
        dt = (time.time() - t0) / ems_points
        res['rows'].append(dict(what='ems_per_lambda_point_all_samples_one_size', L=L, samples=n, s=dt, est_full_grid_s=dt * (len(lam))))
        say(json.dumps(res['rows'][-1]))
    (HERE / 'bench').mkdir(exist_ok=True); f = HERE / 'bench' / f'bench_{"cpu" if DEV != "cuda" else "gpu"}_{time.strftime("%Y%m%dT%H%M%S")}.json'
    f.write_text(json.dumps(res, indent=1, default=float)); say('wrote', f)


def cmd_drive(cfg, out, stage):
    """Stage C through the adapter (frozen dxi worker / lock). A non-zero dxi return code is a failure of this job."""
    import v3_dxi
    rc = v3_dxi.main([stage, '--cfg', str(HERE / cfg['drive']['cfg']), '--out', str(drive_out(cfg, out))])
    if rc:
        raise SystemExit(f'v3_dxi {stage}: return code {rc}')


def run_job(cfg, pwc, rec, out, jid):
    if require_pre(cfg, out, jid) == 'done':
        say(f'{jid}: done already'); return
    if jid == 'ems':
        return cmd_ems(cfg, pwc, rec, out)
    if jid.startswith('drive_'):                         # slot k of the same dxi worker (N_DRIVE_SLOTS: up to 2 restarts)
        return cmd_drive(cfg, out, 'emu')
    if jid == 'lock':
        return cmd_drive(cfg, out, 'lock')
    if jid == 'score':
        import v3_score
        return v3_score.main(['--out', str(drive_out(cfg, out))])
    if jid == 'gate':
        return cmd_gate(cfg, pwc, rec, out)
    if jid == 'convergence':
        return cmd_convergence(cfg, pwc, out)
    if jid.startswith('part_'):
        body, L = jid[len('part_'):].rsplit('_L', 1); smp, pt = body.rsplit('_', 1)
        return cmd_part(cfg, pwc, rec, out, smp, pt, int(L))
    raise SystemExit(f'unknown job {jid}')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['verify', 'jobs', 'pick', 'run', 'ems', 'part', 'convergence', 'gate', 'bench'])
    ap.add_argument('--host'); ap.add_argument('--uuid')
    ap.add_argument('--cfg', default=str(HERE / 'cfg_v3.json')); ap.add_argument('--out', default=None)
    ap.add_argument('--job'); ap.add_argument('--sampler'); ap.add_argument('--part'); ap.add_argument('--size', type=int)
    ap.add_argument('--sizes', type=int, nargs='*', default=[16, 24, 128]); ap.add_argument('--chains', type=int, nargs='*', default=[1728, 1728, 1320])
    ap.add_argument('--reps', type=int, default=3); ap.add_argument('--ems-points', type=int, default=4)
    a = ap.parse_args(argv)
    cfg, pwc = load_cfg(a.cfg); out = rel(a.out or 'OUT'); rec = verify(cfg)
    if a.cmd == 'verify':
        say('inputs verified'); return 0
    if a.cmd == 'jobs':
        J = job_list(cfg, out)
        for j in J:
            print(j['id'], j['status'], ','.join(j['pre']) or '-')
        print('end', len(J)); return 0
    if a.cmd == 'pick':
        try:
            j = pick(cfg, out, a.host, a.uuid)
        except Blocked as e:
            print('BLOCKED: remaining jobs cannot run (no waiting: single worker):\n  ' + str(e)); return 4
        if j is None:
            print('NOTHING-LEFT'); return 10
        print(j); return 0
    if a.cmd == 'run':
        return run_job(cfg, pwc, rec, out, a.job) or 0
    if a.cmd == 'ems':
        return cmd_ems(cfg, pwc, rec, out) or 0
    if a.cmd == 'part':
        return cmd_part(cfg, pwc, rec, out, a.sampler, a.part, a.size) or 0
    if a.cmd == 'convergence':
        return cmd_convergence(cfg, pwc, out) or 0
    if a.cmd == 'gate':
        return cmd_gate(cfg, pwc, rec, out) or 0
    if a.cmd == 'bench':
        return cmd_bench(cfg, pwc, rec, out, a.sizes, a.chains, a.reps, a.ems_points) or 0


if __name__ == '__main__':
    sys.exit(main())
