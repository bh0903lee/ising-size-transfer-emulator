"""G1 job driver (scheduling only; the numbers are made by j2_mlb.py -> frozen mlb.py and by pbb.py).

  python bq.py plan   --task T [--write]      print the job list of a task; --write also fixes OUT/cfg_effective.json and
                                              OUT/queue/plan.json (done once by run_g1.sh before any worker starts)
  python bq.py worker --task T --gpu G|cpu    run jobs of the task on one card (or CPU-only jobs: lock, score)
  python bq.py status [--task T]              counts, failed jobs, GPU-hours used
  tasks: j2s0, j2s1, j2s2 (J2 = 0.5 contracts 0-2; cfg_j2_s<k>.json -> OUT_j2_s<k>) and potts (cfg_potts.json -> OUT_potts).
  --cfg / --out / --kind override the task table (tests).

Job graph per task (unit = family alias x model seed):
  select (one per candidate lr x iters x noise) -> build (per unit) -> roll (per unit x protocol [x L]) -> lock -> score
Stop rule (PLAN.md section 9): a worker claims no new GPU job once the task's summed GPU wall time reaches
cfg g1.max_gpu_h (J2) / cfg max_gpu_h (Potts).
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bjplib  # noqa: E402
from bjplib import jq  # noqa: E402

PY = sys.executable
TASKS = {'j2s0': ('j2', 'cfg_j2_s0.json', 'OUT_j2_s0'), 'j2s1': ('j2', 'cfg_j2_s1.json', 'OUT_j2_s1'), 'j2s2': ('j2', 'cfg_j2_s2.json', 'OUT_j2_s2'),
         'potts': ('potts', 'cfg_potts.json', 'OUT_potts')}


def resolve(a):
    kind, cfg, out = TASKS.get(a.task, (None, None, None))
    kind = a.kind or kind; cfg = Path(a.cfg).resolve() if a.cfg else HERE / cfg; out = Path(a.out).resolve() if a.out else HERE / out
    if kind not in ('j2', 'potts'):
        raise SystemExit('unknown task (use --task or --kind/--cfg/--out)')
    return kind, cfg, out


def plan_j2(cfg_path, out):
    """Same job units as mlb.plan_jobs without the I5 parts and without `decide` (the J2 contracts have no I5 target run)."""
    import j2_mlb
    cfg = json.loads(Path(cfg_path).read_text()); c5, c9 = j2_mlb.check_cfg(cfg); k = cfg['i9_contract_seed']
    sel = dict(json.loads((c5 / 'cfg_effective.json').read_text())['methods'][cfg['ref_method']]['selection'], **(cfg.get('selection_override') or {}))
    ic = json.loads((c9 / 'cfg_effective.json').read_text())
    prots = [p['name'] for p in ic['protocols'] if not cfg.get('i9_protocols') or p['name'] in cfg['i9_protocols']]
    if cfg.get('i9_protocols') and len(prots) != len(cfg['i9_protocols']):
        raise ValueError('i9_protocols names a protocol the external run does not have')
    ms = [f'{f}_s{j}' for f, j in sorted((f, int(j)) for f in cfg['families'] for j in cfg['model_seeds'])]
    on_gpu = (cfg.get('exec') or {}).get('device', 'cuda') == 'cuda'; J = []
    base = ['{PY}', '-B', bjplib.rel(HERE / 'j2_mlb.py')]; common = ['--cfg', bjplib.rel(cfg_path), '--out', bjplib.rel(out)]

    g1 = cfg.get('g1') or {}; mem = g1.get('mem_GiB') or {}; est = g1.get('est_s') or {}; fam = lambda m: cfg['families'][m.rsplit('_s', 1)[0]]['family']
    rout = bjplib.rel(out)

    def add(jid, args, deps, kind, gpu=True, m=None, e=None, progress='wall', globs=None):
        a = base + [args[0]] + common + args[1:]
        J.append(dict(id=jid, kind=kind, argv=a, check=a + ['--check'], deps=deps, gpu=bool(gpu and on_gpu), mem_GiB=m, est_s=e, progress=progress,
                      progress_globs=globs or []))
    rolls = []
    for m in ms:
        cids = []
        for p in cfg['noise_grid']:
            for lr in sel['lr']:
                for it in sel['iters']:
                    jid = f'select_{m}_n{p:g}_lr{lr:g}_it{it}'; cids.append(jid)
                    add(jid, ['select', '--k', str(k), '--method', m, '--cand', f'{lr:g},{it},{p:g}'], [], 'select', m=mem.get(f'train_{fam(m)}'),
                        e=est.get(f'select_{fam(m)}'))
        add(f'build_{m}', ['build', '--k', str(k), '--method', m], cids, 'build', m=mem.get(f'train_{fam(m)}'), e=est.get(f'build_{fam(m)}'))
    for m in ms:
        for pn in prots:
            jid = f'roll_{m}_{pn}'; rolls.append(jid)
            add(jid, ['i9roll', '--method', m, '--protocol', pn], [f'build_{m}'], 'roll', m=mem.get(f'roll_{fam(m)}'), progress='files',
                globs=[f'{rout}/i9/work/{m}_{pn}_L*.ckpt*'])
    add('lock', ['lock', '--task', 'i9'], rolls, 'lock', gpu=False)
    add('score', ['score', '--task', 'i9'], ['lock'], 'score', gpu=False)
    return J, (cfg.get('g1') or {}).get('max_gpu_h')


def plan_potts(cfg_path, out):
    import pbb
    cfg = json.loads(Path(cfg_path).read_text()); pbb.check_cfg(cfg)
    return pbb.plan_jobs(cfg, cfg_path, out), cfg.get('max_gpu_h')


def plan(kind, cfg_path, out):
    return plan_j2(cfg_path, out) if kind == 'j2' else plan_potts(cfg_path, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'worker', 'status', 'release-card'])
    ap.add_argument('--card', help='release-card: the card key (as in the QUARANTINE file)'); ap.add_argument('--reason')
    ap.add_argument('--task'); ap.add_argument('--kind'); ap.add_argument('--cfg'); ap.add_argument('--out')
    ap.add_argument('--write', action='store_true'); ap.add_argument('--gpu', default='cpu')
    ap.add_argument('--poll', type=float, default=30.); ap.add_argument('--idle-exit', action='store_true')
    ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--kinds', nargs='*'); ap.add_argument('--no-busy-check', action='store_true')
    ap.add_argument('--no-wait', action='store_true', help='return 5 instead of polling when nothing is claimable now')
    ap.add_argument('--card-gib', type=float, help='memory of this worker\'s card: GPU jobs with mem_GiB + margin above it are left for larger cards')
    ap.add_argument('--hb-s', type=float, default=60.); ap.add_argument('--stale-s', type=float, default=1800.)
    ap.add_argument('--max-card-gib', type=float, default=48.); ap.add_argument('--stall-roll-s', type=float, default=7200.)
    ap.add_argument('--stall-train-s', type=float, default=172800.)
    a = ap.parse_args(argv)
    if a.cmd == 'release-card':
        if not a.card or not a.reason:
            raise SystemExit('release-card needs --card KEY and --reason TEXT')
        jq.release_card(HERE / 'cards', a.card, a.reason); print('released', a.card); return 0
    if a.cmd == 'status' and not a.task and not a.out:
        for t in TASKS:
            o = HERE / TASKS[t][2]
            print(t, json.dumps({k: v for k, v in jq.status(o).items() if k != 'states'}) if (o / 'queue' / 'plan.json').exists() else 'no plan yet')
        return 0
    kind, cfg_path, out = resolve(a)
    if a.cmd == 'plan':
        J, lim = plan(kind, cfg_path, out)
        for j in J:
            print(f"{j['id']:52s} {j['kind']:6s} {'gpu' if j['gpu'] else 'cpu'}  deps {len(j['deps'])}")
        print(f'{len(J)} jobs; GPU-hour stop limit {lim}', file=sys.stderr)
        if a.write:
            out.mkdir(parents=True, exist_ok=True)
            bjplib.use_mlb()
            import h2h
            h2h.effective_cfg(cfg_path, out)                     # one writer, before any worker (refuses placeholders / a different cfg)
            import torch
            print('wrote', jq.write_plan(out, J, env=dict(torch=torch.__version__)), file=sys.stderr)
        return 0
    if a.cmd == 'status':
        st = jq.status(out); print(json.dumps({k: v for k, v in st.items() if k != 'states'}, indent=1)); return 0 if not st['failed'] else 2
    _, lim = plan(kind, cfg_path, out)
    w = jq.Worker(out, gpu=a.gpu, max_attempts=a.max_attempts, max_gpu_h=lim, poll_s=a.poll, idle_exit=a.idle_exit, kinds=a.kinds,
                  env=dict(os.environ), busy_check=not a.no_busy_check, no_wait=a.no_wait, card_gib=a.card_gib, max_card_gib=a.max_card_gib,
                  hb_s=a.hb_s, stale_s=a.stale_s, stall_roll_s=a.stall_roll_s, stall_train_s=a.stall_train_s, log=lambda *x: print(*x, flush=True))
    return w.loop()


if __name__ == '__main__':
    sys.exit(main())
