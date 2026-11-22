"""Job-graph runner for the Potts main experiment. Builds the DAG of size/candidate/protocol-level jobs and
runs it with pottslib.runner (claims, heartbeats, stale-claim recovery, bounded retries, completed-job skip).

  python potts_run.py --eq-cfg CFG --eq-out OUT [--proto-cfg PCFG --proto-out POUT] [--only-prefix eq:roll ...]
                      [--worker NAME] [--max-retries 2] [--ckpt-every-s 900] [--status] [--base DIR]
                      [--eq-lock-digest HEX] [--proto-lock-digest HEX] [--no-code-hash]

DAG (job ids):
  eq:contract -> eq:classical -> eq:sel:<m>:<lr>,<iters> (base grid, one job per candidate) -> eq:selfinal:<m> (edge
  expansion inside, nets + manifests) -> eq:roll:<m>:L<L> -> eq:lock -> eq:truth_pass1:L<L> -> eq:truth_decide ->
  eq:truth_ext:L<L> -> eq:truth_final -> eq:score -> eq:decide
  proto:classical (parent eq:contract), proto:roll:<k>:<protocol>:L<L> (parent eq:selfinal:<src>: protocol rollouts start
  as soon as the selected net is fixed, they do not wait for the EQ L128 rollouts) -> proto:lock (parents: all proto
  predictions AND eq:lock - the parent EQ lock is verified) -> proto:truth -> proto:score -> proto:decide
Truth-access order: every truth job descends from its task's lock; the protocol lock descends from the EQ lock.
A truth digest override (--eq-lock-digest / --proto-lock-digest, see potts_eq.py) is meant for a run directory that holds
only the frozen config and the locked evaluation grid (reproduction of a released truth stream).
Several workers (ONE per GPU card, all on ONE host - the runner state is host-pinned) may run the same command;
--only-prefix restricts what a worker takes.
Completion tests: every done() is a read-only semantic check - candidates: per-candidate commit
sidecar; pass 1: the parent bundle NPZ/sidecar/state; truth_decide / truth_ext / truth_final: the
extension decision recomputed from pass 1 + the fixed rule; decide: decision bound to the current score /
binding / lock / truth manifest / scorer + decision code and re-derived; lock: LOCK.json parses, schema, the
hashes it records match the files it covers, and the ledgers carry its digest. Every CUDA stage is kind='gpu' with a
per-stage free-memory requirement (STAGE_PEAK_GIB + headroom) and runs under the per-card flock.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import isingemu  # noqa: E402

isingemu.use('potts')
import decide  # noqa: E402
import potts_eq as EQ  # noqa: E402
import potts_proto as PP  # noqa: E402
from pottslib import guard as G_  # noqa: E402
from pottslib.runner import Job, Runner  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.kernels import _cand_name  # noqa: E402


def _ok(f):
    try:
        return bool(f())
    except Exception:  # noqa: BLE001
        return False


# GPU memory each CUDA stage needs FREE on its card before it is claimed (GiB) = peak reserved memory of the largest
# shape of that stage + HEADROOM. train (full-batch Adam, B3456, l12) and rollout (EQ step B1824, l64 = L128) are
# measured peaks; micro (L128 microscopic truth) reuses the rollout value and small (L <= 24 runs) is an estimate.
HEADROOM_GIB = 4.0
STAGE_PEAK_GIB = dict(train=22.42, rollout=4.96, micro=4.96, small=2.0)
DEFAULT_MEM_CAP_GIB = 28.0       # allocator cap per worker: >= train peak 22.42 + ~25 %


def gpu(stage):
    return dict(kind='gpu', mem_gib=STAGE_PEAK_GIB[stage] + HEADROOM_GIB)


def eq_jobs(cfg, out, eff, ck):
    J = []; tg = cfg['targets']
    J.append(Job('eq:contract', lambda: EQ.stage_contract(cfg, out), lambda: (out / 'contract' / 'contract.json').exists() and
                 _ok(lambda: EQ.Contract(out / 'contract')), **gpu('small')))
    J.append(Job('eq:classical', lambda: EQ.stage_classical(cfg, out),
                 lambda: _ok(lambda: json.loads((out / 'pred' / 'classical_info.json').read_text())['contract_id'] == EQ.contract_id(out / 'contract')),
                 ['eq:contract']))
    for m, mc in cfg['methods'].items():
        sel = mc['selection']; cands = []
        for lr in sel['lr']:
            for it in sel['iters']:
                cid = f'eq:sel:{m}:{lr},{it}'; cands.append(cid); cn = _cand_name(lr, it)
                J.append(Job(cid, lambda m=m, lr=lr, it=it: EQ.stage_select(cfg, out, [m], (lr, it)),
                             lambda m=m, cn=cn: _ok(lambda: EQ.candidate_complete(cfg, out, m, cn)), ['eq:contract'], **gpu('train')))
        J.append(Job(f'eq:selfinal:{m}', lambda m=m: EQ.stage_select(cfg, out, [m]), lambda m=m: _ok(lambda: EQ.verify_net(cfg, out, m)), cands,
                     **gpu('train')))
        for L in tg['sizes']:
            def rdone(m=m, L=L):
                man = EQ.verify_net(cfg, out, m); return G_.check_output(out / 'pred' / f'{m}_L{L}.npz', EQ.roll_identity(cfg, out, m, L, man))[0]
            J.append(Job(f'eq:roll:{m}:L{L}', lambda m=m, L=L: EQ.stage_kernels(cfg, out, [m], [L], **ck), lambda f=rdone: _ok(f),
                         [f'eq:selfinal:{m}', 'eq:classical'], **gpu('rollout')))
    rolls = [j.id for j in J if j.id.startswith('eq:roll:')]
    J.append(Job('eq:lock', lambda: EQ.stage_lock(cfg, out, eff), lambda: _ok(lambda: EQ.lock_done(out)), rolls))
    for L in tg['sizes']:
        J.append(Job(f'eq:truth_pass1:L{L}', lambda L=L: EQ.stage_truth_pass1(cfg, out, [L], **ck),
                     lambda L=L: _ok(lambda: EQ.verify_pass1_bundle(cfg, out, L)), ['eq:lock'], **gpu('micro')))
    J.append(Job('eq:truth_decide', lambda: EQ.stage_truth_decide(cfg, out), lambda: _ok(lambda: EQ.verify_decision(cfg, out)),
                 [f'eq:truth_pass1:L{L}' for L in tg['sizes']]))
    for L in tg['sizes']:
        J.append(Job(f'eq:truth_ext:L{L}', lambda L=L: EQ.stage_truth_extend(cfg, out, [L], **ck), lambda L=L: _ok(lambda: EQ.ext_done(cfg, out, L)),
                     ['eq:truth_decide'], **gpu('micro')))
    J.append(Job('eq:truth_final', lambda: EQ.stage_truth_finalize(cfg, out), lambda: _ok(lambda: EQ.truth_final_done(cfg, out)),
                 [f'eq:truth_ext:L{L}' for L in tg['sizes']]))
    J.append(Job('eq:score', lambda: EQ.stage_score(cfg, out), lambda: _ok(lambda: EQ.verify_binding(out)[0]), ['eq:truth_final']))
    J.append(Job('eq:decide', lambda: decide.write_final(out, 'eq'), lambda: _ok(lambda: decide.check_final(out, 'eq')[0]), ['eq:score']))
    return J


def proto_jobs(cfg, out, eff, ck):
    J = []; ev = cfg['eval']; eqo = PP.eq_out(cfg); ecfg = PP._eq_cfg(cfg)
    J.append(Job('proto:classical', lambda: PP.stage_classical(cfg, out),
                 lambda: _ok(lambda: json.loads((out / 'pred' / 'classical_info.json').read_text())['contract_id'] == EQ.contract_id(eqo / 'contract')),
                 ['eq:contract'], **gpu('small')))
    for name, src in cfg['kernels'].items():
        for p in cfg['protocols']:
            for L in PP.sizes_of(p, ev):
                def rdone(name=name, src=src, p=p, L=L):
                    man = EQ.verify_net(ecfg, eqo, src, cfg['net_sha256'][src])
                    return G_.check_output(out / 'pred' / f"{name}_{p['name']}_L{L}.npz", PP.proto_identity(cfg, name, src, man, p, L))[0]
                # the job computes exactly its own (kernel, protocol, L)
                J.append(Job(f"proto:roll:{name}:{p['name']}:L{L}",
                             lambda name=name, pn=p['name'], L=L: PP.stage_kernels(cfg, out, [name], [pn], [L], **ck),
                             lambda f=rdone: _ok(f), [f'eq:selfinal:{src}'], **gpu('rollout')))
    J.append(Job('proto:lock', lambda: PP.stage_lock(cfg, out, eff), lambda: _ok(lambda: EQ.lock_done(out)),
                 [j.id for j in J] + ['eq:lock']))
    J.append(Job('proto:truth', lambda: PP.stage_truth(cfg, out, **ck),
                 lambda: _ok(lambda: EQ.lock.verify_truth_manifest(out, lock.current_sha(out / 'LOCK.json'))['ok']), ['proto:lock'], **gpu('micro')))
    J.append(Job('proto:score', lambda: PP.stage_score(cfg, out), lambda: _ok(lambda: EQ.verify_binding(out, PP.SCORER_CODE)[0]), ['proto:truth']))
    J.append(Job('proto:decide', lambda: decide.write_final(out, 'proto'), lambda: _ok(lambda: decide.check_final(out, 'proto')[0]),
                 ['proto:score']))
    return J


def build(a):
    ck = dict(ckpt_every_s=a.ckpt_every_s, ckpt_every_steps=a.ckpt_every_steps)
    eo = Path(a.eq_out).resolve(); ecfg, eeff = EQ.effective_cfg(a.eq_cfg, eo); jobs = eq_jobs(ecfg, eo, eeff, ck)
    if a.proto_cfg:
        po = Path(a.proto_out).resolve(); pcfg, peff = EQ.effective_cfg(a.proto_cfg, po)
        if PP.eq_out(pcfg) != eo:
            raise RuntimeError(f'proto eq_run {PP.eq_out(pcfg)} is not --eq-out {eo}')
        PP.check_cfg(pcfg, 'runner')
        jobs += proto_jobs(pcfg, po, peff, ck)
    return jobs, eo


def need_gib(job, min_free, headroom):
    """Free GiB required before a GPU job is claimed: per-stage peak + headroom ('auto'), or a fixed number."""
    if min_free != 'auto':
        return float(min_free)
    peak = (job.mem_gib - HEADROOM_GIB) if job.mem_gib is not None else STAGE_PEAK_GIB['train']
    return peak + headroom


def gpu_admit(job, min_free, headroom, cuda):
    """GPU admission. `cuda` = torch.cuda (or a stand-in with mem_get_info,
    memory_reserved, memory_allocated, empty_cache). The device-wide free memory (cudaMemGetInfo) does NOT include this
    process's own cached-but-unused allocator blocks, so a worker that just finished a 22 GiB training job would never
    admit the next one. Hence: (1) empty_cache() first, (2) free_effective = device free + (reserved - allocated) of
    this process, which is memory the allocator will reuse for the next job. Non-gpu jobs are always admitted."""
    if job.kind != 'gpu':
        return True
    try:
        cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    free = cuda.mem_get_info()[0] / 2 ** 30
    own_cache = max(0., (cuda.memory_reserved() - cuda.memory_allocated()) / 2 ** 30)
    return free + own_cache >= need_gib(job, min_free, headroom)


def card_identity():
    """(physical id string, visible index list) of the card this worker uses (cuda:0 under CUDA_VISIBLE_DEVICES)."""
    import torch
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        uid = str(torch.cuda.get_device_properties(0).uuid)
    except Exception:  # noqa: BLE001
        uid = None
    return uid or f'visible{vis}', vis


def forbidden(host, vis, spec):
    """spec 'host:i,host:j' -> True if this worker's CUDA_VISIBLE_DEVICES uses a forbidden card of this host."""
    bad = {tuple(x.split(':', 1)) for x in (spec or '').split(',') if ':' in x}
    return any((host, v.strip()) in bad for v in (vis or '').split(','))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--eq-cfg', required=True); ap.add_argument('--eq-out', required=True)
    ap.add_argument('--proto-cfg'); ap.add_argument('--proto-out'); ap.add_argument('--only-prefix', nargs='*')
    ap.add_argument('--worker'); ap.add_argument('--max-retries', type=int, default=2); ap.add_argument('--stale-s', type=float, default=900.)
    ap.add_argument('--heartbeat-s', type=float, default=30.); ap.add_argument('--poll-s', type=float, default=10.)
    ap.add_argument('--max-wait-s', type=float); ap.add_argument('--ckpt-every-s', type=float, default=900.)
    ap.add_argument('--ckpt-every-steps', type=int); ap.add_argument('--status', action='store_true')
    ap.add_argument('--min-free-gib', default='auto', help="GPU admission: 'auto' (default) = per-stage table STAGE_PEAK_GIB + "
                    "--headroom-gib (provisional values, see potts_run.py); a number = the same threshold for every GPU job")
    ap.add_argument('--headroom-gib', type=float, default=HEADROOM_GIB)
    ap.add_argument('--mem-cap-gib', type=float, default=DEFAULT_MEM_CAP_GIB, help='PyTorch allocator cap of this worker (provisional '
                    'default 28 GiB = measured training peak 22.42 GiB reserved + ~25 %%); 0 disables')
    ap.add_argument('--gpu-lock-dir', default=str(isingemu.work_path('potts_gpu_locks')), help='machine-local directory of the per-card flock files ($ISEMU_WORK)')
    ap.add_argument('--card-lock-key', help='override the card identity used for the flock file (tests on CPU)')
    ap.add_argument('--oom-backoff-s', type=float, default=300.)
    ap.add_argument('--forbid-gpus', default=os.environ.get('POTTS_FORBID_GPUS', ''), help='host:index list never used')
    ap.add_argument('--base', help='base directory of relative config paths (default $POTTS_BASE or <data root>/potts)')
    ap.add_argument('--eq-lock-digest', help='EQ truth: hex digest instead of sha256(LOCK.json) (no preflight)')
    ap.add_argument('--proto-lock-digest', help='protocol truth: hex digest instead of sha256(LOCK.json) (no preflight)')
    ap.add_argument('--no-code-hash', action='store_true', help='lock verification skips the code-file hashes')
    a = ap.parse_args(argv)
    if a.base:
        EQ.BASE = Path(a.base).resolve()
    EQ.CHECK_CODE = not a.no_code_hash
    if a.eq_lock_digest:
        EQ.LOCK_DIGESTS[str(Path(a.eq_out).resolve())] = a.eq_lock_digest
    if a.proto_lock_digest:
        EQ.LOCK_DIGESTS[str(Path(a.proto_out).resolve())] = a.proto_lock_digest
    jobs, eo = build(a)
    card = None; admit = None; post_gpu = None; host = 'node'
    if EQ.DEV == 'cuda' and not a.status:
        import torch
        uid, vis = card_identity()
        if forbidden(host, vis, a.forbid_gpus):
            raise SystemExit(f'CUDA_VISIBLE_DEVICES={vis} uses a forbidden card on {host} ({a.forbid_gpus})')
        if vis is None or ',' in vis:
            raise SystemExit('set CUDA_VISIBLE_DEVICES to exactly one card per worker')
        card = Path(a.gpu_lock_dir) / f'{host}__{(a.card_lock_key or uid).replace("/", "_")}.lock'
        if a.mem_cap_gib:
            torch.cuda.set_per_process_memory_fraction(min(1., a.mem_cap_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))

        admit = lambda job: gpu_admit(job, a.min_free_gib, a.headroom_gib, torch.cuda); post_gpu = torch.cuda.empty_cache
    elif a.card_lock_key:
        card = Path(a.gpu_lock_dir) / f'{host}__{a.card_lock_key}.lock'
    R = Runner(eo / 'work' / 'runner', jobs, a.worker, a.max_retries, a.stale_s, a.heartbeat_s, a.poll_s, a.max_wait_s,
               card_lock=card, oom_backoff_s=a.oom_backoff_s, pin=not a.status, post_gpu=post_gpu)
    if a.status:                                         # read-only: no HOST_PIN write, no pin check
        cache = {}
        print(json.dumps({j.id: dict(done=R._is_done(j.id, cache), kind=j.kind, mem_gib=j.mem_gib, **{k: R.record(j.id)[k] for k in ('state', 'attempts')})
                          for j in jobs}, indent=1)); return
    sel = (lambda j: any(j.startswith(p) for p in a.only_prefix)) if a.only_prefix else None
    res = R.run(sel, admit); print('RUNNER', json.dumps(res), flush=True)
    sys.exit(0 if res['status'] == 'complete' else 3)


if __name__ == '__main__':
    main()
