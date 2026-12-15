"""Job manifest / GPU-time estimate for an I9 config (round-5 I9-1). Usage: python cost_manifest.py cfg.json OUT_PREFIX
Kernel rollout work = chains x (burn + K) blocks x (L/2)^2 coarse sites, K = total sweeps / TAU; truth and pilot = chains x
(burn + K) x TAU x L^2 spin updates; tier-B small runs at the contract sizes. Throughputs as in headtohead/cost_manifest.py
(8.9e6 emulator site-steps/s at chain 192, optional 3rd argument overrides it; 2.6e9 spin updates/s); m3/m3c4 relative costs .14/.62. Not included: retries."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto  # noqa: E402

TP = dict(emu=8.9e6, truth=2.6e9, rel=dict(p2=1., m3=.14, m3c4=.62))


def main(cfg_path, prefix, contract_sizes=(8, 16, 24), emu_tp=None):
    """emu_tp: emulator site-steps/s override (round-6 memo c: C4r5 measured 7.2e6 at ~1k chains)."""
    if emu_tp:
        TP['emu'] = float(emu_tp)
    cfg = json.loads(Path(cfg_path).read_text()); ev = cfg['eval']; jobs = []
    for p in cfg['protocols']:
        K = proto.total_sweeps(p) // proto.TAU; burn = proto.burn_of(p, ev)
        for L in proto.sizes_of(p, ev):
            for n, mc in cfg['kernels'].items():
                rel = TP['rel']['p2'] if mc['type'] == 'p2' else TP['rel']['m3c4'] if mc.get('ar', 1) == 4 else TP['rel']['m3']
                jobs.append(dict(kind='kernel_rollout', protocol=p['name'], L=L, method=n, gpu_h=rel * ev['chains'] * (burn + K) * (L // 2) ** 2 / TP['emu'] / 3600))
            n_truth = 2 if p['kind'] == 'periodic' else 1   # + independent pilot for periodic protocols
            jobs.append(dict(kind='truth', protocol=p['name'], L=L, gpu_h=n_truth * ev['chains'] * (burn + K) * proto.TAU * L * L / TP['truth'] / 3600))
        for Ls in contract_sizes:
            jobs.append(dict(kind='tierB_small', protocol=p['name'], L=Ls, gpu_h=cfg['tierB']['chains'] * (burn + K) * proto.TAU * Ls * Ls / TP['truth'] / 3600))
    tot = sum(j['gpu_h'] for j in jobs); by = {}
    for j in jobs:
        by[j['kind']] = by.get(j['kind'], 0) + j['gpu_h']
    Path(prefix + '.json').write_text(json.dumps(dict(cfg=str(cfg_path), throughput=TP, n_jobs=len(jobs), total_gpu_h=tot, by_kind=by, jobs=jobs), indent=1))
    lines = [f'# I9 job manifest for {cfg_path}', '', f'{len(jobs)} jobs, total {tot:.0f} GPU-h', '', '| kind | GPU-h |', '|---|---|'] + [f'| {k} | {v:.1f} |' for k, v in by.items()]
    Path(prefix + '.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], emu_tp=sys.argv[3] if len(sys.argv) > 3 else None)
