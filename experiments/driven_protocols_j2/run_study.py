"""J2 variant (J2 = 0.5 J1): training contracts, nets, then the driven-protocols pipeline, one process per job.

The configuration (configs/main.json) names the training config and the per-contract protocol configs. Per contract
seed k:
  training   OUT/contract<k>/training: h2h.py contract, classical (diagnostic only; a failure is reported and
             does not stop the pipeline), select (one process per method and
             (lr, iters) candidate), expand (one process per method), then build_nets.py (selected nets + manifests);
  protocols  OUT/contract<k>/protocols: proto.py kernels (one process per kernel), classical, lock, truth, score, and
             the per-contract decision (driven_protocols/contract_decision.py).
Then pooled (pooled_decision.py over contracts 0, 1, 2 -> OUT/pooled_decision.json).
Protocol configs reference the training artefacts as ${DATA}/driven_protocols_j2/contract<k>/training/...; when
OUT/contract<k>/training/contract exists (training run in this OUT), these references are redirected to it.

    python experiments/driven_protocols_j2/run_study.py all --config experiments/driven_protocols_j2/configs/main.json --out OUT
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['contract', 'classical_training', 'select', 'expand', 'nets', 'kernels', 'classical', 'lock', 'truth', 'score',
          'decision', 'pooled']
TRAINING = STAGES[:5]
DIAGNOSTIC = ("import subprocess, sys; r = subprocess.run([sys.executable] + sys.argv[1:]); "
              "print('training classical (diagnostic only) exit code', r.returncode, flush=True)")
_s = importlib.util.spec_from_file_location('driven_protocols_run_study', Path(__file__).resolve().parents[1] / 'driven_protocols' / 'run_study.py')
DP = importlib.util.module_from_spec(_s); _s.loader.exec_module(DP)


def training_steps(names, cfg_path, cfg, o, k):
    h2h = runner.script('matched_comparison', 'h2h.py'); base = ['--cfg', cfg_path, '--out', o, '--contract-seed', k]
    tag = f'contract{k} training'; steps = []
    for st in names:
        if st == 'contract':
            steps.append((f'{tag} contract', [h2h, 'contract'] + base))
        elif st == 'classical_training':   # diagnostic only: a failure does not stop the pipeline
            steps.append((f'{tag} classical (diagnostic)', ['-c', DIAGNOSTIC, h2h, 'classical'] + base))
        elif st == 'select':
            for m, mc in cfg['methods'].items():
                sel = mc.get('selection')
                for lr in (sel or {}).get('lr', []):
                    for it in sel['iters']:
                        steps.append((f'{tag} select {m} {lr:g},{it}', [h2h, 'select'] + base + ['--only', m, '--candidate', f'{lr},{it}']))
        elif st == 'expand':
            steps += [(f'{tag} expand {m}', [h2h, 'select'] + base + ['--only', m, '--candidate', 'expand'])
                      for m, mc in cfg['methods'].items() if mc.get('selection')]
        elif st == 'nets':
            steps.append((f'{tag} nets', [runner.script('driven_protocols_j2', 'build_nets.py'), o]))
    return steps


def main(argv=None):
    ap = runner.parser(STAGES)
    ap.add_argument('--contracts', type=int, nargs='*', default=None, help='subset of the configured contract seeds')
    args = ap.parse_args(argv)
    out, index, _, env = runner.prepare(args)
    root = env['ISEMU_DATA']; src = Path(args.config).resolve().parent
    names = list(STAGES) if args.stage == 'all' else [args.stage]
    seeds = args.contracts if args.contracts is not None else index['contract_seeds']
    tcfg = runner.expand(json.loads((src / index['training']).read_text()), root)
    tpath = out / 'cfg_input_training.json'; tpath.write_text(json.dumps(tcfg, indent=1))
    steps, runs = [], {}
    for k in seeds:
        tdir = out / f'contract{k}' / 'training'
        steps += training_steps([n for n in names if n in TRAINING], tpath, tcfg, tdir, k)
        pcfg = json.loads((src / index['protocols'][str(k)]).read_text())
        if 'contract' in names or (tdir / 'contract').exists():   # training of this contract is (being) run here
            pcfg = json.loads(json.dumps(pcfg).replace(f'${{DATA}}/driven_protocols_j2/contract{k}/training/', f'{tdir}/'))
        ppath = out / f'cfg_input_protocols_contract{k}.json'; ppath.write_text(json.dumps(runner.expand(pcfg, root), indent=1))
        runs[k] = (ppath, out / f'contract{k}' / 'protocols')
    pn = [n for n in names if n not in TRAINING and n != 'pooled']
    if pn:
        steps += DP.protocol_steps('driven_protocols', 'proto.py', pn, args, runs)
    if 'pooled' in names:
        steps += DP.pooled_step('driven_protocols_j2', runs, out, args)
    runner.run_steps(steps, out, env, args.dry_run)


if __name__ == '__main__':
    main()
