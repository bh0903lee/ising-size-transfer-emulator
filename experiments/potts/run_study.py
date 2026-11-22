"""Three-state Potts replication: equilibrium task, then the periodic-drive task, through potts_run.py (sequential job
graph in one process per task).

    python experiments/potts/run_study.py <equilibrium|periodic|decide|all> --config CFG --out OUT [--data-root D]
        [--device cpu|cuda] [--lock-digest EQHEX[,PERIODICHEX]] [--no-code-hash]

The configuration holds both task configurations ({"equilibrium": ..., "periodic": ...}); they are written to
OUT/cfg_equilibrium.json and OUT/cfg_periodic.json. Relative run paths in the periodic configuration (eq_run, the
calibration decision and the draft it was generated from) are below OUT (potts_run.py --base OUT); the equilibrium run is
OUT/<eq_run>, the periodic run OUT/periodic. A smoke periodic configuration without net_sha256 gets the hashes of the
selected nets of the equilibrium run. A non-smoke periodic configuration needs the calibration bundle (draft and
precal decision with its raw runs) in OUT; it is copied from <data root>/potts/periodic_precal when present.
--lock-digest: the truth digests used instead of the LOCK.json digests (first the equilibrium, then the periodic one)."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['equilibrium', 'periodic', 'decide']
STUDY = 'potts'


def main(argv=None):
    args = runner.parser(STAGES).parse_args(argv)
    out, cfg, cfg_path, env = runner.prepare(args)
    eq, pr = cfg['equilibrium'], cfg['periodic']
    eqo = out / pr['eq_run']; po = out / 'periodic'
    files = {}
    for name, c in (('equilibrium', eq), ('periodic', pr)):
        f = out / f'cfg_{name}.json'; text = json.dumps(c, indent=1)
        if not f.exists():
            f.write_text(text)
        files[name] = f
    dig = (args.lock_digest or '').split(',') + ['', '']
    base = [runner.script(STUDY, 'potts_run.py'), '--eq-cfg', files['equilibrium'], '--eq-out', eqo, '--base', out]
    base += ['--no-code-hash'] if args.no_code_hash else []
    base += ['--eq-lock-digest', dig[0]] if dig[0] else []
    names = STAGES if args.stage == 'all' else [args.stage]
    if 'equilibrium' in names:
        runner.run_steps([('equilibrium', base)], out, env, args.dry_run)
    if 'periodic' in names:
        if not pr.get('smoke'):
            bundle = Path(env['ISEMU_DATA']) / 'potts' / 'periodic_precal'
            if bundle.is_dir():
                for p in bundle.iterdir():
                    d = out / p.name
                    if not d.exists():
                        (shutil.copytree if p.is_dir() else shutil.copyfile)(p, d)
            else:
                print(f'note: {bundle} not found; the periodic configuration binding needs its calibration bundle in {out}', flush=True)
        if not pr.get('net_sha256') and not args.dry_run:
            pr = dict(pr, net_sha256={s: json.loads((eqo / 'pred' / f'net_{s}.manifest.json').read_text())['net_sha256']
                                      for s in pr['kernels'].values()})
            f = files['periodic']
            if json.loads(f.read_text()) != pr:
                if (po / 'cfg_effective.json').exists():
                    raise SystemExit(f'{po} was started with another periodic configuration')
                f.write_text(json.dumps(pr, indent=1))
        step = base + ['--proto-cfg', files['periodic'], '--proto-out', po] + (['--proto-lock-digest', dig[1]] if dig[1] else [])
        runner.run_steps([('periodic', step)], out, env, args.dry_run)
    if 'decide' in names:
        dec = runner.script(STUDY, 'decide.py')
        steps = [('decide', [dec, 'eq', eqo])] + ([('decide', [dec, 'proto', po])] if (po / 'score.json').exists() or args.dry_run else [])
        runner.run_steps(steps, out, env, args.dry_run)


if __name__ == '__main__':
    main()
