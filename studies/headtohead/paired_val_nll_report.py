"""Paired validation-NLL report for cached selection candidates of a finished run (Audit review A10, M-A).
Usage: python paired_val_nll_report.py RUN_DIR OUT_PREFIX   (reads RUN_DIR read-only; recomputes per-chain NLL of every
cached candidate on the run's validation chains - same chain split as the run - and writes OUT_PREFIX.{json,md})."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.kernels import FieldEmu, ParamKernel, chain_split, new_p2_emu, paired_nll_table, tie_rule_choice, validation_nll  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402


def main(run, prefix):
    run = Path(run); cfg = json.loads((run / 'cfg_effective.json').read_text()); C = Contract(run / 'contract', verify=False); out = {}
    for name, mc in cfg['methods'].items():
        sel = mc.get('selection'); cache = run / 'pred' / f'sel_{name}'
        if not sel or not cache.exists():
            continue
        data = C.training_data(mc.get('train_sizes'), quench=mc.get('train_on_quench', False))
        tr, va, man = chain_split(data, sel.get('val_frac', .25), sel.get('split_seed', 20261020))
        cands, chain = [], {}
        for js in sorted(cache.glob('cand_*.json')):
            rec = json.loads(js.read_text()); nm = js.stem
            torch.manual_seed(mc['seed'])
            m = FieldEmu(new_p2_emu(mc.get('variant', 'C4r5'))) if mc['type'] == 'p2' else ParamKernel(mc.get('ar', 1)).to(DEV)
            m.load_state_dict(torch.load(cache / (nm + '.pt'), map_location=DEV)); m.eval()
            _, _, ch = validation_nll(m, va, per_chain=True); chain[nm] = ch; cands.append(dict(name=nm, lr=rec['lr'], iters=rec['iters']))
        best, tab = paired_nll_table(cands, chain)
        one, tied = tie_rule_choice(cands, tab, best, 'one_se', 1.0)
        chosen = json.loads((run / 'pred' / f'{name}_selection.json').read_text())['chosen']
        out[name] = dict(min_candidate=best, chosen_in_run=chosen, one_se_choice=one, tied_within_1se=tied, table=tab,
                         n_validation_chains=int(sum(m_['n_val'] for m_ in man)))
    Path(prefix + '.json').write_text(json.dumps(out, indent=1))
    lines = [f'# paired validation-NLL table ({run})', '', 'delta = mean over the SAME validation chains of NLL_cand - NLL_min; SE = SD/sqrt(n_chains).', '']
    for name, r in out.items():
        lines += [f"## {name}: min {r['min_candidate']}, run chose {r['chosen_in_run'].get('name', r['chosen_in_run'])}, one-SE rule -> {r['one_se_choice']} (tied: {r['tied_within_1se']}); n chains {r['n_validation_chains']}", '',
                  '| candidate | mean val NLL | delta vs min | SE | z |', '|---|---|---|---|---|']
        for n, t in sorted(r['table'].items(), key=lambda kv: kv[1]['mean_val_nll']):
            lines.append(f"| {n} | {t['mean_val_nll']:.5f} | {t['delta_vs_min']:.5f} | {t['se']:.5f} | {t['z'] if t['z'] is None else round(t['z'], 2)} |")
        lines.append('')
    Path(prefix + '.md').write_text('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__' and not (len(sys.argv) > 3 and sys.argv[3] == 'rollout'):
    main(sys.argv[1], sys.argv[2])


def rollout_diag(run, prefix, rcfg):
    """Diagnostic only: rollout_val ranking (criterion (b)) of the cached candidates with a REDUCED rollout budget rcfg,
    compared with the val_nll choice. Not the prereg budget; reads the run read-only."""
    from h2hlib.kernels import rollout_val_score
    run = Path(run); cfg = json.loads((run / 'cfg_effective.json').read_text()); C = Contract(run / 'contract', verify=False); out = {}
    for name, mc in cfg['methods'].items():
        sel = mc.get('selection'); cache = run / 'pred' / f'sel_{name}'
        if not sel or not cache.exists():
            continue
        data = C.training_data(mc.get('train_sizes'), quench=mc.get('train_on_quench', False))
        tr, va, man = chain_split(data, sel.get('val_frac', .25), sel.get('split_seed', 20261020)); rows = []
        for js in sorted(cache.glob('cand_*.json')):
            rec = json.loads(js.read_text()); nm = js.stem; torch.manual_seed(mc['seed'])
            m = FieldEmu(new_p2_emu(mc.get('variant', 'C4r5'))) if mc['type'] == 'p2' else ParamKernel(mc.get('ar', 1)).to(DEV)
            m.load_state_dict(torch.load(cache / (nm + '.pt'), map_location=DEV)); m.eval()
            r = rollout_val_score(m, va, rcfg, mc['seed']); rows.append(dict(name=nm, lr=rec['lr'], iters=rec['iters'], val_nll=rec['val_nll'], **r))
            print(name, nm, round(r['score'], 4), flush=True)
        rows.sort(key=lambda r: (r['score'], r['iters'], r['lr'], r['name']))
        chosen_nll = json.loads((run / 'pred' / f'{name}_selection.json').read_text())['chosen']
        out[name] = dict(rollout_val_choice=rows[0]['name'], val_nll_choice=chosen_nll, ranking=rows, rollout_budget=rcfg)
    Path(prefix + '.json').write_text(json.dumps(out, indent=1))
    lines = [f'# rollout_val diagnostic ranking ({run}; reduced budget {rcfg}; NOT the prereg budget)', '']
    for name, r in out.items():
        lines += [f"## {name}: rollout_val -> {r['rollout_val_choice']}; val_nll chose {r['val_nll_choice'].get('name', r['val_nll_choice'])}", '',
                  '| rank | candidate | rollout score | per-entry (E_U4, E_m2) | val NLL |', '|---|---|---|---|---|']
        for i, x in enumerate(r['ranking']):
            det = '; '.join(f"{k}: {v['E_U4']:.3f}, {v['E_m2']:.3f}" for k, v in x['detail'].items())
            lines.append(f"| {i + 1} | {x['name']} | {x['score']:.4f} | {det} | {x['val_nll']:.5f} |")
        lines.append('')
    Path(prefix + '.md').write_text('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__' and len(sys.argv) > 3 and sys.argv[3] == 'rollout':
    rollout_diag(sys.argv[1], sys.argv[2], dict(chains=12, burn=300, nrec=600))
