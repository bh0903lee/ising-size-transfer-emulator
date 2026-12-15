"""Checkpoint selection for the Potts emulator: the user-decided I5 rule (criterion 'rollout_val', 2026-10-15) unchanged.

This is a port of h2hlib.kernels.select_and_train (frozen) in which ONLY the rollout-validation scorer is replaced by its
Potts version (order parameter |M| from block counts, Potts rollout engine). Everything else is imported and called
unchanged: chain_split (chain-level split, strata temperature x initial-condition group), train_candidate (same
initialisation per candidate, Adam + cosine, quench fraction, per-candidate cache), validation_nll, paired_nll_table, _edges
(edge flags), _cand_name. The rule (prereg, = I5 README sec. 3a):
  1. every candidate (lr, iters) of the prespecified grid is trained on the TRAIN chains only;
  2. score = mean over equilibrium validation entries (one per contract size) of E_U4 + E_m2 of a small-L rollout against
     the validation chains' own moments; common RNG label ('selroll', 'selroll|<model seed>|<entry>', L) for all candidates;
  3. smallest score wins; exact ties -> (fewer iters, smaller lr, name);
  4. edge policy: if the initial winner (by the same criterion) is on a grid edge, ONE expansion (lr x4 / lr / 4 / iters x2
     from the winner), re-select over all candidates, final edge flags recorded.
"""
import json
from pathlib import Path

import numpy as np

from .rollout import eq_curve
from .guard import atomic_write_json
from .sim import mag_codes
from h2hlib import kernels as K  # noqa: E402


def rollout_val_score(model, va, rcfg, seed):
    scores, detail = [], {}
    for e, (fr, T, kind) in enumerate(va):
        if kind != 'eq' or fr.shape[1] == 0:
            continue
        l = fr.shape[-1]; Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7))
        m = mag_codes(fr.long().flatten(0, 1)).view(fr.shape[0], fr.shape[1]).numpy().astype(np.float64)   # [nf, B]
        m2v = np.array([(m[:, np.isclose(Tn, t)] ** 2).mean() for t in grid]); m4v = np.array([(m[:, np.isclose(Tn, t)] ** 4).mean() for t in grid])
        U4v = 1 - m4v / (3 * m2v ** 2)
        c = eq_curve('emu', model, 2 * l, grid, rcfg['chains'], rcfg['burn'], rcfg['nrec'], f'selroll|{seed}|{e}', label='selroll')
        m2r, m4r = c['m2'].mean(1), c['m4'].mean(1); U4r = 1 - m4r / (3 * m2r ** 2)
        eu = float(np.sqrt(np.mean((U4r - U4v) ** 2))); em = float(np.mean(np.abs(m2r / m2v - 1)))
        scores.append(eu + em); detail[f'entry{e}_L{2 * l}'] = dict(E_U4=eu, E_m2=em)
    return dict(score=float(np.mean(scores)), detail=detail)


def select_and_train(factory, data, sel, seed, quench_fraction=.25, cache=None, only=None):
    if sel.get('criterion') != 'rollout_val':
        raise ValueError('the Potts replication registers criterion rollout_val only')
    tr, va, man = K.chain_split(data, sel.get('val_frac', .25), sel.get('split_seed', 20261020)); ee = sel.get('eval_every')
    if only is not None:
        _, rec = K.train_candidate(factory, tr, va, only[0], only[1], seed, quench_fraction, ee, cache); return None, rec
    cands, models, roll = [], {}, {}
    for lr in sel['lr']:
        for iters in sel['iters']:
            m, rec = K.train_candidate(factory, tr, va, lr, iters, seed, quench_fraction, ee, cache); cands.append(rec); models[(lr, iters)] = m
    rc = sel['rollout']

    def score(c):
        if c['name'] not in roll:
            rf = None if cache is None else Path(cache) / (c['name'] + f".roll_{rc['chains']}_{rc['burn']}_{rc['nrec']}.json")
            if rf is not None and rf.exists():
                roll[c['name']] = json.loads(rf.read_text())
            else:
                roll[c['name']] = rollout_val_score(models[(c['lr'], c['iters'])], va, rc, seed)
                if rf is not None:   # atomic (N4-05): a truncated score file can never be read back as a cached score
                    atomic_write_json(rf, roll[c['name']])
        return roll[c['name']]['score']

    def choose(cs):
        for c in cs:
            c.setdefault('name', K._cand_name(c['lr'], c['iters']))
        order = sorted(cs, key=lambda c: (score(c), c['iters'], c['lr'], c['name']))
        return order[0]
    init = choose(cands); edges = K._edges(sel['lr'], sel['iters'], init['lr'], init['iters']); expansion = []
    if edges and sel.get('expand_on_edge', True):
        new = set()
        if 'lr_max' in edges: new.add((init['lr'] * 4, init['iters']))
        if 'lr_min' in edges: new.add((init['lr'] / 4, init['iters']))
        if 'iters_max' in edges: new.add((init['lr'], init['iters'] * 2))
        for lr, iters in sorted(new):
            m, rec = K.train_candidate(factory, tr, va, lr, iters, seed, quench_fraction, ee, cache); rec['expansion'] = True
            cands.append(rec); models[(lr, iters)] = m; expansion.append([lr, iters])
    bc = choose(cands)
    chain_nll = {c['name']: np.asarray(c['val_nll_per_chain'], float) for c in cands}
    best_nll, table = K.paired_nll_table(cands, chain_nll)
    final_edges = K._edges(sorted({c['lr'] for c in cands}), sorted({c['iters'] for c in cands}), bc['lr'], bc['iters'])
    tied = [c['name'] for c in cands if roll[c['name']]['score'] == roll[bc['name']]['score']]
    return models[(bc['lr'], bc['iters'])], dict(
        candidates=cands, chosen=dict(lr=bc['lr'], iters=bc['iters'], val_nll=bc['val_nll'], name=bc['name']),
        initial_winner=dict(name=init['name'], lr=init['lr'], iters=init['iters'], criterion='rollout_val'),
        min_val_nll_candidate=best_nll, paired_val_nll_vs_min=table, tied=tied, criterion='rollout_val', rollout_val=roll,
        edge_flags_initial=edges, expansion=expansion, edge_flags_final=final_edges,
        rule="min small-L rollout error against the VALIDATION chains' own equilibrium moments (contract data only; no target truth)",
        split=man)
