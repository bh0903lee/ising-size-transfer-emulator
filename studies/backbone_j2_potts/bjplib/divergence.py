"""Pre-specified divergence rule (PLAN.md section 7.2; internal audit M3). NUMERICAL file (hashed into identities).

A candidate (unit, noise level, lr, iters) whose training loss / validation NLL / rollout_val score is non-finite is
first treated as a possible card fault: its files are set aside and the job is retried on another card (exit 77).
When the non-finite result is REPRODUCED on a second distinct card, it is a genuine divergence of that candidate:
  * the candidate stays in the selection cache with val_nll = +inf (and per-chain values +inf) and rollout_val
    score = +inf (cached score file), so the FROZEN selection rule ranks it last and never chooses it while any finite
    candidate exists; the record carries diverged = true and the cards;
  * the job completes with exit 78 (queue: done, diverged; no card strike);
  * the unit continues. A unit fails only if EVERY candidate of EVERY noise level diverged: then <unit>_TRAINING_FAILED
    is recorded ("training failure within the budget"), the unit has no predictions and stays in the denominator as
    'not available'.
Registry: <out>/diverged/<unit>/noise<p>/<candidate>.json = list of {card, values, utc}.
"""
import json
import math
import os
import time
from pathlib import Path

REPRODUCE_CARDS = 2
INF = float('inf')


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def registry(out, unit, noise, cand):
    return Path(out) / 'diverged' / unit / f'noise{float(noise):g}' / f'{cand}.json'


def register(out, unit, noise, cand, values):
    """Record a non-finite result of this candidate on the current card (BJP_CARD); returns the distinct cards so far."""
    p = registry(out, unit, noise, cand); p.parent.mkdir(parents=True, exist_ok=True)
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        rec = []
    rec.append(dict(card=os.environ.get('BJP_CARD') or 'unknown-card', values=values, utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())))
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(rec, indent=1)); os.replace(tmp, p)
    return sorted({r['card'] for r in rec})


def reproduced(cards):
    return len(set(cards)) >= REPRODUCE_CARDS


def roll_file(nd, cand, sel):
    r = sel['rollout']; return Path(nd) / f"{cand}.roll_{r['chains']}_{r['burn']}_{r['nrec']}.json"


def mark(nd, cand, sel, cards):
    """Rewrite the cached candidate record (+inf) and its cached rollout_val score (+inf); the state file is kept."""
    js = Path(nd) / f'{cand}.json'; rec = json.loads(js.read_text())
    n = len(rec.get('val_nll_per_chain') or [])
    rec.update(val_nll=INF, val_nll_per_chain=[INF] * n, diverged=True, diverged_cards=list(cards),
               diverged_rule='non-finite on 2 distinct cards: genuine divergence, scored +inf (PLAN.md 7.2)')
    js.write_text(json.dumps(rec, indent=1))
    roll_file(nd, cand, sel).write_text(json.dumps(dict(score=INF, detail={}, diverged=True), indent=1))


def is_marked(rec):
    return bool(rec.get('diverged'))
