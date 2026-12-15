"""Rollout adapters (Audit R3-03, 2026-10-19): identity dict -> exact arguments of the resumable engines -> saved
arrays. NUMERICAL file, hashed into mlb.ROLL_CODE. Every argument (L, temperatures, chains, burn, record length /
times, RNG label and tag, protocol) is read FROM THE IDENTITY, and the RNG label recorded in the identity is checked
against the one the engine uses, so an output can only carry the identity of the computation that produced it."""
import numpy as np

from .resumable import eq_curve_resumable, quench_curve_resumable, run_protocol_resumable


def _rng(ident, want):
    if list(ident['rng']) != list(want):
        raise RuntimeError(f"identity RNG label {ident['rng']} != engine label {want}")


def i5_eq(kern, ident, ck):
    L, m = int(ident['L']), ident['method']; _rng(ident, ['roll', m, L])
    c, st = eq_curve_resumable(kern, L, ident['Ts'], int(ident['chains']), int(ident['burn']), int(ident['nrec']), m, ck=ck, label='roll')
    return dict(Ts=np.asarray(ident['Ts'], dtype=float), **c), st


def i5_quench(kern, ident, ck):
    L, m = int(ident['L']), ident['method']; _rng(ident, ['quench', m, L])
    return quench_curve_resumable(kern, L, float(ident['Tq']), int(ident['chains']), list(ident['t']), m, ck=ck, label='quench')


def i9_protocol(proto, kern, ident, ck):
    L, m, p = int(ident['L']), ident['method'], ident['protocol']; _rng(ident, ['protocol', m, p['name'], L])
    return run_protocol_resumable(proto, kern, L, p, int(ident['chains']), int(ident['burn']), m, ck=ck)
