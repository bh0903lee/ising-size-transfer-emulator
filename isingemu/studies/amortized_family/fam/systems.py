"""System family, splits and trajectory identities.

Family (kind = 'ising'): Jx = 1 fixed (sets the energy unit), anisotropy Jy in (0, 1], diagonal J2 >= 0
(ferromagnetic, so every member is in the 2D Ising universality class with a different Tc and different
non-universal amplitudes). Potts systems are a separate family (kind = 'potts') and never mixed with Ising.

Splits (defaults below; a config may override the lists):
  train   4 box corners + a true Latin hypercube (one point per stratum in each coordinate) in the training box
          Jy in JY_TRAIN = [0.5, 1.25], J2 in J2_TRAIN = [0, 0.6]; among N_LHS_CANDIDATES random LHS designs that keep
          every point >= MIN_SEP (normalised units) from every holdout, the maximin one (largest minimum pairwise
          distance) is chosen. Jy > 1 is allowed (Jx = 1 stays the unit), so the project systems J015 / J025 / J050
          (Jy = 1) are strictly inside the box, not on its boundary.
  interp  in-family interpolation holdout inside the box
  extrap  out-of-family extrapolation holdout: J2 above the training range (J075, J100) and/or Jy below it

Trajectory identity. Every simulated block is identified by the tuple
  (system name, role, L, block tag)
and its random stream is make_gen('family', *that tuple). Roles:
  fit      training-system trajectories for the emulator NLL            (train systems only)
  fitval   independent training-system chains for validation NLL       (train systems only)
  ctx      small trajectories fed to the encoder (L <= CTX_MAX_L)      (all systems; for holdouts this is the only
                                                                        coarse dynamics input)
  tcscan   small micro scan used to place temperature grids (L <= 16)   (all systems)
  fsssmall small micro moment summaries for GP-FSS (L <= 24)            (holdouts)
  truth    same-size microscopic reference at the evaluation sizes     (holdouts; evaluation only)
  roll     emulator rollout stream                                     (holdouts; evaluation only)
Distinct tuples give distinct, reproducible streams; check_manifest() verifies uniqueness and role/split rules.
"""
from dataclasses import dataclass, asdict

import numpy as np

JY_TRAIN = (0.5, 1.25)
N_LHS_CANDIDATES = 40000
J2_TRAIN = (0.0, 0.6)
MIN_SEP = 0.2  # minimum distance (in normalised (Jy, J2) units, see code_true) between train and holdout systems
CTX_MAX_L = 24
SMALL_MAX_L = 24
ROLES = ('fit', 'fitval', 'ctx', 'tcscan', 'fsssmall', 'truth', 'roll')
TRAIN_ONLY_ROLES = ('fit', 'fitval')
EVAL_ONLY_ROLES = ('truth', 'roll')


@dataclass(frozen=True)
class System:
    name: str
    split: str  # 'train' | 'interp' | 'extrap'
    kind: str = 'ising'
    Jx: float = 1.0
    Jy: float = 1.0
    J2: float = 0.0

    def as_dict(self):
        return asdict(self)


def code_true(sysm):
    """Oracle system code: couplings normalised to the training box, [-1, 1]^2 inside it."""
    cy = (sysm.Jy - .5 * sum(JY_TRAIN)) / (.5 * (JY_TRAIN[1] - JY_TRAIN[0]))
    c2 = (sysm.J2 - .5 * sum(J2_TRAIN)) / (.5 * (J2_TRAIN[1] - J2_TRAIN[0]))
    return np.array([cy, c2], np.float32)


def _name(Jy, J2):
    if abs(Jy - 1) < 1e-9:
        return f'J{int(round(J2 * 100)):03d}'
    return f'Y{int(round(Jy * 100)):03d}J{int(round(J2 * 100)):03d}'


DEFAULT_INTERP = [(1.0, .15), (1.0, .25), (1.0, .50), (.70, .35), (.60, .10), (.85, .45), (1.15, .30)]
DEFAULT_EXTRAP = [(1.0, .75), (1.0, 1.0), (.35, .20), (.40, .80)]


def lhs(n, rs):
    """True Latin hypercube in [0, 1]^2: exactly one point in each of the n strata of each coordinate."""
    return np.stack([(rs.permutation(n) + rs.rand(n)) / n for _ in range(2)], 1)


def _box(u):
    return (JY_TRAIN[0] + u[:, 0] * (JY_TRAIN[1] - JY_TRAIN[0]), J2_TRAIN[0] + u[:, 1] * (J2_TRAIN[1] - J2_TRAIN[0]))


def _codes(Jy, J2):
    return np.array([code_true(System('x', 'train', Jy=float(a), J2=float(b))) for a, b in zip(Jy, J2)])


def family_design(n_train=24, interp=None, extrap=None, seed=20261014, return_meta=False):
    """Deterministic design: 4 corners + maximin true LHS of n_train - 4 points, all >= MIN_SEP from every holdout
    (coordinates rounded to 1e-3 after selection; the LHS strata property is checked on the unrounded points)."""
    interp = DEFAULT_INTERP if interp is None else interp
    extrap = DEFAULT_EXTRAP if extrap is None else extrap
    hold = [System(_name(a, b), 'interp', Jy=a, J2=b) for a, b in interp] + \
           [System(_name(a, b), 'extrap', Jy=a, J2=b) for a, b in extrap]
    hcode = np.array([code_true(s) for s in hold])
    corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    cc = _codes(*_box(corners))
    if np.min(np.linalg.norm(hcode[:, None] - cc[None], axis=2)) < MIN_SEP:
        raise RuntimeError('a holdout is too close to a box corner')
    rs = np.random.RandomState(seed)
    n = n_train - 4
    best, best_d, n_ok = None, -1., 0
    for _ in range(N_LHS_CANDIDATES):
        u = lhs(n, rs)
        c = _codes(*_box(u))
        if np.min(np.linalg.norm(hcode[:, None] - c[None], axis=2)) < MIN_SEP:
            continue
        n_ok += 1
        allc = np.r_[cc, c]
        d = np.linalg.norm(allc[:, None] - allc[None], axis=2)
        dmin = d[np.triu_indices(len(allc), 1)].min()
        if dmin > best_d:
            best, best_d = u, dmin
    if best is None:
        raise RuntimeError('no LHS candidate satisfies the holdout separation')
    Jy, J2 = _box(np.r_[corners, best])
    train = [System(_name(round(a, 3), round(b, 3)), 'train', Jy=round(float(a), 3), J2=round(float(b), 3))
             for a, b in zip(Jy, J2)]
    systems = train + hold
    names = [s.name for s in systems]
    if len(set(names)) != len(names):
        raise RuntimeError('system name collision')
    tc = np.array([code_true(s) for s in train])
    nb = {}
    for h in hold:
        d = tc - code_true(h)
        r = np.linalg.norm(d, axis=1)
        quad = {(bool(x >= 0), bool(y >= 0)) for (x, y), rr in zip(d, r) if rr <= 0.6}
        nb[h.name] = dict(split=h.split, nearest_train=float(r.min()), quadrants_with_train_within_0p6=len(quad))
    meta = dict(lhs_unit=best.tolist(), lhs_candidates=N_LHS_CANDIDATES, lhs_feasible=n_ok, maximin_distance=float(best_d),
                holdout_neighbourhood=nb,
                note='maximin is limited by the corners + holdout separation geometry, not by the candidate count')
    return (systems, meta) if return_meta else systems


def by_split(systems, split):
    return [s for s in systems if s.split == split]


def block_id(system_name, role, L, tag):
    if role not in ROLES:
        raise ValueError(role)
    return ('family', system_name, role, int(L), str(tag))


def check_manifest(manifest, systems):
    """Leakage / identity checks on a data manifest (list of dicts with keys system, role, L, id).
    Raises AssertionError on violation; returns a summary dict."""
    split = {s.name: s.split for s in systems}
    ids = [tuple(m['id']) for m in manifest]
    assert len(ids) == len(set(ids)), 'duplicate trajectory block id (shared random stream)'
    for m in manifest:
        sp = split[m['system']]
        assert tuple(m['id'])[1:3] == (m['system'], m['role']), 'block id does not match its system/role'
        if m['role'] in TRAIN_ONLY_ROLES:
            assert sp == 'train', f"{m['role']} data from non-training system {m['system']}"
        if m['role'] == 'ctx':
            assert m['L'] <= CTX_MAX_L, 'context trajectory larger than CTX_MAX_L'
        if m['role'] in ('tcscan', 'fsssmall'):
            assert m['L'] <= SMALL_MAX_L, 'small-size block larger than SMALL_MAX_L'
        if m['role'] in EVAL_ONLY_ROLES:
            assert sp != 'train', 'evaluation role on a training system'
    tr = {s.name for s in systems if s.split == 'train'}
    ho = {s.name for s in systems if s.split != 'train'}
    assert not tr & ho
    return dict(n_blocks=len(manifest), train_systems=len(tr), holdout_systems=len(ho))
