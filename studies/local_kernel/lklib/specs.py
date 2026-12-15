"""Capacity ladder of N16 (PLAN.md section 3). Feature = (product of atoms, temperature-polynomial degree).
Atoms and normalisations: lklib/kernel.py docstring. Shells s = r^2 in {1, 2, 4, 5, 8} cover the 5 x 5 window.

Nesting (checked per stage and per parity by tests_lk.py test 16, on the regressors t^d psi_f):
    span(B0) c span(B1) c span(B2) c span(B3) c span(B3p)          (ar = 4)
    span(B4) c span(B4c) c span(B3)                                 (B4: ar = 1; B4c, B3: ar = 4)
B4  = the previous-frame features of B3, ONE coefficient set for all sites (factorized output, ar = 1).
B4c = the previous-frame features of B3 with per-colour coefficients (ar = 4 stage structure) and NO new-frame feature:
      the output is still factorized given the previous frame. B3 vs B4c differ ONLY in the same-time new-frame
      features; B4c vs B4 differ ONLY in the per-colour coefficients (Audit r1, interpretation note)."""
from .kernel import OFFSETS

SH = (1, 2, 4, 5, 8)

# B1: site (complete basis of functions of c: 1, c, c^2, c^3, c^4), linear shell means of the previous frame and of the
# already-sampled new values, and the B0/M3c4 quadratic terms; linear in t. Contains B0 (M3c4) exactly (stage-shared
# coefficients and the restricted class vectors of M3c4 are special cases; test_b0_special_case).
B1 = ([('1', 1), ('c', 1), ('c^2', 1), ('c^3', 1), ('c^4', 1)]
      + [(f'm{s}', 1) for s in SH]
      + [('m1^2', 1), ('m2^2', 1), ('c*m1', 1)]
      + [(f'vb{s}', 1) for s in (1, 2, 5)])

# B2: + fluctuation (shell means of y^2), site x shell and shell x shell products, cubic multibody terms, and nonlinear
# already-sampled-neighbour terms; quadratic in t.
B2_EXTRA = ([(f'q{s}', 2) for s in SH]
            + [(f'c*m{s}', 2) for s in (2, 4, 5, 8)]
            + [(f'm{s}^2', 2) for s in (4, 5, 8)]
            + [('m1*m2', 2), ('m1*m4', 2), ('m2*m5', 2)]
            + [('c^2*m1', 2), ('c^2*m2', 2), ('m1^3', 2), ('c*q1', 2), ('m1*q1', 2)]
            + [(f'c*vb{s}', 2) for s in (1, 2, 5)]
            + [(f'vb{s}*m{s}', 2) for s in (1, 2, 5)]
            + [(f'vb{s}^2', 2) for s in (1, 2, 5)]
            + [(f'vq{s}', 2) for s in (1, 2, 5)]
            + [('c^2*vb1', 2), ('vb1*q1', 2)])
B2 = [(f, 2) for f, _ in B1] + B2_EXTRA

# B3: B2 with cubic t for the site / shell / fluctuation core, and the FULL OFFSET BASIS of the 5 x 5 window for the linear
# terms (orientation-aware: every offset of the previous frame and every known offset of the new frame has its own
# coefficient per stage), replacing the linear shell means m_s and vb_s. The offsets carry t up to degree 2, the degree
# m_s and vb_s have in B2, so that t^2 m_s and t^2 vb_s stay inside the span (Audit r1 F02: with offsets linear in t, as in
# r2, B2 was NOT contained in B3). Raising the offset degree was chosen over keeping the shell terms next to the offsets
# because the latter makes t^0 and t^1 shell columns exact linear combinations of offset columns (a rank-deficient design:
# flat directions at lam = 0 and an ill-defined convergence criterion).
OFFSET_DEG = 2
_CORE3 = {'1', 'c', 'c^2', 'c^3', 'c^4'} | {f'q{s}' for s in SH}
B3 = ([(f, 3 if f in _CORE3 else 2) for f, _ in B2 if not (f[0] == 'm' and f[1:].isdigit()) and not (f.startswith('vb') and f[2:].isdigit())]
      + [(f'o[{i},{j}]', OFFSET_DEG) for i, j in OFFSETS]
      + [(f'v[{i},{j}]', OFFSET_DEG) for i, j in OFFSETS])

# B4 / B4c: the previous-frame features of B3 (no new-frame features); B4 with ar = 1, B4c with ar = 4 (module docstring).
B4 = [(f, d) for f, d in B3 if not any(a in f for a in ('vb', 'vq', 'v['))]

# B3p ("B3+", audit r1 S4; declared before any fit): B3 plus
#   * odd cubic terms in the already-sampled new values, and new x site terms;
#   * cross-shell new x old and new x new products;
#   * c*m1^2, c*m1*m2 and the remaining cubic shell terms of the two inner shells;
#   * orientation-dependent pair products: site x NN offset, NN x NN offset pairs (previous frame), new x old at the same
#     inner offset, new x new NN pairs (present only at stages where both offsets are already sampled);
#   * cubic t on the inner offsets (r^2 <= 2) of the previous and of the new frame (B3 and the outer offsets: quadratic t).
# Full rank (internal audit r3 m1): with the pair products, m1^2 = (4 q1 + 2 sum of NN-offset pairs) / 16, c*m1 =
# sum_NN c*o / 4 and vb1^2 = (4 vq1 + 2 sum of known NN new-value pairs) / 16 exactly. B3p therefore gives the pair products
# quadratic t (the degree of m1^2, c*m1, vb1^2 in B3) and DROPS m1^2, c*m1 and vb1^2: their B3 columns stay in the span
# (nesting test) and the B3p design has no exactly dependent columns (rank test, tests_lk.py test 16).
_NN = ((1, 0), (-1, 0), (0, 1), (0, -1)); _DG = ((1, 1), (1, -1), (-1, 1), (-1, -1)); _INNER = _NN + _DG
_o = lambda o: f'o[{o[0]},{o[1]}]'
_v = lambda o: f'v[{o[0]},{o[1]}]'
_INNER_NAMES = {_o(o) for o in _INNER} | {_v(o) for o in _INNER}
B3P_EXTRA = ([('vb1^3', 2), ('vb2^3', 2), ('vb1^2*vb2', 2), ('vb1*vb2^2', 2), ('vb1*vq1', 2), ('c*vb1^2', 2), ('c*vb1*vb2', 2), ('c^2*vb2', 2), ('vb1^2*m1', 2)]
             + [('vb1*m2', 2), ('vb2*m1', 2), ('vb1*m5', 2), ('vb5*m1', 2), ('vb2*m5', 2), ('vb1*m4', 2), ('vb2*m4', 2), ('vb1*vb2', 2), ('vb1*vb5', 2), ('vb2*vb5', 2)]
             + [('c*m1^2', 2), ('c*m1*m2', 2), ('m1^2*m2', 2), ('m1*m2^2', 2), ('c*m2^2', 2), ('m2^3', 2)]
             + [(f'c*{_o(o)}', 2) for o in _NN]
             + [(f'{_o(a)}*{_o(b)}', 2) for i, a in enumerate(_NN) for b in _NN[i + 1:]]
             + [(f'{_v(o)}*{_o(o)}', 1) for o in _INNER]
             + [(f'{_v(a)}*{_v(b)}', 2) for i, a in enumerate(_NN) for b in _NN[i + 1:]])
B3P_DROPPED = ('m1^2', 'c*m1', 'vb1^2')
B3P = [(f, 3 if f in _INNER_NAMES else d) for f, d in B3 if f not in B3P_DROPPED] + B3P_EXTRA

LADDER = {'B1': dict(spec=B1, ar=4), 'B2': dict(spec=B2, ar=4), 'B3': dict(spec=B3, ar=4), 'B3p': dict(spec=B3P, ar=4), 'B4': dict(spec=B4, ar=1),
          'B4c': dict(spec=B4, ar=4)}
NESTED = (('B1', 'B2'), ('B2', 'B3'), ('B3', 'B3p'), ('B4', 'B4c'), ('B4c', 'B3'))   # (lower, upper) pairs that must be nested
