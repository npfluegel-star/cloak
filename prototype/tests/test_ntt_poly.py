"""Scoreboard for A1b: the NTT and polynomial arithmetic are correct.

Key correctness properties:
  - NTT then INTT is the identity (round-trip).
  - NTT really is "evaluate at the roots of unity" (matches naive Horner eval).
  - Polynomial multiply via NTT matches schoolbook multiply.
These are what let us trust the fast transform before FRI is built on it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp, primitive_root_of_unity
from cloak_stark.ntt import intt, ntt
from cloak_stark.poly import Poly, interpolate


def test_ntt_intt_roundtrip():
    coeffs = [Fp(i * 7 + 1) for i in range(8)]
    assert intt(ntt(coeffs)) == coeffs


def test_ntt_equals_evaluation_on_roots_of_unity():
    # the NTT output at index k must equal f(w^k) computed the slow, honest way
    coeffs = [3, 1, 4, 1, 5, 9, 2, 6]
    f = Poly(coeffs)
    n = 8
    w = primitive_root_of_unity(n)
    fast = ntt([Fp(c) for c in coeffs], n)
    for k in range(n):
        assert fast[k] == f.eval(w.pow(k))


def test_poly_mul_matches_schoolbook():
    a, b = Poly([1, 2, 3]), Poly([4, 0, 5, 6])  # (1+2x+3x^2)(4+5x^2+6x^3)

    def schoolbook(p, q):
        out = [Fp(0)] * (len(p.coeffs) + len(q.coeffs) - 1)
        for i, ci in enumerate(p.coeffs):
            for j, cj in enumerate(q.coeffs):
                out[i + j] = out[i + j] + ci * cj
        return Poly(out)

    assert a * b == schoolbook(a, b)


def test_interpolate_inverts_evaluation():
    f = Poly([9, 8, 7, 6])            # degree 3
    n = 4
    w = primitive_root_of_unity(n)
    values = [f.eval(w.pow(k)) for k in range(n)]
    assert interpolate(values) == f   # values on the grid -> back to the polynomial


def test_eval_horner_basic():
    f = Poly([2, 0, 3])               # 2 + 3x^2
    assert f.eval(0) == Fp(2)
    assert f.eval(2) == Fp(2 + 3 * 4)
