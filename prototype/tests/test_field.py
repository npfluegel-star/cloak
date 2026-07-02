"""Scoreboard for A1a: the Goldilocks field obeys the field axioms + roots of unity.

A finite field is only useful if it actually behaves like one — these tests are the
binary check that our arithmetic is correct before anything is built on top of it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import P, Fp, primitive_root_of_unity


def test_prime_is_goldilocks():
    assert P == 2**64 - 2**32 + 1


def test_add_mul_wrap_mod_p():
    assert Fp(P - 1) + Fp(1) == Fp(0)          # wraps at p
    assert Fp(P - 1) * Fp(2) == Fp(P - 2)      # (p-1)*2 = 2p-2 = p-2 mod p


def test_field_axioms_random():
    # associativity, distributivity on a spread of values
    for a, b, c in [(3, 5, 7), (123456789, 987654321, 2**40), (P - 2, P - 3, 999)]:
        A, B, C = Fp(a), Fp(b), Fp(c)
        assert (A + B) + C == A + (B + C)
        assert (A * B) * C == A * (B * C)
        assert A * (B + C) == A * B + A * C


def test_inverse_and_division():
    for x in [1, 2, 3, 42, 123456789, P - 1]:
        X = Fp(x)
        assert X * X.inv() == Fp(1)            # a * a^-1 = 1
        assert (X / X) == Fp(1)


def test_fermat_little_theorem():
    # a^(p-1) = 1 for every nonzero a — the fact that makes inv() work
    for x in [2, 7, 999999, P - 5]:
        assert Fp(x).pow(P - 1) == Fp(1)


def test_zero_has_no_inverse():
    try:
        Fp(0).inv()
        assert False, "expected ZeroDivisionError"
    except ZeroDivisionError:
        pass


def test_primitive_roots_of_unity():
    # w is a primitive n-th root: w^n = 1 but w^(n/2) != 1 (it must be -1 = P-1)
    for n in [2, 4, 8, 1024, 1 << 20]:
        w = primitive_root_of_unity(n)
        assert w.pow(n) == Fp(1)               # order divides n
        assert w.pow(n // 2) == Fp(P - 1)      # and is exactly n, not smaller
