"""The Goldilocks finite field — the ground everything in a STARK stands on.

WHAT A FINITE FIELD IS (literacy, not just code):
A field is a set of numbers where +, -, *, / all work and behave "normally"
(commutative, associative, distributive, every nonzero element has an inverse). The
reals R are a field. A *finite* field F_p is the integers {0,1,...,p-1} with all
arithmetic done "mod p" (wrap around at p), where p is prime. Because p is prime,
every nonzero element has a multiplicative inverse, so you can divide. STARKs do ALL
their arithmetic here — no floats, no rounding, everything exact and wrap-around.

WHY THIS SPECIFIC PRIME — "Goldilocks":  p = 2^64 - 2^32 + 1
Two properties make it the field of choice for modern STARKs:
  1. It fits in a 64-bit word and has a FAST reduction: multiplying two field
     elements gives a 128-bit number, and reducing it mod p uses only shifts/adds
     (no expensive division) because of the special 2^64 / 2^32 structure.
  2. It is "2-adic": p - 1 = 2^32 * 3 * 5 * ... , i.e. p-1 is divisible by 2^32.
     That means the field contains roots of unity of every order 2^k up to 2^32 —
     which is EXACTLY what the NTT (the fast polynomial transform, next file) needs.
     No 2-adicity → no fast NTT → no practical STARK. This is why the prime matters.
"""

from __future__ import annotations

P = (1 << 64) - (1 << 32) + 1  # 2^64 - 2^32 + 1, the Goldilocks prime
# A generator of the full multiplicative group F_p^* (order p-1). Standard choice.
GENERATOR = 7


class Fp:
    """An element of the Goldilocks field. Immutable, hashable, prints as its int."""

    __slots__ = ("v",)

    def __init__(self, v):
        # idempotent: accept a raw int OR an existing Fp (constructors get re-wrapped
        # all over the NTT), so Fp(Fp(x)) == Fp(x) rather than crashing.
        self.v = (v.v if isinstance(v, Fp) else v) % P

    # --- the four field operations, all mod P ---
    def __add__(self, o): return Fp(self.v + _val(o))
    def __radd__(self, o): return Fp(_val(o) + self.v)
    def __sub__(self, o): return Fp(self.v - _val(o))
    def __rsub__(self, o): return Fp(_val(o) - self.v)
    def __mul__(self, o): return Fp(self.v * _val(o))
    def __rmul__(self, o): return Fp(_val(o) * self.v)
    def __neg__(self): return Fp(-self.v)

    def __truediv__(self, o):  # division = multiply by inverse
        return self * Fp(_val(o)).inv()

    def pow(self, e: int) -> "Fp":
        """Fast exponentiation by squaring — O(log e) multiplications."""
        if e < 0:
            return self.inv().pow(-e)
        result, base = Fp(1), Fp(self.v)
        while e:
            if e & 1:
                result = result * base
            base = base * base
            e >>= 1
        return result

    def inv(self) -> "Fp":
        """Multiplicative inverse via Fermat's little theorem: a^(p-2) = a^-1 mod p.
        (Fermat: a^(p-1) = 1 for a != 0, so a^(p-2) is a's inverse.)"""
        if self.v == 0:
            raise ZeroDivisionError("0 has no inverse in a field")
        return self.pow(P - 2)

    # --- equality / hashing / display ---
    def __eq__(self, o): return isinstance(o, (Fp, int)) and self.v == _val(o)
    def __hash__(self): return hash(self.v)
    def __repr__(self): return f"Fp({self.v})"
    def __int__(self): return self.v


def _val(o) -> int:
    return o.v if isinstance(o, Fp) else int(o) % P


def zero() -> Fp: return Fp(0)
def one() -> Fp: return Fp(1)


def batch_inverse(values: list) -> list:
    """Invert a whole list with ONE field inversion (Montgomery's trick): running products
    forward, one inverse, then unwind backward. Turns m inversions into 1 inv + O(m) muls —
    the STARK prover inverts thousands of public denominators, so this is a big speedup.
    All inputs must be nonzero."""
    n = len(values)
    if n == 0:
        return []
    prefix, acc = [], Fp(1)
    for v in values:
        prefix.append(acc)          # product of everything before index i
        acc = acc * v
    inv = acc.inv()                 # 1 / (product of all)
    out = [Fp(0)] * n
    for i in range(n - 1, -1, -1):
        out[i] = prefix[i] * inv    # = 1 / values[i]
        inv = inv * values[i]
    return out


# --- roots of unity: the bridge to the NTT (next file) -------------------------
# A "primitive n-th root of unity" w satisfies w^n = 1 but w^k != 1 for 0 < k < n.
# They only exist for n | (p-1). Goldilocks guarantees them for every n = 2^k up to
# 2^32. Evaluating a polynomial on the powers {1, w, w^2, ...} is what the NTT does
# fast — this function hands the NTT its evaluation grid.

TWO_ADICITY = 32  # p - 1 is divisible by 2^32


def primitive_root_of_unity(n: int) -> Fp:
    """Return a primitive n-th root of unity, where n MUST be a power of two <= 2^32.

    Construction: g = GENERATOR generates the whole group of order p-1. Then
    g^((p-1)/n) has order exactly n, i.e. it's a primitive n-th root of unity.
    """
    if n & (n - 1) != 0 or n <= 0:
        raise ValueError(f"n must be a power of two, got {n}")
    if n > (1 << TWO_ADICITY):
        raise ValueError(f"n={n} exceeds this field's 2-adicity 2^{TWO_ADICITY}")
    return Fp(GENERATOR).pow((P - 1) // n)
