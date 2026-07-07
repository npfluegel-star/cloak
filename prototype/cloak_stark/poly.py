"""Polynomials over the Goldilocks field — the LANGUAGE a STARK speaks.

The whole trick of a STARK is: take a computation, encode its execution as a
polynomial, and then prove facts about that polynomial. So polynomials are the objects
we manipulate constantly. This file gives them coefficient form, fast multiplication
(via the NTT), evaluation, interpolation, and the "low-degree extension" (evaluate a
small polynomial on a much larger grid) that FRI will need next.
"""

from __future__ import annotations

from .field import Fp, primitive_root_of_unity
from .ntt import intt, ntt


class Poly:
    def __init__(self, coeffs: list):
        # store as Fp, trim trailing zeros so degree is well-defined
        c = [Fp(x) for x in coeffs] or [Fp(0)]
        while len(c) > 1 and c[-1] == Fp(0):
            c.pop()
        self.coeffs = c

    def degree(self) -> int:
        return -1 if self.coeffs == [Fp(0)] else len(self.coeffs) - 1

    def eval(self, x) -> Fp:
        """Evaluate f(x) via Horner's rule (fold from the top coefficient down)."""
        x = Fp(x)
        acc = Fp(0)
        for c in reversed(self.coeffs):
            acc = acc * x + c
        return acc

    def __add__(self, o: "Poly") -> "Poly":
        n = max(len(self.coeffs), len(o.coeffs))
        a = self.coeffs + [Fp(0)] * (n - len(self.coeffs))
        b = o.coeffs + [Fp(0)] * (n - len(o.coeffs))
        return Poly([a[i] + b[i] for i in range(n)])

    def __sub__(self, o: "Poly") -> "Poly":
        n = max(len(self.coeffs), len(o.coeffs))
        a = self.coeffs + [Fp(0)] * (n - len(self.coeffs))
        b = o.coeffs + [Fp(0)] * (n - len(o.coeffs))
        return Poly([a[i] - b[i] for i in range(n)])

    def __mul__(self, o: "Poly") -> "Poly":
        """Multiply via the NTT: convert both to values on a big-enough root-of-unity
        grid, multiply pointwise (cheap!), convert back. O(n log n) instead of O(n^2)."""
        d = self.degree() + o.degree()
        if d < 0:
            return Poly([0])
        size = 1
        while size < d + 1:
            size <<= 1
        fa, fb = ntt(self.coeffs, size), ntt(o.coeffs, size)
        prod = [fa[i] * fb[i] for i in range(size)]
        return Poly(intt(prod))

    def __eq__(self, o) -> bool:
        return isinstance(o, Poly) and self.coeffs == o.coeffs

    def __repr__(self) -> str:
        return "Poly(" + " + ".join(f"{int(c)}x^{i}" for i, c in enumerate(self.coeffs)) + ")"

    # --- the operation FRI needs: low-degree extension -------------------------
    def evaluate_on_domain(self, domain: list) -> list:
        """Evaluate this polynomial at every point of `domain` (a list of field
        elements). Naive Horner per point — fine for small domains."""
        return [self.eval(x) for x in domain]

    def evaluate_on_coset(self, m: int, shift) -> list:
        """Evaluate on the size-m coset {shift*w^k : k<m} in O(m log m) via the NTT.

        f(shift*w^k) = sum_i (c_i * shift^i) * w^(ik), so scaling the coefficients by shift^i
        and running an NTT gives the coset evaluations directly — the fast low-degree
        extension. Matches evaluate_on_domain(coset_domain(m, shift)) exactly, but O(m log m)
        instead of O(m * degree)."""
        shift = Fp(shift)
        scaled, p = [], Fp(1)
        for c in self.coeffs:
            scaled.append(c * p)
            p = p * shift
        return ntt(scaled, m)


def interpolate(values: list) -> "Poly":
    """Recover the polynomial (coefficients) from its values on the roots of unity
    of size n = len(values). This is exactly the inverse NTT."""
    n = len(values)
    if n & (n - 1) != 0:
        raise ValueError("interpolate expects a power-of-two number of values (on the NTT grid)")
    return Poly(intt(values))


def coset_domain(n: int, shift: Fp) -> list:
    """The 'coset' {shift, shift*w, shift*w^2, ...} of size n — a shifted copy of the
    root-of-unity grid. STARKs evaluate on a coset so the evaluation domain never
    overlaps the points where constraints are enforced (avoids division-by-zero)."""
    w = primitive_root_of_unity(n)
    dom, cur = [], Fp(shift)
    for _ in range(n):
        dom.append(cur)
        cur = cur * w
    return dom
