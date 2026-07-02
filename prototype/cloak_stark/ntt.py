"""The Number-Theoretic Transform (NTT) — the engine that makes STARKs fast.

WHY THIS EXISTS (literacy):
A polynomial can be described two ways:
  - by its COEFFICIENTS:  f(x) = c0 + c1*x + c2*x^2 + ...
  - by its VALUES:        the numbers f(a0), f(a1), f(a2), ... at some points a_i.
Both describe the same polynomial. Converting coefficients -> values is "evaluation";
values -> coefficients is "interpolation". Done naively, evaluating a degree-n poly at
n points costs O(n^2).

The NTT is the finite-field version of the FFT: if you evaluate at the special points
{1, w, w^2, ..., w^(n-1)} (the n-th roots of unity from the field file), you can do it
in O(n log n) instead of O(n^2). That speedup is the ONLY reason proving large
computations is feasible. The NTT is literally the FFT with roots of unity from F_p
instead of complex numbers — same butterfly algorithm, exact arithmetic.

WHY STARKs LEAN ON IT:
STARKs constantly (a) multiply polynomials and (b) evaluate one polynomial on a big
grid of points. Both become cheap once you can hop between coefficient- and value-form
quickly. The NTT is that hop.
"""

from __future__ import annotations

from .field import Fp, primitive_root_of_unity


def _bit_reverse(a: list[Fp]) -> None:
    """In-place bit-reversal permutation (the standard iterative-FFT reordering)."""
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def _transform(a: list[Fp], root: Fp) -> list[Fp]:
    """Iterative radix-2 Cooley-Tukey butterfly. `root` is a primitive n-th root of
    unity for the forward transform, or its inverse for the inverse transform."""
    a = list(a)
    n = len(a)
    _bit_reverse(a)
    length = 2
    while length <= n:
        # w_len = primitive (length)-th root, derived from the n-th root
        w_len = root.pow(n // length)
        for start in range(0, n, length):
            w = Fp(1)
            half = length // 2
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w = w * w_len
        length <<= 1
    return a


def _pad_pow2(coeffs: list[Fp], n: int | None) -> list[Fp]:
    if n is None:
        n = 1
        while n < len(coeffs):
            n <<= 1
    if n & (n - 1) != 0:
        raise ValueError("NTT size must be a power of two")
    out = [Fp(c) for c in coeffs] + [Fp(0)] * (n - len(coeffs))
    return out


def ntt(coeffs: list[Fp], n: int | None = None) -> list[Fp]:
    """Coefficients -> evaluations on {1, w, ..., w^(n-1)} where w is a primitive
    n-th root of unity. n defaults to the next power of two >= len(coeffs)."""
    a = _pad_pow2(coeffs, n)
    w = primitive_root_of_unity(len(a))
    return _transform(a, w)


def intt(evals: list[Fp]) -> list[Fp]:
    """Evaluations -> coefficients. Inverse NTT: same butterfly with the inverse root,
    then divide every entry by n (the transform's scaling factor)."""
    n = len(evals)
    if n & (n - 1) != 0:
        raise ValueError("INTT size must be a power of two")
    w_inv = primitive_root_of_unity(n).inv()
    out = _transform([Fp(e) for e in evals], w_inv)
    n_inv = Fp(n).inv()
    return [x * n_inv for x in out]
