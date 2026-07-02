"""A5 — a verifiable DOT PRODUCT: the atomic operation of every neural-network layer.

A linear layer y = W x is just a batch of dot products; a matmul is a grid of them. So the
irreducible thing to prove is  z = sum_k a_k * b_k. Prove that, and you can prove a linear
layer (one per output) and a matmul (one per output cell). This is also exactly the operation
Track C's summit targets — a *verifiable confidential* linear layer — so A5 builds the plaintext
version of the thing we later do on encrypted data.

The trace runs the accumulation one step per row (columns a, b, acc):
    acc[0] = 0                         (leading zero row, so the start is a public boundary)
    acc[t+1] = acc[t] + a[t+1]*b[t+1]  (a degree-2 transition)
    z = acc[n-1]                       (public output boundary)

a and b are the (hidden) input vectors; only z is public. Multiply-accumulate as a STARK.
"""

from __future__ import annotations

from .field import Fp
from .air import AIR, prove_air, verify_air


def dot_product_air(z, length, n_blind=2) -> AIR:
    """Statement: 'I know vectors a, b of length `length` with sum_k a_k b_k = z.'"""
    n = length + 1                        # +1 leading zero row (must be a power of two)

    def transition(cur, nxt, x):
        # acc advances by the product of the incoming row's a and b
        return [nxt[2] - (cur[2] + nxt[0] * nxt[1])]

    boundaries = [(2, 0, 0), (2, n - 1, int(Fp(z)))]
    return AIR(3, n, transition, boundaries, constraint_degree=2, n_blind=n_blind)


def dot_columns(a, b):
    """Build the (a, b, acc) trace columns for vectors a, b (with the leading zero row)."""
    A = [Fp(0)] + [Fp(v) for v in a]
    B = [Fp(0)] + [Fp(v) for v in b]
    acc = [Fp(0)]
    for k in range(1, len(A)):
        acc.append(acc[-1] + A[k] * B[k])
    return [A, B, acc]


def dot(a, b) -> Fp:
    return sum((Fp(x) * Fp(y) for x, y in zip(a, b)), Fp(0))


def prove_linear_layer(W, x, seed=None):
    """Prove y = W x, one dot-product proof per output row. Returns (y, [proofs], [airs])."""
    y, proofs, airs = [], [], []
    for i, row in enumerate(W):
        zi = dot(row, x)
        air = dot_product_air(int(zi), len(x))
        proofs.append(prove_air(air, dot_columns(row, x), seed=None if seed is None else seed + i))
        airs.append(air)
        y.append(zi)
    return y, proofs, airs


def verify_linear_layer(proofs, airs) -> bool:
    return all(verify_air(air, pf) for air, pf in zip(airs, proofs))
