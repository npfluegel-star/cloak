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

from .field import Fp, primitive_root_of_unity
from .poly import interpolate
from .air import AIR, COSET_SHIFT, prove_air, verify_air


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


# --- BATCHED: prove MANY independent dot products in ONE STARK proof --------------
# The upgrade over dot_product_air: instead of one proof per dot product, we lay D of them
# end-to-end in a single trace, separated by a public RESET selector. One FRI proof then
# certifies the whole batch — this is what turns "32 proofs for a layer" into "1 proof".
#
# Trace (columns a, b, acc), block size B = dot_len + 1 per dot product:
#   at each block start (row r with r % B == 0): acc is RESET to 0 (a leading zero row);
#   within a block: acc[t+1] = acc[t] + a[t+1]*b[t+1];
#   the dot product z_d lands at the block's last row.
# `first(x)` is a public 0/1 polynomial marking block starts; the transition reads first(g*x)
# (the next row's flag) to decide reset-vs-accumulate — so the reset is baked into one uniform
# constraint:  acc_next = (1 - first_next) * (acc_cur + a_next*b_next).

def batched_dot_air(zs, dot_len, n_blind=0) -> AIR:
    """One AIR proving D dot products z_d = sum_k a_{d,k} b_{d,k}, each of length `dot_len`."""
    D = len(zs)
    B = dot_len + 1
    n = D * B
    if n & (n - 1) != 0:
        raise ValueError(f"D*(dot_len+1) must be a power of two, got {n}")
    first_poly = interpolate([Fp(1 if r % B == 0 else 0) for r in range(n)])  # public selector

    # The transition needs first(g*x) — the NEXT row's flag — at every coset point x = D[k].
    # Precompute it once on the coset via NTT and index it, instead of a Horner per point.
    sel = {}  # populated after the AIR (hence the coset) is built

    def transition(cur, nxt, x):
        first_next = sel.get(x, Fp(0))       # default only hits the constraint-count probe (x=1)
        return [nxt[2] - (Fp(1) - first_next) * (cur[2] + nxt[0] * nxt[1])]

    boundaries = [(2, 0, 0)]                          # first block starts at acc 0
    boundaries += [(2, d * B + (B - 1), int(Fp(z))) for d, z in enumerate(zs)]  # each output
    air = AIR(3, n, transition, boundaries, constraint_degree=3, n_blind=n_blind)

    first_on_coset = first_poly.evaluate_on_coset(air.m, COSET_SHIFT)
    dstep = air.m // n                               # multiplying by g shifts a coset index by this
    for k in range(air.m):
        sel[air.domain[k]] = first_on_coset[(k + dstep) % air.m]   # first(g * D[k])
    return air


def neuron_square_air(y_out, length, n_blind=2) -> AIR:
    """Verifiable nonlinear neuron: prove y_out = (sum_k a_k b_k)^2 — a dot product followed by a
    SQUARE activation — while hiding the inputs a,b AND the pre-activation z. The square is a
    nonlinear point constraint at the output row (z^2 - y_out), which the plain boundary
    mechanism can't express. This is verifiable nonlinear inference (zkML)."""
    n = length + 1

    def transition(cur, nxt, x):
        return [nxt[2] - (cur[2] + nxt[0] * nxt[1])]        # dot accumulation

    boundaries = [(2, 0, 0)]                                 # acc starts at 0
    point = [(n - 1, lambda cur: cur[2] * cur[2] - Fp(y_out))]  # acc[n-1]^2 == y_out
    return AIR(3, n, transition, boundaries,
               constraint_degree=2, n_blind=n_blind, point_constraints=point)


def batched_dot_columns(a_lists, b_lists, dot_len):
    """Trace columns for D dot products: each block is a zero row then `dot_len` MAC rows."""
    A, B_, ACC = [], [], []
    for a_vec, b_vec in zip(a_lists, b_lists):
        A.append(Fp(0)); B_.append(Fp(0)); ACC.append(Fp(0))      # block-start reset row
        acc = Fp(0)
        for k in range(dot_len):
            a, b = Fp(a_vec[k]), Fp(b_vec[k])
            acc = acc + a * b
            A.append(a); B_.append(b); ACC.append(acc)
    return [A, B_, ACC]
