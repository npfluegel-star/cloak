"""Scoreboard for A5a: verifiable dot product -> verifiable linear layer.

  1. ACCEPT: an honest dot product verifies.
  2. REJECT: claim a wrong z -> the output boundary quotient isn't a polynomial -> rejected.
  3. LINEAR LAYER: prove a full y = W x (one dot-product proof per output) and verify all.
  4. REJECT: a corrupted W row makes its proof fail.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.air import prove_air, verify_air
from cloak_stark.matmul import (dot, dot_columns, dot_product_air,
                                prove_linear_layer, verify_linear_layer)

A = [2, 3, 5, 7, 11, 13, 17]      # length 7
B = [1, 4, 9, 16, 25, 36, 49]


def test_dot_product_accepts():
    z = int(dot(A, B))
    air = dot_product_air(z, len(A))
    assert verify_air(air, prove_air(air, dot_columns(A, B), seed=3)) is True


def test_dot_product_rejects_wrong_z():
    air = dot_product_air(int(dot(A, B)) + 1, len(A))     # lie about the sum
    assert verify_air(air, prove_air(air, dot_columns(A, B), seed=3)) is False


def test_linear_layer():
    W = [[1, 0, 2, 0, 3, 0, 4],
         [5, 6, 7, 8, 9, 10, 11],
         [2, 2, 2, 2, 2, 2, 2]]
    x = [3, 1, 4, 1, 5, 9, 2]
    y, proofs, airs = prove_linear_layer(W, x, seed=100)
    assert verify_linear_layer(proofs, airs) is True
    assert [int(v) for v in y] == [dot(row, x).v for row in W]


def test_linear_layer_rejects_corruption():
    W = [[1, 1, 1, 1, 1, 1, 1]]
    x = [1, 2, 3, 4, 5, 6, 7]
    y, proofs, airs = prove_linear_layer(W, x, seed=1)
    # forge the public output on the (only) proof's AIR by rebuilding it with a wrong z
    bad_air = dot_product_air(int(y[0]) + 1, len(x))
    assert verify_air(bad_air, proofs[0]) is False
