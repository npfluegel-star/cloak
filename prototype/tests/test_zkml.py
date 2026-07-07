"""Scoreboard for C7: verifiable NONLINEAR inference (zkML).

Prove y = (w . x)^2 — a neuron with a square activation — in one STARK, hiding the inputs and
the pre-activation. The nonlinearity is a quadratic point constraint the plain boundary
mechanism can't express; this exercises the AIR's new point-constraint support.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.matmul import dot, dot_columns, neuron_square_air
from cloak_stark.air import prove_air, verify_air

A = [3, 1, 4, 1, 5, 9, 2]
B = [2, 0, 1, 7, 3, 1, 4]


def test_nonlinear_neuron_accepts():
    z = int(dot(A, B))
    air = neuron_square_air(z * z, len(A))                  # y = z^2
    assert verify_air(air, prove_air(air, dot_columns(A, B), seed=2)) is True


def test_nonlinear_neuron_rejects_wrong_activation():
    z = int(dot(A, B))
    air = neuron_square_air(z * z + 1, len(A))              # claim a wrong squared output
    assert verify_air(air, prove_air(air, dot_columns(A, B), seed=2)) is False


def test_nonlinear_neuron_rejects_non_square():
    # a y that isn't the square of ANY consistent pre-activation for this (a,b)
    air = neuron_square_air(12345, len(A))
    assert verify_air(air, prove_air(air, dot_columns(A, B), seed=2)) is False
