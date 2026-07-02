"""Scoreboard for A3: a full STARK — prove a Fibonacci computation ran correctly.

The whole point: an HONEST computation proves; every flavour of CHEATING is rejected.
  1. ACCEPT: correct trace + correct output verifies.
  2. REJECT: lie about the output -> boundary quotient isn't a polynomial -> FRI rejects.
  3. REJECT: corrupt one step of the trace -> transition quotient isn't a polynomial.
  4. REJECT: forge a revealed trace value -> its Merkle path no longer checks.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.stark import fib_trace, prove_stark, verify_stark


def test_stark_accepts_honest_computation():
    trace = fib_trace(8)                 # [1, 1, 2, 3, 5, 8, 13, 21]
    assert int(trace[-1]) == 21
    proof = prove_stark(trace, 21)
    assert verify_stark(proof) is True


def test_stark_rejects_wrong_output():
    trace = fib_trace(8)
    proof = prove_stark(trace, 22)       # claim the wrong answer
    assert verify_stark(proof) is False


def test_stark_rejects_tampered_trace():
    trace = fib_trace(8)
    trace[4] = trace[4] + Fp(1)          # break one Fibonacci step
    proof = prove_stark(trace, int(trace[-1]))
    assert verify_stark(proof) is False


def test_stark_rejects_forged_opening():
    trace = fib_trace(8)
    proof = prove_stark(trace, 21)
    assert verify_stark(proof) is True

    idx = next(iter(proof["trace_openings"]))     # a genuinely-queried position
    v, path = proof["trace_openings"][idx]
    proof["trace_openings"][idx] = (v + 1, path)  # forge the revealed value
    assert verify_stark(proof) is False
