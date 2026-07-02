"""Scoreboard for A4a: the general multi-column AIR + zero-knowledge blinding.

  1. The general framework subsumes A3: a 2-column Fibonacci AIR verifies.
  2. It still rejects a wrong public output and a tampered trace.
  3. ZERO-KNOWLEDGE: prove "I know a secret seed producing output y" — WITHOUT the seed
     in the statement — and show (a) it verifies, (b) blinding randomizes the openings so
     two honest proofs of the same fact reveal different values (a necessary ZK condition).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.air import AIR, prove_air, verify_air

N = 8


def _fib_cols(s0, s1, n=N):
    """Two columns a, b with a_{i+1}=b_i, b_{i+1}=a_i+b_i, seeded by (s0, s1)."""
    a, b = [Fp(s0)], [Fp(s1)]
    for _ in range(n - 1):
        a.append(b[-1])
        b.append(a[-2] + b[-1])
    return [a, b]


def _transition(cur, nxt, x):
    return [nxt[0] - cur[1], nxt[1] - (cur[0] + cur[1])]


def _public_air(output, n=N, n_blind=0):
    # public seed (1,1) + public output — subsumes the A3 Fibonacci statement
    boundaries = [(0, 0, 1), (1, 0, 1), (0, n - 1, output)]
    return AIR(2, n, _transition, boundaries, constraint_degree=1, n_blind=n_blind)


def _zk_air(output, n=N, n_blind=8):
    # ONLY the output is public; the seed is a hidden witness
    return AIR(2, n, _transition, [(0, n - 1, output)], constraint_degree=1, n_blind=n_blind)


def test_air_subsumes_fibonacci():
    cols = _fib_cols(1, 1)
    out = int(cols[0][-1])                        # 21
    assert verify_air(_public_air(out), prove_air(_public_air(out), cols)) is True


def test_air_rejects_wrong_output():
    cols = _fib_cols(1, 1)
    proof = prove_air(_public_air(999), cols)     # claim a wrong result
    assert verify_air(_public_air(999), proof) is False


def test_air_rejects_tampered_trace():
    cols = _fib_cols(1, 1)
    cols[1][3] = cols[1][3] + Fp(1)               # break one step
    out = int(cols[0][-1])
    assert verify_air(_public_air(out), prove_air(_public_air(out), cols)) is False


def test_air_zero_knowledge_hides_seed():
    s0, s1 = 123456789, 987654321                 # the secret
    cols = _fib_cols(s0, s1)
    out = int(cols[0][-1])
    air = _zk_air(out)

    p1 = prove_air(air, cols, seed=1)
    p2 = prove_air(air, cols, seed=2)             # same fact, different blinding
    assert verify_air(air, p1) is True
    assert verify_air(air, p2) is True

    # necessary ZK condition: the openings are randomized, not the raw trace
    opened1 = {v for row in p1["opens"].values() for (v, _) in row}
    opened2 = {v for row in p2["opens"].values() for (v, _) in row}
    assert opened1 != opened2                     # blinding actually varies the revealed values
    assert s0 not in opened1 and s1 not in opened1 # the secret seed is never revealed verbatim
