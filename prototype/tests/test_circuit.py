"""Scoreboard for the CAPSTONE: a verifiable multi-layer network in one PLONK proof.

y = W2 . square(W1 . x) is compiled to an arithmetic circuit and proven in a single proof. The
hidden intermediates (x, the pre-activations h, the activations p) are committed and bound to each
other by copy constraints, but never appear in the public statement (only W1, W2, y do).

  1. ACCEPT: the network proof verifies and the public output equals the plaintext computation.
  2. REJECT: claim a wrong output -> the output pin gate fails.
  3. REJECT: a broken copy (an intermediate that doesn't thread through) -> the permutation fails.

Note: like the base STARK before A4, this PLONK omits witness blinding, so it is succinct + sound
but not yet fully zero-knowledge (a few query openings leak witness values); the intermediates are
nonetheless absent from the public statement. Full ZK = add the A4-style blinding.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.circuit import build_network_circuit, network_plain
from cloak_stark.plonk import prove_plonk, verify_plonk

X = [3, 1, 2]
W1 = [[1, 2, 0], [0, 1, 1]]         # hidden dim 2
W2 = [[1, 1], [2, 0]]               # output dim 2


def test_network_accepts_and_matches_plaintext():
    ck, y = build_network_circuit(W1, W2, X)
    assert verify_plonk(ck, prove_plonk(ck)) is True
    assert y == network_plain(X, W1, W2)


def test_network_rejects_wrong_output():
    ck, _ = build_network_circuit(W1, W2, X)
    for i in range(ck.n):                          # corrupt an output-pin gate's public value
        if ck.qL[i] == 1 and ck.qO[i] == 0 and ck.qC[i] != 0:
            ck.qC[i] += 1
            break
    assert verify_plonk(ck, prove_plonk(ck)) is False


def test_network_rejects_broken_intermediate():
    ck, _ = build_network_circuit(W1, W2, X)
    # tamper a witness cell so a copy-constrained intermediate no longer threads through
    ck.a[3] = ck.a[3] + 1
    assert verify_plonk(ck, prove_plonk(ck)) is False
