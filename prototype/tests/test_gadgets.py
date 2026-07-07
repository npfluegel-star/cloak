"""Scoreboard for the PLONK gadgets: range checks + verifiable modular reduction.

These complete the proof-system toolkit (arithmetic gates + copy constraints + range checks) and
are the pieces a verifiable-FHE circuit needs: every ring op reduces mod q, which is a
division-with-remainder plus a range check on the remainder.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.circuit import (build_range_circuit, build_modreduce_circuit,
                                 build_fhe_mac_circuit)
from cloak_stark.plonk import prove_plonk, verify_plonk


def test_range_check_accepts_in_range():
    for v in (0, 1, 200, 255):
        ck = build_range_circuit(v, 8)
        assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True


def test_range_check_rejects_out_of_range():
    for v in (256, 300, 1000):
        ck = build_range_circuit(v, 8)
        assert verify_plonk(ck, prove_plonk(ck, seed=1)) is False


def test_verifiable_modular_reduction():
    for a, k in [(1000, 8), (255, 8), (70000, 10), (5, 4)]:
        ck, r = build_modreduce_circuit(a, k)
        assert verify_plonk(ck, prove_plonk(ck, seed=2)) is True
        assert r == a % (1 << k)                 # the proven remainder is the true reduction


def test_verifiable_confidential_mac_with_reduction():
    # a confidential linear-op coefficient with the mod-q reduction proven in-circuit (fusion atom)
    cs, ws, k = [100, 250, 7, 64], [3, 1, 5, 2], 8
    ck, r = build_fhe_mac_circuit(cs, ws, k)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    assert r == sum(w * c for w, c in zip(ws, cs)) % (1 << k)
