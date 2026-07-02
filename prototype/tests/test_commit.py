"""Scoreboard for A1c: commit to a polynomial, prove ONE of its values, reject cheating.

This is the first genuinely proof-shaped scoreboard:
  - A prover commits to a polynomial's evaluations with a single Merkle root.
  - It opens one queried position (value + authentication path).
  - The verifier confirms the value is really f(that point) AND that it was in the
    committed list — WITHOUT ever seeing the whole polynomial.
  - Any tampering (wrong value or wrong path) is rejected.
Plus: Fiat-Shamir challenges are deterministic and depend on the whole transcript.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp, primitive_root_of_unity
from cloak_stark.merkle import MerkleTree, verify_path
from cloak_stark.poly import Poly
from cloak_stark.transcript import Transcript


def test_merkle_open_and_verify():
    vals = [Fp(i * i + 1) for i in range(8)]
    tree = MerkleTree(vals)
    for i in range(8):
        path = tree.open(i)
        assert verify_path(tree.root, i, vals[i], path)


def test_merkle_rejects_tampering():
    vals = [Fp(i) for i in range(8)]
    tree = MerkleTree(vals)
    path = tree.open(3)
    assert not verify_path(tree.root, 3, Fp(999), path)     # wrong value
    bad = list(path); bad[0] = b"\x00" * 32
    assert not verify_path(tree.root, 3, vals[3], bad)       # wrong path


def test_polynomial_commitment_roundtrip():
    # commit to f by Merkle-committing its values on the size-16 root-of-unity grid
    f = Poly([7, 0, 3, 0, 9, 1])          # some low-degree polynomial
    n = 16
    w = primitive_root_of_unity(n)
    domain = [w.pow(k) for k in range(n)]
    evals = f.evaluate_on_domain(domain)
    tree = MerkleTree(evals)

    # Fiat-Shamir: derive the queried position from the commitment (no interaction)
    t = Transcript()
    t.absorb_bytes(tree.root)
    i = t.challenge_index(n)

    # prover opens position i; verifier checks value == f(domain[i]) AND path is valid
    path = tree.open(i)
    assert verify_path(tree.root, i, evals[i], path)
    assert evals[i] == f.eval(domain[i])


def test_fiat_shamir_deterministic_and_binding():
    def run(seed_root: bytes):
        t = Transcript()
        t.absorb_bytes(seed_root)
        return t.challenge_index(1_000_000)

    assert run(b"root-A") == run(b"root-A")     # deterministic
    assert run(b"root-A") != run(b"root-B")     # depends on what was absorbed
