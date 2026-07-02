"""Scoreboard for A4b: a zero-knowledge proof of a Poseidon preimage.

  1. The hash is deterministic (sanity on the permutation).
  2. ACCEPT: prove "I know x with H(x)=y" for the true y — verifies.
  3. REJECT: claim a wrong y — the output boundary quotient isn't a polynomial -> rejected.
  4. ZK: the secret preimage x never appears in the proof's openings.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.air import prove_air, verify_air
from cloak_stark.poseidon import hash_one, preimage_air, preimage_columns

SECRET = 424242


def test_hash_is_deterministic():
    assert hash_one(SECRET) == hash_one(SECRET)
    assert hash_one(SECRET) != hash_one(SECRET + 1)


def test_preimage_proof_accepts():
    y = int(hash_one(SECRET))
    air = preimage_air(y)
    proof = prove_air(air, preimage_columns(SECRET), seed=7)
    assert verify_air(air, proof) is True


def test_preimage_proof_rejects_wrong_output():
    y_wrong = int(hash_one(SECRET)) + 1
    air = preimage_air(y_wrong)
    proof = prove_air(air, preimage_columns(SECRET), seed=7)   # x doesn't hash to y_wrong
    assert verify_air(air, proof) is False


def test_preimage_hides_secret():
    y = int(hash_one(SECRET))
    air = preimage_air(y)
    proof = prove_air(air, preimage_columns(SECRET), seed=7)
    opened = {v for row in proof["opens"].values() for (v, _) in row}
    assert SECRET not in opened                # the preimage is never revealed verbatim
