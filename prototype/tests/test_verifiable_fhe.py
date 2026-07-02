"""Scoreboard for C3: prove the encrypted dot product in our OWN from-scratch STARK.

  1. ACCEPT: the honest encrypted MAC verifies (every coefficient proof passes), and the result
     ciphertext decrypts to the true plaintext dot product.
  2. REJECT: corrupt one output coefficient -> its dot-product proof fails.

Everything here is hand-rolled: the FHE (bfv), the STARK (air/fri/matmul), the field. No zkVM.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.bfv import BFV
from cloak_stark.matmul import dot_product_air
from cloak_stark.air import verify_air
from cloak_stark.verifiable_fhe import prove_encrypted_dot, verify_encrypted_dot

T = 17
X = [3, 1, 4, 1, 5, 9, 2, 6]        # secret inputs (client)
W = [2, 0, 1, 7, 3, 1, 4, 1]        # plaintext weights (server model)


def _instance():
    bfv = BFV(n=16, t=T, q=(1 << 32), seed=99)   # small q so the MAC fits the Goldilocks field
    s = bfv.keygen()
    enc = [bfv.encrypt(s, xi) for xi in X]
    return bfv, s, enc


def test_c3_verifiable_encrypted_dot_accepts():
    bfv, s, enc = _instance()
    out, proofs, airs = prove_encrypted_dot(bfv, enc, W, seed=7)

    assert verify_encrypted_dot(proofs, airs) is True
    # the proven ciphertext decrypts to the true plaintext dot product (mod t)
    assert bfv.decrypt(s, out)[0] == sum(w * x for w, x in zip(W, X)) % T


def test_c3_rejects_corrupted_output():
    bfv, s, enc = _instance()
    out, proofs, airs = prove_encrypted_dot(bfv, enc, W, seed=7)

    # forge the claimed value of coefficient 0 of c0: rebuild its AIR with a wrong z
    bad_air = dot_product_air(int(out[0][0]) + 1, 15, n_blind=0)
    assert verify_air(bad_air, proofs[0]) is False
