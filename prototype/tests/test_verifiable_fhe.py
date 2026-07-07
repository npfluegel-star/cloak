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
from cloak_stark.matmul import dot_product_air, batched_dot_air
from cloak_stark.air import verify_air
from cloak_stark.verifiable_fhe import (prove_encrypted_dot, verify_encrypted_dot,
                                        prove_encrypted_dot_single, verify_encrypted_dot_single,
                                        prove_confidential_layer, verify_confidential_layer)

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


# --- C4: the whole encrypted layer in ONE proof ---
X7 = [3, 1, 4, 1, 5, 9, 2]          # dot_len 7 -> trace n = 2*16*8 = 256 (power of two)
W7 = [2, 0, 1, 7, 3, 1, 4]


def _instance7():
    bfv = BFV(n=16, t=T, q=(1 << 32), seed=99)
    s = bfv.keygen()
    enc = [bfv.encrypt(s, xi) for xi in X7]
    return bfv, s, enc


def test_c4_single_proof_encrypted_layer_accepts():
    bfv, s, enc = _instance7()
    out, air, proof = prove_encrypted_dot_single(bfv, enc, W7, seed=7)

    assert verify_encrypted_dot_single(air, proof) is True      # ONE proof for all 2N coeffs
    assert bfv.decrypt(s, out)[0] == sum(w * x for w, x in zip(W7, X7)) % T


def test_c4_single_proof_rejects_corruption():
    bfv, s, enc = _instance7()
    out, air, proof = prove_encrypted_dot_single(bfv, enc, W7, seed=7)

    # rebuild the batched AIR with one output coefficient flipped -> the single proof fails
    zs = [out[poly][i] + (1 if (poly, i) == (0, 0) else 0)
          for poly in (0, 1) for i in range(bfv.n)]
    bad_air = batched_dot_air(zs, len(enc), n_blind=0)
    assert verify_encrypted_dot_single(bad_air, proof) is False


# --- C5: a full multi-neuron confidential layer y = W x in ONE proof ---
def test_c5_confidential_layer():
    # small ring keeps the multi-neuron trace quick; D = 3 neurons * 2N = 24 dots -> padded to 32
    bfv = BFV(n=4, t=T, q=(1 << 32), seed=5)
    s = bfv.keygen()
    x = [3, 1, 4, 1, 5, 9, 2]                       # L = 7 encrypted inputs
    W = [[2, 0, 1, 7, 3, 1, 4],                     # 3 output neurons
         [1, 1, 1, 1, 1, 1, 1],
         [0, 2, 0, 2, 0, 2, 0]]
    enc = [bfv.encrypt(s, xi) for xi in x]

    outputs, air, proof = prove_confidential_layer(bfv, enc, W, seed=1)
    assert verify_confidential_layer(air, proof) is True         # ONE proof for the whole layer

    # every neuron's output ciphertext decrypts to the true plaintext dot product
    y = [bfv.decrypt(s, out)[0] for out in outputs]
    expected = [sum(w * xi for w, xi in zip(row, x)) % T for row in W]
    assert y == expected

