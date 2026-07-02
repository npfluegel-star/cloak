"""Scoreboard for C1: hand-rolled leveled BFV homomorphic encryption.

  1. encrypt -> decrypt roundtrips.
  2. ciphertext + ciphertext  decrypts to the sum of messages (mod t).
  3. ciphertext * plaintext    decrypts to the product (mod t).
  4. an ENCRYPTED DOT PRODUCT (weighted sum of encrypted inputs) decrypts to the plaintext
     dot product — a confidential linear-layer neuron, the plaintext-verifiable summit op.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.bfv import BFV

T = 257


def test_encrypt_decrypt_roundtrip():
    bfv = BFV(seed=1)
    s = bfv.keygen()
    for m in (0, 1, 42, 256):
        assert bfv.decrypt(s, bfv.encrypt(s, m))[0] == m % T


def test_homomorphic_add():
    bfv = BFV(seed=2)
    s = bfv.keygen()
    m1, m2 = 111, 200
    ct = bfv.add(bfv.encrypt(s, m1), bfv.encrypt(s, m2))
    assert bfv.decrypt(s, ct)[0] == (m1 + m2) % T


def test_ciphertext_times_plaintext():
    bfv = BFV(seed=3)
    s = bfv.keygen()
    m, w = 12, 20
    assert bfv.decrypt(s, bfv.mul_plain(bfv.encrypt(s, m), w))[0] == (m * w) % T


def test_encrypted_dot_product():
    bfv = BFV(seed=4)
    s = bfv.keygen()
    x = [3, 1, 4, 1, 5, 9, 2, 6]        # secret inputs
    w = [2, 0, 1, 7, 3, 1, 4, 1]        # plaintext weights (the server's model)
    enc_xs = [bfv.encrypt(s, xi) for xi in x]
    result = bfv.decrypt(s, bfv.encrypted_dot(s, enc_xs, w))[0]
    expected = sum(wi * xi for wi, xi in zip(w, x)) % T
    assert result == expected           # server computed a dot product WITHOUT seeing x
