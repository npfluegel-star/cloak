"""Scoreboard for the frontier: a 2-layer confidential network under FHE (square activation).

The whole network y = W2 . square(W1 . x) runs on encrypted data; the decrypted output must equal
the plaintext reference (mod t). This exercises ciphertext*ciphertext multiply + relinearization
(the square) sandwiched between two linear layers — a genuine nonlinear encrypted computation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.bfv import BFV
from cloak_stark.nn import two_layer, two_layer_plain

T = 17


def test_two_layer_confidential_network():
    bfv = BFV(n=16, t=T, q=(1 << 128), seed=3, base_bits=25)   # large q for the multiplicative level
    s = bfv.keygen()
    rlk = bfv.relin_key(s)

    x = [3, 1, 4, 2]                          # secret input
    W1 = [[1, 2, 0, 1],                        # hidden dim 3
          [0, 1, 1, 1],
          [2, 0, 1, 0]]
    W2 = [[1, 1, 1],                           # output dim 2
          [0, 2, 1]]

    enc_x = [bfv.encrypt(s, xi) for xi in x]
    y_enc = two_layer(bfv, s, rlk, enc_x, W1, W2)
    y = [bfv.decrypt(s, ct)[0] for ct in y_enc]

    assert y == two_layer_plain(x, W1, W2, T)  # encrypted network == plaintext, and it's nonlinear
