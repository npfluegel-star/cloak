"""A 2-layer confidential neural network under FHE — the frontier step.

Single linear layers (C1-C5) never needed ciphertext*ciphertext multiplication. A real network
has a NONLINEAR ACTIVATION between layers, and that is where leveled FHE gets hard. We use the
FHE-friendly nonlinearity — a SQUARE activation (CryptoNets-style) — so the network is:

    y = W2 . square(W1 . x)

  * W1 . x    : linear layer (ciphertext * plaintext + add)  -> encrypted hidden vector h
  * square(h) : the nonlinearity                             -> needs ct*ct multiply + relin
  * W2 . a    : second linear layer                          -> encrypted output y

The square is the whole point: it consumes a multiplicative level (the reason leveled schemes are
"leveled") and needs relinearization. The server runs the entire network on encrypted data and
never sees x; the client decrypts y = W2 . (W1 x)^2  (mod t).
"""

from __future__ import annotations


def two_layer(bfv, s, rlk, enc_x, W1, W2):
    """Run the encrypted 2-layer network. Returns the list of output ciphertexts."""
    h = [bfv.encrypted_dot(s, enc_x, row) for row in W1]     # linear layer 1
    a = [bfv.square(hi, rlk) for hi in h]                    # square activation (ct*ct)
    y = [bfv.encrypted_dot(s, a, row) for row in W2]         # linear layer 2
    return y


def two_layer_plain(x, W1, W2, t):
    """The plaintext reference, computed mod t at each step (BFV's plaintext space is Z_t)."""
    h = [sum(w * xi for w, xi in zip(row, x)) % t for row in W1]
    a = [(hi * hi) % t for hi in h]
    y = [sum(w * ai for w, ai in zip(row, a)) % t for row in W2]
    return y
