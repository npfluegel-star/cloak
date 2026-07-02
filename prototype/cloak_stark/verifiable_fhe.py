"""C3 (the purist summit) — prove the encrypted dot product in OUR OWN from-scratch STARK.

C2 proved the homomorphic dot product inside a RISC0 zkVM. C3 does the same with no external
prover at all: our FRI-STARK from Track A proves that the server correctly computed the
encrypted linear layer. Now every layer of trust is hand-rolled — field, FRI, AIR, and the FHE.

THE TRICK that makes it fit the Goldilocks field:
The homomorphic dot product is a componentwise multiply-accumulate on the two ciphertext
polynomials: out.c[i] = sum_k input_k.c[i] * w_k. We keep this sum UN-reduced (no mod q). That
is sound because decryption reduces mod q anyway, so the un-reduced ciphertext decrypts to the
exact same plaintext. With a small q, every intermediate stays below p (~2^64), so the STARK
proves the EXACT integer relation — and each coefficient's MAC is precisely the verifiable dot
product we built in A5 (`matmul.dot_product_air`). So C3 = prove all 2N coefficient MACs.
"""

from __future__ import annotations

from .matmul import dot_product_air, dot_columns
from .air import prove_air, verify_air

# a dot_product_air trace has length = MAC_LEN + 1 (a power of two), so MAC_LEN = 15 lets us
# carry up to 15 terms (>= our fan-in) with a size-16 trace.
MAC_LEN = 15


def _pad(vec, length):
    return list(vec) + [0] * (length - len(vec))


def encrypted_dot_unreduced(enc_xs, weights, n):
    """out.c[i] = sum_k enc_xs[k].c[i] * w_k, un-reduced, componentwise on c0 and c1."""
    c0 = [sum(ct[0][i] * w for ct, w in zip(enc_xs, weights)) for i in range(n)]
    c1 = [sum(ct[1][i] * w for ct, w in zip(enc_xs, weights)) for i in range(n)]
    return (c0, c1)


def prove_encrypted_dot(bfv, enc_xs, weights, seed=0):
    """Prove, in our STARK, that (out_c0, out_c1) is the correct ciphertext MAC.

    Returns (output_ciphertext, proofs, airs): one dot-product proof per coefficient of each of
    the two ciphertext polynomials (2 * n proofs)."""
    n = bfv.n
    out = encrypted_dot_unreduced(enc_xs, weights, n)
    w_pad = _pad(weights, MAC_LEN)

    proofs, airs = [], []
    for poly in (0, 1):                       # c0, then c1
        for i in range(n):
            coeffs = _pad([enc_xs[k][poly][i] for k in range(len(enc_xs))], MAC_LEN)
            z = out[poly][i]
            air = dot_product_air(z, MAC_LEN, n_blind=0)     # ciphertexts are public; no ZK needed
            proofs.append(prove_air(air, dot_columns(coeffs, w_pad), seed=seed))
            airs.append(air)
    return out, proofs, airs


def verify_encrypted_dot(proofs, airs) -> bool:
    """Verify every coefficient-MAC proof. True == the whole encrypted linear layer is correct."""
    return all(verify_air(air, pf) for air, pf in zip(airs, proofs))
