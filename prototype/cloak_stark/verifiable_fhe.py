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

from .matmul import (dot_product_air, dot_columns,
                     batched_dot_air, batched_dot_columns)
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


# --- C4: the WHOLE encrypted linear layer in a SINGLE STARK proof ----------------
# C3 emits 2N proofs (one per ciphertext coefficient). Here we batch all 2N coefficient MACs
# into ONE trace with the reset-selector AIR, so the entire confidential linear layer is
# certified by a single FRI proof — the efficient, production-shaped form.

def _mac_batch(enc_xs, weights, n):
    a_lists, zs = [], []
    for poly in (0, 1):                       # c0 then c1
        for i in range(n):
            a_lists.append([enc_xs[k][poly][i] for k in range(len(enc_xs))])
            zs.append(sum(enc_xs[k][poly][i] * weights[k] for k in range(len(enc_xs))))
    b_lists = [list(weights)] * len(a_lists)
    return a_lists, b_lists, zs


def prove_encrypted_dot_single(bfv, enc_xs, weights, seed=0):
    """Prove the ENTIRE encrypted dot product (all 2N coefficient MACs) in ONE proof.

    Returns (output_ciphertext, air, proof)."""
    n = bfv.n
    a_lists, b_lists, zs = _mac_batch(enc_xs, weights, n)
    dot_len = len(enc_xs)
    air = batched_dot_air(zs, dot_len, n_blind=0)
    proof = prove_air(air, batched_dot_columns(a_lists, b_lists, dot_len), seed=seed)
    out = encrypted_dot_unreduced(enc_xs, weights, n)
    return out, air, proof


def verify_encrypted_dot_single(air, proof) -> bool:
    return verify_air(air, proof)


# --- C5: a full multi-neuron confidential layer  y = W x  in ONE proof ------------
# A real linear layer has r output neurons, each with its own weight row. Every neuron is an
# encrypted dot product of the SAME encrypted inputs against a DIFFERENT weight vector -> r
# output ciphertexts, r * 2N coefficient MACs. The batched AIR already takes a per-dot weight
# vector, so the whole layer is one trace; we just pad the dot count to a power of two.

def _pad_pow2_dots(a_lists, b_lists, zs, dot_len):
    D = len(zs)
    Dp = 1
    while Dp < D:
        Dp <<= 1
    for _ in range(Dp - D):                   # dummy zero dots: sum of 0*0 = 0
        a_lists.append([0] * dot_len)
        b_lists.append([0] * dot_len)
        zs.append(0)
    return a_lists, b_lists, zs


def prove_confidential_layer(bfv, enc_xs, W, seed=0):
    """Prove y = W x (r neurons) over encrypted inputs in ONE proof.

    W is r x L plaintext weights; enc_xs are L ciphertexts. Returns (output_ciphertexts, air,
    proof) where output_ciphertexts[i] decrypts to the i-th neuron's dot product."""
    n = bfv.n
    L = len(enc_xs)
    outputs, a_lists, b_lists, zs = [], [], [], []
    for row in W:                             # each neuron = one weight row
        out_i = encrypted_dot_unreduced(enc_xs, row, n)
        outputs.append(out_i)
        for poly in (0, 1):
            for j in range(n):
                a_lists.append([enc_xs[k][poly][j] for k in range(L)])
                b_lists.append(list(row))
                zs.append(out_i[poly][j])
    _pad_pow2_dots(a_lists, b_lists, zs, L)
    air = batched_dot_air(zs, L, n_blind=0)
    proof = prove_air(air, batched_dot_columns(a_lists, b_lists, L), seed=seed)
    return outputs, air, proof


def verify_confidential_layer(air, proof) -> bool:
    return verify_air(air, proof)
