"""Emit a real encrypted-dot-product instance for the zkVM to prove (C2 test vector).

Uses our from-scratch BFV (C1). The zkVM guest will recompute the homomorphic dot product on
the ciphertexts and prove it did so correctly; the host checks the guest's output equals the
`expected` ciphertext here. Separately we confirm that ciphertext decrypts to the plaintext
dot product — so: verifiable (STARK receipt) + confidential (server never sees x).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototype"))

from cloak_stark.bfv import BFV

bfv = BFV(seed=2026)
s = bfv.keygen()

x = [3, 1, 4, 1, 5, 9, 2, 6]        # secret inputs (client-side)
w = [2, 0, 1, 7, 3, 1, 4, 1]        # plaintext weights (server's model)

enc_xs = [bfv.encrypt(s, xi) for xi in x]
expected_ct = bfv.encrypted_dot(s, enc_xs, w)

# sanity: the expected ciphertext decrypts to the true plaintext dot product
dec = bfv.decrypt(s, expected_ct)[0]
plain = sum(wi * xi for wi, xi in zip(w, x)) % bfv.t
assert dec == plain, (dec, plain)

vector = {
    "n": bfv.n,
    "q": bfv.q,
    "t": bfv.t,
    "weights": w,
    "inputs": [{"c0": c0, "c1": c1} for (c0, c1) in enc_xs],
    "expected": {"c0": expected_ct[0], "c1": expected_ct[1]},
    "plain_dot": plain,
}

out = Path(__file__).resolve().parent / "vector.json"
out.write_text(json.dumps(vector, indent=2))
print(f"wrote {out}")
print(f"plaintext dot = {plain}; expected ciphertext decrypts to {dec} (match)")
print(f"n={bfv.n} q={bfv.q} t={bfv.t}, {len(x)} encrypted inputs")
