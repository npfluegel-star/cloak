"""Emit a real BFV confidential-layer instance for the Rust prover (end-to-end pipeline).

Encrypts an input x, computes y = W x homomorphically as ciphertext-coefficient MACs, and dumps
(a, b, zs) for every MAC to rust/layer_vector.json. The Rust `prove_layer` binary then proves the
whole layer was computed correctly. The plaintext y printed here is what the proven+decrypted
result equals — the server never sees x.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cloak_stark.bfv import BFV
from cloak_stark.verifiable_fhe import encrypted_dot_unreduced

bfv = BFV(n=16, t=17, q=(1 << 32), seed=7)
s = bfv.keygen()

x = [3, 1, 4, 1, 5, 9, 2]                       # secret input, L = 7
W = [[2, 0, 1, 7, 3, 1, 4],                     # 3 output neurons
     [1, 1, 1, 1, 1, 1, 1],
     [0, 2, 0, 2, 0, 2, 0]]
enc = [bfv.encrypt(s, xi) for xi in x]
n, L = bfv.n, len(x)

a_lists, b_lists, zs, outputs = [], [], [], []
for row in W:
    out = encrypted_dot_unreduced(enc, row, n)
    outputs.append(out)
    for poly in (0, 1):                          # c0 then c1 of the output ciphertext
        for j in range(n):
            a_lists.append([enc[k][poly][j] for k in range(L)])
            b_lists.append(list(row))
            zs.append(out[poly][j])

# pad the dot count to a power of two (dummy zero dots) so the trace length is valid
D = len(zs)
Dp = 1
while Dp < D:
    Dp <<= 1
for _ in range(Dp - D):
    a_lists.append([0] * L)
    b_lists.append([0] * L)
    zs.append(0)

out_path = Path(__file__).resolve().parents[1] / "rust" / "layer_vector.json"
out_path.write_text(json.dumps({"dot_len": L, "a": a_lists, "b": b_lists, "zs": zs}))

y = [bfv.decrypt(s, out)[0] for out in outputs]
expected = [sum(w * xi for w, xi in zip(row, x)) % bfv.t for row in W]
assert y == expected, (y, expected)
print(f"wrote {out_path.name}: {Dp} dot products (ring N={n}, {len(W)} neurons)")
print(f"decrypted layer output y = {y}  (the Rust proof certifies the encrypted computation of these)")
