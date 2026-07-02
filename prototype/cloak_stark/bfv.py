"""C1 — a leveled BFV/RLWE homomorphic encryption scheme, from scratch.

This is the FHE half of the summit, hand-rolled (no library). It lets a server compute on data
it cannot read: encrypted inputs go in, an encrypted result comes out, and only the key-holder
can decrypt. We build exactly enough for a LINEAR LAYER — ciphertext+ciphertext addition and
ciphertext*plaintext multiplication — which is "leveled" (bounded depth, NO bootstrapping, the
part that makes solo FHE tractable).

THE MATH (RLWE / BFV):
  * Work in the ring R_q = Z_q[X] / (X^N + 1): degree-<N polynomials, coeffs mod q, and
    X^N = -1 (negacyclic).
  * Secret key s: a small (ternary) polynomial.
  * Encrypt(m): pick random a and small noise e, set
        c0 = -(a*s) + e + delta*m   (mod q),   c1 = a,     delta = floor(q/t)
    Security rests on RLWE: (a, a*s + e) is indistinguishable from uniform without s.
  * Decrypt(c0, c1): c0 + c1*s = delta*m + e; scale by t/q and round -> m (mod t), as long as
    the noise e stayed small — which is why depth is bounded (each op grows the noise).
  * Homomorphism: add ciphertexts -> messages add; multiply a ciphertext by a plaintext poly ->
    the message is multiplied. Add + scalar-multiply == a dot product == a linear layer.
"""

from __future__ import annotations

import random


class BFV:
    def __init__(self, n=16, t=257, q=(1 << 60), seed=None):
        self.n = n                      # ring degree (power of two)
        self.t = t                      # plaintext modulus
        self.q = q                      # ciphertext modulus (q >> t^2 * fan-in for correctness)
        self.delta = q // t
        self.rng = random.Random(seed)

    # --- negacyclic ring arithmetic in R_q = Z_q[X]/(X^N + 1) ---
    def _mul(self, a, b):
        n, q = self.n, self.q
        acc = [0] * (2 * n)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    acc[i + j] += ai * bj
        return [(acc[i] - acc[i + n]) % q for i in range(n)]     # X^N = -1

    def _add(self, a, b):
        return [(x + y) % self.q for x, y in zip(a, b)]

    def _small(self):
        return [self.rng.randint(-1, 1) for _ in range(self.n)]  # ternary noise / key

    def _uniform(self):
        return [self.rng.randrange(self.q) for _ in range(self.n)]

    # --- scheme ---
    def keygen(self):
        return self._small()

    def _encode(self, m):
        """A message (scalar or coeff list) as a length-N plaintext polynomial."""
        if isinstance(m, int):
            m = [m]
        return [(m[i] if i < len(m) else 0) % self.t for i in range(self.n)]

    def encrypt(self, s, m):
        mp = self._encode(m)
        a = self._uniform()
        e = self._small()
        c0 = [(-(self._mul(a, s)[i]) + e[i] + self.delta * mp[i]) % self.q
              for i in range(self.n)]
        return (c0, list(a))

    def decrypt(self, s, ct):
        c0, c1 = ct
        phase = self._add(c0, self._mul(c1, s))         # = delta*m + noise (mod q)
        out = []
        for v in phase:
            if v > self.q // 2:                         # center to (-q/2, q/2]
                v -= self.q
            out.append(self._round_div(self.t * v, self.q) % self.t)
        return out

    @staticmethod
    def _round_div(num, den):
        """Round num/den to the nearest integer (num may be negative)."""
        if num >= 0:
            return (num + den // 2) // den
        return -((-num + den // 2) // den)

    # --- homomorphic operations (leveled: bounded noise, no bootstrap) ---
    def add(self, ct1, ct2):
        return (self._add(ct1[0], ct2[0]), self._add(ct1[1], ct2[1]))

    def mul_plain(self, ct, p):
        pp = self._encode(p)                            # plaintext polynomial
        return (self._mul(ct[0], pp), self._mul(ct[1], pp))

    # --- the payload: an encrypted dot product == a confidential linear-layer neuron ---
    def encrypted_dot(self, s, enc_xs, weights):
        """Given ciphertexts of x_k and PLAINTEXT weights w_k, return Enc(sum_k w_k x_k)."""
        acc = self.mul_plain(enc_xs[0], weights[0])
        for ct, w in zip(enc_xs[1:], weights[1:]):
            acc = self.add(acc, self.mul_plain(ct, w))
        return acc
