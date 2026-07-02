"""Merkle trees — how you COMMIT to a big list of values with one short hash.

THE PROBLEM IT SOLVES (literacy):
A prover has a long list of numbers (e.g. a polynomial's values at thousands of points).
It wants to (a) commit to the whole list up front with something tiny, so it can't
change its mind later, and (b) later reveal ONE entry and prove that entry was really in
the committed list — WITHOUT revealing or re-sending the whole list.

A Merkle tree does both:
  - Hash every value into a leaf.
  - Hash pairs of leaves into parents, repeatedly, until one hash remains: the ROOT.
  - The root (32 bytes) is the commitment. It is "binding": you can't find a different
    list with the same root (that would break the hash), so once you publish the root
    you're locked in.
  - To reveal entry i, you give the value plus the O(log n) sibling hashes along the
    path from that leaf to the root (the "authentication path"). The verifier re-hashes
    up the path and checks it lands on the committed root. One value, a few hashes, done.

This is THE commitment primitive in a STARK: the prover Merkle-commits to a polynomial's
evaluations, and FRI later asks it to open a handful of them.
"""

from __future__ import annotations

import hashlib

from .field import Fp


def _h(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=32).digest()


def _leaf_bytes(x: Fp) -> bytes:
    return int(x).to_bytes(8, "little")  # Goldilocks elements fit in 8 bytes


def hash_leaf(x: Fp) -> bytes:
    return _h(b"leaf" + _leaf_bytes(x))


class MerkleTree:
    """Binary Merkle tree over a list whose length is a power of two."""

    def __init__(self, values: list):
        n = len(values)
        if n & (n - 1) != 0:
            raise ValueError("Merkle tree needs a power-of-two number of leaves")
        # layers[0] = leaves, layers[-1] = [root]
        layer = [hash_leaf(Fp(v)) for v in values]
        self.layers = [layer]
        while len(layer) > 1:
            layer = [_h(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
            self.layers.append(layer)

    @property
    def root(self) -> bytes:
        return self.layers[-1][0]

    def open(self, index: int) -> list:
        """Authentication path for leaf `index`: the sibling hash at each level."""
        path, idx = [], index
        for level in self.layers[:-1]:
            sibling = idx ^ 1                       # flip last bit = the pair partner
            path.append(level[sibling])
            idx >>= 1
        return path


def verify_path(root: bytes, index: int, value: Fp, path: list) -> bool:
    """Recompute the root from a claimed (index, value) + its path; check it matches."""
    node = hash_leaf(Fp(value))
    idx = index
    for sibling in path:
        # order matters: left child first. idx's last bit says which side we're on.
        node = _h(node + sibling) if idx % 2 == 0 else _h(sibling + node)
        idx >>= 1
    return node == root
