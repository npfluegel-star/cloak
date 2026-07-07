"""A permutation / multiset-equality argument (grand product) — the copy-constraint primitive.

Everything so far proved *arithmetic within one trace*. Real circuits also need to assert that
two cells are EQUAL ("wire b of gate 5 is the output of gate 2") — copy constraints — which is
how a multi-layer network's intermediate activations get bound without being revealed. The tool
is a permutation argument, and its engine is a GRAND PRODUCT:

    for a random gamma,   prod_i (a_i + gamma)  ==  prod_i (b_i + gamma)   <=>  a, b same multiset.

A running-product column z accumulates the ratio: z_0 = 1, z_{i+1} = z_i * (a_i+g)/(b_i+g). If
a and b are permutations of each other the product telescopes to 1, so z ends at 1. We prove:
  * transition:  z_{i+1} * (b_i + g) == z_i * (a_i + g)   (rows 0..n-2)
  * boundary:    z_0 == 1  and  z_{n-1} == 1

CRUCIAL: gamma must be unpredictable to the prover, so it is drawn by Fiat-Shamir AFTER a and b
are committed — a genuine TWO-ROUND protocol (commit a,b -> gamma -> build & commit z -> prove).
That two-round structure is exactly what the single-round AIR could not express.
"""

from __future__ import annotations

from .field import Fp, batch_inverse, primitive_root_of_unity
from .merkle import MerkleTree, verify_path
from .poly import coset_domain, interpolate
from .transcript import Transcript
from .fri import prove_fri, verify_fri, fri_query_indices
from .air import COSET_SHIFT

BLOWUP = 4


def _next_pow2(x):
    p = 1
    while p < x:
        p <<= 1
    return p


def _params(length):
    n = _next_pow2(length + 1)                 # +1 so z can start at 1 and end at 1
    m = BLOWUP * _next_pow2(2 * n + n)          # composition degree ~ 2n (z*b is degree 2)
    return n, m


def _lde(col, m):
    return interpolate(col).evaluate_on_coset(m, Fp(COSET_SHIFT))


def prove_permutation(a, b):
    """Prove that sequences a and b are permutations of each other (same multiset)."""
    length = len(a)
    n, m = _params(length)
    step = m // n
    g = primitive_root_of_unity(n)
    D = coset_domain(m, Fp(COSET_SHIFT))

    ac = [Fp(v) for v in a] + [Fp(0)] * (n - length)   # pad; padding rows have ratio 1
    bc = [Fp(v) for v in b] + [Fp(0)] * (n - length)

    # ROUND 1: commit a, b
    t = Transcript()
    a_ev, b_ev = _lde(ac, m), _lde(bc, m)
    a_tree, b_tree = MerkleTree(a_ev), MerkleTree(b_ev)
    t.absorb_bytes(a_tree.root)
    t.absorb_bytes(b_tree.root)

    # gamma AFTER committing a, b — the prover cannot rig the permutation
    gamma = t.challenge_field()

    # ROUND 2: build the grand-product column z and commit it
    z = [Fp(1)]
    for i in range(n - 1):
        z.append(z[-1] * (ac[i] + gamma) / (bc[i] + gamma))
    z_ev = _lde(z, m)
    z_tree = MerkleTree(z_ev)
    t.absorb_bytes(z_tree.root)

    a0, a1, a2 = (t.challenge_field() for _ in range(3))   # constraint-mixing challenges

    inv_Z = batch_inverse([D[k].pow(n) - Fp(1) for k in range(m)])
    last = [D[k] - g.pow(n - 1) for k in range(m)]
    inv_r0 = batch_inverse([D[k] - g.pow(0) for k in range(m)])
    inv_rl = batch_inverse([D[k] - g.pow(n - 1) for k in range(m)])

    cp = []
    for k in range(m):
        za, zb, zz = a_ev[k], b_ev[k], z_ev[k]
        zn = z_ev[(k + step) % m]
        trans = zn * (zb + gamma) - zz * (za + gamma)      # z_{i+1}(b_i+g) - z_i(a_i+g)
        acc = a0 * trans * last[k] * inv_Z[k]
        acc = acc + a1 * (zz - Fp(1)) * inv_r0[k]          # z_0 = 1
        acc = acc + a2 * (zz - Fp(1)) * inv_rl[k]          # z_{n-1} = 1
        cp.append(acc)

    fri = prove_fri(cp, domain=D)

    opens = {}
    for j0 in fri["qidx"]:
        for base in (j0, j0 + m // 2):
            for idx in (base % m, (base + step) % m):
                if idx not in opens:
                    opens[idx] = (int(a_ev[idx]), a_tree.open(idx),
                                  int(b_ev[idx]), b_tree.open(idx),
                                  int(z_ev[idx]), z_tree.open(idx))

    return {"length": length, "a_root": a_tree.root, "b_root": b_tree.root,
            "z_root": z_tree.root, "fri": fri, "opens": opens}


def verify_permutation(proof):
    length = proof["length"]
    n, m = _params(length)
    step = m // n
    g = primitive_root_of_unity(n)
    D = coset_domain(m, Fp(COSET_SHIFT))
    a_root, b_root, z_root = proof["a_root"], proof["b_root"], proof["z_root"]

    if not verify_fri(proof["fri"]):
        return False

    # re-derive gamma and the mixing challenges (exactly the prover's order)
    t = Transcript()
    t.absorb_bytes(a_root)
    t.absorb_bytes(b_root)
    gamma = t.challenge_field()
    t.absorb_bytes(z_root)
    a0, a1, a2 = (t.challenge_field() for _ in range(3))

    qidx = fri_query_indices(proof["fri"])
    opens = proof["opens"]

    def row(idx):
        if idx not in opens:
            return None
        av, ap, bv, bp, zv, zp = opens[idx]
        av, bv, zv = Fp(av), Fp(bv), Fp(zv)
        if not (verify_path(a_root, idx, av, ap) and verify_path(b_root, idx, bv, bp)
                and verify_path(z_root, idx, zv, zp)):
            return None
        return av, bv, zv

    for q, j0 in enumerate(qidx):
        layer0 = proof["fri"]["queries"][q][0]
        for base, cp_val in ((j0, Fp(layer0["v_j"])), (j0 + m // 2, Fp(layer0["v_sib"]))):
            k = base % m
            cur = row(k)
            nxt = row((k + step) % m)
            if cur is None or nxt is None:
                return False
            za, zb, zz = cur
            zn = nxt[2]
            trans = zn * (zb + gamma) - zz * (za + gamma)
            invz = (D[k].pow(n) - Fp(1)).inv()
            acc = a0 * trans * (D[k] - g.pow(n - 1)) * invz
            acc = acc + a1 * (zz - Fp(1)) / (D[k] - g.pow(0))
            acc = acc + a2 * (zz - Fp(1)) / (D[k] - g.pow(n - 1))
            if acc != cp_val:
                return False
    return True
