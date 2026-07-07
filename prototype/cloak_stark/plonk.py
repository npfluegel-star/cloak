"""A minimal PLONK — arithmetic circuits with copy constraints, proven by our STARK/FRI.

This unifies everything: a general arithmetic circuit is a list of gates, each obeying the
universal PLONK gate identity

    q_L*a + q_R*b + q_M*(a*b) + q_O*c + q_C = 0

(so a gate can add, multiply, scalar-multiply, or pin a public value, by choosing selectors),
plus COPY CONSTRAINTS that wire one gate's output to another's input — enforced by a permutation
grand product. With gates (including the multiply for a square activation) and copy constraints
(to bind hidden intermediates across layers), a whole multi-layer network becomes one circuit and
one proof, with x, the hidden activations, and everything between them committed but never revealed.

Two rounds of Fiat-Shamir: commit the witness (a,b,c) -> draw beta,gamma for the permutation ->
build & commit the grand-product column Z -> draw the constraint-mixing alphas -> FRI.
"""

from __future__ import annotations

import random

from .field import Fp, P, batch_inverse, primitive_root_of_unity
from .merkle import MerkleTree, verify_path
from .poly import Poly, coset_domain, interpolate
from .transcript import Transcript
from .fri import prove_fri, verify_fri, fri_query_indices
from .air import COSET_SHIFT

BLOWUP = 4
N_BLIND = 8            # witness-blinding terms -> the hidden intermediates stay hidden (ZK)


def _next_pow2(x):
    p = 1
    while p < x:
        p <<= 1
    return p


def _domain_size(n):
    # composition degree ~ 4*(n + blinding); size the coset to certify it
    return BLOWUP * _next_pow2(4 * (n + N_BLIND) + 1)


def _lde(col, m):
    return interpolate([Fp(v) for v in col]).evaluate_on_coset(m, Fp(COSET_SHIFT))


def _lde_blinded(col, m, n, rng):
    """LDE a WITNESS column with r(x)*(x^n-1) added: unchanged on the trace rows (constraints
    still hold) but randomized on the coset, so the query openings reveal nothing."""
    poly = interpolate([Fp(v) for v in col])
    if N_BLIND > 0:
        z_h = Poly([-1] + [0] * (n - 1) + [1])
        poly = poly + Poly([rng.randrange(P) for _ in range(N_BLIND)]) * z_h
    return poly.evaluate_on_coset(m, Fp(COSET_SHIFT))


class Circuit:
    """A PLONK circuit: n gates (selectors), a witness (a,b,c), and copy-constraint wires."""

    def __init__(self, n):
        self.n = n
        self.qL = [0] * n
        self.qR = [0] * n
        self.qM = [0] * n
        self.qO = [0] * n
        self.qC = [0] * n
        self.a = [0] * n
        self.b = [0] * n
        self.c = [0] * n
        self._cells = [(col, i) for col in range(3) for i in range(n)]  # ordering for ids
        self._groups = []            # each is a list of (col, row) cells that must be equal

    def wire(self, *cells):
        """Declare that these (col, row) cells all hold the same value (a copy constraint)."""
        self._groups.append(list(cells))

    # id of a cell as a distinct field element
    def _id(self, col, row):
        return col * self.n + row

    def permutation(self):
        """Build sigma (as id lists per column) from the wire groups: each cell maps to the next
        cell in its equality cycle (identity if unwired)."""
        nxt = {}                     # cell -> next cell in its cycle
        for group in self._groups:
            for i, cell in enumerate(group):
                nxt[cell] = group[(i + 1) % len(group)]
        sa, sb, sc = [], [], []
        for row in range(self.n):
            for col, out in ((0, sa), (1, sb), (2, sc)):
                partner = nxt.get((col, row), (col, row))
                out.append(self._id(*partner))
        return sa, sb, sc

    def ids(self):
        n = self.n
        return ([self._id(0, i) for i in range(n)],
                [self._id(1, i) for i in range(n)],
                [self._id(2, i) for i in range(n)])


def prove_plonk(ckt: Circuit, seed=None) -> dict:
    n = ckt.n
    m = _domain_size(n)
    step = m // n
    g = primitive_root_of_unity(n)
    D = coset_domain(m, Fp(COSET_SHIFT))
    rng = random.Random(seed)

    # ROUND 1: commit the (blinded) witness columns
    t = Transcript()
    a_ev = _lde_blinded(ckt.a, m, n, rng)
    b_ev = _lde_blinded(ckt.b, m, n, rng)
    c_ev = _lde_blinded(ckt.c, m, n, rng)
    wt = [MerkleTree(a_ev), MerkleTree(b_ev), MerkleTree(c_ev)]
    for tree in wt:
        t.absorb_bytes(tree.root)
    beta, gamma = t.challenge_field(), t.challenge_field()

    # permutation preprocessing (public)
    ida, idb, idc = ckt.ids()
    sa, sb, sc = ckt.permutation()

    # ROUND 2: build the grand-product column Z from the copy-constraint permutation
    def term(w, label):
        return Fp(w) + beta * Fp(label) + gamma

    z = [Fp(1)]
    for i in range(n - 1):
        num = term(ckt.a[i], ida[i]) * term(ckt.b[i], idb[i]) * term(ckt.c[i], idc[i])
        den = term(ckt.a[i], sa[i]) * term(ckt.b[i], sb[i]) * term(ckt.c[i], sc[i])
        z.append(z[-1] * num / den)
    z_ev = _lde_blinded(z, m, n, rng)
    zt = MerkleTree(z_ev)
    t.absorb_bytes(zt.root)
    a0, a1, a2 = (t.challenge_field() for _ in range(3))

    # public selector / id / sigma polynomials on the coset (verifier recomputes these)
    qL, qR, qM, qO, qC = (_lde(getattr(ckt, q), m) for q in ("qL", "qR", "qM", "qO", "qC"))
    IDA, IDB, IDC = _lde(ida, m), _lde(idb, m), _lde(idc, m)
    SA, SB, SC = _lde(sa, m), _lde(sb, m), _lde(sc, m)

    inv_ZH = batch_inverse([D[k].pow(n) - Fp(1) for k in range(m)])
    inv_x1 = batch_inverse([D[k] - Fp(1) for k in range(m)])

    cp = []
    for k in range(m):
        a, b, c, z0 = a_ev[k], b_ev[k], c_ev[k], z_ev[k]
        zg = z_ev[(k + step) % m]
        gate = qL[k] * a + qR[k] * b + qM[k] * a * b + qO[k] * c + qC[k]
        num = (a + beta * IDA[k] + gamma) * (b + beta * IDB[k] + gamma) * (c + beta * IDC[k] + gamma)
        den = (a + beta * SA[k] + gamma) * (b + beta * SB[k] + gamma) * (c + beta * SC[k] + gamma)
        perm = zg * den - z0 * num
        acc = a0 * gate * inv_ZH[k] + a1 * perm * inv_ZH[k] + a2 * (z0 - Fp(1)) * inv_x1[k]
        cp.append(acc)

    fri = prove_fri(cp, domain=D)

    opens = {}
    for j0 in fri["qidx"]:
        for base in (j0, j0 + m // 2):
            for idx in (base % m, (base + step) % m):
                if idx not in opens:
                    opens[idx] = (int(a_ev[idx]), wt[0].open(idx),
                                  int(b_ev[idx]), wt[1].open(idx),
                                  int(c_ev[idx]), wt[2].open(idx),
                                  int(z_ev[idx]), zt.open(idx))

    return {"roots": [wt[0].root, wt[1].root, wt[2].root], "z_root": zt.root,
            "fri": fri, "opens": opens}


def verify_plonk(ckt: Circuit, proof: dict) -> bool:
    n = ckt.n
    m = _domain_size(n)
    step = m // n
    D = coset_domain(m, Fp(COSET_SHIFT))
    roots, z_root = proof["roots"], proof["z_root"]

    if not verify_fri(proof["fri"]):
        return False

    t = Transcript()
    for r in roots:
        t.absorb_bytes(r)
    beta, gamma = t.challenge_field(), t.challenge_field()
    t.absorb_bytes(z_root)
    a0, a1, a2 = (t.challenge_field() for _ in range(3))

    # recompute the public polynomials on the coset
    ida, idb, idc = ckt.ids()
    sa, sb, sc = ckt.permutation()
    qL, qR, qM, qO, qC = (_lde(getattr(ckt, q), m) for q in ("qL", "qR", "qM", "qO", "qC"))
    IDA, IDB, IDC = _lde(ida, m), _lde(idb, m), _lde(idc, m)
    SA, SB, SC = _lde(sa, m), _lde(sb, m), _lde(sc, m)

    qidx = fri_query_indices(proof["fri"])
    opens = proof["opens"]

    def row(idx):
        if idx not in opens:
            return None
        av, ap, bv, bp, cv, cp_, zv, zp = opens[idx]
        av, bv, cv, zv = Fp(av), Fp(bv), Fp(cv), Fp(zv)
        if not (verify_path(roots[0], idx, av, ap) and verify_path(roots[1], idx, bv, bp)
                and verify_path(roots[2], idx, cv, cp_) and verify_path(z_root, idx, zv, zp)):
            return None
        return av, bv, cv, zv

    for q, j0 in enumerate(qidx):
        layer0 = proof["fri"]["queries"][q][0]
        for base, cp_val in ((j0, Fp(layer0["v_j"])), (j0 + m // 2, Fp(layer0["v_sib"]))):
            k = base % m
            cur = row(k)
            nxt = row((k + step) % m)
            if cur is None or nxt is None:
                return False
            a, b, c, z0 = cur
            zg = nxt[3]
            gate = qL[k] * a + qR[k] * b + qM[k] * a * b + qO[k] * c + qC[k]
            num = (a + beta * IDA[k] + gamma) * (b + beta * IDB[k] + gamma) * (c + beta * IDC[k] + gamma)
            den = (a + beta * SA[k] + gamma) * (b + beta * SB[k] + gamma) * (c + beta * SC[k] + gamma)
            perm = zg * den - z0 * num
            inv_ZH = (D[k].pow(n) - Fp(1)).inv()
            acc = a0 * gate * inv_ZH + a1 * perm * inv_ZH + a2 * (z0 - Fp(1)) / (D[k] - Fp(1))
            if acc != cp_val:
                return False
    return True
