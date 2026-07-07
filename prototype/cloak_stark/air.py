"""A general AIR (Algebraic Intermediate Representation) STARK — multi-column, with ZK.

A3's `stark.py` hard-wired one computation (Fibonacci, single column). To prove anything
richer — a hash, a matmul — we need the general shape:

  * a trace of `w` COLUMNS x `n` ROWS,
  * a TRANSITION rule relating each row to the next  (transition(cur, nxt) == 0),
  * BOUNDARY facts pinning specific cells (public inputs/outputs),

and the same STARK recipe as before: interpolate each column, low-degree-extend onto a
coset, turn every constraint into a quotient (polynomial iff the constraint holds), mix
into one composition polynomial, and FRI-test it. A cheat makes some quotient non-polynomial
→ CP high-degree → FRI rejects.

ZERO-KNOWLEDGE (the A4 upgrade): the plain proof leaks the trace — enough query openings
interpolate the columns and recover any secret witness. We BLIND: add r_c(x)*Z_H(x) to each
column polynomial, where Z_H(x) = x^n - 1 vanishes on the trace domain. On the trace points
the columns are UNCHANGED (so every constraint still holds), but on the coset — the only
place the verifier ever looks — they're randomized. With enough blinding terms, the openings
are pure noise and reveal nothing about the witness.
"""

from __future__ import annotations

import random

from .field import Fp, GENERATOR, P, batch_inverse, primitive_root_of_unity
from .merkle import MerkleTree, verify_path
from .poly import Poly, coset_domain, interpolate
from .fri import prove_fri, verify_fri, fri_query_indices

COSET_SHIFT = GENERATOR


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


class AIR:
    """A public statement: 'there exists a trace of this shape obeying these rules'.

    transition(cur, nxt) -> list[Fp]: constraints that must be 0 for every consecutive
        row pair (rows 0..n-2). cur/nxt are length-w lists of Fp.
    boundaries: list of (col, row, value) cells that must hold (public inputs/outputs).
    constraint_degree: the max multiplicative degree of `transition` in the trace cells
        (1 for linear, 7 for an x^7 S-box) — used to size the FRI domain.
    """

    def __init__(self, width, length, transition, boundaries,
                 constraint_degree=1, blowup=4, n_blind=0, point_constraints=None):
        self.w = width
        self.n = length
        self.transition = transition
        self.boundaries = list(boundaries)
        # point constraints: (row, fn) where fn(row_cells) must be 0 at that single row.
        # Unlike boundaries (linear cell == value), fn can be nonlinear (e.g. acc^2 - Y),
        # which is what a square activation needs.
        self.point_constraints = list(point_constraints or [])
        self.constraint_degree = constraint_degree
        self.blowup = blowup
        self.n_blind = n_blind
        self.g = primitive_root_of_unity(length)
        # FRI must certify degree up to the composition degree; size the coset for it.
        cp_deg = constraint_degree * (length + n_blind) + length
        self.m = blowup * _next_pow2(cp_deg + 1)
        self.step = self.m // length
        self.domain = coset_domain(self.m, Fp(COSET_SHIFT))

    # ---- the shared constraint->composition map (identical for prover & verifier) ----
    def _n_trans(self):
        zero_row = [Fp(0)] * self.w
        return len(self.transition(zero_row, zero_row, Fp(1)))

    def _composition(self, x, cur, nxt, alphas):
        g, n = self.g, self.n
        Z = x.pow(n) - Fp(1)                      # vanishes on the whole trace domain
        last = x - g.pow(n - 1)                    # the one row a 2-row transition can't reach
        terms = []
        # transition quotients: enforced on rows 0..n-2. `x` is passed so constraints can
        # read public position-dependent values (e.g. Poseidon's per-row round constants).
        for t in self.transition(cur, nxt, x):
            terms.append(t * last / Z)
        # boundary quotients: (f_col(x) - value) / (x - g^row)
        for (col, row, val) in self.boundaries:
            terms.append((cur[col] - Fp(val)) / (x - g.pow(row)))
        # point-constraint quotients: fn(row) / (x - g^row) — fn may be nonlinear
        for (row, fn) in self.point_constraints:
            terms.append(fn(cur) / (x - g.pow(row)))
        return sum((a * q for a, q in zip(alphas, terms)), Fp(0))

    def n_constraints(self):
        return self._n_trans() + len(self.boundaries) + len(self.point_constraints)


def _alphas(roots, k):
    from .transcript import Transcript
    t = Transcript()
    for r in roots:
        t.absorb_bytes(r)
    return [t.challenge_field() for _ in range(k)]


def _blind(poly: Poly, n: int, n_blind: int, rng) -> Poly:
    """Add r(x) * (x^n - 1): unchanged on the trace domain, randomized off it."""
    if n_blind <= 0:
        return poly
    z_h = Poly([-1] + [0] * (n - 1) + [1])         # x^n - 1
    r = Poly([rng.randrange(P) for _ in range(n_blind)])
    return poly + r * z_h


def prove_air(air: AIR, columns, seed=None) -> dict:
    rng = random.Random(seed)
    n, m, step, D = air.n, air.m, air.step, air.domain

    # 1) each column -> polynomial, blinded for ZK, low-degree-extended onto the coset.
    #    The LDE uses the NTT-based coset evaluation (O(m log m)), the prover's hot path.
    polys = [_blind(interpolate([Fp(v) for v in col]), n, air.n_blind, rng) for col in columns]
    col_evals = [pz.evaluate_on_coset(m, COSET_SHIFT) for pz in polys]
    trees = [MerkleTree(ev) for ev in col_evals]
    roots = [tr.root for tr in trees]

    # 2) mixing challenges, then the composition polynomial's values on the coset.
    #    All constraint denominators are PUBLIC (depend only on x), so batch-invert them once
    #    across the whole coset instead of dividing at every point.
    alphas = _alphas(roots, air.n_constraints())
    n_trans = air._n_trans()
    g, one = air.g, Fp(1)
    inv_Z = batch_inverse([D[k].pow(n) - one for k in range(m)])            # 1 / (x^n - 1)
    last = [D[k] - g.pow(n - 1) for k in range(m)]                          # transition's kept factor
    rows = {row for (_, row, _) in air.boundaries} | {row for (row, _) in air.point_constraints}
    inv_bound = {row: batch_inverse([D[k] - g.pow(row) for k in range(m)]) for row in rows}

    cp_evals = []
    for k in range(m):
        cur = [col_evals[c][k] for c in range(air.w)]
        nxt = [col_evals[c][(k + step) % m] for c in range(air.w)]
        acc = Fp(0)
        tq = last[k] * inv_Z[k]                                            # (x - g^{n-1}) / (x^n - 1)
        for j, t in enumerate(air.transition(cur, nxt, D[k])):
            acc = acc + alphas[j] * t * tq
        bi = n_trans
        for (col, row, val) in air.boundaries:
            acc = acc + alphas[bi] * (cur[col] - Fp(val)) * inv_bound[row][k]
            bi += 1
        for (row, fn) in air.point_constraints:
            acc = acc + alphas[bi] * fn(cur) * inv_bound[row][k]
            bi += 1
        cp_evals.append(acc)

    # 3) FRI proves CP is low-degree == every constraint held
    fri_proof = prove_fri(cp_evals, domain=D)

    # 4) bind: open every column at each query point (and its next-row neighbour)
    opens = {}
    for j0 in fri_proof["qidx"]:
        for base in (j0, j0 + m // 2):
            for idx in (base % m, (base + step) % m):
                if idx not in opens:
                    opens[idx] = [(int(col_evals[c][idx]), trees[c].open(idx))
                                  for c in range(air.w)]

    return {"roots": roots, "fri": fri_proof, "opens": opens}


def verify_air(air: AIR, proof: dict) -> bool:
    n, m, step, D = air.n, air.m, air.step, air.domain
    roots, fri, opens = proof["roots"], proof["fri"], proof["opens"]

    # 1) CP low-degree (catches any violated constraint)
    if not verify_fri(fri):
        return False

    # 2) re-derive challenges and probe points trustlessly
    alphas = _alphas(roots, air.n_constraints())
    qidx = fri_query_indices(fri)

    def read_row(idx):
        """Fetch + Merkle-check every column at a row; returns the row or None."""
        if idx not in opens:
            return None
        row = []
        for c in range(air.w):
            v, path = opens[idx][c]
            v = Fp(v)
            if not verify_path(roots[c], idx, v, path):
                return None
            row.append(v)
        return row

    # 3) at each probe, re-derive CP from the committed trace and match FRI's value
    for q, j0 in enumerate(qidx):
        layer0 = fri["queries"][q][0]
        for base, cp_val in ((j0, Fp(layer0["v_j"])), (j0 + m // 2, Fp(layer0["v_sib"]))):
            k = base % m
            cur = read_row(k)
            nxt = read_row((k + step) % m)
            if cur is None or nxt is None:
                return False
            if air._composition(D[k], cur, nxt, alphas) != cp_val:
                return False
    return True
