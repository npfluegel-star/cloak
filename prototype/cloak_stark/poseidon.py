"""Poseidon — a STARK-friendly hash — and a zero-knowledge proof of a preimage.

Ordinary hashes (SHA-256, blake2) are built from bit operations that are BRUTAL to express
as field-arithmetic constraints. Poseidon is designed the other way round: it is *nothing
but* field arithmetic, so it drops straight into an AIR. Each round is:

    state -> state + round_constants        (add)
          -> [ s^7 for s in state ]         (S-box: x^7, a permutation of the Goldilocks field)
          -> MDS . state                    (mix: multiply by a fixed invertible matrix)

We use width 3 (one rate lane + two capacity lanes) and hash a single field element:
    H(x) = permutation([x, 0, 0])[0].

THE PROOF (A4's real goal): prove "I know x such that H(x) = y" while revealing NOTHING about
x. The execution trace is the sequence of states through the rounds; x sits in row 0, lane 0,
constrained only by the transitions and the public output y — it has no boundary of its own,
and the ZK blinding (air.py) hides the openings. The verifier learns y, and that *some* x
hashes to it, and nothing more.

The x^7 S-box makes this the highest-degree AIR so far (degree-7 constraints), which is
exactly why the FRI domain has to grow — the first place the degree accounting bites.
"""

from __future__ import annotations

import hashlib

from .field import Fp, P
from .poly import Poly, interpolate
from .air import AIR

WIDTH = 3
ROUNDS = 8                      # => trace length 8 (states s_0..s_7, 7 rounds applied)
MDS = [[Fp(2), Fp(1), Fp(1)],   # a fixed invertible mixing matrix
       [Fp(1), Fp(2), Fp(1)],
       [Fp(1), Fp(1), Fp(2)]]


def _round_constants():
    """Deterministic pseudo-random round constants (public, part of the spec)."""
    rc = []
    for r in range(ROUNDS):
        row = []
        for i in range(WIDTH):
            h = hashlib.blake2b(f"cloak-poseidon-{r}-{i}".encode(), digest_size=8).digest()
            row.append(Fp(int.from_bytes(h, "little")))
        rc.append(row)
    return rc


RC = _round_constants()


def _sbox(v):
    return v.pow(7)


def _mix(state):
    return [sum((MDS[i][j] * state[j] for j in range(WIDTH)), Fp(0)) for i in range(WIDTH)]


def permutation_trace(state):
    """Every intermediate state: trace[0] = input, trace[r+1] = round r applied. len == ROUNDS."""
    s = [Fp(v) for v in state]
    trace = [list(s)]
    for r in range(ROUNDS - 1):
        s = [s[i] + RC[r][i] for i in range(WIDTH)]
        s = [_sbox(v) for v in s]
        s = _mix(s)
        trace.append(list(s))
    return trace


def hash_one(x) -> Fp:
    return permutation_trace([Fp(x), Fp(0), Fp(0)])[-1][0]


# --- the AIR: round constants become public per-row polynomials rc_i(x) ----------
def _rc_polys(n):
    g_pts = list(range(ROUNDS))
    cols = []
    for i in range(WIDTH):
        vals = [RC[r][i] for r in range(ROUNDS)]     # rc at trace rows g^0..g^{n-1}
        cols.append(interpolate(vals))               # public polynomial, verifier recomputes it
    return cols


def preimage_air(y, n_blind=2) -> AIR:
    """Statement: 'I know x with H(x) = y.'  Public: the output y (and the zeroed capacity)."""
    rc_polys = _rc_polys(ROUNDS)

    def transition(cur, nxt, x):
        rc = [rc_polys[i].eval(x) for i in range(WIDTH)]
        added = [cur[i] + rc[i] for i in range(WIDTH)]
        sb = [_sbox(v) for v in added]
        mixed = _mix(sb)
        return [nxt[i] - mixed[i] for i in range(WIDTH)]

    # public boundaries: capacity lanes start at 0; output lane ends at y. x is NOT pinned.
    boundaries = [(1, 0, 0), (2, 0, 0), (0, ROUNDS - 1, int(Fp(y)))]
    return AIR(WIDTH, ROUNDS, transition, boundaries,
               constraint_degree=7, blowup=4, n_blind=n_blind)


def preimage_columns(x):
    """The witness trace: WIDTH columns, ROUNDS rows, from hashing the secret x."""
    trace = permutation_trace([Fp(x), Fp(0), Fp(0)])   # rows
    return [[trace[r][c] for r in range(ROUNDS)] for c in range(WIDTH)]  # -> columns
