"""Poseidon — a STARK-friendly hash — and a zero-knowledge proof of a preimage.

Hardened from the earlier all-full-rounds toy to the REAL Poseidon structure:

  * width t = 3 (one rate lane + two capacity lanes);
  * R_F full rounds, split R_F/2 at the start and R_F/2 at the end;
  * R_P PARTIAL rounds in the middle (the S-box hits only lane 0 — this is Poseidon's
    efficiency trick: partial rounds are cheap but still mix via the MDS layer);
  * S-box x^7 (7 is coprime to p-1, so it's a permutation of the Goldilocks field);
  * a CAUCHY MDS matrix M[i][j] = 1/(i + j + 3) — Cauchy matrices are always MDS, giving
    maximal diffusion (every partial round's single S-box spreads across all lanes).

Each round: state += round_constants; S-box (all lanes if full, lane 0 only if partial);
state = MDS . state.

H(x) = permutation([x, 0, 0])[0].

THE PROOF: "I know x such that H(x) = y" while revealing nothing about x. The trace is the
sequence of states; x sits in row 0 lane 0, constrained only by the transitions and the public
output y, and the ZK blinding (air.py) hides the openings.

Honesty note: the round structure, S-box, and MDS are the real Poseidon construction. The exact
round counts (R_F, R_P) and constants come from a security-driven parameter generator; here we
use standard-shaped values and deterministic constants — the construction is faithful, the
specific parameters are not independently security-vetted.
"""

from __future__ import annotations

import hashlib

from .field import Fp
from .poly import interpolate
from .air import AIR

WIDTH = 3
R_F = 8                       # full rounds (R_F/2 before + R_F/2 after the partial rounds)
R_P = 23                      # partial rounds
ROUNDS = R_F + R_P            # 31 rounds -> trace length ROUNDS + 1 = 32 (a power of two)
N = ROUNDS + 1
HALF_F = R_F // 2

# Cauchy MDS matrix: M[i][j] = 1/(i + j + 3) — always MDS, hence maximal diffusion.
MDS = [[Fp(i + j + 3).inv() for j in range(WIDTH)] for i in range(WIDTH)]


def _is_full(r: int) -> bool:
    return r < HALF_F or r >= HALF_F + R_P


def _round_constants():
    rc = []
    for r in range(ROUNDS):
        row = []
        for i in range(WIDTH):
            h = hashlib.blake2b(f"cloak-poseidon-v2-{r}-{i}".encode(), digest_size=8).digest()
            row.append(Fp(int.from_bytes(h, "little")))
        rc.append(row)
    return rc


RC = _round_constants()


def _sbox(v):
    return v.pow(7)


def _mix(state):
    return [sum((MDS[i][j] * state[j] for j in range(WIDTH)), Fp(0)) for i in range(WIDTH)]


def permutation_trace(state):
    """Every intermediate state: trace[0] = input, trace[r+1] = round r applied. len == N."""
    s = [Fp(v) for v in state]
    trace = [list(s)]
    for r in range(ROUNDS):
        y = [s[i] + RC[r][i] for i in range(WIDTH)]
        if _is_full(r):
            sb = [_sbox(v) for v in y]
        else:
            sb = [_sbox(y[0]), y[1], y[2]]      # partial round: S-box lane 0 only
        s = _mix(sb)
        trace.append(list(s))
    return trace


def hash_one(x) -> Fp:
    return permutation_trace([Fp(x), Fp(0), Fp(0)])[-1][0]


# --- the AIR: round constants + the full/partial selector become public polynomials -------
def _public_polys():
    rc_polys = []
    for i in range(WIDTH):
        vals = [RC[r][i] if r < ROUNDS else Fp(0) for r in range(N)]
        rc_polys.append(interpolate(vals))
    full_poly = interpolate([Fp(1 if (r < ROUNDS and _is_full(r)) else 0) for r in range(N)])
    return rc_polys, full_poly


def preimage_air(y, n_blind=2) -> AIR:
    """Statement: 'I know x with H(x) = y.'  Public: the output y (and the zeroed capacity)."""
    rc_polys, full_poly = _public_polys()

    def transition(cur, nxt, x):
        rc = [rc_polys[i].eval(x) for i in range(WIDTH)]
        full = full_poly.eval(x)
        y_lane = [cur[i] + rc[i] for i in range(WIDTH)]
        # lane 0 always S-boxed; lanes 1,2 S-boxed only in full rounds (full=1)
        sb = [_sbox(y_lane[0])]
        for i in (1, 2):
            sb.append(full * _sbox(y_lane[i]) + (Fp(1) - full) * y_lane[i])
        mixed = [sum((MDS[i][j] * sb[j] for j in range(WIDTH)), Fp(0)) for i in range(WIDTH)]
        return [nxt[i] - mixed[i] for i in range(WIDTH)]

    boundaries = [(1, 0, 0), (2, 0, 0), (0, N - 1, int(Fp(y)))]
    return AIR(WIDTH, N, transition, boundaries, constraint_degree=7, blowup=4, n_blind=n_blind)


def preimage_columns(x):
    """The witness trace: WIDTH columns, N rows, from hashing the secret x."""
    trace = permutation_trace([Fp(x), Fp(0), Fp(0)])
    return [[trace[r][c] for r in range(N)] for c in range(WIDTH)]
