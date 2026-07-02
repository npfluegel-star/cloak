"""A3 — the first COMPLETE STARK: prove a computation ran correctly, end to end.

This is where everything converges. We take a real computation (a Fibonacci sequence),
and produce a proof that it was executed correctly — that a verifier can check by looking
at only a handful of numbers, never re-running the computation and never seeing the trace.

THE FOUR MOVES (this is the STARK recipe; memorize this shape):

  1. ARITHMETIZE — write the computation as a TRACE (a table of its steps) and interpolate
     that table into a polynomial f, so f(g^i) = step i. The "rules the computation must
     obey" become polynomial CONSTRAINTS:
       * boundary: it started at (1, 1) and ended at the claimed output;
       * transition: every row is the sum of the two before it — f(g^2 x) - f(g x) - f(x) = 0
         on the trace points.

  2. QUOTIENT — here's the whole trick. "Constraint C(x) = 0 at every trace point" is the
     SAME statement as "C(x) is divisible by the vanishing polynomial of those points." So
     divide. If the constraint truly holds, the division is exact and the quotient is a
     LOW-DEGREE polynomial. If the computation cheated ANYWHERE, the division leaves a
     remainder — the 'quotient' is not a polynomial at all, and its degree blows up. This
     is the bridge you asked about: CORRECTNESS becomes LOW-DEGREE-NESS.

  3. COMBINE — mix all the constraint-quotients into ONE composition polynomial CP with
     random Fiat-Shamir weights. CP is low-degree  <=>  ALL constraints hold.

  4. LOW-DEGREE TEST — run FRI (A2!) on CP. FRI accepting == "CP is low-degree" == "the
     computation was correct." A cheat makes CP high-degree and FRI rejects it.

Plus a binding step: at each point FRI probes, the prover opens the committed trace there,
and the verifier RE-DERIVES CP from those trace values — so the low-degree thing FRI tested
is provably the composition of the very trace that was committed, not some unrelated poly.

We evaluate everything on a COSET (shifted domain) disjoint from the trace points, so the
quotient's denominator never hits zero.
"""

from __future__ import annotations

from .field import Fp, GENERATOR, primitive_root_of_unity
from .merkle import MerkleTree, verify_path
from .poly import coset_domain, interpolate
from .fri import fri_query_indices, prove_fri, verify_fri

BLOWUP = 4                 # LDE domain is BLOWUP x the trace length
N_CONSTRAINTS = 4          # 3 boundary (a0, a1, output) + 1 transition
COSET_SHIFT = GENERATOR    # 7 — not a root of unity, so the coset avoids the trace domain


def fib_trace(n: int) -> list:
    """The execution trace of Fibonacci: [1, 1, 2, 3, 5, 8, ...] of length n."""
    a = [Fp(1), Fp(1)]
    for _ in range(n - 2):
        a.append(a[-1] + a[-2])
    return a


def _alphas(trace_root: bytes, k: int) -> list:
    """The constraint-mixing challenges — drawn from the trace commitment (Fiat-Shamir),
    so the prover must fix the whole trace before it learns how the constraints get mixed."""
    from .transcript import Transcript
    t = Transcript()
    t.absorb_bytes(trace_root)
    return [t.challenge_field() for _ in range(k)]


def _composition(x, fx, fgx, fg2x, g, n, output, alphas):
    """CP(x): mix the constraint-quotients. Each quotient is a genuine polynomial IFF its
    constraint holds; on the coset every denominator is nonzero, so this always returns a
    value — but the RESULT is only low-degree when the computation was correct."""
    a0, a1, a2, a3 = alphas
    one = Fp(1)
    # boundary quotients: numerator must vanish at the named trace point, so it divides out
    qb0 = (fx - one) / (x - one)                 # f(g^0) = 1  (a_0)
    qb1 = (fx - one) / (x - g)                   # f(g^1) = 1  (a_1)
    qb_out = (fx - Fp(output)) / (x - g.pow(n - 1))   # f(g^{n-1}) = claimed output
    # transition quotient: f(g^2 x) - f(g x) - f(x) = 0 on the first n-2 trace points.
    # vanishing poly of ALL trace points is x^n - 1; multiply back the 2 points it must
    # NOT enforce (the last two, where Fibonacci wraps) so only the right points divide out.
    p = fg2x - fgx - fx
    Z = x.pow(n) - one
    q_trans = p * (x - g.pow(n - 2)) * (x - g.pow(n - 1)) / Z
    return a0 * qb0 + a1 * qb1 + a2 * qb_out + a3 * q_trans


def prove_stark(trace: list, claimed_output) -> dict:
    n = len(trace)
    m = n * BLOWUP
    step = m // n                            # multiplying by g shifts a coset index by this
    g = primitive_root_of_unity(n)
    D = coset_domain(m, Fp(COSET_SHIFT))

    # 1) ARITHMETIZE: trace -> polynomial, low-degree-extend onto the coset, commit
    f = interpolate([Fp(v) for v in trace]) # f(g^i) = trace[i]
    f_evals = f.evaluate_on_domain(D)
    trace_tree = MerkleTree(f_evals)
    trace_root = trace_tree.root

    # 2) constraint-mixing challenges (after committing the trace)
    alphas = _alphas(trace_root, N_CONSTRAINTS)

    # 3) QUOTIENT + COMBINE: composition polynomial's values on the coset
    cp_evals = [
        _composition(D[k], f_evals[k], f_evals[(k + step) % m],
                     f_evals[(k + 2 * step) % m], g, n, claimed_output, alphas)
        for k in range(m)
    ]

    # 4) LOW-DEGREE TEST: FRI proves CP is low-degree (i.e. the computation was correct)
    fri_proof = prove_fri(cp_evals, domain=D)

    # 5) BIND: open the trace at every FRI query point (and its x, g*x, g^2*x neighbours)
    #    so the verifier can re-derive CP there from the committed trace.
    opens = {}
    for j0 in fri_proof["qidx"]:
        for base in (j0, j0 + m // 2):
            for idx in (base % m, (base + step) % m, (base + 2 * step) % m):
                if idx not in opens:
                    opens[idx] = (int(f_evals[idx]), trace_tree.open(idx))

    return {
        "n": n,
        "output": int(Fp(claimed_output)),
        "trace_root": trace_root,
        "fri": fri_proof,
        "trace_openings": opens,
    }


def verify_stark(proof: dict) -> bool:
    n = proof["n"]
    output = proof["output"]
    m = n * BLOWUP
    step = m // n
    g = primitive_root_of_unity(n)
    D = coset_domain(m, Fp(COSET_SHIFT))
    trace_root = proof["trace_root"]
    fri = proof["fri"]
    opens = proof["trace_openings"]

    # 1) CP must be low-degree. This single check catches ANY violated constraint.
    if not verify_fri(fri):
        return False

    # 2) re-derive the mixing challenges and the query points (trustlessly)
    alphas = _alphas(trace_root, N_CONSTRAINTS)
    qidx = fri_query_indices(fri)

    # 3) at each probed point, re-derive CP from the COMMITTED trace and check it matches
    #    the value FRI actually tested — binding the low-degree poly to this exact trace.
    for q, j0 in enumerate(qidx):
        layer0 = fri["queries"][q][0]
        for base, cp_val in ((j0, Fp(layer0["v_j"])), (j0 + m // 2, Fp(layer0["v_sib"]))):
            k = base % m
            vals = []
            for idx in (k, (k + step) % m, (k + 2 * step) % m):
                if idx not in opens:
                    return False
                v, path = opens[idx]
                v = Fp(v)
                if not verify_path(trace_root, idx, v, path):
                    return False
                vals.append(v)
            fx, fgx, fg2x = vals
            if _composition(D[k], fx, fgx, fg2x, g, n, output, alphas) != cp_val:
                return False
    return True
