"""FRI — the low-degree test. THE HEART of a STARK.

WHAT PROBLEM IT SOLVES (literacy):
A STARK reduces "my computation ran correctly" to a single, strange-sounding claim:
"this polynomial has LOW DEGREE." (Why that's equivalent is A3's job — the AIR.) So the
whole proof system hinges on one gadget: a way to convince a verifier that a giant list of
numbers really is the evaluation table of a low-degree polynomial — *without* sending the
polynomial, and while the verifier only ever looks at a HANDFUL of the numbers. That gadget
is FRI (Fast Reed-Solomon Interactive Oracle Proof of Proximity).

WHY LOW DEGREE IS THE WHOLE GAME:
Encode d numbers as a degree-<d polynomial and write out its values on a domain of size
N = blowup*d (say 4d). That's a Reed-Solomon codeword. Its magic property: any TWO distinct
degree-<d polynomials disagree on at least N-d of the N points — i.e. a genuine low-degree
codeword and a "cheating" table that isn't low-degree are FAR APART (differ almost
everywhere). So if a prover is lying, a few random spot-checks will catch a disagreement
with overwhelming odds. Low-degree-ness is a global property you can police with local peeks.

THE MECHANISM — fold, commit, query:
  * FOLD. Any polynomial splits into even and odd parts: f(x) = f_even(x^2) + x*f_odd(x^2).
    The verifier sends ONE random alpha; we combine the halves into f'(y) = f_even(y) +
    alpha*f_odd(y) — HALF the degree, on a HALF-size domain. In evaluation form the fold is
    purely local: the pair (x, -x) lives at indices i and i+N/2 (because w^(N/2) = -1), and
        f'(x^2) = (f(x) + f(-x))/2  +  alpha * (f(x) - f(-x))/(2x).
    Fold again, and again: degree 8 -> 4 -> 2 -> 1. After log2(d) folds it must be a CONSTANT.
  * COMMIT. Merkle-commit each layer's codeword; absorb the root into the transcript BEFORE
    drawing that layer's alpha (Fiat-Shamir discipline — wrong order = forgeable proof).
  * QUERY. Fiat-Shamir picks random positions. At each, open f(x) and f(-x) with Merkle
    paths and check the fold relation ties every layer to the next. A codeword that ISN'T
    low-degree either fails a fold check or fails the "final layer is constant" gate.

That's it. This one file is why the toolbox exists.
"""

from __future__ import annotations

from .field import Fp, primitive_root_of_unity
from .merkle import MerkleTree, verify_path
from .transcript import Transcript

TWO = Fp(2)


def fri_domain(n: int, shift=Fp(1)) -> list:
    """The evaluation domain: the size-n subgroup {w^0, ..., w^(n-1)}, optionally shifted
    by `shift` to form a COSET {shift*w^0, ..., shift*w^(n-1)}. The sibling of index i (the
    point -x paired with x) is index i + n/2, since w^(n/2) = -1 — true for a coset too.
    STARKs run FRI on a coset so the domain stays disjoint from the trace points."""
    w = primitive_root_of_unity(n)
    s = Fp(shift)
    return [s * w.pow(i) for i in range(n)]


def fri_fold(codeword: list, alpha, domain: list) -> list:
    """One FRI fold: collapse a size-N codeword into size N/2 using challenge `alpha`.

    Pair up x = domain[i] with -x = domain[i + N/2], set y = x^2, and combine:
        f_even(y) = (f(x) + f(-x)) / 2
        f_odd(y)  = (f(x) - f(-x)) / (2x)
        f'(y)     = f_even(y) + alpha * f_odd(y)
    The output is the evaluation table of a HALF-degree polynomial on the SQUARED domain."""
    n = len(codeword)
    half = n // 2
    alpha = Fp(alpha)
    out = []
    for i in range(half):
        x = domain[i]
        fx, fnx = Fp(codeword[i]), Fp(codeword[i + half])
        f_even = (fx + fnx) / TWO
        f_odd = (fx - fnx) / (TWO * x)
        out.append(f_even + alpha * f_odd)
    return out


def prove_fri(codeword: list, domain: list = None, n_queries: int = 16,
              final_size: int = 4) -> dict:
    """Commit-fold-query. Returns a proof dict a verifier can check WITHOUT the codeword.

    `codeword` must be a low-degree polynomial's values on `domain` (defaults to the plain
    size-N subgroup; pass a coset for a STARK). We fold (and Merkle-commit) until the layer
    shrinks to `final_size`, which — if the input really was low-degree — is a constant we
    send in the clear."""
    n0 = len(codeword)
    dom = list(domain) if domain is not None else fri_domain(n0)
    shift = dom[0]                         # coset shift; 1 for the plain subgroup
    t = Transcript()

    layers = []           # one per committed (folded-from) layer
    cw = [Fp(v) for v in codeword]
    d = dom
    while len(cw) > final_size:
        tree = MerkleTree(cw)
        t.absorb_bytes(tree.root)          # commit this layer...
        alpha = t.challenge_field()        # ...THEN draw its folding challenge
        layers.append({"codeword": cw, "tree": tree, "root": tree.root})
        cw = fri_fold(cw, alpha, d)
        d = [p * p for p in d[: len(d) // 2]]   # squared domain, half the size

    final = cw
    for v in final:                        # bind the final layer before choosing queries
        t.absorb_field(v)

    half0 = n0 // 2
    qidx = [t.challenge_index(half0) for _ in range(n_queries)]
    queries = []
    for j0 in qidx:
        opening = []
        for layer in layers:
            half = len(layer["codeword"]) // 2
            j = j0 % half                  # this query's index at this layer
            opening.append({
                "v_j": layer["codeword"][j],
                "path_j": layer["tree"].open(j),
                "v_sib": layer["codeword"][j + half],
                "path_sib": layer["tree"].open(j + half),
            })
        queries.append(opening)

    return {
        "n0": n0,
        "shift": int(shift),
        "final_size": final_size,
        "n_queries": n_queries,
        "roots": [layer["root"] for layer in layers],
        "final": final,
        "queries": queries,
        "qidx": qidx,                      # query indices (prover convenience; verifier re-derives)
    }


def fri_query_indices(proof: dict) -> list:
    """Re-derive the query indices from the proof's transcript alone (roots + final layer).
    Lets a caller (e.g. a STARK) learn WHERE FRI probed without trusting the prover."""
    t = Transcript()
    for root in proof["roots"]:
        t.absorb_bytes(root)
        t.challenge_field()                # draw-and-discard to keep the transcript in sync
    for v in proof["final"]:
        t.absorb_field(Fp(v))
    half0 = proof["n0"] // 2
    return [t.challenge_index(half0) for _ in range(proof["n_queries"])]


def verify_fri(proof: dict) -> bool:
    """Check a FRI proof. Returns True iff the committed codeword is (close to) low-degree
    AND every opening is authentic. The verifier NEVER trusts the prover's challenges or
    indices — it re-derives them from the transcript, which is the whole point."""
    n0 = proof["n0"]
    roots = proof["roots"]
    final = [Fp(v) for v in proof["final"]]
    n_queries = proof["n_queries"]

    # (1) LOW-DEGREE GATE: a genuine degree-<d codeword folds down to a constant.
    if any(v != final[0] for v in final):
        return False

    # Rebuild each layer's domain (verifier does this itself; nothing to trust).
    domains = []
    dom = fri_domain(n0, Fp(proof["shift"]))
    for _ in roots:
        domains.append(dom)
        dom = [d * d for d in dom[: len(dom) // 2]]

    # Replay the transcript to recover the SAME alphas and query indices the prover used.
    t = Transcript()
    alphas = []
    for root in roots:
        t.absorb_bytes(root)
        alphas.append(t.challenge_field())
    for v in final:
        t.absorb_field(v)

    half0 = n0 // 2
    for q in range(n_queries):
        j0 = t.challenge_index(half0)
        opening = proof["queries"][q]
        for k, op in enumerate(opening):
            half = len(domains[k]) // 2
            j = j0 % half
            v_j, v_sib = Fp(op["v_j"]), Fp(op["v_sib"])

            # (2) AUTHENTICITY: both opened values really sit in the committed layer.
            if not verify_path(roots[k], j, v_j, op["path_j"]):
                return False
            if not verify_path(roots[k], j + half, v_sib, op["path_sib"]):
                return False

            # (3) FOLD CONSISTENCY: this layer folds to the claimed value in the next layer.
            x = domains[k][j]
            folded = (v_j + v_sib) / TWO + alphas[k] * (v_j - v_sib) / (TWO * x)
            if k + 1 < len(opening):
                nxt = opening[k + 1]
                half_next = len(domains[k + 1]) // 2
                expected = Fp(nxt["v_j"]) if j < half_next else Fp(nxt["v_sib"])
            else:
                expected = final[j]        # last fold lands in the constant final layer
            if folded != expected:
                return False
    return True
