"""Scoreboard for A2: FRI, the low-degree test — the heart of a STARK.

Four checks, from the smallest gear to the whole machine:
  1. fri_fold really halves the degree (unit check on the fold gadget itself).
  2. ACCEPT: an honest low-degree codeword verifies.
  3. REJECT (not low degree): corrupt a few points -> honest folding can't reach a
     constant -> the final-layer gate fails.
  4. REJECT (tampering): flip one opened value in a valid proof -> its Merkle path
     no longer checks -> rejected.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.field import Fp
from cloak_stark.fri import fri_domain, fri_fold, prove_fri, verify_fri
from cloak_stark.poly import Poly, interpolate

COEFFS = [3, 1, 4, 1, 5, 9, 2, 6]      # a fixed degree-7 (i.e. degree < 8) polynomial
N = 32                                  # blowup x4 over the size-8 message


def _low_degree_codeword():
    """f evaluated on the size-32 subgroup — a genuine Reed-Solomon codeword."""
    f = Poly(COEFFS)
    return f.evaluate_on_domain(fri_domain(N))


def test_fri_fold_halves_degree():
    domain = fri_domain(N)
    codeword = Poly(COEFFS).evaluate_on_domain(domain)
    alpha = Fp(12345)

    folded = fri_fold(codeword, alpha, domain)          # size 32 -> 16
    assert len(folded) == N // 2

    # The folded codeword is g(y) = f_even(y) + alpha*f_odd(y) on the squared domain.
    g = interpolate(folded)
    expected = Poly([
        COEFFS[0] + alpha * COEFFS[1],
        COEFFS[2] + alpha * COEFFS[3],
        COEFFS[4] + alpha * COEFFS[5],
        COEFFS[6] + alpha * COEFFS[7],
    ])
    assert g == expected
    assert g.degree() == 3                              # was 7, now 3 — halved


def test_fri_accepts_low_degree():
    proof = prove_fri(_low_degree_codeword())
    assert verify_fri(proof) is True


def test_fri_rejects_high_degree():
    cw = _low_degree_codeword()
    # corrupt a few points: the table is no longer any low-degree polynomial's evaluations
    cw[3] = cw[3] + Fp(1)
    cw[10] = cw[10] + Fp(7)
    cw[21] = cw[21] + Fp(123)
    proof = prove_fri(cw)          # prover folds honestly from corrupted data...
    assert verify_fri(proof) is False   # ...final layer isn't constant -> rejected


def test_fri_rejects_random_codeword():
    # a codeword with no low-degree structure at all
    cw = [Fp(7 * i * i + 13 * i + 1) for i in range(N)]
    assert verify_fri(prove_fri(cw)) is False


def test_fri_rejects_tampered_opening():
    proof = prove_fri(_low_degree_codeword())
    assert verify_fri(proof) is True                    # valid before tampering

    # flip one opened value; its Merkle authentication path will no longer check out
    proof["queries"][0][0]["v_j"] = Fp(proof["queries"][0][0]["v_j"]) + Fp(1)
    assert verify_fri(proof) is False
