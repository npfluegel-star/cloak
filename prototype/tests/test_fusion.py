"""Scoreboard for THE FUSION (toy scale): verifiable AND confidential nonlinear inference.

The north star was: run a nonlinear computation on encrypted data (confidential) and prove it was
done correctly (verifiable). These prove the FHE ring operations IN-CIRCUIT:
  1. the nonlinear op alone: a homomorphic multiply + rescale, e = floor(t*h*h/q);
  2. a full confidential nonlinear NEURON: MAC (mod q) -> square-rescale, composed in one proof
     with the intermediate ciphertext coefficient bound across the two steps by copy constraints.

Toy scale (q < field size) so the modular arithmetic fits one field element; real q > p needs
multi-limb encoding (the genuine research wall). But the fusion mechanism is real and end-to-end.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.circuit import (build_fhe_mul_rescale_circuit,
                                 build_confidential_nonlinear_neuron_circuit,
                                 build_confidential_network_circuit,
                                 confidential_network_ref, build_bigmul_circuit,
                                 build_bigmul_modq_circuit,
                                 build_multilimb_nonlinear_circuit)
from cloak_stark.field import P
from cloak_stark.plonk import prove_plonk, verify_plonk


def test_verifiable_nonlinear_fhe_op():
    for h, k, t in [(50, 8, 17), (200, 8, 17), (7, 6, 5)]:
        ck, e = build_fhe_mul_rescale_circuit(h, h, k, t)   # square: c == cp == h
        assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
        assert e == (t * h * h) // (1 << k)                 # correct product-and-rescale


def test_confidential_nonlinear_neuron_in_circuit():
    cs, ws, k, t = [100, 250, 7, 64], [3, 1, 5, 2], 8, 17
    ck, e = build_confidential_nonlinear_neuron_circuit(cs, ws, k, t)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    q = 1 << k
    h = sum(w * c for w, c in zip(ws, cs)) % q
    assert e == (t * h * h) // q                            # MAC-reduce then square-rescale, proven


def test_full_confidential_nonlinear_network_in_circuit():
    # the north star: a whole nonlinear 2-layer network proven correct on encrypted data
    cs, W1, W2, k, t = [100, 250], [[3, 1]], [[2]], 8, 17
    ck, y = build_confidential_network_circuit(cs, W1, W2, k, t)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    assert y == confidential_network_ref(cs, W1, W2, k, t)   # layer2(square(layer1(cs))), all in-circuit


def test_multilimb_modmul_beyond_the_field():
    # THE research wall: modular multiply where the modulus q > the field prime p, so the operands
    # do not fit one field element. Multi-limb (base 2^w) makes it fit; this is what real q needs.
    w, L = 17, 4
    q = 1 << (w * L)                                         # 2^68 > p (~2^64)
    assert q > P
    x, y = (1 << 66) + 12345, (1 << 65) + 999               # both larger than the field prime
    ck, z = build_bigmul_circuit(x, y, w, L)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    assert z == (x * y) % q                                  # correct multi-limb modular product


def test_multilimb_modmul_arbitrary_modulus():
    # the general case: an ARBITRARY (non-power-of-two) modulus q > p, via the identity
    # x*y = k*q + z with a multi-limb z < q comparison. Completes real-q modular arithmetic.
    w, L = 22, 3
    q = (1 << 65) + (1 << 33) + 7                            # arbitrary, > p
    assert q > P
    x, y = (1 << 64) + 123456789, (1 << 63) + 987654321     # both > p
    ck, z = build_bigmul_modq_circuit(x, y, q, w, L)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    assert z == (x * y) % q


def test_multilimb_nonlinear_step_at_real_q():
    # the scale-up: a NONLINEAR step (multiply then square) chained from multi-limb modmuls at a
    # real modulus q > p, the intermediate coefficient bound across the two ops by copy constraints.
    w, L = 22, 3
    q = (1 << 65) + (1 << 33) + 7
    assert q > P
    a, b = (1 << 40) + 7, (1 << 41) + 3
    ck, s = build_multilimb_nonlinear_circuit(a, b, q, w, L)
    assert verify_plonk(ck, prove_plonk(ck, seed=1)) is True
    h = (a * b) % q
    assert s == (h * h) % q                                  # (a*b)^2 mod q, all multi-limb, real q>p
