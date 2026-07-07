# Cloak

A from-scratch crypto moonshot: **build a STARK proof system by hand**, then climb toward
**verifiable confidential inference** — running a model on encrypted data (FHE) *and* emitting a
zero-knowledge proof it was computed correctly.

This is a deliberately-hard learning build (Rust + cryptography from ~zero). Value is optional;
the point is the climb. Everything is STARK/FRI, bottom-up — because production zkVMs (RISC0 / SP1)
*are* STARK provers, so hand-rolling one demystifies the tools used at the summit.

**→ [`docs/DESIGN.md`](docs/DESIGN.md) is the full walkthrough** — the trust chain, the key idea per
layer, how the pieces fit, and how to run everything.

## Where it's at

**Track A — STARK from scratch** (Python prototype in `prototype/`, Rust port later):

| Milestone | What | Status |
|---|---|---|
| A1 | Toolbox: Goldilocks field, NTT, polynomials, Merkle, Fiat-Shamir | ✅ |
| A2 | FRI — the low-degree test (fold / commit / query) | ✅ |
| A3 | First full STARK: Fibonacci AIR → composition poly → FRI, with trace↔proof binding | ✅ |
| A4 | Zero-knowledge: general multi-column AIR + trace blinding + a Poseidon hash-preimage proof | ✅ |
| A5 | Verifiable dot product / linear layer AIR + Rust port of the hot paths (parity-tested) | ✅ |

**Track B — Concrete-ML** ✅ (encrypted inference: `fhe/b1_logistic.py`, `fhe/b2_mlp.py` — FHE preds match
plaintext).

**Track C — the summit** ✅ **REACHED.** `bfv.py` hand-rolls a leveled BFV/RLWE scheme (encrypt / add /
ct×plaintext / decrypt → an encrypted dot product). `zkvm/` then proves that homomorphic dot product
correct inside a **RISC0 zkVM**: the guest recomputes the encrypted linear layer and commits the result,
the host verifies the zk-STARK receipt and checks it decrypts to the true value. A **verifiable confidential
linear layer** — the server never sees `x`, the client never re-runs the computation.

**C3 — the purist summit** ✅: `verifiable_fhe.py` proves that same encrypted dot product in **our own
from-scratch STARK** (no zkVM). The homomorphic MAC is kept un-reduced so it fits the Goldilocks field, and
each coefficient's multiply-accumulate is proven with the A5 dot-product AIR. Now *every* layer of trust is
hand-rolled: field → FRI → AIR → FHE. Run: `cd prototype && python3 -m pytest tests/test_verifiable_fhe.py`.

**C4 — the whole layer in ONE proof** ✅: a **batched multi-dot-product AIR** (reset-selector trace) folds
all `2N` coefficient MACs into a single trace, so the entire confidential linear layer is certified by *one*
FRI proof instead of `2N` — the efficient, production-shaped form (`matmul.batched_dot_air`,
`verifiable_fhe.prove_encrypted_dot_single`).

**C5 — a full multi-neuron layer** ✅: `verifiable_fhe.prove_confidential_layer` proves an entire
`y = W·x` (several output neurons, one weight row each) over encrypted inputs in a **single** proof — the
batched trace just carries `r·2N` dot products (padded to a power of two). Each output ciphertext decrypts
to the true plaintext neuron. A real confidential linear layer, verified end to end.

**Frontier ✅ — a full verifiable *multi-layer* network.** `bfv` gained ciphertext×ciphertext multiply +
relinearization, so `nn.py` runs a **nonlinear** 2-layer network `y = W₂·square(W₁·x)` fully encrypted
(`test_nn`). On the proving side, a from-scratch **PLONK** (`plonk.py`: universal gate + permutation copy
constraints, two-round Fiat-Shamir) lets `circuit.py` compile that whole network into one circuit and prove
it in a **single proof** with the hidden intermediates bound by copy constraints (`test_circuit`). Poseidon
was also hardened to real full/partial-round structure. That's verifiable *multi-layer nonlinear* inference,
end to end — the north-star fragment, realized.

## Layout

```
prototype/cloak_stark/   the from-scratch STARK (field, ntt, poly, merkle, transcript, fri, stark, air, poseidon, matmul, bfv)
prototype/tests/         a binary scoreboard per milestone (accept truth, reject every cheat)
rust/                    Rust port: hot paths (field, ntt, merkle, fri) + a full batched STARK prover
                         (stark.rs), multi-threaded (rayon) with O(m log m) composition. Proves an
                         N=16 3-neuron layer in ~90ms (vs ~27s in Python) and scales near-linearly:
                         a 32768-row trace proves in ~2.9s. `cargo run --release --bin bench`
fhe/                     Track B: encrypted inference with Concrete-ML (needs a Python <3.13 venv)
zkvm/                    Track C summit: RISC0 proof of the encrypted dot product (core + guest + host)
```

## Run

```
cd prototype && python3 -m pytest -q                 # Python: the readable reference
cd rust && cargo test                                # Rust: the fast port, parity-checked against Python
cd zkvm && python3 gen_vector.py && cargo run --release -p host   # the summit: prove + verify the encrypted linear layer
```

End-to-end confidential-layer pipeline (BFV in Python → fast STARK proof in Rust):

```
python3 prototype/gen_layer_vector.py         # encrypt x, compute y = W x, dump the ciphertext MACs
cd rust && cargo run --release --bin prove_layer   # prove + verify the whole encrypted layer (~0.5s)
```

## Design notes

- **Field:** Goldilocks `p = 2^64 − 2^32 + 1` (fast reduction, 2-adic → fast NTT).
- **No elliptic curves / pairings** — FRI-based STARK, transparent (no trusted setup).
- **Roll your own field** (instructive); **don't** hand-roll pairings (a security foot-gun, and unneeded).
