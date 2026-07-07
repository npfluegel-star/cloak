# Cloak — Design Walkthrough

A from-scratch build of **verifiable confidential inference**: run a computation on *encrypted*
data (so the server never sees it) and emit a *zero-knowledge proof* it was done correctly (so
the client trusts the result without re-running it). Every layer of trust here is hand-rolled —
finite field, hash commitments, FRI, the STARK, the homomorphic encryption — with a small,
tested scoreboard at each step. Value is beside the point; the point is that the whole chain is
understood, not imported.

This document is the map. Code lives in `prototype/` (Python, the readable reference), `rust/`
(the fast port), `fhe/` (encrypted inference via a library), and `zkvm/` (the RISC0 summit).

---

## 1. The one idea, and the trust chain

A STARK rests on a single, initially-strange equivalence:

> **"My computation ran correctly"  ≡  "this polynomial has low degree."**

Everything else is machinery to (a) make that equivalence hold and (b) test low-degree-ness
cheaply. Cloak builds that machinery bottom-up, then points it at a private-inference fragment:

```
  Goldilocks field ─▶ NTT ─▶ Merkle + Fiat-Shamir ─▶ FRI ─▶ AIR / STARK ─▶ zero-knowledge
                                                                 │
                                            leveled FHE (BFV) ───┴──▶ verifiable confidential
                                                                       linear layer  (the summit)
```

The throughline: **production zkVMs (RISC0, SP1) *are* STARK provers.** So hand-rolling a STARK
demystifies the exact tool used at the summit — you meet the same machine twice, once built by
hand and once as a black box, and they agree.

---

## 2. The stack, layer by layer

Each layer below names the **key idea** — the thing that makes it work — rather than restating
the code. Files are pointers.

### Finite field — `field.py` / `field.rs`
All arithmetic happens in the **Goldilocks field** `F_p`, `p = 2^64 − 2^32 + 1`. Two properties
earn it: it fits a 64-bit word with a cheap reduction, and `p − 1` is divisible by `2^32`, so the
field contains roots of unity of every order `2^k` up to `2^32`. **No 2-adicity → no fast NTT →
no practical STARK.** That's why the prime is not arbitrary.

### NTT — `ntt.py` / `ntt.rs`
A polynomial has two faces: **coefficients** and **values** on a grid of points. The NTT is the
FFT over `F_p`: it converts between them in `O(n log n)` when the grid is the roots of unity. Every
"multiply polynomials" or "evaluate on a big grid" in a STARK routes through this. *(Key idea:
coefficient⇄value duality, done fast.)*

### Commitments — `merkle.py`, `transcript.py`
- **Merkle tree:** commit to a long list of numbers with one 32-byte root ("binding": you can't
  find a different list with the same root), then later reveal one entry with an `O(log n)`
  authentication path. This is how the prover commits to a polynomial's values without sending
  them all.
- **Fiat-Shamir:** a STARK is naturally a conversation (prover commits, verifier throws random
  challenges). Replace the verifier's coins with a **hash of everything said so far** and the
  conversation becomes a single offline proof. The discipline that keeps it sound: *absorb every
  commitment before deriving a challenge from it.* Getting that order wrong is a whole genre of
  real ZK exploits.

### FRI — `fri.py` / `fri.rs`  *(the heart)*
FRI proves a giant list of numbers really is a **low-degree** polynomial's evaluation table,
while the verifier looks at only a handful. Why a few peeks suffice: encode `d` numbers as a
degree-`<d` polynomial and write its values on a `4d`-point domain (a Reed–Solomon codeword). Any
two distinct low-degree polynomials disagree *almost everywhere*, so an honest codeword and a
cheating one are **far apart** — a few random spot-checks slam into the difference.

The mechanism is **fold / commit / query**: split `f(x) = f_even(x²) + x·f_odd(x²)`, mix the
halves with one random `α` into a half-degree polynomial on a half-size domain, Merkle-commit each
layer, repeat until a constant remains. In value form the fold is local — it only pairs `x` with
`−x` — so a query opens two points per layer and checks the fold relation down the ladder. A
not-low-degree codeword fails either a fold check or the final "is it constant?" gate.

### AIR / STARK — `stark.py`, `air.py`  *(where correctness becomes low-degree)*
The equivalence from §1, made concrete. Write a computation's execution as a **trace** (a table);
interpolate each column into a polynomial. The rules become **constraints**:
- *boundary* — it started/ended at specific values;
- *transition* — every row follows from the previous ones.

The trick that turns a constraint into low-degree-ness: **"C(x) = 0 at every trace row" is the
same statement as "C(x) is divisible by the vanishing polynomial of those rows."** So divide. If
the constraint holds, the quotient is a genuine low-degree polynomial; if the computation cheated
*anywhere*, the division leaves a remainder and the quotient's degree explodes. Mix all
constraint-quotients into one **composition polynomial** with random weights, and it is low-degree
**iff every constraint held.** Then FRI decides it.

One subtlety makes it *sound* rather than a demo: FRI proving "*some* polynomial is low-degree" is
worthless unless that polynomial is provably built from the **committed trace**. So at each query
the prover opens the trace and the verifier **re-derives the composition value itself** and checks
it matches — binding the low-degree object to the actual computation.

`air.py` generalizes this to multi-column traces with arbitrary transition/boundary constraints;
`stark.py` is the first concrete instance (a Fibonacci trace).

### Zero-knowledge — `air.py` (blinding)
The plain proof leaks the trace (enough query openings interpolate it). To hide a witness, add
`r(x)·(xⁿ − 1)` to each column polynomial: `xⁿ − 1` vanishes on the trace domain, so the columns
are **unchanged on the trace** (every constraint still holds) but **randomized on the evaluation
coset** (the only place the verifier looks). With enough blinding the openings are noise.

### Poseidon preimage — `poseidon.py`
A hash designed to *be* field arithmetic (add round constants → `x⁷` S-box → MDS mix), so it drops
straight into an AIR. Proving "I know `x` with `H(x) = y`" while revealing nothing about `x` is the
first proof that hides a real secret — and the `x⁷` S-box is the first high-degree constraint,
which is exactly where the FRI domain has to grow. *(A faithful toy: real security parameters —
partial rounds, vetted constants/MDS — are not yet in.)*

### Verifiable linear layer — `matmul.py`
The atomic operation of a neural network is a **dot product** `z = Σ aₖ bₖ`, proven by a degree-2
multiply-accumulate AIR. A linear layer is a batch of these; `batched_dot_air` proves *many*
independent dot products in one trace, separated by a public **reset selector** polynomial, so the
whole layer is one FRI proof.

### Leveled FHE — `bfv.py`
Homomorphic encryption from scratch, in the ring `R_q = Z_q[X]/(Xⁿ + 1)`. A ciphertext is
`(c0, c1)` with `c0 = −a·s + e + Δ·m`; decryption computes `c0 + c1·s = Δ·m + e` and rounds.
Security rests on **RLWE** (`(a, a·s + e)` looks uniform without the secret `s`). "Leveled" = we
only do **ciphertext + ciphertext** and **ciphertext × plaintext** — bounded noise, **no
bootstrapping** (the part that makes solo FHE tractable). Add + scalar-multiply is exactly a dot
product, so `encrypted_dot` computes a **confidential linear-layer neuron**: the server computes
`Σ wₖ xₖ` without ever seeing `x`.

### The summit — `verifiable_fhe.py`, `zkvm/`
Fuse the two halves: prove that the *encrypted* dot product was computed correctly.
- **C2 (`zkvm/`)** proves it in a **RISC0 zkVM** — the guest recomputes the homomorphic MAC and
  commits the result; the host verifies the zk-STARK receipt.
- **C3/C4/C5 (`verifiable_fhe.py`)** prove the *same thing in our own STARK* (no external prover).
  The enabling trick: keep the homomorphic MAC **un-reduced** — decryption reduces mod `q` anyway,
  so an un-reduced ciphertext decrypts identically — and with a small `q` every value fits the
  Goldilocks field, making each ciphertext-coefficient MAC exactly the dot-product AIR. C4 folds
  all `2N` coefficient MACs into one proof; C5 proves a full multi-neuron layer `y = W·x`.

Either way, the result is a **verifiable confidential linear layer**: server never sees `x`,
client never re-runs, decryption yields the true `W·x`.

---

## 3. Making it fast

The Python prototype is the readable reference; the `rust/` crate is the fast port (field / NTT /
Merkle parity-tested byte-for-byte against Python). Four optimizations took the confidential-layer
prover from "27 s toy" to "sub-second, near-linear":

1. **NTT low-degree extension** — evaluating a low-degree polynomial on the `m`-point coset *is* an
   NTT (`O(m log m)`), not Horner-per-point (`O(m·deg)`). See `poly.evaluate_on_coset`.
2. **Batch inversion** — STARK constraint denominators are *public*, so never divide in the hot
   loop: gather them all and invert with **one** field inversion (Montgomery). See
   `field.batch_inverse`.
3. **Batched boundary constraint** — pinning `D` outputs with `D` separate constraints makes the
   composition `O(m·D)` (quadratic in layer size). Collapsing them into **one** constraint via
   public selector/value polynomials restores `O(m log m)`. This is the difference between the
   Python prover (per-output boundaries) and the Rust prover (batched pin) — same statement proven,
   cheaper constraint system.
4. **Multi-threading** — the composition, LDEs, and Merkle construction are embarrassingly
   parallel (`rayon`).

Result: the prover scales near-linearly with trace size; a 32,768-row trace proves in ~2.9 s.
Run `cd rust && cargo run --release --bin bench` for the size-vs-time table.

---

## 4. Milestone ladder

| | Milestone | Scoreboard |
|---|---|---|
| A1 | Field, NTT, polynomials, Merkle, Fiat-Shamir | commit + open a polynomial value |
| A2 | FRI low-degree test | accept low-degree, reject tampered |
| A3 | First full STARK (Fibonacci AIR) | accept honest, reject every cheat |
| A4 | Zero-knowledge + Poseidon hash-preimage | verifies **and** hides `x` |
| A5 | Verifiable dot product / linear layer + Rust port | matmul proof; Rust↔Python parity |
| B | Encrypted inference (Concrete-ML) | FHE preds == plaintext |
| C1 | Leveled BFV/RLWE from scratch | homomorphic ops decrypt correctly |
| C2 | Verifiable confidential layer via RISC0 zkVM | receipt verifies + decrypts correctly |
| C3 | The same, in **our own** STARK | proof verifies + decrypts correctly |
| C4 | Whole layer (all `2N` MACs) in one proof | single FRI proof for the layer |
| C5 | Multi-neuron layer `y = W·x` in one proof | each output decrypts to the true neuron |
| perf | NTT LDE + batch-invert + batched-pin + rayon | ~45× → near-linear scaling |
| — | Poseidon hardened (full+partial rounds, Cauchy MDS) | preimage proof still verifies + hides x |
| C6 | ct×ct multiply + relin → **nonlinear confidential** net `W₂·square(W₁·x)` | encrypted == plaintext |
| C7 | Verifiable **nonlinear** neuron `y=(w·x)²` (point constraints) | rejects wrong activation |
| — | Permutation / grand-product argument (copy constraints) | rejects non-permutations |
| **PLONK** | **Verifiable multi-layer network** in one proof (gates + copy constraints, ZK) | intermediates hidden + bound |

---

## 5. Running it

```bash
# Python — the readable reference (46 tests)
cd prototype && python3 -m pytest -q

# Rust — the fast port + prover (13 tests) and the scaling benchmark
cd rust && cargo test && cargo run --release --bin bench

# Track B — encrypted inference (needs Python <3.13; use a 3.11 venv)
uv venv --python 3.11 fhe/.venv
uv pip install --python fhe/.venv/bin/python -r fhe/requirements.txt
fhe/.venv/bin/python fhe/b1_logistic.py

# The summit — verifiable confidential linear layer in a RISC0 zkVM
cd zkvm && python3 gen_vector.py && cargo run --release -p host

# End-to-end — BFV (Python) encrypts a layer, Rust proves it
python3 prototype/gen_layer_vector.py
cd rust && cargo run --release --bin prove_layer
```

---

## 6. Honest scope

What's real: the STARK (with zero-knowledge), FRI, the AIR framework, the leveled FHE, and the
verifiable-confidential-linear-layer fragment — proven three independent ways, and fast.

Multi-layer inference now exists in **both** dimensions, but *separately*:
- **Verifiable** multi-layer — a from-scratch **PLONK** (`plonk.py`: universal gate + permutation copy
  constraints, two-round Fiat-Shamir, witness-blinded for ZK) proves a whole `y = W₂·square(W₁·x)`
  network (`circuit.py`) in one zero-knowledge proof, over the field. Intermediates are hidden and
  bound by copy constraints. (`test_circuit`)
- **Confidential** multi-layer — `bfv` now has ciphertext×ciphertext multiply + relinearization, so
  `nn.py` runs the same 2-layer network with a **square activation** entirely on encrypted data. (`test_nn`)

**The fusion — the north star itself — now runs at toy scale.** With gates + copy constraints + range
checks + verifiable modular reduction, `circuit.build_confidential_network_circuit` proves a whole
nonlinear 2-layer network `y = layer2(square(layer1(cs)))` **computed on encrypted data** — every FHE ring
operation (MAC, mod-`q` reduction, homomorphic multiply, rescale) proven in-circuit, the hidden
intermediate ciphertext coefficients bound across layers by copy constraints (`test_fusion`). The server
proves it ran a nonlinear network on ciphertexts correctly; the client verifies without re-running. That is
**verifiable confidential inference**, end to end.

What's still a deliberate toy or the genuine frontier:
- **Poseidon** has the real full/partial-round structure and a Cauchy MDS, but the exact round
  counts/constants are standard-shaped, not independently security-vetted.
- **FHE** is *leveled* (bounded depth; the square costs one level) — no bootstrapping, no CKKS.
- **Scale — the real wall, now cracked at its core.** The fusion runs at toy `q < p`. Real FHE uses `q > p`,
  where a coefficient can't fit one field element — the genuine research frontier. `circuit.build_bigmul_circuit`
  breaks this: it represents big values as base-`2^w` **limbs** and proves a full multi-limb schoolbook
  modular multiply in-circuit (column sums of partial products, carry-normalized, each limb range-checked) —
  demonstrated for `q = 2^68 > p` with operands both larger than the field prime (`test_fusion`). Every value
  the circuit touches stays below `p`; the big number lives only in the limbs. `build_bigmul_modq_circuit`
  extends this to an **arbitrary** (non-power-of-two) modulus `q > p` — proving `x·y = k·q + z` across two
  multi-limb products plus a multi-limb `z < q` comparison (demonstrated at `q = 2^65+2^33+7 > p`). So the
  multi-limb mechanism is complete for **any real modulus**. The only thing left is *mechanical*: wiring the
  limb arithmetic through the whole FHE network — a large, slow composition, but not a new idea.

The value was always the climb. This one reached the summit it was pointed at, and then cracked every
conceptual wall past it — down to arithmetic on numbers bigger than the field itself. What's left is scale,
not insight.
