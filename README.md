# Cloak

A from-scratch crypto moonshot: **build a STARK proof system by hand**, then climb toward
**verifiable confidential inference** — running a model on encrypted data (FHE) *and* emitting a
zero-knowledge proof it was computed correctly.

This is a deliberately-hard learning build (Rust + cryptography from ~zero). Value is optional;
the point is the climb. Everything is STARK/FRI, bottom-up — because production zkVMs (RISC0 / SP1)
*are* STARK provers, so hand-rolling one demystifies the tools used at the summit.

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
plaintext) · **Track C — the summit** ▶️ (hand-roll leveled BGV/RLWE → prove one encrypted linear layer via
a zkVM). See the plan for the full ladder.

## Layout

```
prototype/cloak_stark/   the from-scratch STARK (field, ntt, poly, merkle, transcript, fri, stark, air, poseidon, matmul)
prototype/tests/         a binary scoreboard per milestone (accept truth, reject every cheat)
rust/                    Rust port of the hot paths (field, ntt, merkle, fri) — parity-tested vs Python
```

## Run

```
cd prototype && python3 -m pytest -q      # Python: the readable reference
cd rust && cargo test                     # Rust: the fast port, parity-checked against Python
```

## Design notes

- **Field:** Goldilocks `p = 2^64 − 2^32 + 1` (fast reduction, 2-adic → fast NTT).
- **No elliptic curves / pairings** — FRI-based STARK, transparent (no trusted setup).
- **Roll your own field** (instructive); **don't** hand-roll pairings (a security foot-gun, and unneeded).
