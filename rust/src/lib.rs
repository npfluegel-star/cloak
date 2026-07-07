//! Cloak STARK — Rust port of the hot paths (A5b).
//!
//! Mirrors the Python `cloak_stark` package: Goldilocks field, NTT, Merkle commitments, and
//! the FRI fold. Every module carries parity tests against Python-computed constants, so the
//! two implementations are provably the same computation — the Python stays the readable
//! reference, the Rust is the fast, port-forward foundation for Track C's zkVM work.

pub mod field;
pub mod fri;
pub mod merkle;
pub mod ntt;
pub mod poly;
pub mod stark;
pub mod transcript;
