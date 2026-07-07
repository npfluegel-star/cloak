//! Polynomial helpers for the prover — Rust port of the pieces of `poly.py` the STARK needs.

use crate::field::{primitive_root_of_unity, Fp};
use crate::ntt::{intt, ntt};

/// Recover coefficients from values on the size-n root-of-unity grid (inverse NTT).
pub fn interpolate(values: &[Fp]) -> Vec<Fp> {
    intt(values)
}

/// Evaluate a polynomial (given by `coeffs`) on the size-m coset {shift*w^k} via NTT: the
/// fast low-degree extension. f(shift*w^k) = sum_i (c_i * shift^i) * w^(ik).
pub fn evaluate_on_coset(coeffs: &[Fp], m: usize, shift: Fp) -> Vec<Fp> {
    let mut scaled = Vec::with_capacity(coeffs.len());
    let mut p = Fp(1);
    for &c in coeffs {
        scaled.push(c.mul(p));
        p = p.mul(shift);
    }
    ntt(&scaled, Some(m))
}

/// The coset {shift, shift*w, shift*w^2, ...} of size m.
pub fn coset_domain(m: usize, shift: Fp) -> Vec<Fp> {
    let w = primitive_root_of_unity(m as u64);
    let mut out = Vec::with_capacity(m);
    let mut cur = shift;
    for _ in 0..m {
        out.push(cur);
        cur = cur.mul(w);
    }
    out
}

/// Evaluate a polynomial at a single point via Horner (used at the few verifier query points).
pub fn eval_horner(coeffs: &[Fp], x: Fp) -> Fp {
    let mut acc = Fp(0);
    for &c in coeffs.iter().rev() {
        acc = acc.mul(x).add(c);
    }
    acc
}
