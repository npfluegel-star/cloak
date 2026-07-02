//! Shared types + the computation the zkVM proves: the homomorphic dot product.
//!
//! This is the exact operation our from-scratch BFV (`bfv.py`) performs in `encrypted_dot`:
//! a scalar multiply-accumulate on ciphertext polynomials. Because Concrete's `tfhe-rs` does
//! not compile inside the zkVM, we prove OUR hand-rolled leveled op instead — which is the
//! whole reason C1 built a small, self-contained scheme.
//!
//! No secret key ever appears here: the guest only touches ciphertexts, exactly like an
//! untrusted server would. The proof convinces the client the server computed the encrypted
//! linear layer correctly, without the client re-running it and without the server seeing x.

#![no_std]
extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Ciphertext {
    pub c0: Vec<u64>,
    pub c1: Vec<u64>,
}

#[derive(Serialize, Deserialize)]
pub struct DotInput {
    pub q: u64,
    pub n: usize,
    pub weights: Vec<u64>,
    pub inputs: Vec<Ciphertext>,
}

/// result.c[i] = ( sum_k inputs[k].c[i] * weights[k] ) mod q, componentwise on c0 and c1.
///
/// Ciphertext * plaintext-scalar is componentwise (the plaintext is a constant polynomial, so
/// there is no negacyclic wraparound); ciphertext + ciphertext is componentwise. So the whole
/// encrypted dot product is this MAC — matching `BFV.encrypted_dot` in the Python reference.
pub fn compute_dot(input: &DotInput) -> Ciphertext {
    let q = input.q as u128;
    let n = input.n;
    let mut c0 = vec![0u64; n];
    let mut c1 = vec![0u64; n];
    for i in 0..n {
        let mut a0: u128 = 0;
        let mut a1: u128 = 0;
        for (k, ct) in input.inputs.iter().enumerate() {
            let w = input.weights[k] as u128;
            a0 = (a0 + (ct.c0[i] as u128) * w) % q;
            a1 = (a1 + (ct.c1[i] as u128) * w) % q;
        }
        c0[i] = a0 as u64;
        c1[i] = a1 as u64;
    }
    Ciphertext { c0, c1 }
}
