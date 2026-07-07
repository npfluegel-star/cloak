//! End-to-end: prove a real BFV confidential linear layer with the Rust STARK prover.
//!
//! `prototype/gen_layer_vector.py` encrypts an input, computes a confidential layer's ciphertext
//! MACs, and dumps them to `layer_vector.json`. Here the (untrusted) server proves it computed
//! those MACs correctly; a client verifies the receipt in milliseconds and decrypts the outputs.
//! The whole verifiable-confidential-inference loop, from scratch, at Rust speed.

use std::time::Instant;

use serde::Deserialize;

use cloak_stark::field::Fp;
use cloak_stark::stark::BatchedAir;

#[derive(Deserialize)]
struct Vector {
    dot_len: usize,
    a: Vec<Vec<u64>>,
    b: Vec<Vec<u64>>,
    zs: Vec<u64>,
}

fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/layer_vector.json");
    let v: Vector = serde_json::from_str(
        &std::fs::read_to_string(path).expect("run prototype/gen_layer_vector.py first"),
    )
    .unwrap();

    let a: Vec<Vec<Fp>> =
        v.a.iter().map(|r| r.iter().map(|&x| Fp::new(x)).collect()).collect();
    let b: Vec<Vec<Fp>> =
        v.b.iter().map(|r| r.iter().map(|&x| Fp::new(x)).collect()).collect();
    let zs: Vec<Fp> = v.zs.iter().map(|&x| Fp::new(x)).collect();

    let air = BatchedAir::new(&zs, v.dot_len);

    let t0 = Instant::now();
    let proof = air.prove(&a, &b);
    let prove_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let ok = air.verify(&proof);
    let verify_ms = t1.elapsed().as_millis();

    println!(
        "confidential layer: {} dot products (dot_len {}) -> trace n = {}",
        zs.len(),
        v.dot_len,
        zs.len() * (v.dot_len + 1)
    );
    println!("prove:  {} ms", prove_ms);
    println!("verify: {} ms", verify_ms);
    println!("verified: {}", ok);
    assert!(ok, "the confidential layer proof must verify");
    println!("\nSCOREBOARD: PASS — the encrypted linear layer was proven correct, from scratch, in Rust.");
}
