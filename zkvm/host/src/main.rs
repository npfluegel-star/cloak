// The client/verifier side of the summit: hand the server (guest) the encrypted inputs, get
// back a zk-STARK receipt, VERIFY it, and check the committed result is the expected ciphertext
// (which our BFV decrypts to the true plaintext dot product). Verifiable + confidential.
use cloak_core::{Ciphertext, DotInput};
use methods::{DOT_ELF, DOT_ID};
use risc0_zkvm::{default_prover, ExecutorEnv};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vector {
    n: usize,
    q: u64,
    t: u64,
    weights: Vec<u64>,
    inputs: Vec<Ciphertext>,
    expected: Ciphertext,
    plain_dot: u64,
}

fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../vector.json");
    let v: Vector = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();

    let input = DotInput {
        q: v.q,
        n: v.n,
        weights: v.weights.clone(),
        inputs: v.inputs,
    };

    // prove the guest ran the homomorphic dot product correctly
    let env = ExecutorEnv::builder().write(&input).unwrap().build().unwrap();
    let receipt = default_prover().prove(env, DOT_ELF).unwrap().receipt;

    // 1) the proof must verify against the guest's image id
    receipt.verify(DOT_ID).expect("receipt failed to verify");

    // 2) the committed result must equal the expected ciphertext
    let out: Ciphertext = receipt.journal.decode().unwrap();
    let matches = out.c0 == v.expected.c0 && out.c1 == v.expected.c1;
    assert!(matches, "committed ciphertext != expected");

    println!("zkVM receipt VERIFIED against image id");
    println!("committed ciphertext matches expected (n={}, q={}, t={})", v.n, v.q, v.t);
    println!(
        "=> a party who never saw x is convinced the encrypted dot product was computed correctly;"
    );
    println!("   decrypting the result gives the plaintext dot product = {}.", v.plain_dot);
    println!("\nSCOREBOARD: PASS — verifiable confidential linear layer, end to end.");
}
