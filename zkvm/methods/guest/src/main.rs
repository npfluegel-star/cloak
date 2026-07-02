// The proven program: read the ciphertexts + weights, compute the homomorphic dot product,
// and commit the resulting ciphertext to the journal. RISC0 produces a STARK proof that this
// exact computation ran — the same kind of proof our Track A prover makes, but for a whole VM.
use cloak_core::{compute_dot, Ciphertext, DotInput};
use risc0_zkvm::guest::env;

fn main() {
    let input: DotInput = env::read();
    let result: Ciphertext = compute_dot(&input);
    env::commit(&result);
}
