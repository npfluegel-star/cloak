//! Benchmark the Rust batched STARK prover on the same workload as the Python N=16, 3-neuron
//! confidential layer: 3 neurons * 2N(=32) coefficient MACs = 96 dot products (padded to 128),
//! dot length 7 -> trace n = 1024. (Python proves + verifies this in ~27s.)

use std::time::Instant;

use cloak_stark::field::Fp;
use cloak_stark::stark::BatchedAir;

fn dot(a: &[Fp], b: &[Fp]) -> Fp {
    a.iter().zip(b).fold(Fp(0), |s, (&x, &y)| s.add(x.mul(y)))
}

fn main() {
    let d_real = 96usize;
    let d_pad = 128usize; // power of two
    let len = 7usize;

    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut zs = Vec::new();
    for i in 0..d_pad {
        if i < d_real {
            let av: Vec<Fp> = (0..len).map(|k| Fp::new(((i * 7 + k) % 100) as u64)).collect();
            let bv: Vec<Fp> = (0..len).map(|k| Fp::new(((i + k) % 50) as u64)).collect();
            zs.push(dot(&av, &bv));
            a.push(av);
            b.push(bv);
        } else {
            a.push(vec![Fp(0); len]); // dummy zero dot
            b.push(vec![Fp(0); len]);
            zs.push(Fp(0));
        }
    }

    let air = BatchedAir::new(&zs, len);

    let t0 = Instant::now();
    let proof = air.prove(&a, &b);
    let prove_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let ok = air.verify(&proof);
    let verify_ms = t1.elapsed().as_millis();

    println!(
        "batched STARK: {} real dots (padded {}), dot_len {} -> trace n = {}",
        d_real,
        d_pad,
        len,
        d_pad * (len + 1)
    );
    println!("prove:  {} ms", prove_ms);
    println!("verify: {} ms", verify_ms);
    println!("verified: {}", ok);
}
