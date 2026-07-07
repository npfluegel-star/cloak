//! Scaling benchmark for the multi-threaded batched STARK prover: prove-time vs layer size.
//! Each row is a bigger confidential layer (more dot products / a wider trace).

use std::time::Instant;

use cloak_stark::field::Fp;
use cloak_stark::stark::BatchedAir;

fn dot(a: &[Fp], b: &[Fp]) -> Fp {
    a.iter().zip(b).fold(Fp(0), |s, (&x, &y)| s.add(x.mul(y)))
}

fn build(d_pad: usize, len: usize) -> (Vec<Vec<Fp>>, Vec<Vec<Fp>>, Vec<Fp>) {
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut zs = Vec::new();
    for i in 0..d_pad {
        let av: Vec<Fp> = (0..len).map(|k| Fp::new(((i * 7 + k) % 100) as u64)).collect();
        let bv: Vec<Fp> = (0..len).map(|k| Fp::new(((i + k) % 50) as u64)).collect();
        zs.push(dot(&av, &bv));
        a.push(av);
        b.push(bv);
    }
    (a, b, zs)
}

fn main() {
    let len = 7;
    println!("threads: {}", rayon::current_num_threads());
    println!("{:>8} {:>10} {:>12} {:>12}", "dots", "trace_n", "prove_ms", "verify_ms");
    for &d_pad in &[128usize, 256, 512, 1024, 2048, 4096] {
        let (a, b, zs) = build(d_pad, len);
        let air = BatchedAir::new(&zs, len);
        let t0 = Instant::now();
        let proof = air.prove(&a, &b);
        let prove_ms = t0.elapsed().as_millis();
        let t1 = Instant::now();
        let ok = air.verify(&proof);
        let verify_ms = t1.elapsed().as_millis();
        assert!(ok);
        println!("{:>8} {:>10} {:>12} {:>12}", d_pad, d_pad * (len + 1), prove_ms, verify_ms);
    }
}
