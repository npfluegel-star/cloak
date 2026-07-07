//! Batched dot-product STARK — the Rust port of the confidential-layer prover.
//!
//! Mirrors Python's `air.prove_air`/`verify_air` specialized to `matmul.batched_dot_air`: prove
//! D independent dot products z_d = sum_k a_{d,k} b_{d,k} in one trace, separated by a public
//! reset selector, via a single FRI proof. This is the exact workload behind a verifiable
//! confidential linear layer (each ciphertext-coefficient MAC is one dot product), ported to
//! Rust for speed. No ZK blinding (ciphertexts are public), so the prover is deterministic.
//!
//! Key scaling fix vs the Python reference: instead of D separate boundary constraints (one per
//! output, making the composition O(m*D)), all outputs are pinned by ONE constraint using public
//! selector/value polynomials evaluated on the coset via NTT — so the composition is O(m log m)
//! and the prover scales near-linearly with the layer size.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::field::{batch_inverse, primitive_root_of_unity, Fp, GENERATOR};
use crate::fri::{fri_query_indices, prove_fri, verify_fri, FriProof};
use crate::merkle::{verify_path, MerkleTree};
use crate::poly::{coset_domain, evaluate_on_coset, interpolate};
use crate::transcript::Transcript;

const BLOWUP: usize = 4;
const CONSTRAINT_DEGREE: usize = 3;
const N_QUERIES: usize = 16;
const FRI_FINAL: usize = 4;
const N_CONSTRAINTS: usize = 2; // one transition + one (batched) pin constraint

fn next_pow2(x: usize) -> usize {
    let mut p = 1;
    while p < x {
        p <<= 1;
    }
    p
}

pub struct AirProof {
    pub roots: [[u8; 32]; 3],
    pub fri: FriProof,
    pub opens: HashMap<usize, Vec<(Fp, Vec<[u8; 32]>)>>,
}

/// Public statement + parameters for a batch of D dot products of length `dot_len`.
pub struct BatchedAir {
    n: usize,          // trace length = D * (dot_len + 1)
    m: usize,          // coset (LDE) size
    step: usize,       // coset-index shift for one row (m / n)
    dot_len: usize,
    domain: Vec<Fp>,   // the size-m coset
    g: Fp,             // trace-domain generator
    sel: Vec<Fp>,      // sel[k]  = first(g * domain[k])  — the next row's reset flag
    sel_out: Vec<Fp>,  // sel_out[k] = 1 at pin rows (row 0 + each output row), on the coset
    ovals: Vec<Fp>,    // ovals[k]   = the pinned acc value at those rows, on the coset
}

impl BatchedAir {
    pub fn new(zs: &[Fp], dot_len: usize) -> Self {
        let d = zs.len();
        let b = dot_len + 1;
        let n = d * b;
        assert!(n.is_power_of_two(), "D*(dot_len+1) must be a power of two");

        let cp_deg = CONSTRAINT_DEGREE * n + n;
        let m = BLOWUP * next_pow2(cp_deg + 1);
        let step = m / n;
        let shift = Fp::new(GENERATOR);
        let domain = coset_domain(m, shift);
        let g = primitive_root_of_unity(n as u64);

        // reset selector: 1 at each block start, evaluated on the coset (NTT), shifted by one row
        let first_vals: Vec<Fp> = (0..n).map(|r| Fp::new((r % b == 0) as u64)).collect();
        let first_on_coset = evaluate_on_coset(&interpolate(&first_vals), m, shift);
        let sel: Vec<Fp> = (0..m).map(|k| first_on_coset[(k + step) % m]).collect();

        // ONE pin constraint for all outputs: acc must equal 0 at row 0 and z_d at each output row.
        let mut sel_vals = vec![Fp(0); n];
        let mut oval_vals = vec![Fp(0); n];
        sel_vals[0] = Fp(1); // pin acc[0] = 0
        for (d_i, &z) in zs.iter().enumerate() {
            let r = d_i * b + (b - 1); // this dot product's output row
            sel_vals[r] = Fp(1);
            oval_vals[r] = z;
        }
        let sel_out = evaluate_on_coset(&interpolate(&sel_vals), m, shift);
        let ovals = evaluate_on_coset(&interpolate(&oval_vals), m, shift);

        BatchedAir { n, m, step, dot_len, domain, g, sel, sel_out, ovals }
    }

    fn build_columns(&self, a_lists: &[Vec<Fp>], b_lists: &[Vec<Fp>]) -> [Vec<Fp>; 3] {
        let mut ca = Vec::with_capacity(self.n);
        let mut cb = Vec::with_capacity(self.n);
        let mut cc = Vec::with_capacity(self.n);
        for (av, bv) in a_lists.iter().zip(b_lists.iter()) {
            ca.push(Fp(0));
            cb.push(Fp(0));
            cc.push(Fp(0)); // block-start reset row
            let mut acc = Fp(0);
            for k in 0..self.dot_len {
                acc = acc.add(av[k].mul(bv[k]));
                ca.push(av[k]);
                cb.push(bv[k]);
                cc.push(acc);
            }
        }
        [ca, cb, cc]
    }

    /// Transition numerator: acc_next - (1 - first_next) * (acc_cur + a_next * b_next).
    fn transition(cur: &[Fp; 3], nxt: &[Fp; 3], first_next: Fp) -> Fp {
        nxt[2].sub(Fp(1).sub(first_next).mul(cur[2].add(nxt[0].mul(nxt[1]))))
    }

    /// Composition value at coset index k, given the current/next rows and 1/(x^n-1). O(1).
    fn compose(&self, k: usize, cur: &[Fp; 3], nxt: &[Fp; 3], inv_z: Fp, last: Fp, a: &[Fp]) -> Fp {
        let trans_q = Self::transition(cur, nxt, self.sel[k]).mul(last).mul(inv_z);
        let pin_q = self.sel_out[k].mul(cur[2].sub(self.ovals[k])).mul(inv_z);
        a[0].mul(trans_q).add(a[1].mul(pin_q))
    }

    pub fn prove(&self, a_lists: &[Vec<Fp>], b_lists: &[Vec<Fp>]) -> AirProof {
        let m = self.m;
        let shift = Fp::new(GENERATOR);
        let cols = self.build_columns(a_lists, b_lists);
        let col_evals: Vec<Vec<Fp>> =
            cols.par_iter().map(|c| evaluate_on_coset(&interpolate(c), m, shift)).collect();
        let trees: Vec<MerkleTree> = col_evals.par_iter().map(|e| MerkleTree::new(e)).collect();
        let roots = [trees[0].root(), trees[1].root(), trees[2].root()];

        let mut t = Transcript::new();
        for r in &roots {
            t.absorb_bytes(r);
        }
        let alphas: Vec<Fp> = (0..N_CONSTRAINTS).map(|_| t.challenge_field()).collect();

        let inv_z = batch_inverse(
            &(0..m).map(|k| self.domain[k].pow(self.n as u64).sub(Fp(1))).collect::<Vec<_>>(),
        );
        let g_last = self.g.pow((self.n - 1) as u64);

        // composition — parallel over the m coset points, O(1) work each
        let cp: Vec<Fp> = (0..m)
            .into_par_iter()
            .map(|k| {
                let cur = [col_evals[0][k], col_evals[1][k], col_evals[2][k]];
                let kn = (k + self.step) % m;
                let nxt = [col_evals[0][kn], col_evals[1][kn], col_evals[2][kn]];
                self.compose(k, &cur, &nxt, inv_z[k], self.domain[k].sub(g_last), &alphas)
            })
            .collect();

        let fri = prove_fri(&cp, &self.domain, N_QUERIES, FRI_FINAL);

        let mut opens: HashMap<usize, Vec<(Fp, Vec<[u8; 32]>)>> = HashMap::new();
        for &j0 in &fri.qidx {
            for base in [j0, j0 + m / 2] {
                for idx in [base % m, (base + self.step) % m] {
                    opens.entry(idx).or_insert_with(|| {
                        (0..3).map(|c| (col_evals[c][idx], trees[c].open(idx))).collect()
                    });
                }
            }
        }

        AirProof { roots, fri, opens }
    }

    pub fn verify(&self, proof: &AirProof) -> bool {
        if !verify_fri(&proof.fri) {
            return false;
        }
        let m = self.m;
        let mut t = Transcript::new();
        for r in &proof.roots {
            t.absorb_bytes(r);
        }
        let alphas: Vec<Fp> = (0..N_CONSTRAINTS).map(|_| t.challenge_field()).collect();
        let qidx = fri_query_indices(&proof.fri);
        let g_last = self.g.pow((self.n - 1) as u64);

        let read_row = |idx: usize| -> Option<[Fp; 3]> {
            let cols = proof.opens.get(&idx)?;
            let mut row = [Fp(0); 3];
            for c in 0..3 {
                let (v, path) = &cols[c];
                if !verify_path(&proof.roots[c], idx, *v, path) {
                    return None;
                }
                row[c] = *v;
            }
            Some(row)
        };

        for (q, &j0) in qidx.iter().enumerate() {
            let layer0 = &proof.fri.queries[q][0];
            for (base, cp_val) in [(j0, layer0.v_j), (j0 + m / 2, layer0.v_sib)] {
                let k = base % m;
                let cur = match read_row(k) {
                    Some(r) => r,
                    None => return false,
                };
                let nxt = match read_row((k + self.step) % m) {
                    Some(r) => r,
                    None => return false,
                };
                let inv_z = self.domain[k].pow(self.n as u64).sub(Fp(1)).inv();
                let got = self.compose(k, &cur, &nxt, inv_z, self.domain[k].sub(g_last), &alphas);
                if got != cp_val {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[Fp], b: &[Fp]) -> Fp {
        a.iter().zip(b).fold(Fp(0), |s, (&x, &y)| s.add(x.mul(y)))
    }

    fn problem(d: usize, len: usize) -> (Vec<Vec<Fp>>, Vec<Vec<Fp>>, Vec<Fp>) {
        let a: Vec<Vec<Fp>> =
            (0..d).map(|i| (0..len).map(|k| Fp::new((i * 7 + k) as u64 % 100)).collect()).collect();
        let b: Vec<Vec<Fp>> =
            (0..d).map(|i| (0..len).map(|k| Fp::new((i + k) as u64 % 50)).collect()).collect();
        let zs: Vec<Fp> = (0..d).map(|i| dot(&a[i], &b[i])).collect();
        (a, b, zs)
    }

    #[test]
    fn batched_prove_verify_accepts() {
        let (a, b, zs) = problem(2, 7); // n = 16
        let air = BatchedAir::new(&zs, 7);
        assert!(air.verify(&air.prove(&a, &b)));
    }

    #[test]
    fn batched_rejects_corruption() {
        let (a, b, mut zs) = problem(4, 7); // n = 32
        let air = BatchedAir::new(&zs, 7);
        let proof = air.prove(&a, &b);
        assert!(air.verify(&proof)); // honest passes
        zs[0] = zs[0].add(Fp(1)); // claim a wrong output
        let bad = BatchedAir::new(&zs, 7);
        assert!(!bad.verify(&proof)); // proof no longer matches the statement
    }
}
