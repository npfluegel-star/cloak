//! FRI fold — Rust port of the hot inner loop of `fri.py`.
//!
//! One fold collapses a size-N codeword to N/2 using a challenge alpha, pairing x with -x
//! (indices i and i+N/2). Folding a genuinely low-degree codeword all the way down yields a
//! constant; folding a random one does not — the essence of the low-degree test.

use crate::field::{primitive_root_of_unity, Fp};

/// The size-n subgroup domain {w^0, ..., w^(n-1)}.
pub fn fri_domain(n: usize) -> Vec<Fp> {
    let w = primitive_root_of_unity(n as u64);
    (0..n as u64).map(|i| w.pow(i)).collect()
}

pub fn fri_fold(codeword: &[Fp], alpha: Fp, domain: &[Fp]) -> Vec<Fp> {
    let n = codeword.len();
    let half = n / 2;
    let two_inv = Fp::new(2).inv();
    (0..half)
        .map(|i| {
            let x = domain[i];
            let fx = codeword[i];
            let fnx = codeword[i + half];
            let f_even = fx.add(fnx).mul(two_inv);
            let f_odd = fx.sub(fnx).mul(Fp::new(2).mul(x).inv());
            f_even.add(alpha.mul(f_odd))
        })
        .collect()
}

/// Fold a codeword repeatedly to a single value; return the final layer.
pub fn fold_to_constant(codeword: &[Fp], alphas: &[Fp]) -> Vec<Fp> {
    let mut cw = codeword.to_vec();
    let mut dom = fri_domain(cw.len());
    let mut i = 0;
    while cw.len() > 1 {
        cw = fri_fold(&cw, alphas[i % alphas.len()], &dom);
        dom = dom[..dom.len() / 2].iter().map(|d| d.mul(*d)).collect();
        i += 1;
    }
    cw
}

// --- full FRI prove / verify (port of fri.py) ------------------------------------
use crate::merkle::{verify_path, MerkleTree};
use crate::transcript::Transcript;

pub struct LayerOpen {
    pub v_j: Fp,
    pub path_j: Vec<[u8; 32]>,
    pub v_sib: Fp,
    pub path_sib: Vec<[u8; 32]>,
}

pub struct FriProof {
    pub n0: usize,
    pub shift: Fp,
    pub final_size: usize,
    pub n_queries: usize,
    pub roots: Vec<[u8; 32]>,
    pub final_layer: Vec<Fp>,
    pub queries: Vec<Vec<LayerOpen>>,
    pub qidx: Vec<usize>,
}

/// Commit-fold-query over the given coset `domain`. Returns a self-contained proof.
pub fn prove_fri(codeword: &[Fp], domain: &[Fp], n_queries: usize, final_size: usize) -> FriProof {
    let n0 = codeword.len();
    let shift = domain[0];
    let mut t = Transcript::new();

    let mut layer_cw: Vec<Vec<Fp>> = Vec::new();
    let mut layer_tree: Vec<MerkleTree> = Vec::new();
    let mut roots: Vec<[u8; 32]> = Vec::new();

    let mut cw = codeword.to_vec();
    let mut dom = domain.to_vec();
    while cw.len() > final_size {
        let tree = MerkleTree::new(&cw);
        t.absorb_bytes(&tree.root());
        let alpha = t.challenge_field();
        roots.push(tree.root());
        layer_cw.push(cw.clone());
        layer_tree.push(tree);
        cw = fri_fold(&cw, alpha, &dom);
        dom = dom[..dom.len() / 2].iter().map(|d| d.mul(*d)).collect();
    }
    let final_layer = cw;
    for &v in &final_layer {
        t.absorb_field(v);
    }

    let half0 = n0 / 2;
    let qidx: Vec<usize> = (0..n_queries).map(|_| t.challenge_index(half0)).collect();
    let mut queries = Vec::with_capacity(n_queries);
    for &j0 in &qidx {
        let mut opening = Vec::with_capacity(layer_cw.len());
        for (cwl, tree) in layer_cw.iter().zip(layer_tree.iter()) {
            let half = cwl.len() / 2;
            let j = j0 % half;
            opening.push(LayerOpen {
                v_j: cwl[j],
                path_j: tree.open(j),
                v_sib: cwl[j + half],
                path_sib: tree.open(j + half),
            });
        }
        queries.push(opening);
    }

    FriProof { n0, shift, final_size, n_queries, roots, final_layer, queries, qidx }
}

/// Re-derive query indices from a proof's transcript alone (roots + final layer).
pub fn fri_query_indices(p: &FriProof) -> Vec<usize> {
    let mut t = Transcript::new();
    for r in &p.roots {
        t.absorb_bytes(r);
        t.challenge_field();
    }
    for &v in &p.final_layer {
        t.absorb_field(v);
    }
    let half0 = p.n0 / 2;
    (0..p.n_queries).map(|_| t.challenge_index(half0)).collect()
}

pub fn verify_fri(p: &FriProof) -> bool {
    let final0 = p.final_layer[0];
    if p.final_layer.iter().any(|&v| v != final0) {
        return false; // low-degree gate: final layer must be constant
    }

    // rebuild each layer's domain
    let mut domains: Vec<Vec<Fp>> = Vec::new();
    let mut dom = fri_domain_shifted(p.n0, p.shift);
    for _ in &p.roots {
        domains.push(dom.clone());
        dom = dom[..dom.len() / 2].iter().map(|d| d.mul(*d)).collect();
    }

    let mut t = Transcript::new();
    let mut alphas = Vec::with_capacity(p.roots.len());
    for r in &p.roots {
        t.absorb_bytes(r);
        alphas.push(t.challenge_field());
    }
    for &v in &p.final_layer {
        t.absorb_field(v);
    }

    let half0 = p.n0 / 2;
    let two_inv = Fp::new(2).inv();
    for q in 0..p.n_queries {
        let j0 = t.challenge_index(half0);
        let opening = &p.queries[q];
        for (k, op) in opening.iter().enumerate() {
            let half = domains[k].len() / 2;
            let j = j0 % half;
            if !verify_path(&p.roots[k], j, op.v_j, &op.path_j) {
                return false;
            }
            if !verify_path(&p.roots[k], j + half, op.v_sib, &op.path_sib) {
                return false;
            }
            let x = domains[k][j];
            let folded = op.v_j.add(op.v_sib).mul(two_inv).add(
                alphas[k].mul(op.v_j.sub(op.v_sib)).mul(Fp::new(2).mul(x).inv()),
            );
            let expected = if k + 1 < opening.len() {
                let nxt = &opening[k + 1];
                let half_next = domains[k + 1].len() / 2;
                if j < half_next {
                    nxt.v_j
                } else {
                    nxt.v_sib
                }
            } else {
                p.final_layer[j]
            };
            if folded != expected {
                return false;
            }
        }
    }
    true
}

fn fri_domain_shifted(n: usize, shift: Fp) -> Vec<Fp> {
    let w = crate::field::primitive_root_of_unity(n as u64);
    (0..n as u64).map(|i| shift.mul(w.pow(i))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::ntt;

    fn all_equal(cw: &[Fp]) -> bool {
        cw.iter().all(|&v| v == cw[0])
    }

    fn fps(v: &[u64]) -> Vec<Fp> {
        v.iter().map(|&x| Fp::new(x)).collect()
    }

    #[test]
    fn fold_halves_length() {
        let cw = fps(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let dom = fri_domain(8);
        assert_eq!(fri_fold(&cw, Fp::new(9), &dom).len(), 4);
    }

    #[test]
    fn low_degree_folds_to_constant() {
        // a degree-<4 polynomial, evaluated on the size-16 subgroup, must fold to a constant
        let evals = ntt(&fps(&[7, 3, 9, 1]), Some(16));
        let alphas = fps(&[11, 22, 33, 44]);
        let final_layer = fold_to_constant(&evals, &alphas);
        assert_eq!(final_layer.len(), 1);
        // fold a *few* layers and check the size-2 layer is already constant (degree < 1)
        let mut cw = evals.clone();
        let mut dom = fri_domain(cw.len());
        for a in &alphas[..3] {
            cw = fri_fold(&cw, *a, &dom);
            dom = dom[..dom.len() / 2].iter().map(|d| d.mul(*d)).collect();
        }
        assert!(all_equal(&cw), "low-degree codeword should fold to a constant layer");
    }

    #[test]
    fn random_codeword_does_not_fold_to_constant() {
        let cw: Vec<Fp> = (0..16u64).map(|i| Fp::new(7 * i * i + 13 * i + 1)).collect();
        let alphas = fps(&[11, 22, 33]);
        let mut c = cw.clone();
        let mut dom = fri_domain(c.len());
        for a in &alphas {
            c = fri_fold(&c, *a, &dom);
            dom = dom[..dom.len() / 2].iter().map(|d| d.mul(*d)).collect();
        }
        assert!(!all_equal(&c), "a non-low-degree codeword must NOT fold to a constant");
    }
}
