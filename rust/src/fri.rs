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
