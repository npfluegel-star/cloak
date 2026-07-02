//! NTT — Rust port of `ntt.py`. Same iterative radix-2 Cooley-Tukey butterfly and the same
//! bit-reversal ordering, so outputs match the Python reference element for element.

use crate::field::{primitive_root_of_unity, Fp};

fn bit_reverse(a: &mut [Fp]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}

fn transform(input: &[Fp], root: Fp) -> Vec<Fp> {
    let mut a = input.to_vec();
    let n = a.len();
    bit_reverse(&mut a);
    let mut length = 2usize;
    while length <= n {
        let w_len = root.pow((n / length) as u64);
        let mut start = 0usize;
        while start < n {
            let mut w = Fp(1);
            let half = length / 2;
            for k in 0..half {
                let u = a[start + k];
                let v = a[start + k + half].mul(w);
                a[start + k] = u.add(v);
                a[start + k + half] = u.sub(v);
                w = w.mul(w_len);
            }
            start += length;
        }
        length <<= 1;
    }
    a
}

fn pad_pow2(coeffs: &[Fp], n: Option<usize>) -> Vec<Fp> {
    let n = n.unwrap_or_else(|| coeffs.len().next_power_of_two().max(1));
    assert!(n.is_power_of_two(), "NTT size must be a power of two");
    let mut out = coeffs.to_vec();
    out.resize(n, Fp(0));
    out
}

/// Coefficients -> evaluations on {1, w, ..., w^(n-1)}.
pub fn ntt(coeffs: &[Fp], n: Option<usize>) -> Vec<Fp> {
    let a = pad_pow2(coeffs, n);
    let w = primitive_root_of_unity(a.len() as u64);
    transform(&a, w)
}

/// Evaluations -> coefficients (inverse root, then divide by n).
pub fn intt(evals: &[Fp]) -> Vec<Fp> {
    let n = evals.len();
    assert!(n.is_power_of_two(), "INTT size must be a power of two");
    let w_inv = primitive_root_of_unity(n as u64).inv();
    let out = transform(evals, w_inv);
    let n_inv = Fp::new(n as u64).inv();
    out.into_iter().map(|x| x.mul(n_inv)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fps(v: &[u64]) -> Vec<Fp> {
        v.iter().map(|&x| Fp::new(x)).collect()
    }

    #[test]
    fn roundtrip() {
        let coeffs = fps(&[1, 2, 3, 4]);
        let back = intt(&ntt(&coeffs, None));
        assert_eq!(back, coeffs);
    }

    #[test]
    fn parity_with_python() {
        let out = ntt(&fps(&[1, 2, 3, 4]), Some(4));
        let expected = [10u64, 18446181119461163007, 18446744069414584319, 562949953421310];
        assert_eq!(out.iter().map(|x| x.0).collect::<Vec<_>>(), expected);
    }
}
