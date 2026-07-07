//! The Goldilocks field  p = 2^64 - 2^32 + 1  — Rust port of the Python `field.py`.
//!
//! Same prime, same generator, same semantics: all STARK arithmetic lives here. We use a
//! straightforward u128 intermediate for multiplication (correct, if not the fastest
//! reduction) — the point of the port is a faithful, fast-enough reference that matches the
//! Python bit for bit.

pub const P: u64 = 0xFFFF_FFFF_0000_0001; // 2^64 - 2^32 + 1
pub const GENERATOR: u64 = 7;
pub const TWO_ADICITY: u32 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fp(pub u64);

impl Fp {
    #[inline]
    pub fn new(v: u64) -> Self {
        Fp(v % P)
    }
    #[inline]
    fn from_u128(v: u128) -> Self {
        Fp((v % P as u128) as u64)
    }
    #[inline]
    pub fn add(self, o: Fp) -> Fp {
        Fp::from_u128(self.0 as u128 + o.0 as u128)
    }
    #[inline]
    pub fn sub(self, o: Fp) -> Fp {
        Fp::from_u128(self.0 as u128 + P as u128 - o.0 as u128)
    }
    #[inline]
    pub fn mul(self, o: Fp) -> Fp {
        Fp::from_u128(self.0 as u128 * o.0 as u128)
    }
    #[inline]
    pub fn neg(self) -> Fp {
        if self.0 == 0 {
            Fp(0)
        } else {
            Fp(P - self.0)
        }
    }
    pub fn pow(self, mut e: u64) -> Fp {
        let mut r = Fp(1);
        let mut b = self;
        while e > 0 {
            if e & 1 == 1 {
                r = r.mul(b);
            }
            b = b.mul(b);
            e >>= 1;
        }
        r
    }
    /// Multiplicative inverse via Fermat: a^(p-2).
    pub fn inv(self) -> Fp {
        assert!(self.0 != 0, "0 has no inverse");
        self.pow(P - 2)
    }
}

/// A primitive n-th root of unity (n a power of two <= 2^32): g^((p-1)/n).
pub fn primitive_root_of_unity(n: u64) -> Fp {
    assert!(n.is_power_of_two() && n <= (1u64 << TWO_ADICITY));
    Fp(GENERATOR).pow((P - 1) / n)
}

/// Invert a whole slice with ONE field inversion (Montgomery's trick). All inputs nonzero.
pub fn batch_inverse(values: &[Fp]) -> Vec<Fp> {
    let n = values.len();
    if n == 0 {
        return vec![];
    }
    let mut prefix = Vec::with_capacity(n);
    let mut acc = Fp(1);
    for &v in values {
        prefix.push(acc);
        acc = acc.mul(v);
    }
    let mut inv = acc.inv();
    let mut out = vec![Fp(0); n];
    for i in (0..n).rev() {
        out[i] = prefix[i].mul(inv);
        inv = inv.mul(values[i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axioms_and_inverse() {
        let a = Fp::new(123456789);
        let b = Fp::new(987654321);
        assert_eq!(a.add(b), b.add(a));
        assert_eq!(a.mul(b), b.mul(a));
        assert_eq!(a.sub(a), Fp(0));
        assert_eq!(a.mul(a.inv()), Fp(1));
        assert_eq!(a.add(a.neg()), Fp(0));
    }

    #[test]
    fn root_of_unity_has_correct_order() {
        let w = primitive_root_of_unity(8);
        assert_eq!(w.pow(8), Fp(1));
        assert_ne!(w.pow(4), Fp(1)); // primitive: no smaller power is 1
    }

    // --- parity with the Python reference (values computed by cloak_stark Python) ---
    #[test]
    fn parity_constants() {
        assert_eq!(P, 18446744069414584321);
        assert_eq!(primitive_root_of_unity(8).0, 18446744069397807105);
        assert_eq!(primitive_root_of_unity(4).0, 281474976710656);
        assert_eq!(Fp::new(123456789).pow(7).0, 17392421769430955995);
        assert_eq!(Fp::new(123456789).inv().0, 2348054723721534454);
    }
}
