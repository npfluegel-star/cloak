//! Fiat-Shamir transcript — Rust port of `transcript.py`, mirroring its blake2b chaining and
//! challenge derivation so prover and verifier stay in lockstep.

use crate::field::{Fp, P};
use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest};

type H = Blake2b<U32>;

fn h(data: &[u8]) -> [u8; 32] {
    let mut d = H::new();
    d.update(data);
    d.finalize().into()
}

fn limbs_le(o: &[u8; 32]) -> [u64; 4] {
    let mut l = [0u64; 4];
    for i in 0..4 {
        l[i] = u64::from_le_bytes(o[i * 8..i * 8 + 8].try_into().unwrap());
    }
    l
}

/// Reduce the 256-bit little-endian digest modulo `m` (Horner with base 2^64 mod m).
fn reduce_mod(o: &[u8; 32], m: u128) -> u128 {
    let l = limbs_le(o);
    let base = (1u128 << 64) % m;
    let mut acc = 0u128;
    for i in (0..4).rev() {
        acc = (acc * base + (l[i] as u128 % m)) % m;
    }
    acc
}

pub struct Transcript {
    state: [u8; 32],
}

impl Transcript {
    pub fn new() -> Self {
        Transcript { state: h(b"cloak-stark") }
    }

    fn absorb(&mut self, label: &[u8], data: &[u8]) {
        let mut b = self.state.to_vec();
        b.extend_from_slice(label);
        b.extend_from_slice(data);
        self.state = h(&b);
    }

    pub fn absorb_bytes(&mut self, data: &[u8]) {
        self.absorb(b"bytes", data);
    }

    pub fn absorb_field(&mut self, x: Fp) {
        self.absorb(b"fp", &x.0.to_le_bytes());
    }

    fn squeeze(&mut self, label: &[u8]) -> [u8; 32] {
        let mut b = self.state.to_vec();
        b.extend_from_slice(label);
        let o = h(&b);
        self.state = o;
        o
    }

    pub fn challenge_field(&mut self) -> Fp {
        let o = self.squeeze(b"challenge_fp");
        Fp(reduce_mod(&o, P as u128) as u64)
    }

    pub fn challenge_index(&mut self, bound: usize) -> usize {
        let o = self.squeeze(b"challenge_idx");
        reduce_mod(&o, bound as u128) as usize
    }
}

impl Default for Transcript {
    fn default() -> Self {
        Self::new()
    }
}
