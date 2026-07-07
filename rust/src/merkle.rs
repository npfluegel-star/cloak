//! Merkle tree — Rust port of `merkle.py`, byte-for-byte compatible.
//!
//! Same hash (blake2b with a 32-byte digest), same domain separation (`b"leaf"` prefix on
//! leaves, 8-byte little-endian field encoding), same left||right parent rule. So a tree
//! built here produces the identical root the Python produces.

use crate::field::Fp;
use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest};
use rayon::prelude::*;

type H = Blake2b<U32>;

fn h(data: &[u8]) -> [u8; 32] {
    let mut d = H::new();
    d.update(data);
    d.finalize().into()
}

pub fn hash_leaf(x: Fp) -> [u8; 32] {
    let mut buf = Vec::with_capacity(12);
    buf.extend_from_slice(b"leaf");
    buf.extend_from_slice(&x.0.to_le_bytes());
    h(&buf)
}

fn hash_node(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(l);
    buf.extend_from_slice(r);
    h(&buf)
}

pub struct MerkleTree {
    pub layers: Vec<Vec<[u8; 32]>>,
}

impl MerkleTree {
    pub fn new(values: &[Fp]) -> Self {
        let n = values.len();
        assert!(n.is_power_of_two(), "Merkle tree needs a power-of-two leaf count");
        // leaf hashing and each layer's pairing are independent -> parallelize with rayon
        let mut layer: Vec<[u8; 32]> = values.par_iter().map(|&v| hash_leaf(v)).collect();
        let mut layers = vec![layer.clone()];
        while layer.len() > 1 {
            layer = layer
                .par_chunks(2)
                .map(|pair| hash_node(&pair[0], &pair[1]))
                .collect();
            layers.push(layer.clone());
        }
        MerkleTree { layers }
    }

    pub fn root(&self) -> [u8; 32] {
        self.layers.last().unwrap()[0]
    }

    pub fn open(&self, index: usize) -> Vec<[u8; 32]> {
        let mut path = Vec::new();
        let mut idx = index;
        for level in &self.layers[..self.layers.len() - 1] {
            path.push(level[idx ^ 1]);
            idx >>= 1;
        }
        path
    }
}

pub fn verify_path(root: &[u8; 32], index: usize, value: Fp, path: &[[u8; 32]]) -> bool {
    let mut node = hash_leaf(value);
    let mut idx = index;
    for sibling in path {
        node = if idx % 2 == 0 {
            hash_node(&node, sibling)
        } else {
            hash_node(sibling, &node)
        };
        idx >>= 1;
    }
    &node == root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fps(v: &[u64]) -> Vec<Fp> {
        v.iter().map(|&x| Fp::new(x)).collect()
    }

    #[test]
    fn open_verify_roundtrip() {
        let vals = fps(&[3, 1, 4, 1, 5, 9, 2, 6]);
        let tree = MerkleTree::new(&vals);
        for i in 0..vals.len() {
            assert!(verify_path(&tree.root(), i, vals[i], &tree.open(i)));
        }
    }

    #[test]
    fn rejects_tampering() {
        let vals = fps(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let tree = MerkleTree::new(&vals);
        assert!(!verify_path(&tree.root(), 3, Fp::new(999), &tree.open(3)));
    }

    #[test]
    fn parity_root_with_python() {
        let tree = MerkleTree::new(&fps(&[0, 1, 2, 3]));
        let hex: String = tree.root().iter().map(|b| format!("{:02x}", b)).collect();
        assert_eq!(hex, "8125575e0a6455682f2129e34b77dc92bf7833861fb0fbb5ded93b748d5d11e6");
    }
}
