"""Scoreboard for the permutation / multiset-equality (grand-product) argument.

  1. ACCEPT: b is a permutation of a -> the grand product telescopes to 1.
  2. REJECT: b is a different multiset -> z does not end at 1.
  3. REJECT: b shares a's sum but not its multiset (guards against a weak check).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak_stark.permutation import prove_permutation, verify_permutation


def test_permutation_accepts():
    a = [5, 2, 9, 1, 7, 3, 8]
    b = [9, 1, 5, 8, 3, 7, 2]                  # a shuffled
    assert verify_permutation(prove_permutation(a, b)) is True


def test_permutation_rejects_different_multiset():
    a = [5, 2, 9, 1, 7, 3, 8]
    b = [5, 2, 9, 1, 7, 3, 9]                  # 8 -> 9: not a permutation
    assert verify_permutation(prove_permutation(a, b)) is False


def test_permutation_rejects_same_sum_different_multiset():
    a = [1, 1, 4]                               # sum 6
    b = [2, 2, 2]                               # sum 6 but different multiset
    assert verify_permutation(prove_permutation(a, b)) is False
