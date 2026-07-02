"""Fiat-Shamir transcript — how an INTERACTIVE proof becomes a NON-interactive one.

THE IDEA (literacy):
STARKs are naturally a conversation: the prover sends a commitment, the verifier sends a
RANDOM challenge, the prover answers, and so on. The randomness is what keeps the prover
honest — it can't predict the challenge, so it can't rig its answers in advance.

But we want a single, offline proof the prover can just hand over. The Fiat-Shamir
transform replaces the verifier's coin flips with a HASH of everything said so far:

    challenge = Hash(everything in the transcript up to now)

Because a good hash is unpredictable and depends on all prior messages, the prover STILL
can't predict or control its challenges — as long as it commits to each message before
the challenge is derived from it. This "hash as a stand-in for a random verifier" is the
random-oracle heuristic, and it's what makes STARKs a one-shot, publicly-verifiable
artifact instead of a live back-and-forth.

Get this wrong (derive a challenge before absorbing what it should depend on) and the
proof becomes forgeable — Fiat-Shamir bugs are a whole genre of real-world ZK exploits.
"""

from __future__ import annotations

import hashlib

from .field import P, Fp


class Transcript:
    def __init__(self, label: bytes = b"cloak-stark"):
        self._state = hashlib.blake2b(label, digest_size=32).digest()

    def absorb(self, label: bytes, data: bytes) -> None:
        """Fold a prover message into the transcript. Everything the prover commits to
        must be absorbed BEFORE any challenge that should depend on it."""
        self._state = hashlib.blake2b(self._state + label + data, digest_size=32).digest()

    def absorb_bytes(self, data: bytes) -> None:
        self.absorb(b"bytes", data)

    def absorb_field(self, x: Fp) -> None:
        self.absorb(b"fp", int(x).to_bytes(8, "little"))

    def _squeeze(self, label: bytes) -> bytes:
        # advance the state and return fresh randomness; distinct labels avoid reuse
        out = hashlib.blake2b(self._state + label, digest_size=32).digest()
        self._state = out
        return out

    def challenge_field(self) -> Fp:
        """A pseudo-random field element derived from the transcript so far."""
        raw = int.from_bytes(self._squeeze(b"challenge_fp"), "little")
        return Fp(raw % P)

    def challenge_index(self, bound: int) -> int:
        """A pseudo-random index in [0, bound) — used to pick which positions to open."""
        raw = int.from_bytes(self._squeeze(b"challenge_idx"), "little")
        return raw % bound
