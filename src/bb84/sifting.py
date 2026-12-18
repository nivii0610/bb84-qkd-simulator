"""Basis reconciliation (sifting) for BB84."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SiftingResult:
    """Result of Alice-Bob public basis comparison.

    Attributes:
        kept_indices: Indices where ``alice_bases[i] == bob_bases[i]``.
        alice_sifted_bits: Alice's bits at matching basis positions.
        bob_sifted_bits: Bob's bits at matching basis positions.
        n_sifted: Number of sifted bits retained.
        sifted_ratio: Fraction of total transmitted bits retained after sifting.
    """

    kept_indices: np.ndarray
    alice_sifted_bits: np.ndarray
    bob_sifted_bits: np.ndarray
    n_sifted: int
    sifted_ratio: float


def sift_keys(
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    bob_bits: np.ndarray,
    bob_bases: np.ndarray,
) -> SiftingResult:
    """Keep only bit positions where Alice and Bob used identical bases.

    Args:
        alice_bits: Alice's generated classical bits, shape ``(n_bits,)``.
        alice_bases: Alice's preparation bases, shape ``(n_bits,)``.
        bob_bits: Bob's measured classical bits, shape ``(n_bits,)``.
        bob_bases: Bob's measurement bases, shape ``(n_bits,)``.

    Returns:
        ``SiftingResult`` containing sifted keys and retention ratio.

    Raises:
        ValueError: If input arrays do not all share the same 1D length.
    """
    n_bits = alice_bits.shape[0]
    if (
        alice_bits.ndim != 1
        or alice_bases.shape != (n_bits,)
        or bob_bits.shape != (n_bits,)
        or bob_bases.shape != (n_bits,)
    ):
        raise ValueError("All sifting inputs must be 1D arrays of identical length.")

    matching_mask = alice_bases == bob_bases
    kept_indices = np.flatnonzero(matching_mask)
    alice_sifted = alice_bits[kept_indices].astype(np.int8, copy=True)
    bob_sifted = bob_bits[kept_indices].astype(np.int8, copy=True)
    n_sifted = int(kept_indices.size)
    sifted_ratio = float(n_sifted / n_bits) if n_bits > 0 else 0.0

    return SiftingResult(
        kept_indices=kept_indices,
        alice_sifted_bits=alice_sifted,
        bob_sifted_bits=bob_sifted,
        n_sifted=n_sifted,
        sifted_ratio=sifted_ratio,
    )
