"""Random sample disclosure, QBER estimation, and security threshold decision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QBERResult:
    """Result of BB84 error estimation and key-exchange decision.

    Attributes:
        sample_indices: Indices within the sifted key that were publicly disclosed.
        sample_size: Number of disclosed sample bits compared.
        errors: Number of mismatched bits in the disclosed sample.
        qber_percent: Estimated Quantum Bit Error Rate in percent, or ``None`` if
            ``status == "INSUFFICIENT_SAMPLE"``.
        status: Decision string in
            ``{"ACCEPT", "REVIEW", "ABORT", "INSUFFICIENT_SAMPLE"}``.
        final_alice_key: Undisclosed bits retained by Alice.
        final_bob_key: Undisclosed bits retained by Bob.
    """

    sample_indices: np.ndarray
    sample_size: int
    errors: int
    qber_percent: float | None
    status: str
    final_alice_key: np.ndarray
    final_bob_key: np.ndarray


def evaluate_qber(
    alice_sifted_bits: np.ndarray,
    bob_sifted_bits: np.ndarray,
    sample_fraction: float = 0.2,
    qber_threshold: float = 11.0,
    abort_threshold: float = 15.0,
    min_sifted_bits: int = 2,
    rng: np.random.Generator | None = None,
) -> QBERResult:
    """Disclose a random sifted subset, compute QBER %, and decide ACCEPT/REVIEW/ABORT.

    Disclosed bits are permanently discarded from ``final_alice_key`` and
    ``final_bob_key``. If ``sample_size == 0`` or ``len(alice_sifted_bits) < min_sifted_bits``,
    returns ``status="INSUFFICIENT_SAMPLE"`` without dividing by zero.

    Args:
        alice_sifted_bits: Alice's sifted bit array.
        bob_sifted_bits: Bob's sifted bit array.
        sample_fraction: Fraction of sifted bits to disclose in ``[0.0, 1.0]``.
        qber_threshold: QBER percentage at or above which key is flagged
            (default ``11.0``).
        abort_threshold: QBER percentage at or above which key is aborted
            (default ``15.0``).
        min_sifted_bits: Minimum sifted key length required for evaluation.
        rng: Optional NumPy random generator for sample selection.

    Returns:
        ``QBERResult`` with sample stats, QBER %, decision status, and final keys.

    Raises:
        ValueError: If array lengths mismatch or thresholds/fractions are invalid.
    """
    if alice_sifted_bits.ndim != 1 or alice_sifted_bits.shape != bob_sifted_bits.shape:
        raise ValueError("Sifted bit arrays must be 1D with identical shape.")
    if not 0.0 <= sample_fraction <= 1.0:
        raise ValueError(
            f"sample_fraction must be in [0.0, 1.0], got {sample_fraction}"
        )
    if qber_threshold < 0.0 or abort_threshold < 0.0:
        raise ValueError("Thresholds must be non-negative.")

    n_sifted = int(alice_sifted_bits.size)
    sample_size = int(np.floor(n_sifted * sample_fraction))

    if n_sifted < min_sifted_bits or sample_size <= 0:
        return QBERResult(
            sample_indices=np.empty(0, dtype=np.int64),
            sample_size=0,
            errors=0,
            qber_percent=None,
            status="INSUFFICIENT_SAMPLE",
            final_alice_key=alice_sifted_bits.copy(),
            final_bob_key=bob_sifted_bits.copy(),
        )

    generator = rng if rng is not None else np.random.default_rng()
    sample_indices = np.sort(
        generator.choice(n_sifted, size=sample_size, replace=False)
    )

    errors = int(
        np.count_nonzero(
            alice_sifted_bits[sample_indices] != bob_sifted_bits[sample_indices]
        )
    )
    qber_percent = round((errors / sample_size) * 100.0, 4)

    keep_mask = np.ones(n_sifted, dtype=bool)
    keep_mask[sample_indices] = False
    final_alice_key = alice_sifted_bits[keep_mask].copy()
    final_bob_key = bob_sifted_bits[keep_mask].copy()

    effective_abort = max(qber_threshold, abort_threshold)
    if qber_percent < qber_threshold:
        status = "ACCEPT"
    elif qber_percent < effective_abort:
        status = "REVIEW"
    else:
        status = "ABORT"

    return QBERResult(
        sample_indices=sample_indices,
        sample_size=sample_size,
        errors=errors,
        qber_percent=qber_percent,
        status=status,
        final_alice_key=final_alice_key,
        final_bob_key=final_bob_key,
    )
