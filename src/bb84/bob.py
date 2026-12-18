"""Bob's random basis selection and projective quantum measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.bb84.alice import KET_1, KET_MINUS


@dataclass(frozen=True)
class BobMeasurement:
    """Container for Bob's chosen measurement bases and measured outcomes.

    Attributes:
        bases: Array of shape ``(n_bits,)`` with values in ``{"Z", "X"}``.
        bits: Array of shape ``(n_bits,)`` with measured values in ``{0, 1}``.
    """

    bases: np.ndarray
    bits: np.ndarray


def measure_in_basis(
    states: np.ndarray,
    bases: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Measure an array of single-qubit states in the specified bases.

    Uses the Born rule:
        - In ``Z`` basis, outcome 1 probability is ``|<1|psi>|^2``.
        - In ``X`` basis, outcome 1 probability is ``|<-|psi>|^2``.

    Args:
        states: Complex statevector array of shape ``(n_bits, 2)``.
        bases: String array of shape ``(n_bits,)`` with values in ``{"Z", "X"}``.
        rng: Optional NumPy random generator for probabilistic collapse.

    Returns:
        Measured classical bit array of shape ``(n_bits,)`` with dtype ``int8``.

    Raises:
        ValueError: If array shapes do not match or invalid basis values appear.
    """
    if states.ndim != 2 or states.shape[1] != 2:
        raise ValueError(f"states must have shape (n, 2), got {states.shape}")
    if bases.shape != (states.shape[0],):
        raise ValueError(
            f"bases shape {bases.shape} does not match n_bits={states.shape[0]}"
        )

    n_bits = states.shape[0]
    if n_bits == 0:
        return np.empty(0, dtype=np.int8)

    invalid_bases = ~np.isin(bases, ("Z", "X"))
    if np.any(invalid_bases):
        raise ValueError("bases must contain only 'Z' or 'X'.")

    generator = rng if rng is not None else np.random.default_rng()
    prob_one = np.empty(n_bits, dtype=np.float64)

    is_z = bases == "Z"
    if np.any(is_z):
        overlaps_z = states[is_z] @ np.conj(KET_1)
        prob_one[is_z] = np.clip(np.abs(overlaps_z) ** 2, 0.0, 1.0)
    if np.any(~is_z):
        overlaps_x = states[~is_z] @ np.conj(KET_MINUS)
        prob_one[~is_z] = np.clip(np.abs(overlaps_x) ** 2, 0.0, 1.0)

    draws = generator.random(n_bits)
    return (draws < prob_one).astype(np.int8)


def measure_states(
    states: np.ndarray,
    rng: np.random.Generator | None = None,
) -> BobMeasurement:
    """Select random Z/X bases for Bob and measure incoming quantum states.

    Args:
        states: Complex statevector array of shape ``(n_bits, 2)``.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        ``BobMeasurement`` containing Bob's bases and measured bits.
    """
    if states.ndim != 2 or states.shape[1] != 2:
        raise ValueError(f"states must have shape (n, 2), got {states.shape}")

    generator = rng if rng is not None else np.random.default_rng()
    n_bits = states.shape[0]
    basis_indices = generator.integers(0, 2, size=n_bits, dtype=np.int8)
    bases = np.where(basis_indices == 0, "Z", "X")
    bits = measure_in_basis(states, bases, rng=generator)

    return BobMeasurement(bases=bases, bits=bits)
