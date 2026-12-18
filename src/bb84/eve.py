"""Optional intercept-resend eavesdropper (Eve) for the BB84 protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.bb84.alice import KET_0, KET_1, KET_MINUS, KET_PLUS
from src.bb84.bob import measure_in_basis


@dataclass(frozen=True)
class EveResult:
    """Outcome of Eve's optional intercept-resend attack.

    Attributes:
        outgoing_states: Statevectors forwarded to Bob, shape ``(n_bits, 2)``.
        intercepted_mask: Boolean mask indicating which qubits Eve intercepted.
        eve_bases: Bases chosen by Eve for intercepted positions (``""`` if skipped).
        eve_bits: Bits measured by Eve for intercepted positions (``-1`` if skipped).
        intercepted_count: Total number of qubits intercepted.
    """

    outgoing_states: np.ndarray
    intercepted_mask: np.ndarray
    eve_bases: np.ndarray
    eve_bits: np.ndarray
    intercepted_count: int


def intercept_and_resend(
    states: np.ndarray,
    eve_enabled: bool = False,
    intercept_fraction: float = 1.0,
    rng: np.random.Generator | None = None,
) -> EveResult:
    """Simulate an intercept-resend attack on transmitted qubits.

    When ``eve_enabled`` is True, Eve intercepts each qubit independently with
    probability ``intercept_fraction``, measures it in a randomly chosen basis
    (``"Z"`` or ``"X"``), and resends the collapsed post-measurement eigenstate
    to Bob.

    Args:
        states: Incoming statevectors from Alice, shape ``(n_bits, 2)``.
        eve_enabled: Whether Eve is active on the channel.
        intercept_fraction: Probability in ``[0.0, 1.0]`` of intercepting each bit.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        ``EveResult`` containing forwarded states and interception metadata.

    Raises:
        ValueError: If ``states`` has invalid shape or ``intercept_fraction`` is
            outside ``[0.0, 1.0]``.
    """
    if states.ndim != 2 or states.shape[1] != 2:
        raise ValueError(f"states must have shape (n, 2), got {states.shape}")
    if not 0.0 <= intercept_fraction <= 1.0:
        raise ValueError(
            f"intercept_fraction must be in [0.0, 1.0], got {intercept_fraction}"
        )

    n_bits = states.shape[0]
    outgoing_states = states.copy()
    intercepted_mask = np.zeros(n_bits, dtype=bool)
    eve_bases = np.full(n_bits, "", dtype="<U1")
    eve_bits = np.full(n_bits, -1, dtype=np.int8)

    if not eve_enabled or intercept_fraction == 0.0 or n_bits == 0:
        return EveResult(
            outgoing_states=outgoing_states,
            intercepted_mask=intercepted_mask,
            eve_bases=eve_bases,
            eve_bits=eve_bits,
            intercepted_count=0,
        )

    generator = rng if rng is not None else np.random.default_rng()
    intercepted_mask = generator.random(n_bits) < intercept_fraction
    intercept_indices = np.flatnonzero(intercepted_mask)

    if intercept_indices.size > 0:
        basis_draws = generator.integers(0, 2, size=intercept_indices.size, dtype=np.int8)
        chosen_bases = np.where(basis_draws == 0, "Z", "X")
        measured_bits = measure_in_basis(
            states[intercept_indices], chosen_bases, rng=generator
        )

        eve_bases[intercept_indices] = chosen_bases
        eve_bits[intercept_indices] = measured_bits

        resent = np.empty((intercept_indices.size, 2), dtype=np.complex128)
        is_z = chosen_bases == "Z"
        resent[is_z & (measured_bits == 0)] = KET_0
        resent[is_z & (measured_bits == 1)] = KET_1
        resent[(~is_z) & (measured_bits == 0)] = KET_PLUS
        resent[(~is_z) & (measured_bits == 1)] = KET_MINUS
        outgoing_states[intercept_indices] = resent

    return EveResult(
        outgoing_states=outgoing_states,
        intercepted_mask=intercepted_mask,
        eve_bases=eve_bases,
        eve_bits=eve_bits,
        intercepted_count=int(intercept_indices.size),
    )
