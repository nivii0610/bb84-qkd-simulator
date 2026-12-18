"""Simulated noisy quantum channel for BB84 state transmission."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Pauli-Y (up to global phase) flips both Z-basis (|0> <-> |1>) and X-basis
# (|+> <-> |->) eigenstates symmetrically, modeling basis-independent bit flips.
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)


@dataclass(frozen=True)
class ChannelResult:
    """Output of passing quantum states through the noisy channel.

    Attributes:
        states: Transmitted qubit statevectors of shape ``(n_bits, 2)``.
        flipped_mask: Boolean array indicating which qubits experienced noise.
        flipped_count: Number of qubits affected by channel bit-flip noise.
    """

    states: np.ndarray
    flipped_mask: np.ndarray
    flipped_count: int


def transmit_through_channel(
    states: np.ndarray,
    noise_level: float = 0.0,
    rng: np.random.Generator | None = None,
) -> ChannelResult:
    """Apply symmetric bit-flip noise to qubits traversing the quantum channel.

    Each qubit experiences a state flip with probability ``noise_level``
    independently. Applying the Pauli-Y operator flips both rectilinear
    (``|0> <-> |1>``) and diagonal (``|+> <-> |->``) BB84 states symmetrically.

    Args:
        states: Input statevectors of shape ``(n_bits, 2)``.
        noise_level: Bit-flip probability in ``[0.0, 1.0]``.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        ``ChannelResult`` with transmitted statevectors and flip statistics.

    Raises:
        ValueError: If ``states`` has invalid shape or ``noise_level`` is outside
            ``[0.0, 1.0]``.
    """
    if states.ndim != 2 or states.shape[1] != 2:
        raise ValueError(f"states must have shape (n, 2), got {states.shape}")
    if not 0.0 <= noise_level <= 1.0:
        raise ValueError(f"noise_level must be in [0.0, 1.0], got {noise_level}")

    n_bits = states.shape[0]
    transmitted = states.copy()
    flipped_mask = np.zeros(n_bits, dtype=bool)

    if noise_level == 0.0 or n_bits == 0:
        return ChannelResult(
            states=transmitted,
            flipped_mask=flipped_mask,
            flipped_count=0,
        )

    generator = rng if rng is not None else np.random.default_rng()
    flipped_mask = generator.random(n_bits) < noise_level
    if np.any(flipped_mask):
        transmitted[flipped_mask] = transmitted[flipped_mask] @ _PAULI_Y.T

    return ChannelResult(
        states=transmitted,
        flipped_mask=flipped_mask,
        flipped_count=int(np.count_nonzero(flipped_mask)),
    )
