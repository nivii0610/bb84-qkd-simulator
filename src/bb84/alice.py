"""Alice's random bit/basis generation and BB84 quantum state preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BASES: tuple[str, str] = ("Z", "X")

_INV_SQRT2 = 1.0 / np.sqrt(2.0)

# Single-qubit statevectors in the computational {|0>, |1>} basis.
KET_0 = np.array([1.0, 0.0], dtype=np.complex128)
KET_1 = np.array([0.0, 1.0], dtype=np.complex128)
KET_PLUS = np.array([_INV_SQRT2, _INV_SQRT2], dtype=np.complex128)
KET_MINUS = np.array([_INV_SQRT2, -_INV_SQRT2], dtype=np.complex128)


@dataclass(frozen=True)
class AliceTransmission:
    """Container for Alice's generated bits, bases, and prepared qubit states.

    Attributes:
        bits: Array of shape ``(n_bits,)`` with values in ``{0, 1}``.
        bases: Array of shape ``(n_bits,)`` with values in ``{"Z", "X"}``.
        states: Complex statevector array of shape ``(n_bits, 2)``.
    """

    bits: np.ndarray
    bases: np.ndarray
    states: np.ndarray


def encode_qubit_state(bit: int, basis: str) -> np.ndarray:
    """Encode a classical bit into a BB84 single-qubit statevector.

    Mapping:
        - ``Z`` basis: ``0 -> |0>``, ``1 -> |1>``
        - ``X`` basis: ``0 -> |+>``, ``1 -> |->``

    Args:
        bit: Classical bit value (0 or 1).
        basis: Preparation basis (``"Z"`` or ``"X"``).

    Returns:
        Normalized 2-element complex statevector.

    Raises:
        ValueError: If ``bit`` is not 0/1 or ``basis`` is not ``"Z"``/``"X"``.
    """
    if bit not in (0, 1):
        raise ValueError(f"bit must be 0 or 1, got {bit!r}")
    if basis == "Z":
        return (KET_0 if bit == 0 else KET_1).copy()
    if basis == "X":
        return (KET_PLUS if bit == 0 else KET_MINUS).copy()
    raise ValueError(f"basis must be 'Z' or 'X', got {basis!r}")


def prepare_alice_states(
    n_bits: int,
    rng: np.random.Generator | None = None,
) -> AliceTransmission:
    """Generate random bits and bases for Alice and prepare corresponding states.

    Args:
        n_bits: Number of qubits to prepare (must be >= 0).
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        ``AliceTransmission`` containing bits, bases, and statevectors.

    Raises:
        ValueError: If ``n_bits < 0``.
    """
    if n_bits < 0:
        raise ValueError(f"n_bits must be non-negative, got {n_bits}")

    generator = rng if rng is not None else np.random.default_rng()
    bits = generator.integers(0, 2, size=n_bits, dtype=np.int8)
    basis_indices = generator.integers(0, 2, size=n_bits, dtype=np.int8)
    bases = np.where(basis_indices == 0, "Z", "X")

    states = np.empty((n_bits, 2), dtype=np.complex128)
    if n_bits > 0:
        is_z = bases == "Z"
        states[is_z & (bits == 0)] = KET_0
        states[is_z & (bits == 1)] = KET_1
        states[(~is_z) & (bits == 0)] = KET_PLUS
        states[(~is_z) & (bits == 1)] = KET_MINUS

    return AliceTransmission(bits=bits, bases=bases, states=states)


def build_bb84_qiskit_circuit(
    alice_bit: int,
    alice_basis: str,
    bob_basis: str,
) -> dict[str, Any]:
    """Build an optional educational single-qubit Qiskit circuit and statevector.

    This helper uses ``qiskit`` (without ``qiskit-aer``) solely for classroom
    visualization of a single BB84 qubit round.

    Args:
        alice_bit: Bit prepared by Alice (0 or 1).
        alice_basis: Alice's preparation basis (``"Z"`` or ``"X"``).
        bob_basis: Bob's measurement basis (``"Z"`` or ``"X"``).

    Returns:
        Dictionary containing the Qiskit ``QuantumCircuit`` (under ``"circuit"``),
        ASCII circuit drawing (under ``"diagram"``), and pre-measurement
        ``Statevector`` probabilities (under ``"probabilities"``).

    Raises:
        ValueError: If bit or basis values are invalid.
        ImportError: If ``qiskit`` is not installed in the active environment.
    """
    if alice_bit not in (0, 1):
        raise ValueError(f"alice_bit must be 0 or 1, got {alice_bit!r}")
    if alice_basis not in BASES or bob_basis not in BASES:
        raise ValueError("Bases must be 'Z' or 'X'.")

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(1, 1, name="bb84_round")
    if alice_bit == 1:
        qc.x(0)
    if alice_basis == "X":
        qc.h(0)

    prepared_sv = Statevector.from_instruction(qc)

    if bob_basis == "X":
        qc.h(0)
    probabilities = Statevector.from_instruction(qc).probabilities_dict()
    qc.measure(0, 0)

    return {
        "circuit": qc,
        "diagram": str(qc.draw(output="text")),
        "prepared_statevector": prepared_sv.data,
        "probabilities": {k: float(v) for k, v in probabilities.items()},
    }
