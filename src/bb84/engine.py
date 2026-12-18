"""End-to-end reproducible BB84 simulation engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.bb84.alice import prepare_alice_states
from src.bb84.bob import measure_states
from src.bb84.channel import transmit_through_channel
from src.bb84.eve import intercept_and_resend
from src.bb84.qber import evaluate_qber
from src.bb84.sifting import sift_keys


@dataclass(frozen=True)
class ExperimentResult:
    """Complete summary of a single BB84 simulation run."""

    n_bits: int
    eve_enabled: bool
    intercept_fraction: float
    noise_level: float
    sample_fraction: float
    qber_threshold: float
    seed: int | None
    n_sifted: int
    sifted_ratio: float
    sample_size: int
    errors: int
    qber_percent: float | None
    status: str
    final_key_length: int
    final_key_match_rate: float | None
    eve_intercepted_count: int
    channel_flipped_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for DataFrames and JSON logging."""
        return asdict(self)

    def to_serial_payload(self) -> dict[str, Any]:
        """Build the USB-Serial RESULT JSON payload for the ESP32 panel."""
        return {
            "type": "RESULT",
            "status": self.status,
            "qber_percent": self.qber_percent,
            "n_transmitted": self.n_bits,
            "n_sifted": self.n_sifted,
            "sample_size": self.sample_size,
            "errors": self.errors,
            "eve_enabled": self.eve_enabled,
        }


def run_experiment(
    n_bits: int = 1000,
    eve_enabled: bool = False,
    intercept_fraction: float = 1.0,
    noise_level: float = 0.0,
    sample_fraction: float = 0.2,
    qber_threshold: float = 11.0,
    seed: int | None = 42,
    abort_threshold: float = 15.0,
    min_sifted_bits: int = 2,
) -> ExperimentResult:
    """Run an end-to-end reproducible BB84 quantum key distribution simulation.

    Args:
        n_bits: Number of qubits transmitted by Alice.
        eve_enabled: Whether Eve performs an intercept-resend attack.
        intercept_fraction: Probability in ``[0.0, 1.0]`` that Eve intercepts a qubit.
        noise_level: Channel bit-flip probability in ``[0.0, 1.0]``.
        sample_fraction: Fraction of sifted bits disclosed for QBER estimation.
        qber_threshold: QBER threshold (%) separating ACCEPT from REVIEW/ABORT.
        seed: Random seed passed to ``numpy.random.default_rng(seed)``.
        abort_threshold: QBER threshold (%) at or above which status is ABORT.
        min_sifted_bits: Minimum sifted bits needed before reporting QBER.

    Returns:
        ``ExperimentResult`` containing protocol metrics and security status.
    """
    rng = np.random.default_rng(seed)

    alice = prepare_alice_states(n_bits=n_bits, rng=rng)
    eve = intercept_and_resend(
        alice.states,
        eve_enabled=eve_enabled,
        intercept_fraction=intercept_fraction,
        rng=rng,
    )
    channel = transmit_through_channel(
        eve.outgoing_states,
        noise_level=noise_level,
        rng=rng,
    )
    bob = measure_states(channel.states, rng=rng)
    sifting = sift_keys(
        alice_bits=alice.bits,
        alice_bases=alice.bases,
        bob_bits=bob.bits,
        bob_bases=bob.bases,
    )
    qber = evaluate_qber(
        alice_sifted_bits=sifting.alice_sifted_bits,
        bob_sifted_bits=sifting.bob_sifted_bits,
        sample_fraction=sample_fraction,
        qber_threshold=qber_threshold,
        abort_threshold=abort_threshold,
        min_sifted_bits=min_sifted_bits,
        rng=rng,
    )

    final_len = int(qber.final_alice_key.size)
    if final_len > 0:
        matches = np.count_nonzero(qber.final_alice_key == qber.final_bob_key)
        final_match_rate = round(float(matches / final_len), 6)
    else:
        final_match_rate = None

    return ExperimentResult(
        n_bits=n_bits,
        eve_enabled=bool(eve_enabled),
        intercept_fraction=float(intercept_fraction if eve_enabled else 0.0),
        noise_level=float(noise_level),
        sample_fraction=float(sample_fraction),
        qber_threshold=float(qber_threshold),
        seed=seed,
        n_sifted=sifting.n_sifted,
        sifted_ratio=round(sifting.sifted_ratio, 6),
        sample_size=qber.sample_size,
        errors=qber.errors,
        qber_percent=qber.qber_percent,
        status=qber.status,
        final_key_length=final_len,
        final_key_match_rate=final_match_rate,
        eve_intercepted_count=eve.intercepted_count,
        channel_flipped_count=channel.flipped_count,
    )
