"""Pytest verification suite (T1-T9) for the Hardware-Assisted BB84 QKD Simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.dataset import generate_experiment_dataset
from src.analysis.ml_classifier import CLASS_NAMES, evaluate_models, split_by_seed
from src.bb84.alice import prepare_alice_states
from src.bb84.bob import measure_states
from src.bb84.engine import run_experiment
from src.bb84.qber import evaluate_qber
from src.bb84.sifting import sift_keys
from src.hardware.serial_controller import (
    ProtocolError,
    QKDSerialController,
    parse_incoming_json,
)


class _MockSerialPort:
    """In-memory SerialLike mock for hardware-free protocol and error tests."""

    def __init__(
        self,
        incoming_lines: list[bytes] | None = None,
        raise_on_read: Exception | None = None,
    ) -> None:
        self.is_open = True
        self._incoming = list(incoming_lines or [])
        self._raise_on_read = raise_on_read
        self.written: list[bytes] = []

    def readline(self) -> bytes:
        if self._raise_on_read is not None:
            raise self._raise_on_read
        if not self._incoming:
            return b""
        return self._incoming.pop(0)

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.is_open = False


def test_t1_reproducibility_sifting_and_sample_discard() -> None:
    """T1: Same seed reproduces exact results; sifting and sample disclosure behave correctly."""
    r1 = run_experiment(
        n_bits=500,
        eve_enabled=False,
        intercept_fraction=0.0,
        noise_level=0.0,
        sample_fraction=0.2,
        qber_threshold=11.0,
        seed=123,
    )
    r2 = run_experiment(
        n_bits=500,
        eve_enabled=False,
        intercept_fraction=0.0,
        noise_level=0.0,
        sample_fraction=0.2,
        qber_threshold=11.0,
        seed=123,
    )
    assert r1 == r2
    assert r1.final_key_length == r1.n_sifted - r1.sample_size

    rng = np.random.default_rng(7)
    alice = prepare_alice_states(200, rng=rng)
    bob = measure_states(alice.states, rng=rng)
    sifted = sift_keys(alice.bits, alice.bases, bob.bits, bob.bases)
    expected_kept = np.flatnonzero(alice.bases == bob.bases)
    assert np.array_equal(sifted.kept_indices, expected_kept)

    qber_res = evaluate_qber(
        sifted.alice_sifted_bits,
        sifted.bob_sifted_bits,
        sample_fraction=0.25,
        rng=rng,
    )
    assert qber_res.final_alice_key.size == sifted.n_sifted - qber_res.sample_size


def test_t2_ideal_channel_zero_qber() -> None:
    """T2: Ideal channel (Eve off, 0% noise) yields 0% QBER and ACCEPT."""
    for seed in range(1, 6):
        res = run_experiment(
            n_bits=1000,
            eve_enabled=False,
            intercept_fraction=0.0,
            noise_level=0.0,
            sample_fraction=0.2,
            qber_threshold=11.0,
            seed=seed,
        )
        assert res.qber_percent == 0.0
        assert res.errors == 0
        assert res.status == "ACCEPT"
        assert res.final_key_match_rate == 1.0


def test_t3_full_intercept_resend_mean_qber() -> None:
    """T3: Full intercept-resend (100% Eve, 0% noise) averages ~25% QBER across seeds."""
    qbers = []
    statuses = []
    for seed in range(200, 225):
        res = run_experiment(
            n_bits=1500,
            eve_enabled=True,
            intercept_fraction=1.0,
            noise_level=0.0,
            sample_fraction=0.2,
            qber_threshold=11.0,
            seed=seed,
        )
        assert res.qber_percent is not None
        qbers.append(res.qber_percent)
        statuses.append(res.status)

    mean_qber = float(np.mean(qbers))
    assert 21.0 <= mean_qber <= 29.0
    assert all(s in {"REVIEW", "ABORT"} for s in statuses)


def test_t4_partial_eve_rising_qber() -> None:
    """T4: Rising Eve intercept_fraction produces monotonically rising mean QBER."""
    fractions = [0.0, 0.25, 0.5, 1.0]
    means = []
    for frac in fractions:
        runs = [
            run_experiment(
                n_bits=1500,
                eve_enabled=(frac > 0.0),
                intercept_fraction=frac,
                noise_level=0.0,
                sample_fraction=0.2,
                qber_threshold=11.0,
                seed=seed,
            ).qber_percent
            for seed in range(300, 315)
        ]
        means.append(float(np.mean([q for q in runs if q is not None])))

    assert means[0] == 0.0
    assert means[0] < means[1] < means[2] < means[3]


def test_t5_channel_noise_rising_qber() -> None:
    """T5: Rising channel noise_level (Eve off) produces monotonically rising mean QBER."""
    noise_levels = [0.0, 0.02, 0.06, 0.12]
    means = []
    for noise in noise_levels:
        runs = [
            run_experiment(
                n_bits=1500,
                eve_enabled=False,
                intercept_fraction=0.0,
                noise_level=noise,
                sample_fraction=0.2,
                qber_threshold=11.0,
                seed=seed,
            ).qber_percent
            for seed in range(400, 415)
        ]
        means.append(float(np.mean([q for q in runs if q is not None])))

    assert means[0] == 0.0
    assert means[0] < means[1] < means[2] < means[3]


def test_t6_insufficient_sample_handling() -> None:
    """T6: Zero/tiny sifted samples return INSUFFICIENT_SAMPLE without ZeroDivisionError."""
    res_zero = run_experiment(
        n_bits=0,
        eve_enabled=False,
        intercept_fraction=0.0,
        noise_level=0.0,
        sample_fraction=0.2,
        qber_threshold=11.0,
        seed=42,
    )
    assert res_zero.status == "INSUFFICIENT_SAMPLE"
    assert res_zero.qber_percent is None
    assert res_zero.sample_size == 0

    res_tiny = run_experiment(
        n_bits=2,
        eve_enabled=False,
        intercept_fraction=0.0,
        noise_level=0.0,
        sample_fraction=0.2,
        qber_threshold=11.0,
        seed=42,
    )
    assert res_tiny.status == "INSUFFICIENT_SAMPLE"
    assert res_tiny.qber_percent is None

    res_no_sample = run_experiment(
        n_bits=200,
        eve_enabled=False,
        intercept_fraction=0.0,
        noise_level=0.0,
        sample_fraction=0.0,
        qber_threshold=11.0,
        seed=42,
    )
    assert res_no_sample.status == "INSUFFICIENT_SAMPLE"
    assert res_no_sample.qber_percent is None


def test_t7_serial_json_protocol_validation() -> None:
    """T7: Valid ESP32 JSON commands parse cleanly; malformed payloads raise ProtocolError."""
    cmd_run = parse_incoming_json(
        b'{"cmd":"RUN","eve":true,"intercept_fraction":1.0,"n_bits":1000}\n'
    )
    assert cmd_run["cmd"] == "RUN"
    assert cmd_run["eve"] is True
    assert cmd_run["intercept_fraction"] == 1.0
    assert cmd_run["n_bits"] == 1000

    for simple_cmd in ("RESET", "STATUS", "PING"):
        parsed = parse_incoming_json(json.dumps({"cmd": simple_cmd}))
        assert parsed == {"cmd": simple_cmd}

    invalid_inputs = [
        b"",
        b"{bad json",
        b"[]",
        b'{"cmd":"UNKNOWN"}',
        b'{"cmd":"RUN","eve":"yes"}',
        b'{"cmd":"RUN","eve":true,"intercept_fraction":1.5}',
        b'{"cmd":"RUN","eve":false,"n_bits":2}',
        b"\xff\xfe",
    ]
    for bad in invalid_inputs:
        with pytest.raises(ProtocolError):
            parse_incoming_json(bad)


def test_t8_serial_controller_timeout_malformed_and_disconnect() -> None:
    """T8: Controller handles timeouts, malformed messages, valid RUN, and disconnects safely."""
    # Empty readline -> timeout returns None without fabricating a QBER result
    timeout_port = _MockSerialPort(incoming_lines=[])
    ctrl_timeout = QKDSerialController(serial_conn=timeout_port)
    assert ctrl_timeout.process_once() is None
    assert timeout_port.written == []

    # Malformed line -> writes structured ERROR response
    bad_port = _MockSerialPort(incoming_lines=[b"{not-valid-json\n"])
    ctrl_bad = QKDSerialController(serial_conn=bad_port)
    err_resp = ctrl_bad.process_once()
    assert err_resp is not None
    assert err_resp["type"] == "ERROR"
    assert len(bad_port.written) == 1

    # Valid RUN + PING + RESET + STATUS round trip
    run_port = _MockSerialPort(
        incoming_lines=[
            b'{"cmd":"PING"}\n',
            b'{"cmd":"RUN","eve":true,"intercept_fraction":1.0,"n_bits":500,"seed":99}\n',
            b'{"cmd":"STATUS"}\n',
            b'{"cmd":"RESET"}\n',
        ]
    )
    ctrl = QKDSerialController(serial_conn=run_port)
    pong = ctrl.process_once()
    result = ctrl.process_once()
    status = ctrl.process_once()
    reset = ctrl.process_once()

    assert pong == {"type": "PONG", "status": "OK"}
    assert result is not None
    assert result["type"] == "RESULT"
    assert result["eve_enabled"] is True
    assert result["n_transmitted"] == 500
    assert status is not None and status["has_last_result"] is True
    assert reset == {"type": "ACK", "cmd": "RESET", "status": "READY"}

    # COM port disconnect during read -> marks disconnected and returns None
    dc_port = _MockSerialPort(raise_on_read=serial.SerialException("Port unplugged"))
    ctrl_dc = QKDSerialController(serial_conn=dc_port)
    assert ctrl_dc.process_once() is None
    assert ctrl_dc.connected is False


def test_t9_dataset_and_ml_zero_seed_leakage() -> None:
    """T9: E1-E6 batch runner and ML evaluation maintain strict seed-disjoint train/test splits."""
    seeds = list(range(101, 113))
    df = generate_experiment_dataset(seeds=seeds, n_bits=600)

    assert set(df["experiment_id"].unique()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert set(df["scenario_label"].unique()) == set(CLASS_NAMES)

    train_df, test_df, train_seeds, test_seeds = split_by_seed(
        df, test_size=0.3, random_state=42
    )
    assert set(train_seeds).isdisjoint(set(test_seeds))
    assert set(train_df["seed"]).isdisjoint(set(test_df["seed"]))

    _, report, preds_df = evaluate_models(df, test_size=0.3, random_state=42, n_estimators=50)
    assert set(report.train_seeds).isdisjoint(set(report.test_seeds))
    assert 0.0 <= report.rf_accuracy <= 1.0
    assert 0.0 <= report.binary_eve_baseline_accuracy <= 1.0
    assert len(report.rf_confusion_matrix) == len(CLASS_NAMES)
    assert "rf_predicted_label" in preds_df.columns
