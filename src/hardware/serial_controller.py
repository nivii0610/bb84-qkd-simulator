"""PySerial 115200-baud newline-delimited JSON controller for the ESP32 QKD panel."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import serial
from serial.tools import list_ports

from src.bb84.engine import ExperimentResult, run_experiment

logger = logging.getLogger(__name__)

DEFAULT_BAUD_RATE = 115200
DEFAULT_TIMEOUT_SECONDS = 5.0
VALID_COMMANDS = frozenset({"RUN", "RESET", "STATUS", "PING"})


class ProtocolError(ValueError):
    """Raised when an incoming serial JSON message fails schema validation."""


class SerialLike(Protocol):
    """Minimal serial stream interface enabling hardware-free unit testing."""

    is_open: bool

    def readline(self) -> bytes:
        ...

    def write(self, data: bytes) -> int:
        ...

    def flush(self) -> None:
        ...

    def close(self) -> None:
        ...


def serialize_payload(payload: dict[str, Any]) -> bytes:
    """Serialize a dictionary as a compact, newline-terminated UTF-8 JSON line."""
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    return text.encode("utf-8")


def parse_incoming_json(raw_message: str | bytes) -> dict[str, Any]:
    """Decode and validate an incoming ESP32 JSON command line.

    Expected commands:
        - ``{"cmd":"RUN","eve":true,"intercept_fraction":1.0,"n_bits":1000}``
        - ``{"cmd":"RESET"}``
        - ``{"cmd":"STATUS"}``
        - ``{"cmd":"PING"}``

    Args:
        raw_message: Raw bytes or string read from the serial line.

    Returns:
        Validated and normalized command dictionary.

    Raises:
        ProtocolError: If UTF-8 decoding fails, JSON is malformed, or fields
            violate protocol constraints.
    """
    if isinstance(raw_message, bytes):
        try:
            text = raw_message.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"Invalid UTF-8 serial payload: {exc}") from exc
    elif isinstance(raw_message, str):
        text = raw_message.strip()
    else:
        raise ProtocolError(f"Expected str or bytes, got {type(raw_message).__name__}")

    if not text:
        raise ProtocolError("Empty serial message.")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"Malformed JSON payload: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ProtocolError("JSON payload must be an object.")

    cmd = parsed.get("cmd")
    if not isinstance(cmd, str) or cmd.upper() not in VALID_COMMANDS:
        raise ProtocolError(
            f"Unsupported or missing 'cmd': {cmd!r}. Expected one of {sorted(VALID_COMMANDS)}."
        )

    normalized_cmd = cmd.upper()
    if normalized_cmd != "RUN":
        return {"cmd": normalized_cmd}

    eve = parsed.get("eve", False)
    if not isinstance(eve, bool):
        raise ProtocolError(f"'eve' must be a boolean, got {eve!r}")

    intercept_fraction = parsed.get("intercept_fraction", 1.0 if eve else 0.0)
    if isinstance(intercept_fraction, bool) or not isinstance(
        intercept_fraction, (int, float)
    ):
        raise ProtocolError(
            f"'intercept_fraction' must be numeric, got {intercept_fraction!r}"
        )
    intercept_fraction = float(intercept_fraction)
    if not 0.0 <= intercept_fraction <= 1.0:
        raise ProtocolError(
            f"'intercept_fraction' must be in [0.0, 1.0], got {intercept_fraction}"
        )

    n_bits = parsed.get("n_bits", 1000)
    if isinstance(n_bits, bool) or not isinstance(n_bits, int) or not 10 <= n_bits <= 1_000_000:
        raise ProtocolError(
            f"'n_bits' must be an integer between 10 and 1,000,000, got {n_bits!r}"
        )

    noise_level = parsed.get("noise_level", 0.0)
    if isinstance(noise_level, bool) or not isinstance(noise_level, (int, float)):
        raise ProtocolError(f"'noise_level' must be numeric, got {noise_level!r}")
    noise_level = float(noise_level)
    if not 0.0 <= noise_level <= 1.0:
        raise ProtocolError(f"'noise_level' must be in [0.0, 1.0], got {noise_level}")

    sample_fraction = parsed.get("sample_fraction", 0.2)
    if isinstance(sample_fraction, bool) or not isinstance(
        sample_fraction, (int, float)
    ):
        raise ProtocolError(
            f"'sample_fraction' must be numeric, got {sample_fraction!r}"
        )
    sample_fraction = float(sample_fraction)
    if not 0.0 <= sample_fraction <= 1.0:
        raise ProtocolError(
            f"'sample_fraction' must be in [0.0, 1.0], got {sample_fraction}"
        )

    qber_threshold = parsed.get("qber_threshold", 11.0)
    if isinstance(qber_threshold, bool) or not isinstance(
        qber_threshold, (int, float)
    ):
        raise ProtocolError(f"'qber_threshold' must be numeric, got {qber_threshold!r}")
    qber_threshold = float(qber_threshold)
    if qber_threshold < 0.0:
        raise ProtocolError(f"'qber_threshold' must be >= 0.0, got {qber_threshold}")

    seed = parsed.get("seed", None)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ProtocolError(f"'seed' must be an integer or null, got {seed!r}")

    return {
        "cmd": "RUN",
        "eve": eve,
        "intercept_fraction": intercept_fraction,
        "n_bits": n_bits,
        "noise_level": noise_level,
        "sample_fraction": sample_fraction,
        "qber_threshold": qber_threshold,
        "seed": seed,
    }


def list_available_ports() -> list[dict[str, str]]:
    """Return available serial ports on the host OS without raising on failure."""
    try:
        return [
            {
                "device": port.device,
                "description": port.description or "",
                "hwid": port.hwid or "",
            }
            for port in list_ports.comports()
        ]
    except Exception as exc:  # pragma: no cover - defensive OS enumeration guard
        logger.warning("Failed to enumerate COM ports: %s", exc)
        return []


@dataclass
class QKDSerialController:
    """Manages bidirectional JSON communication between Python BB84 engine and ESP32.

    Attributes:
        port: Serial port device name (e.g. ``"COM3"``) when opening hardware port.
        baud_rate: Serial baud rate (default ``115200``).
        timeout_seconds: Read timeout in seconds (default ``5.0``).
        default_noise_level: Fallback noise level applied if omitted in ``RUN``.
        default_qber_threshold: Fallback QBER threshold (%) if omitted in ``RUN``.
        serial_conn: Optional injected serial-like connection for testing.
    """

    port: str | None = None
    baud_rate: int = DEFAULT_BAUD_RATE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    default_noise_level: float = 0.0
    default_sample_fraction: float = 0.2
    default_qber_threshold: float = 11.0
    serial_conn: SerialLike | None = None
    last_result: ExperimentResult | None = field(default=None, init=False)
    connected: bool = field(default=False, init=False)
    last_error: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.serial_conn is not None:
            self.connected = bool(getattr(self.serial_conn, "is_open", True))

    def connect(self) -> bool:
        """Open the configured COM port if not already connected."""
        if self.serial_conn is not None and getattr(self.serial_conn, "is_open", True):
            self.connected = True
            return True
        if not self.port:
            self.last_error = "No serial port specified."
            self.connected = False
            return False

        try:
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout_seconds,
                write_timeout=2.0,
            )
            self.connected = True
            self.last_error = None
            return True
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"Failed to open serial port {self.port}: {exc}"
            logger.error(self.last_error)
            self.connected = False
            return False

    def close(self) -> None:
        """Close the serial port cleanly."""
        if self.serial_conn is not None:
            try:
                self.serial_conn.close()
            except (serial.SerialException, OSError):
                pass
        self.connected = False

    def __enter__(self) -> QKDSerialController:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def handle_command(self, command: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a validated command dict and return the JSON-serializable response."""
        cmd = command["cmd"]
        if cmd == "PING":
            return {"type": "PONG", "status": "OK"}

        if cmd == "RESET":
            self.last_result = None
            self.last_error = None
            return {"type": "ACK", "cmd": "RESET", "status": "READY"}

        if cmd == "STATUS":
            return {
                "type": "STATUS",
                "status": "READY" if self.last_result is None else self.last_result.status,
                "has_last_result": self.last_result is not None,
                "last_result": (
                    self.last_result.to_serial_payload()
                    if self.last_result is not None
                    else None
                ),
            }

        if cmd == "RUN":
            noise = command.get("noise_level", 0.0)
            if noise == 0.0 and self.default_noise_level > 0.0:
                noise = self.default_noise_level
            sample_fraction = command.get(
                "sample_fraction", self.default_sample_fraction
            )
            qber_threshold = command.get(
                "qber_threshold", self.default_qber_threshold
            )
            result = run_experiment(
                n_bits=command["n_bits"],
                eve_enabled=command["eve"],
                intercept_fraction=command["intercept_fraction"],
                noise_level=noise,
                sample_fraction=sample_fraction,
                qber_threshold=qber_threshold,
                seed=command.get("seed"),
            )
            self.last_result = result
            return result.to_serial_payload()

        raise ProtocolError(f"Unhandled command: {cmd!r}")

    def send_payload(self, payload: dict[str, Any]) -> bool:
        """Write a JSON payload line to the serial port, handling disconnects."""
        if self.serial_conn is None or not getattr(self.serial_conn, "is_open", True):
            self.connected = False
            self.last_error = "Serial connection is not open."
            return False

        try:
            self.serial_conn.write(serialize_payload(payload))
            self.serial_conn.flush()
            return True
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"Serial write error / disconnect: {exc}"
            logger.error(self.last_error)
            self.connected = False
            return False

    def read_command_line(self) -> bytes | None:
        """Read one line from serial. Returns ``None`` on timeout or disconnect."""
        if self.serial_conn is None or not getattr(self.serial_conn, "is_open", True):
            self.connected = False
            self.last_error = "Serial connection is not open."
            return None

        try:
            raw = self.serial_conn.readline()
            if not raw:
                return None
            return raw
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"Serial read error / disconnect: {exc}"
            logger.error(self.last_error)
            self.connected = False
            return None

    def process_once(self) -> dict[str, Any] | None:
        """Read one command line, validate, execute, and send the JSON response.

        Returns:
            Response payload sent (or generated), or ``None`` if no line arrived
            before timeout or the port disconnected.
        """
        raw = self.read_command_line()
        if raw is None:
            return None

        try:
            command = parse_incoming_json(raw)
            response = self.handle_command(command)
        except ProtocolError as exc:
            response = {
                "type": "ERROR",
                "code": "MALFORMED_MESSAGE",
                "message": str(exc),
            }
            self.last_error = str(exc)

        self.send_payload(response)
        return response

    def listen_loop(
        self,
        stop_event: threading.Event | None = None,
        on_response: Callable[[dict[str, Any]], None] | None = None,
        idle_sleep_seconds: float = 0.02,
    ) -> None:
        """Continuously process incoming ESP32 JSON commands until stopped or disconnected."""
        if not self.connected and not self.connect():
            return

        while self.connected:
            if stop_event is not None and stop_event.is_set():
                break
            response = self.process_once()
            if response is not None and on_response is not None:
                on_response(response)
            elif response is None and self.connected:
                time.sleep(idle_sleep_seconds)
