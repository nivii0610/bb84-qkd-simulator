"""Hardware communication package for ESP32 USB-Serial control."""

from src.hardware.serial_controller import (
    DEFAULT_BAUD_RATE,
    DEFAULT_TIMEOUT_SECONDS,
    ProtocolError,
    QKDSerialController,
    list_available_ports,
    parse_incoming_json,
    serialize_payload,
)

__all__ = [
    "DEFAULT_BAUD_RATE",
    "DEFAULT_TIMEOUT_SECONDS",
    "ProtocolError",
    "QKDSerialController",
    "list_available_ports",
    "parse_incoming_json",
    "serialize_payload",
]
