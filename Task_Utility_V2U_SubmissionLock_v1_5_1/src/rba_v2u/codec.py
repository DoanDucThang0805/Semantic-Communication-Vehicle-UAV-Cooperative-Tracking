from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np


CLASS_TO_ID = {
    "unknown": 0,
    "car": 1,
    "truck": 2,
    "vehicle": 3,
    "cyclist": 4,
    "pedestrian": 5,
}
ID_TO_CLASS = {value: key for key, value in CLASS_TO_ID.items()}


@dataclass(frozen=True)
class CodecConfig:
    position_range_m: float
    velocity_range_mps: float
    dimension_range_m: float
    position_bits: int
    velocity_bits: int
    dimension_bits: int
    yaw_bits: int
    confidence_bits: int
    covariance_bits: int
    class_bits: int
    sender_track_id_bits: int
    header_bits: int


def _quantize(value: float, low: float, high: float, bits: int) -> int:
    levels = (1 << bits) - 1
    clipped = float(np.clip(value, low, high))
    return int(round((clipped - low) * levels / (high - low)))


def _dequantize(code: int, low: float, high: float, bits: int) -> float:
    levels = (1 << bits) - 1
    return float(low + code * (high - low) / levels)


class BitWriter:
    def __init__(self):
        self.value = 0
        self.n_bits = 0

    def write(self, value: int, bits: int) -> None:
        if value < 0 or value >= (1 << bits):
            raise ValueError(f"Value {value} does not fit in {bits} bits.")
        self.value = (self.value << bits) | value
        self.n_bits += bits

    def to_bytes(self) -> bytes:
        n_bytes = (self.n_bits + 7) // 8
        padding = n_bytes * 8 - self.n_bits
        return (self.value << padding).to_bytes(n_bytes, "big")


class BitReader:
    def __init__(self, payload: bytes):
        self.value = int.from_bytes(payload, "big")
        self.remaining = len(payload) * 8

    def read(self, bits: int) -> int:
        if bits > self.remaining:
            raise ValueError("Insufficient payload bits.")
        shift = self.remaining - bits
        result = (self.value >> shift) & ((1 << bits) - 1)
        self.remaining -= bits
        return result


class ObjectSemanticCodec:
    """Digital object-state message; ground-truth ID is never encoded."""

    def __init__(self, cfg: CodecConfig):
        self.cfg = cfg

    @property
    def payload_bits(self) -> int:
        c = self.cfg
        fields = (
            c.header_bits
            + c.sender_track_id_bits
            + c.class_bits
            + 3 * c.position_bits
            + 3 * c.dimension_bits
            + c.yaw_bits
            + 2 * c.velocity_bits
            + c.confidence_bits
            + 2 * c.covariance_bits
        )
        return int(8 * ((fields + 7) // 8))

    def encode(self, message: dict) -> bytes:
        c = self.cfg
        w = BitWriter()
        w.write(1, c.header_bits)
        w.write(
            int(message["sender_track_id"]) % (1 << c.sender_track_id_bits),
            c.sender_track_id_bits,
        )
        class_id = CLASS_TO_ID.get(str(message["class_name"]).lower(), 0)
        w.write(class_id, c.class_bits)
        for key in ("x", "y", "z"):
            w.write(
                _quantize(
                    message[key],
                    -c.position_range_m,
                    c.position_range_m,
                    c.position_bits,
                ),
                c.position_bits,
            )
        for key in ("length", "width", "height"):
            w.write(
                _quantize(
                    message[key],
                    0.0,
                    c.dimension_range_m,
                    c.dimension_bits,
                ),
                c.dimension_bits,
            )
        w.write(
            _quantize(message["yaw"], -np.pi, np.pi, c.yaw_bits),
            c.yaw_bits,
        )
        for key in ("vx", "vy"):
            w.write(
                _quantize(
                    message[key],
                    -c.velocity_range_mps,
                    c.velocity_range_mps,
                    c.velocity_bits,
                ),
                c.velocity_bits,
            )
        w.write(
            _quantize(message["confidence"], 0.0, 1.0, c.confidence_bits),
            c.confidence_bits,
        )
        for key in ("sigma_pos", "sigma_vel"):
            w.write(
                _quantize(message[key], 0.0, 16.0, c.covariance_bits),
                c.covariance_bits,
            )
        payload = w.to_bytes()
        if len(payload) * 8 != self.payload_bits:
            raise RuntimeError("Codec bit accounting mismatch.")
        return payload

    def decode(self, payload: bytes) -> dict:
        c = self.cfg
        r = BitReader(payload)
        _ = r.read(c.header_bits)
        result = {"sender_track_id": r.read(c.sender_track_id_bits)}
        result["class_name"] = ID_TO_CLASS.get(r.read(c.class_bits), "unknown")
        for key in ("x", "y", "z"):
            result[key] = _dequantize(
                r.read(c.position_bits),
                -c.position_range_m,
                c.position_range_m,
                c.position_bits,
            )
        for key in ("length", "width", "height"):
            result[key] = _dequantize(
                r.read(c.dimension_bits),
                0.0,
                c.dimension_range_m,
                c.dimension_bits,
            )
        result["yaw"] = _dequantize(
            r.read(c.yaw_bits), -np.pi, np.pi, c.yaw_bits
        )
        for key in ("vx", "vy"):
            result[key] = _dequantize(
                r.read(c.velocity_bits),
                -c.velocity_range_mps,
                c.velocity_range_mps,
                c.velocity_bits,
            )
        result["confidence"] = _dequantize(
            r.read(c.confidence_bits), 0.0, 1.0, c.confidence_bits
        )
        for key in ("sigma_pos", "sigma_vel"):
            result[key] = _dequantize(
                r.read(c.covariance_bits), 0.0, 16.0, c.covariance_bits
            )
        return result


class FloatObjectCodec:
    """Byte-aligned float32 object-state codec for the preregistered ablation.

    Layout: 32-bit header, 24-bit sender track ID, 8-bit class ID, followed by
    twelve IEEE-754 float32 values (center, dimensions, yaw, velocity,
    confidence, and position/velocity uncertainty). Total: 56 bytes / 448 bits.
    """

    _FLOAT_FIELDS = (
        "x",
        "y",
        "z",
        "length",
        "width",
        "height",
        "yaw",
        "vx",
        "vy",
        "confidence",
        "sigma_pos",
        "sigma_vel",
    )

    @property
    def payload_bits(self) -> int:
        return 448

    def encode(self, message: dict) -> bytes:
        track_id = int(message["sender_track_id"]) % (1 << 24)
        class_id = CLASS_TO_ID.get(str(message["class_name"]).lower(), 0)
        prefix = (1).to_bytes(4, "big") + track_id.to_bytes(3, "big") + bytes([class_id])
        values = [float(message[name]) for name in self._FLOAT_FIELDS]
        payload = prefix + struct.pack(">12f", *values)
        if len(payload) * 8 != self.payload_bits:
            raise RuntimeError("Float codec bit accounting mismatch.")
        return payload

    def decode(self, payload: bytes) -> dict:
        if len(payload) * 8 != self.payload_bits:
            raise ValueError("Float codec requires exactly 56 bytes.")
        result = {
            "sender_track_id": int.from_bytes(payload[4:7], "big"),
            "class_name": ID_TO_CLASS.get(payload[7], "unknown"),
        }
        values = struct.unpack(">12f", payload[8:])
        result.update(dict(zip(self._FLOAT_FIELDS, map(float, values))))
        return result
