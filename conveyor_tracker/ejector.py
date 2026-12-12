"""Turn line-crossing events into timed PLC ejector commands.

A camera sees an object cross a virtual line; a pneumatic ejector sits a
fixed distance downstream. The controller must fire the right valve when
the object arrives, after allowing for inference latency and valve
response time. Commands can be serialised as Modbus RTU "Write Single
Coil" (FC05) frames for a PLC such as a Delta DVP.
"""

from __future__ import annotations

from dataclasses import dataclass

from .counter import CrossingEvent


def crc16_modbus(data: bytes) -> int:
    """Standard Modbus RTU CRC-16 (poly 0xA001, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def write_single_coil_frame(slave_id: int, coil: int, on: bool) -> bytes:
    """Build a Modbus RTU FC05 frame, CRC appended little-endian."""
    if not 0 <= slave_id <= 247:
        raise ValueError("slave_id must be 0..247")
    if not 0 <= coil <= 0xFFFF:
        raise ValueError("coil address must be 0..65535")
    pdu = bytes([slave_id, 0x05, coil >> 8, coil & 0xFF, 0xFF if on else 0x00, 0x00])
    crc = crc16_modbus(pdu)
    return pdu + bytes([crc & 0xFF, crc >> 8])


@dataclass(frozen=True)
class BeltConfig:
    fps: float = 15.0
    mm_per_px: float = 1.0
    ejector_distance_mm: float = 400.0  # from the counting line to the air nozzle
    nominal_speed_mm_s: float = 250.0  # used when the track speed is unreliable
    inference_latency_ms: float = 60.0  # camera -> decision delay
    valve_response_ms: float = 25.0  # solenoid opening time
    pulse_ms: float = 80.0
    min_track_speed_px: float = 0.5  # below this, trust the nominal belt speed


@dataclass(frozen=True)
class EjectCommand:
    track_id: int
    cls: str
    coil: int
    detect_time_s: float
    fire_at_s: float
    pulse_ms: float
    speed_mm_s: float
    feasible: bool

    def modbus_frames(self, slave_id: int = 1) -> tuple[bytes, bytes]:
        """ON frame (sent at ``fire_at_s``) and OFF frame (after ``pulse_ms``)."""
        return (
            write_single_coil_frame(slave_id, self.coil, True),
            write_single_coil_frame(slave_id, self.coil, False),
        )


class EjectorScheduler:
    """Maps classes to ejector coils and computes when to fire them."""

    def __init__(self, belt: BeltConfig, coil_map: dict[str, int]) -> None:
        self.belt = belt
        self.coil_map = dict(coil_map)
        self.commands: list[EjectCommand] = []

    def speed_mm_s(self, event: CrossingEvent) -> float:
        b = self.belt
        if abs(event.velocity_px) < b.min_track_speed_px:
            return b.nominal_speed_mm_s
        return abs(event.velocity_px) * b.mm_per_px * b.fps

    def schedule(self, event: CrossingEvent) -> EjectCommand | None:
        """Return a command for classes that have a coil, else ``None`` (pass through)."""
        coil = self.coil_map.get(event.cls)
        if coil is None:
            return None
        b = self.belt
        speed = self.speed_mm_s(event)
        detect_t = event.frame / b.fps
        # At detection the object is already ``overshoot_px`` past the line.
        remaining_mm = max(0.0, b.ejector_distance_mm - event.overshoot_px * b.mm_per_px)
        travel_s = remaining_mm / speed
        # The frame was captured inference_latency earlier than we act on it,
        # and the valve needs valve_response to open: fire early by that much,
        # centred on the object.
        half_pulse = b.pulse_ms / 2000.0
        lead_s = b.valve_response_ms / 1000.0 + half_pulse
        fire_at = detect_t + travel_s - lead_s
        earliest = detect_t + b.inference_latency_ms / 1000.0
        cmd = EjectCommand(
            track_id=event.track_id,
            cls=event.cls,
            coil=coil,
            detect_time_s=round(detect_t, 4),
            fire_at_s=round(max(fire_at, earliest), 4),
            pulse_ms=b.pulse_ms,
            speed_mm_s=round(speed, 1),
            feasible=fire_at >= earliest,
        )
        self.commands.append(cmd)
        return cmd
