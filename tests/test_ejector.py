import pytest

from conveyor_tracker import (BeltConfig, CrossingEvent, EjectorScheduler, crc16_modbus,
                              write_single_coil_frame)


def test_crc_matches_modbus_spec_example():
    # Modbus spec example: slave 0x11, FC05, coil 0x00AC ON -> CRC 4E 8B
    frame = write_single_coil_frame(0x11, 0x00AC, True)
    assert frame.hex(" ") == "11 05 00 ac ff 00 4e 8b"


def test_crc_known_value():
    assert crc16_modbus(b"123456789") == 0x4B37


def test_off_frame_and_validation():
    assert write_single_coil_frame(1, 2, False)[:6] == bytes([1, 5, 0, 2, 0, 0])
    with pytest.raises(ValueError):
        write_single_coil_frame(300, 0, True)
    with pytest.raises(ValueError):
        write_single_coil_frame(1, 70000, True)


def belt(**kw):
    base = dict(fps=10, mm_per_px=2.0, ejector_distance_mm=500, inference_latency_ms=50,
                valve_response_ms=20, pulse_ms=60, nominal_speed_mm_s=250)
    base.update(kw)
    return BeltConfig(**base)


def test_fire_time_from_track_speed():
    # 12.5 px/frame * 2 mm/px * 10 fps = 250 mm/s -> 2.0 s travel
    sched = EjectorScheduler(belt(), {"PET": 3})
    cmd = sched.schedule(CrossingEvent(frame=10, track_id=1, cls="PET", velocity_px=12.5))
    assert cmd.coil == 3
    assert cmd.speed_mm_s == 250
    assert cmd.detect_time_s == 1.0
    assert cmd.fire_at_s == pytest.approx(1.0 + 2.0 - 0.020 - 0.030)
    assert cmd.feasible


def test_overshoot_shortens_travel():
    sched = EjectorScheduler(belt(), {"PET": 0})
    a = sched.schedule(CrossingEvent(10, 1, "PET", 12.5, overshoot_px=0))
    b = sched.schedule(CrossingEvent(10, 2, "PET", 12.5, overshoot_px=25))  # 50 mm
    assert a.fire_at_s - b.fire_at_s == pytest.approx(0.2)


def test_unmapped_class_passes_through():
    assert EjectorScheduler(belt(), {"PET": 0}).schedule(CrossingEvent(1, 1, "glass", 10)) is None


def test_stalled_track_uses_nominal_speed():
    cmd = EjectorScheduler(belt(), {"PET": 0}).schedule(CrossingEvent(1, 1, "PET", 0.0))
    assert cmd.speed_mm_s == 250


def test_ejector_too_close_is_flagged_infeasible():
    cmd = EjectorScheduler(belt(ejector_distance_mm=10), {"PET": 0}).schedule(
        CrossingEvent(10, 1, "PET", 12.5))
    assert not cmd.feasible
    assert cmd.fire_at_s == pytest.approx(1.05)
