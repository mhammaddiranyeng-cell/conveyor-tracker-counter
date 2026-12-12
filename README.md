# conveyor-tracker-counter

[![CI](https://github.com/mhammaddiranyeng-cell/conveyor-tracker-counter/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/conveyor-tracker-counter/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Turns per-frame object detections from a conveyor-belt camera into reliable counts and accurately timed PLC ejector pulses.**

A detector such as YOLOv8n on a Raspberry Pi reports *boxes per frame*. A sorting line needs to know
*how many objects of each class passed* and *when to fire the air-jet that knocks each one off the belt*.
Between those two sits the part that usually breaks in the field: missed frames, wobbling boxes, labels that
flicker between classes, and objects entering half-visible at the frame edge. This library fills that gap. It is pure
Python and numpy, runs in about 1 ms per frame and needs no camera, model or GPU to try out.

It grew out of the [RiverExtract](https://github.com/mhammaddiranyeng-cell/RiverExtract) waste-sorting line
(YOLOv8 on a Raspberry Pi driving a Delta PLC).

## The problem

| Field issue | What goes wrong | How this repo handles it |
|---|---|---|
| Detector misses an object for a few frames | Object gets a new ID and is counted twice | Constant-velocity *coasting* keeps the track alive for `max_misses` frames |
| Low FPS / fast belt | Predicted and detected boxes no longer overlap | Second matching stage gated on centre distance |
| Label flickers (PET → glass → PET) | Wrong bin, wrong counts | Confidence-weighted class vote over the whole track |
| Object enters clipped at the image edge | Box centre moves too fast, so the speed estimate is too high and the jet fires early | Clipped boxes are excluded from a least-squares speed fit |
| Object already past the line when first seen | Ejector fires up to one frame early | Overshoot past the line is subtracted from the travel distance |
| Inference latency and valve response time | Jet misses the object | Fire time leads by valve response time plus half the pulse; flagged *infeasible* if the ejector is too close |

## How it works

```mermaid
flowchart LR
    A[Camera / YOLOv8<br/>or simulator] -->|boxes per frame| B[ConveyorTracker<br/>IoU + distance matching<br/>coasting, class vote]
    B -->|confirmed tracks| C[LineCounter<br/>virtual line x = 320]
    C -->|CrossingEvent<br/>class, speed, overshoot| D[EjectorScheduler<br/>belt geometry, latency]
    D -->|EjectCommand fire_at, coil| E[Modbus RTU FC05<br/>to PLC coil]
    C --> F[Counts per class]
```

* **`geometry.py`**: vectorised IoU and greedy assignment (no scipy, Pi-friendly).
* **`tracker.py`**: `ConveyorTracker` with constant-velocity prediction, two-stage matching, coasting and a class vote.
* **`counter.py`**: `LineCounter` counts each track once in the chosen direction, including crossings that happen during missed frames.
* **`ejector.py`**: `EjectorScheduler` turns crossings into `EjectCommand`s and builds Modbus RTU *Write Single Coil* frames with CRC-16 (checked against the example in the Modbus spec).
* **`simulator.py`**: a synthetic belt with a noisy detector (miss rate, box jitter, class confusion, false positives) with ground truth.
* **`pipeline.py`**: the end-to-end run plus evaluation: count accuracy, double counts, ID switches, class accuracy, ejector hits and timing error.

## Example output

`python -m conveyor_tracker simulate` (900 frames, 10 % missed detections, 8 % label noise):

| Metric | Value |
|---|---:|
| Count accuracy | 100.0 % (76 / 76 objects) |
| Double counts / false counts | 0 / 0 |
| Class accuracy of counted objects | 100.0 % (frame-level label noise is 8 %) |
| Correct / wrong / missed ejections | 44 / 0 / 0 |
| Mean ejector timing error | 15 ms (valve pulse is 80 ms) |
| Tracker cost | ≈1 ms / frame |

Robustness sweep, included in the report:

| Miss rate | Count accuracy | Double counts | ID switches |
|---:|---:|---:|---:|
| 0 % | 100.0 % | 0 | 0 |
| 20 % | 100.0 % | 0 | 0 |
| 30 % | 100.0 % | 0 | 3 |
| 40 % | 97.4 % | 0 | 8 |

The full report is in [`examples/sample_report.md`](examples/sample_report.md). It includes the ejector command table with
ready-to-send Modbus frames such as `01 05 00 00 ff 00 8c 3a` (slave 1, coil 0 ON).

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/conveyor-tracker-counter
cd conveyor-tracker-counter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Synthetic belt -> Markdown report
python -m conveyor_tracker simulate --miss-rate 0.2 --report report.md

# 2. Your own detections (one JSON line per frame) -> counts + ejector commands
python -m conveyor_tracker track examples/detections.jsonl --fps 15 --mm-per-px 1.0 \
    --ejector-mm 400 --coils '{"PET": 0, "HDPE": 1, "aluminium": 2}'

# 3. Tests
pytest -q
```

Detections format (`track`):

```json
{"frame": 1, "detections": [{"box": [x1, y1, x2, y2], "cls": "PET", "conf": 0.91}]}
```

To produce this from a real YOLOv8 model, run `examples/yolo_to_jsonl.py` (needs `ultralytics`; it is optional and not used by the tests).

### Library use

```python
from conveyor_tracker import BeltConfig, ConveyorTracker, EjectorScheduler, LineCounter

tracker = ConveyorTracker(frame_width=640)
counter = LineCounter(line_x=320)
ejector = EjectorScheduler(BeltConfig(fps=15, mm_per_px=1.2, ejector_distance_mm=450),
                           coil_map={"PET": 0, "aluminium": 2})

for detections in camera_stream():          # list[Detection] per frame
    tracker.update(detections)
    for event in counter.update(tracker.tracks):
        if cmd := ejector.schedule(event):
            on, off = cmd.modbus_frames(slave_id=1)
            plc_queue.put((cmd.fire_at_s, on, cmd.pulse_ms, off))
```

## Tuning notes

* `max_misses`: how long a track may coast. Set it to about (frames an object stays in view) / 4.
* `max_distance`: about 1.5 × belt displacement per frame in pixels.
* `min_hits`: 2 removes most one-frame false positives without delaying counts.
* Put the counting line where boxes are no longer clipped (at least one object width from the edge).
* Measure `inference_latency_ms` on the target device. If commands come back `feasible: false`, move the ejector further downstream or lower the latency.

## Tech

Python 3.10+, numpy, pytest, GitHub Actions. Optional: Ultralytics YOLOv8 for real detections, and any Modbus RTU master (pyserial / pymodbus) to send the generated frames to a PLC.

## License

MIT
