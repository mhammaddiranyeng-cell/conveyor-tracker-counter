# Conveyor tracking report

Simulated 900 frames at 15 FPS, belt 250 mm/s, miss rate 10%, class confusion 8%, seed 7. Counting line at x = 320 px.

## Counts by class

| Class | Ground truth | Counted |
|---|---:|---:|
| HDPE | 10 | 10 |
| PET | 19 | 19 |
| aluminium | 15 | 15 |
| glass | 19 | 19 |
| organic | 13 | 13 |
| **Total** | **76** | **76** |

## Quality

| Metric | Value |
|---|---:|
| Count accuracy (objects counted at least once) | 100.0% |
| Missed objects | 0 |
| Double counts | 0 |
| False counts (from false-positive detections) | 0 |
| Class accuracy of counted objects | 100.0% |
| ID switches | 0 |
| Correct / wrong / missed ejections | 44 / 0 / 0 |
| Mean ejector timing error | 15.0 ms |
| Tracker cost | 0.498 ms/frame |

## Robustness to missed detections

| Miss rate | Count accuracy | Double counts | ID switches | Class accuracy |
|---:|---:|---:|---:|---:|
| 0% | 100.0% | 0 | 0 | 100.0% |
| 10% | 100.0% | 0 | 0 | 100.0% |
| 20% | 100.0% | 0 | 0 | 100.0% |
| 30% | 100.0% | 0 | 3 | 100.0% |
| 40% | 97.4% | 0 | 8 | 100.0% |

## First ejector commands

| Track | Class | Coil | Seen at (s) | Fire at (s) | Speed (mm/s) | Modbus RTU ON frame |
|---:|---|---:|---:|---:|---:|---|
| 1 | PET | 0 | 1.733 | 3.282 | 242 | `01 05 00 00 ff 00 8c 3a` |
| 3 | HDPE | 1 | 2.667 | 4.226 | 245 | `01 05 00 01 ff 00 dd fa` |
| 4 | aluminium | 2 | 3.333 | 4.807 | 248 | `01 05 00 02 ff 00 2d fa` |
| 5 | aluminium | 2 | 4.667 | 6.277 | 232 | `01 05 00 02 ff 00 2d fa` |
| 7 | aluminium | 2 | 6.000 | 7.559 | 243 | `01 05 00 02 ff 00 2d fa` |
| 12 | aluminium | 2 | 8.667 | 10.042 | 264 | `01 05 00 02 ff 00 2d fa` |
| 15 | PET | 0 | 11.000 | 12.542 | 246 | `01 05 00 00 ff 00 8c 3a` |
| 16 | HDPE | 1 | 11.333 | 12.776 | 259 | `01 05 00 01 ff 00 dd fa` |

