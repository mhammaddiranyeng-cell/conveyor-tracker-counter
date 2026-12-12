"""Convert YOLOv8 predictions on a video into the JSONL format used by `track`.

Requires `pip install ultralytics` and a trained model (e.g. a RiverExtract
waste-sorting model). Not needed for tests or the simulator.

    python examples/yolo_to_jsonl.py best.pt belt.mp4 > detections.jsonl
    python -m conveyor_tracker track detections.jsonl --fps 15
"""

import json
import sys


def main(weights: str, source: str) -> None:
    from ultralytics import YOLO  # optional dependency

    model = YOLO(weights)
    for frame, result in enumerate(model.predict(source, stream=True, verbose=False), start=1):
        dets = [
            {"box": [round(v, 1) for v in box.xyxy[0].tolist()],
             "cls": result.names[int(box.cls)],
             "conf": round(float(box.conf), 3)}
            for box in result.boxes
        ]
        print(json.dumps({"frame": frame, "detections": dets}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: yolo_to_jsonl.py WEIGHTS VIDEO")
    main(sys.argv[1], sys.argv[2])
