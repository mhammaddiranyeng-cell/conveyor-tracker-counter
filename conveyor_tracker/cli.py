"""Command-line entry point: ``python -m conveyor_tracker``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .ejector import BeltConfig
from .geometry import Detection
from .pipeline import run_pipeline
from .report import DEFAULT_COILS, render_markdown, run_simulation, sweep_miss_rate
from .simulator import SimConfig
from .tracker import ConveyorTracker


def load_jsonl(path: Path) -> list[list[Detection]]:
    """Read detections, one JSON object per frame:

    ``{"frame": 1, "detections": [{"box": [x1, y1, x2, y2], "cls": "PET", "conf": 0.9}]}``
    """
    frames: list[list[Detection]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        frames.append([
            Detection(*map(float, d["box"]), cls=str(d["cls"]), conf=float(d.get("conf", 1.0)))
            for d in rec.get("detections", [])
        ])
    return frames


def cmd_simulate(a: argparse.Namespace) -> int:
    cfg = SimConfig(frames=a.frames, fps=a.fps, belt_speed_mm_s=a.speed,
                    miss_rate=a.miss_rate, seed=a.seed)
    res, ev = run_simulation(cfg, a.line_x)
    sweep = None if a.no_sweep else sweep_miss_rate(cfg, a.line_x)
    md = render_markdown(cfg, a.line_x, res, ev, sweep)
    if a.report:
        Path(a.report).write_text(md + "\n")
        print(f"report written to {a.report}", file=sys.stderr)
    else:
        print(md)
    return 0


def cmd_track(a: argparse.Namespace) -> int:
    belt = BeltConfig(fps=a.fps, mm_per_px=a.mm_per_px, ejector_distance_mm=a.ejector_mm)
    coils = json.loads(a.coils) if a.coils else DEFAULT_COILS
    tracker = ConveyorTracker(frame_width=a.frame_width or None)
    res = run_pipeline(load_jsonl(Path(a.detections)), a.line_x, belt, coils, tracker=tracker)
    out = {
        "frames": res.frames,
        "totals": dict(res.totals),
        "commands": [
            {**asdict(c), "modbus_on": c.modbus_frames(a.slave)[0].hex(),
             "modbus_off": c.modbus_frames(a.slave)[1].hex()}
            for c in res.commands
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="conveyor_tracker", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="run on a synthetic belt and print a Markdown report")
    s.add_argument("--frames", type=int, default=900)
    s.add_argument("--fps", type=float, default=15.0)
    s.add_argument("--speed", type=float, default=250.0, help="belt speed, mm/s")
    s.add_argument("--miss-rate", type=float, default=0.10)
    s.add_argument("--line-x", type=float, default=320.0)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--report", help="write Markdown here instead of stdout")
    s.add_argument("--no-sweep", action="store_true", help="skip the miss-rate sweep")
    s.set_defaults(func=cmd_simulate)

    t = sub.add_parser("track", help="track detections from a JSONL file")
    t.add_argument("detections")
    t.add_argument("--fps", type=float, default=15.0)
    t.add_argument("--mm-per-px", type=float, default=1.0)
    t.add_argument("--ejector-mm", type=float, default=400.0)
    t.add_argument("--line-x", type=float, default=320.0)
    t.add_argument("--frame-width", type=float, default=640.0,
                   help="image width in px (0 disables edge-clipping handling)")
    t.add_argument("--coils", help='JSON class->coil map, e.g. \'{"PET": 0}\'')
    t.add_argument("--slave", type=int, default=1, help="Modbus slave id")
    t.set_defaults(func=cmd_track)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
