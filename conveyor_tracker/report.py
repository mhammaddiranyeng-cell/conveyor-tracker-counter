"""Markdown report rendering."""

from __future__ import annotations

from dataclasses import replace

from .ejector import BeltConfig
from .pipeline import Evaluation, PipelineResult, evaluate, run_pipeline
from .simulator import SimConfig, simulate
from .tracker import ConveyorTracker

DEFAULT_COILS = {"PET": 0, "HDPE": 1, "aluminium": 2}


def run_simulation(cfg: SimConfig, line_x: float, belt: BeltConfig | None = None,
                   coil_map: dict[str, int] | None = None) -> tuple[PipelineResult, Evaluation]:
    belt = belt or BeltConfig(fps=cfg.fps, mm_per_px=cfg.mm_per_px,
                              nominal_speed_mm_s=cfg.belt_speed_mm_s)
    coil_map = DEFAULT_COILS if coil_map is None else coil_map
    sim = simulate(cfg)
    res = run_pipeline(sim.frames, line_x, belt, coil_map,
                       tracker=ConveyorTracker(frame_width=cfg.width))
    return res, evaluate(sim, res, line_x, belt, coil_map)


def sweep_miss_rate(cfg: SimConfig, line_x: float, rates=(0.0, 0.1, 0.2, 0.3, 0.4)) -> list[tuple[float, Evaluation]]:
    return [(r, run_simulation(replace(cfg, miss_rate=r), line_x)[1]) for r in rates]


def render_markdown(cfg: SimConfig, line_x: float, res: PipelineResult, ev: Evaluation,
                    sweep: list[tuple[float, Evaluation]] | None = None, max_commands: int = 8) -> str:
    lines = [
        "# Conveyor tracking report",
        "",
        f"Simulated {res.frames} frames at {cfg.fps:g} FPS, belt {cfg.belt_speed_mm_s:g} mm/s, "
        f"miss rate {cfg.miss_rate:.0%}, class confusion {cfg.class_confusion:.0%}, seed {cfg.seed}. "
        f"Counting line at x = {line_x:g} px.",
        "",
        "## Counts by class",
        "",
        "| Class | Ground truth | Counted |",
        "|---|---:|---:|",
    ]
    for cls in sorted(set(ev.gt_totals) | set(res.totals)):
        lines.append(f"| {cls} | {ev.gt_totals.get(cls, 0)} | {res.totals.get(cls, 0)} |")
    lines += [
        f"| **Total** | **{ev.gt_count}** | **{ev.counted}** |",
        "",
        "## Quality",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Count accuracy (objects counted at least once) | {ev.count_accuracy:.1%} |",
        f"| Missed objects | {ev.missed} |",
        f"| Double counts | {ev.double_counted} |",
        f"| False counts (from false-positive detections) | {ev.false_counts} |",
        f"| Class accuracy of counted objects | {ev.class_accuracy:.1%} |",
        f"| ID switches | {ev.id_switches} |",
        f"| Correct / wrong / missed ejections | {ev.correct_ejects} / {ev.wrong_ejects} / {ev.missed_ejects} |",
        f"| Mean ejector timing error | {ev.mean_timing_error_ms:.1f} ms |",
        f"| Tracker cost | {res.ms_per_frame:.3f} ms/frame |",
        "",
    ]
    if sweep:
        lines += [
            "## Robustness to missed detections",
            "",
            "| Miss rate | Count accuracy | Double counts | ID switches | Class accuracy |",
            "|---:|---:|---:|---:|---:|",
        ]
        for rate, e in sweep:
            lines.append(f"| {rate:.0%} | {e.count_accuracy:.1%} | {e.double_counted} | "
                         f"{e.id_switches} | {e.class_accuracy:.1%} |")
        lines.append("")
    if res.commands:
        lines += [
            "## First ejector commands",
            "",
            "| Track | Class | Coil | Seen at (s) | Fire at (s) | Speed (mm/s) | Modbus RTU ON frame |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
        for c in res.commands[:max_commands]:
            on, _ = c.modbus_frames()
            lines.append(f"| {c.track_id} | {c.cls} | {c.coil} | {c.detect_time_s:.3f} | "
                         f"{c.fire_at_s:.3f} | {c.speed_mm_s:.0f} | `{on.hex(' ')}` |")
        lines.append("")
    return "\n".join(lines)
