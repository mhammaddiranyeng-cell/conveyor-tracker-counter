"""End-to-end pipeline: detections -> tracks -> counts -> ejector commands."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .counter import CrossingEvent, LineCounter
from .ejector import BeltConfig, EjectCommand, EjectorScheduler
from .geometry import Detection
from .simulator import SimResult
from .tracker import ConveyorTracker


@dataclass
class PipelineResult:
    events: list[CrossingEvent]
    commands: list[EjectCommand]
    totals: Counter
    frames: int
    ms_per_frame: float
    tracker: ConveyorTracker = field(repr=False)


def run_pipeline(
    frames: Iterable[list[Detection]],
    line_x: float,
    belt: BeltConfig,
    coil_map: dict[str, int],
    tracker: ConveyorTracker | None = None,
) -> PipelineResult:
    tracker = tracker or ConveyorTracker()
    counter = LineCounter(line_x, min_hits=tracker.min_hits)
    ejector = EjectorScheduler(belt, coil_map)
    n = 0
    t0 = time.perf_counter()
    for dets in frames:
        n += 1
        tracker.update(dets)
        for ev in counter.update(tracker.tracks):
            ejector.schedule(ev)
    elapsed = time.perf_counter() - t0
    return PipelineResult(
        events=counter.events,
        commands=ejector.commands,
        totals=counter.totals,
        frames=n,
        ms_per_frame=1000 * elapsed / max(n, 1),
        tracker=tracker,
    )


@dataclass
class Evaluation:
    gt_totals: Counter
    counted: int
    gt_count: int
    missed: int
    double_counted: int
    false_counts: int
    class_accuracy: float
    id_switches: int
    correct_ejects: int
    wrong_ejects: int
    missed_ejects: int
    mean_timing_error_ms: float

    @property
    def count_accuracy(self) -> float:
        if self.gt_count == 0:
            return 1.0
        good = self.gt_count - self.missed
        return good / self.gt_count


def evaluate(sim: SimResult, res: PipelineResult, line_x: float, belt: BeltConfig,
             coil_map: dict[str, int]) -> Evaluation:
    cfg = sim.config
    by_id = {o.obj_id: o for o in sim.objects}
    last_frame = res.frames
    # Ground truth: objects whose centre crosses the line while being tracked
    # (we ignore the last few frames: nothing can be confirmed there).
    margin = res.tracker.min_hits + 1
    gt = [o for o in sim.objects if 1 + margin <= o.frame_at_x(line_x) <= last_frame - margin]
    gt_ids = {o.obj_id for o in gt}
    gt_totals = Counter(o.cls for o in gt)

    counts_per_obj: Counter = Counter()
    false_counts = 0
    cls_ok = 0
    tracks = {t.track_id: t for t in res.tracker.all_tracks()}
    for ev in res.events:
        ref = tracks[ev.track_id].ref
        if ref is None:
            false_counts += 1
            continue
        counts_per_obj[ref] += 1
        cls_ok += by_id[ref].cls == ev.cls
    counted_refs = [e for e in res.events if tracks[e.track_id].ref is not None]
    missed = sum(1 for oid in gt_ids if counts_per_obj[oid] == 0)
    double = sum(c - 1 for c in counts_per_obj.values() if c > 1)

    tracks_per_obj: dict[int, set[int]] = defaultdict(set)
    for t in tracks.values():
        if t.ref is not None and t.hits >= res.tracker.min_hits:
            tracks_per_obj[t.ref].add(t.track_id)
    id_switches = sum(len(s) - 1 for oid, s in tracks_per_obj.items() if oid in gt_ids and len(s) > 1)

    correct = wrong = 0
    timing_errors: list[float] = []
    ejected_refs: set[int] = set()
    distance_px = belt.ejector_distance_mm / cfg.mm_per_px
    for cmd in res.commands:
        ref = tracks[cmd.track_id].ref
        if ref is not None and by_id[ref].cls in coil_map and coil_map[by_id[ref].cls] == cmd.coil:
            correct += 1
            ejected_refs.add(ref)
            arrival_s = by_id[ref].frame_at_x(line_x + distance_px) / cfg.fps
            centre_s = cmd.fire_at_s + (belt.valve_response_ms + belt.pulse_ms / 2) / 1000
            timing_errors.append(abs(centre_s - arrival_s) * 1000)
        else:
            wrong += 1
    should_eject = {o.obj_id for o in gt if o.cls in coil_map}
    missed_ejects = len(should_eject - ejected_refs)

    return Evaluation(
        gt_totals=gt_totals,
        counted=len(res.events),
        gt_count=len(gt),
        missed=missed,
        double_counted=double,
        false_counts=false_counts,
        class_accuracy=cls_ok / max(len(counted_refs), 1),
        id_switches=id_switches,
        correct_ejects=correct,
        wrong_ejects=wrong,
        missed_ejects=missed_ejects,
        mean_timing_error_ms=sum(timing_errors) / len(timing_errors) if timing_errors else 0.0,
    )
