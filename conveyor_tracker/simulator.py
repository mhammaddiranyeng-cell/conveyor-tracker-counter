"""Synthetic conveyor belt + imperfect object detector.

Generates ground-truth objects moving along a belt and the noisy detections
a YOLOv8n-class model on a Raspberry Pi would produce: missed frames, box
jitter, class confusion and the odd false positive. No camera, model or
GPU required.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Detection

DEFAULT_CLASSES = ("PET", "HDPE", "aluminium", "glass", "organic")


@dataclass(frozen=True)
class SimConfig:
    frames: int = 600
    fps: float = 15.0
    width: int = 640
    height: int = 480
    mm_per_px: float = 1.0
    belt_speed_mm_s: float = 250.0
    speed_jitter: float = 0.04  # per-object fractional speed variation
    spawn_gap_px: tuple[float, float] = (120.0, 260.0)
    size_px: tuple[float, float] = (40.0, 90.0)
    miss_rate: float = 0.10  # probability a visible object is not detected in a frame
    box_jitter_px: float = 3.0
    class_confusion: float = 0.08  # probability of a wrong label in one frame
    false_positives_per_frame: float = 0.03
    classes: tuple[str, ...] = DEFAULT_CLASSES
    seed: int = 0


@dataclass
class GroundTruthObject:
    obj_id: int
    cls: str
    x0: float  # centre x at frame 0
    y: float
    w: float
    h: float
    speed_px: float  # px / frame

    def center_x(self, frame: int) -> float:
        return self.x0 + self.speed_px * frame

    def frame_at_x(self, x: float) -> float:
        return (x - self.x0) / self.speed_px


@dataclass
class SimResult:
    config: SimConfig
    objects: list[GroundTruthObject]
    frames: list[list[Detection]] = field(default_factory=list)


def simulate(cfg: SimConfig = SimConfig()) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    base_speed = cfg.belt_speed_mm_s / cfg.fps / cfg.mm_per_px
    total_travel = base_speed * cfg.frames

    # Spawn objects upstream (negative x) with gaps so they enter over time.
    objects: list[GroundTruthObject] = []
    x = -cfg.size_px[1]
    obj_id = 0
    while x > -total_travel:
        w, h = rng.uniform(*cfg.size_px, size=2)
        y = rng.uniform(h / 2 + 20, cfg.height - h / 2 - 20)
        speed = base_speed * (1 + rng.normal(0, cfg.speed_jitter))
        objects.append(
            GroundTruthObject(obj_id, str(rng.choice(cfg.classes)), x, y, w, h, speed)
        )
        obj_id += 1
        x -= rng.uniform(*cfg.spawn_gap_px)

    result = SimResult(cfg, objects)
    for f in range(1, cfg.frames + 1):
        dets: list[Detection] = []
        for o in objects:
            cx = o.center_x(f)
            if cx + o.w / 2 < 0 or cx - o.w / 2 > cfg.width:
                continue
            if rng.random() < cfg.miss_rate:
                continue
            j = rng.normal(0, cfg.box_jitter_px, size=4)
            x1 = max(0.0, cx - o.w / 2 + j[0])
            x2 = min(float(cfg.width), cx + o.w / 2 + j[2])
            if x2 - x1 < 8:  # sliver at the frame edge: detectors drop these
                continue
            cls = o.cls
            if rng.random() < cfg.class_confusion:
                cls = str(rng.choice([c for c in cfg.classes if c != o.cls]))
            conf = float(np.clip(rng.normal(0.8, 0.08), 0.3, 0.99))
            dets.append(
                Detection(x1, o.y - o.h / 2 + j[1], x2, o.y + o.h / 2 + j[3], cls, conf, ref=o.obj_id)
            )
        for _ in range(rng.poisson(cfg.false_positives_per_frame)):
            fx, fy = rng.uniform(0, cfg.width - 50), rng.uniform(0, cfg.height - 50)
            dets.append(
                Detection(fx, fy, fx + 45, fy + 45, str(rng.choice(cfg.classes)), 0.35)
            )
        result.frames.append(dets)
    return result
