"""Lightweight multi-object tracker tuned for conveyor belts.

Objects on a belt move almost purely along one axis at a near-constant
speed, so a constant-velocity prediction plus IoU matching is enough. A
second, distance-gated stage recovers fast objects whose predicted box no
longer overlaps the detection (low FPS on a Raspberry Pi).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import Detection, greedy_match, iou_matrix


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hits: int = 1
    misses: int = 0
    age: int = 1
    class_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    history: list[tuple[int, float, float]] = field(default_factory=list)
    refs: list[int | None] = field(default_factory=list)
    fit_points: list[tuple[int, float, float]] = field(default_factory=list)

    @property
    def ref(self) -> int | None:
        """Most frequent external reference id among matched detections."""
        known = [r for r in self.refs if r is not None]
        if not known:
            return None
        return max(set(known), key=lambda r: (known.count(r), -r))

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    @property
    def cls(self) -> str:
        """Confidence-weighted majority vote over every detection so far."""
        if not self.class_votes:
            return "unknown"
        return max(self.class_votes.items(), key=lambda kv: (kv[1], kv[0]))[0]

    def predicted_box(self) -> np.ndarray:
        dx, dy = self.velocity
        return self.box + np.array([dx, dy, dx, dy])

    def update(self, det: Detection, frame: int, window: int, clipped: bool = False) -> None:
        new_c = np.array(det.center)
        self.history.append((frame, float(new_c[0]), float(new_c[1])))
        if not clipped:
            self.fit_points.append(self.history[-1])
        self.velocity = self._estimate_velocity(window)
        self.box = det.box
        self.hits += 1
        self.misses = 0
        self.age += 1
        self.class_votes[det.cls] += det.conf
        self.refs.append(det.ref)

    def _estimate_velocity(self, window: int) -> np.ndarray:
        """Least-squares slope of centre vs frame over the last ``window`` points.

        Boxes clipped by the image border are excluded: their centre moves
        faster than the object while it enters the frame, which would bias
        the speed (and therefore the ejector timing) upwards.
        """
        pts = self.fit_points if len(self.fit_points) >= 2 else self.history
        pts = np.array(pts[-window:], dtype=float)
        if len(pts) < 2:
            return self.velocity
        f = pts[:, 0] - pts[:, 0].mean()
        denom = float((f * f).sum())
        if denom == 0:
            return self.velocity
        return np.array([(f * (pts[:, 1] - pts[:, 1].mean())).sum() / denom,
                         (f * (pts[:, 2] - pts[:, 2].mean())).sum() / denom])

    def coast(self) -> None:
        """No detection this frame: advance along the predicted path."""
        self.box = self.predicted_box()
        self.misses += 1
        self.age += 1


class ConveyorTracker:
    """IoU + distance tracker with constant-velocity prediction.

    Parameters
    ----------
    iou_threshold: minimum IoU between predicted track box and detection.
    max_distance: pixel gate for the fallback centre-distance stage.
    max_misses: frames a track may coast without detections before deletion.
    min_hits: detections needed before a track is "confirmed" (reported).
    velocity_window: observed positions used for the least-squares speed fit.
    frame_width: image width; boxes touching either border are not used for
        the speed fit. ``None`` disables the check.
    """

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_distance: float = 60.0,
        max_misses: int = 5,
        min_hits: int = 2,
        velocity_window: int = 16,
        frame_width: float | None = None,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.velocity_window = velocity_window
        self.frame_width = frame_width
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1
        self.frame = 0

    def _new_track(self, det: Detection) -> Track:
        t = Track(track_id=self._next_id, box=det.box)
        t.class_votes[det.cls] += det.conf
        t.refs.append(det.ref)
        cx, cy = det.center
        t.history.append((self.frame, cx, cy))
        if not self._clipped(det):
            t.fit_points.append(t.history[-1])
        self._next_id += 1
        return t

    def _clipped(self, det: Detection, margin: float = 1.0) -> bool:
        if self.frame_width is None:
            return False
        return det.x1 <= margin or det.x2 >= self.frame_width - margin

    def update(self, detections: list[Detection]) -> list[Track]:
        """Feed one frame of detections; returns confirmed, currently-seen tracks."""
        self.frame += 1
        dets = list(detections)
        preds = np.array([t.predicted_box() for t in self.tracks]).reshape(-1, 4)
        det_boxes = np.array([d.box for d in dets]).reshape(-1, 4)

        # Stage 1: IoU on predicted boxes.
        cost = 1.0 - iou_matrix(preds, det_boxes)
        matches = greedy_match(cost, max_cost=1.0 - self.iou_threshold)
        matched_t = {r for r, _ in matches}
        matched_d = {c for _, c in matches}

        # Stage 2: centre distance for whatever is left.
        rest_t = [i for i in range(len(self.tracks)) if i not in matched_t]
        rest_d = [j for j in range(len(dets)) if j not in matched_d]
        if rest_t and rest_d:
            pc = (preds[rest_t, :2] + preds[rest_t, 2:]) / 2
            dc = (det_boxes[rest_d, :2] + det_boxes[rest_d, 2:]) / 2
            dist = np.linalg.norm(pc[:, None, :] - dc[None, :, :], axis=2)
            for r, c in greedy_match(dist, max_cost=self.max_distance):
                matches.append((rest_t[r], rest_d[c]))
                matched_t.add(rest_t[r])
                matched_d.add(rest_d[c])

        for ti, di in matches:
            det = dets[di]
            self.tracks[ti].update(det, self.frame, self.velocity_window, self._clipped(det))
        for ti, track in enumerate(self.tracks):
            if ti not in matched_t:
                track.coast()
        for di, det in enumerate(dets):
            if di not in matched_d:
                self.tracks.append(self._new_track(det))

        alive: list[Track] = []
        for t in self.tracks:
            if t.misses > self.max_misses:
                self.finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive
        return [t for t in self.tracks if t.hits >= self.min_hits and t.misses == 0]

    def all_tracks(self) -> list[Track]:
        return self.finished + self.tracks
