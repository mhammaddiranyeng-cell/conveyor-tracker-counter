"""Virtual line-crossing counter."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .tracker import Track


@dataclass(frozen=True)
class CrossingEvent:
    frame: int
    track_id: int
    cls: str
    velocity_px: float  # px / frame along the belt axis at crossing time
    overshoot_px: float = 0.0  # how far past the line the centre already is


class LineCounter:
    """Counts each track once when its centre crosses ``line_x``.

    ``direction=+1`` counts left-to-right motion (the default belt
    direction); ``-1`` counts right-to-left. Crossings are detected between
    consecutive *observed* positions, so a track that coasts through a
    missed detection still counts once it is seen again.
    """

    def __init__(self, line_x: float, direction: int = 1, min_hits: int = 2) -> None:
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        self.line_x = float(line_x)
        self.direction = direction
        self.min_hits = min_hits
        self.counted: set[int] = set()
        self.events: list[CrossingEvent] = []

    def _crossed(self, x_prev: float, x_now: float) -> bool:
        if self.direction == 1:
            return x_prev < self.line_x <= x_now
        return x_prev > self.line_x >= x_now

    def update(self, tracks: list[Track]) -> list[CrossingEvent]:
        new: list[CrossingEvent] = []
        for t in tracks:
            if t.track_id in self.counted or t.hits < self.min_hits or len(t.history) < 2:
                continue
            (_, x_prev, _), (frame, x_now, _) = t.history[-2], t.history[-1]
            if self._crossed(x_prev, x_now):
                ev = CrossingEvent(frame, t.track_id, t.cls, float(t.velocity[0]),
                                   abs(x_now - self.line_x))
                self.counted.add(t.track_id)
                self.events.append(ev)
                new.append(ev)
        return new

    @property
    def totals(self) -> Counter:
        return Counter(e.cls for e in self.events)
