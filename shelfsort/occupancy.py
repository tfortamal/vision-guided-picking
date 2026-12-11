"""Occupancy over time: a slot only changes state after N stable frames.

Single frames lie: a hand passes in front of a label, a reflection hides a
QR code for one frame, motion blur. The tracker keeps the last committed
state of each slot and only accepts a new reading once it has been seen in
N consecutive frames. UNREADABLE readings never commit over a known ID
(the box is assumed to still be there, just hidden) unless they persist for
`unreadable_commit` frames, after which the slot is flagged for a re-scan.

A frame where the shelf markers are lost is skipped entirely.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .id_reader import EMPTY, UNREADABLE


@dataclass
class Event:
    frame: int
    t: float
    slot: str
    before: str | None
    after: str | None

    def __str__(self) -> str:
        b, a = self.before or "empty", self.after or "empty"
        if self.before == UNREADABLE:
            what = f"{self.slot} re-scanned: {a}"
        elif self.before is None:
            what = f"{a} placed in {self.slot}"
        elif self.after is None:
            what = f"{b} removed from {self.slot}"
        else:
            what = f"{self.slot}: {b} -> {a}"
        return f"[{self.t:7.2f}s] {what}"


@dataclass
class OccupancyTracker:
    slot_ids: list[str]
    stable_frames: int = 5
    unreadable_commit: int = 30
    state: dict = field(default_factory=dict)       # slot -> box id | None | UNREADABLE
    _cand: dict = field(default_factory=dict)       # slot -> (reading, count)
    events: list = field(default_factory=list)
    frames_seen: int = 0
    frames_skipped: int = 0
    initialised: bool = False

    def __post_init__(self):
        self.state = {s: UNREADABLE for s in self.slot_ids}  # unknown until first stable reading
        self._cand = {s: (None, 0) for s in self.slot_ids}

    @staticmethod
    def _norm(r: str) -> str | None:
        return None if r == EMPTY else r

    def skip(self) -> None:
        """Call when the shelf could not be located in a frame."""
        self.frames_skipped += 1

    def update(self, readings: dict[str, str], t: float = 0.0) -> list[Event]:
        self.frames_seen += 1
        new_events = []
        for s in self.slot_ids:
            r = self._norm(readings.get(s, UNREADABLE))
            prev, n = self._cand[s]
            n = n + 1 if r == prev else 1
            self._cand[s] = (r, n)
            cur = self.state[s]
            if r == cur:
                continue
            # a known slot going UNREADABLE is probably just hidden: wait longer
            need = self.unreadable_commit if (r == UNREADABLE and cur != UNREADABLE) else self.stable_frames
            if n >= need:
                self.state[s] = r
                if self.initialised and r != UNREADABLE:
                    new_events.append(Event(self.frames_seen, t, s, cur, r))
        if not self.initialised and all(v != UNREADABLE for v in self.state.values()):
            self.initialised = True
        self.events.extend(new_events)
        return new_events

    @property
    def occupancy(self) -> dict:
        """slot -> box id or None. Slots still UNREADABLE are reported as such."""
        return dict(self.state)

    def needs_rescan(self) -> list[str]:
        return [s for s, v in self.state.items() if v == UNREADABLE]

    def ready(self) -> bool:
        """True when every slot has a confident reading (safe to plan)."""
        return not self.needs_rescan()
