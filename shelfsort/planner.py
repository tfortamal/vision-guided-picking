"""Sort planner: the shortest list of moves that puts every box in its slot.

A move picks one box and places it in an EMPTY slot (the robot holds one box
at a time). With at least one empty slot, sorting is a permutation problem:

* A misplaced box whose target slot is empty goes straight there (1 move).
* Misplaced boxes whose target slots are all held by other misplaced boxes
  form CYCLES. A cycle cannot start until one of its boxes is parked in an
  empty slot, which costs one extra move per cycle.

So the minimum number of moves is

    misplaced boxes + cycles that contain no empty slot

and the greedy rule below achieves it (verified against brute-force search
in tests/test_planner.py):

    while something is misplaced:
        if an empty slot is the target of a misplaced box: move that box in
        else: park one box from an unsolved cycle in an empty slot

Unknown IDs (not in the target map) are moved out of target slots into a
free non-target slot, and reported. Missing boxes leave their target slot
empty, which is fine: it just acts as an extra buffer while sorting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

Occupancy = dict[str, str | None]  # slot_id -> box_id or None (empty)


class PlanError(RuntimeError):
    pass


@dataclass
class Plan:
    moves: list[tuple[str, str, str]] = field(default_factory=list)  # (box, from_slot, to_slot)
    missing: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    final: Occupancy = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.moves)


def lower_bound_moves(occ: Occupancy, target: dict[str, str]) -> int:
    """Theoretical minimum for known boxes: misplaced + cycles with no empty slot."""
    where = {b: s for s, b in occ.items() if b is not None}
    misplaced = [b for b, s in where.items() if b in target and target[b] != s]
    # follow box -> its target slot -> the box sitting there -> ...
    seen: set[str] = set()
    cycles = 0
    for start in misplaced:
        if start in seen:
            continue
        chain: list[str] = []
        b: str | None = start
        while b is not None and b not in seen and b in target and target[b] != where.get(b):
            seen.add(b)
            chain.append(b)
            b = occ.get(target[b])
        if b == start:  # closed loop with every slot occupied
            cycles += 1
    # unknown boxes sitting in the target slot of a PRESENT box need one move each
    needed = {target[b] for b in where if b in target}
    unknown_blocking = sum(1 for s, b in occ.items() if b is not None and b not in target and s in needed)
    return len(misplaced) + cycles + unknown_blocking


def plan_sort(occ: Occupancy, target: dict[str, str], max_moves: int = 1000) -> Plan:
    """Return the move list to sort `occ` so that every box b ends in target[b].

    occ    : slot_id -> box_id or None, for EVERY slot on the shelf
    target : box_id -> slot_id
    """
    state: Occupancy = dict(occ)
    plan = Plan()

    seen_boxes: dict[str, str] = {}
    for s, b in state.items():
        if b is None:
            continue
        if b in seen_boxes:
            plan.duplicates.append(b)
        seen_boxes[b] = s
    if plan.duplicates:
        raise PlanError(f"box id read in more than one slot: {sorted(set(plan.duplicates))}")

    plan.missing = sorted(b for b in target if b not in seen_boxes)
    plan.unknown = sorted(b for b in seen_boxes if b not in target)
    target_slots = set(target.values())
    # slots that a box actually on the shelf must end up in
    needed_slots = {target[b] for b in seen_boxes if b in target}
    for s in target_slots:
        if s not in state:
            raise PlanError(f"target slot {s} is not on the shelf")

    def empties() -> list[str]:
        return sorted(s for s, b in state.items() if b is None)

    def move(b: str, src: str, dst: str) -> None:
        assert state[src] == b and state[dst] is None
        state[src], state[dst] = None, b
        plan.moves.append((b, src, dst))

    def misplaced() -> list[tuple[str, str]]:
        return sorted((b, s) for s, b in state.items() if b is not None and b in target and target[b] != s)

    def unknown_blocking() -> list[tuple[str, str]]:
        return sorted((b, s) for s, b in state.items() if b is not None and b not in target and s in needed_slots)

    while misplaced() or unknown_blocking():
        if len(plan.moves) >= max_moves:
            raise PlanError("move limit reached")
        free = empties()
        if not free:
            raise PlanError("no empty slot: at least one free slot is needed as a buffer")

        # 1. a box can go straight into its (empty) target slot
        direct = [(b, s) for b, s in misplaced() if state[target[b]] is None]
        if direct:
            b, s = direct[0]
            move(b, s, target[b])
            continue

        # 2. an unknown box blocks a needed slot: move it to a free slot that
        # no present box needs (prefer a slot that is nobody's target).
        # After step 1, no free slot is needed by a misplaced box.
        free_sorted = sorted(free, key=lambda x: (x in target_slots, x))
        blk = unknown_blocking()
        if blk:
            b, s = blk[0]
            move(b, s, free_sorted[0])
            continue

        # 3. only cycles remain: park one box in a free slot to open the cycle,
        # preferring a true buffer (a slot that is nobody's target).
        b, s = misplaced()[0]
        move(b, s, free_sorted[0])

    plan.final = state
    return plan


def is_sorted(occ: Occupancy, target: dict[str, str]) -> bool:
    return all(b is None or b not in target or target[b] == s for s, b in occ.items())
