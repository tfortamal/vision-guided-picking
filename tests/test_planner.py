"""Planner tests, including a brute-force check that the plan is minimal."""
import itertools
import random
from collections import deque

import pytest

from shelfsort.planner import PlanError, is_sorted, lower_bound_moves, plan_sort

SLOTS = ["S1", "S2", "S3", "S4", "S5"]
TARGET = {"A": "S1", "B": "S2", "C": "S3", "D": "S4"}  # S5 is the buffer


def apply(occ, moves):
    occ = dict(occ)
    for b, src, dst in moves:
        assert occ[src] == b, f"{b} is not in {src}"
        assert occ[dst] is None, f"{dst} is not empty"
        occ[src], occ[dst] = None, b
    return occ


def bfs_min_moves(occ, target):
    """Exact minimum by breadth-first search over shelf states."""
    slots = sorted(occ)
    start = tuple(occ[s] for s in slots)
    def done(st):
        return all(b is None or b not in target or target[b] == s for s, b in zip(slots, st))
    q, seen = deque([(start, 0)]), {start}
    while q:
        st, d = q.popleft()
        if done(st):
            return d
        empties = [i for i, b in enumerate(st) if b is None]
        for i, b in enumerate(st):
            if b is None:
                continue
            for j in empties:
                n = list(st)
                n[i], n[j] = None, b
                n = tuple(n)
                if n not in seen:
                    seen.add(n)
                    q.append((n, d + 1))
    return None


def occ_from(order):
    return dict(zip(SLOTS, order))


def check(occ, target=TARGET):
    p = plan_sort(occ, target)
    final = apply(occ, p.moves)
    assert is_sorted(final, target)
    assert final == p.final
    return p


def test_already_sorted():
    p = check(occ_from(["A", "B", "C", "D", None]))
    assert len(p) == 0


def test_one_swap_needs_three_moves():
    p = check(occ_from(["B", "A", "C", "D", None]))
    assert len(p) == 3  # park one, move the other, bring the parked one back


def test_direct_move():
    p = check(occ_from(["A", "B", "C", None, "D"]))
    assert p.moves == [("D", "S5", "S4")]


def test_missing_box():
    p = check(occ_from(["B", "A", None, "D", None]))
    assert p.missing == ["C"]
    assert len(p) == 3


def test_unknown_id_is_moved_out_of_a_target_slot():
    # X (unknown) sits in A's slot; D is missing, so its slot S4 is the only free one
    occ = occ_from(["X", "B", "C", None, "A"])
    p = check(occ)
    assert p.unknown == ["X"] and p.missing == ["D"]
    assert p.final["S1"] == "A"
    assert p.final["S4"] == "X"
    assert len(p) == 2


def test_no_empty_slot_raises():
    with pytest.raises(PlanError):
        plan_sort({"S1": "B", "S2": "A"}, {"A": "S1", "B": "S2"})


def test_duplicate_read_raises():
    with pytest.raises(PlanError):
        plan_sort(occ_from(["A", "A", "C", "D", None]), TARGET)


@pytest.mark.parametrize("order", list(itertools.permutations(["A", "B", "C", "D", None])))
def test_every_shuffle_is_minimal(order):
    occ = occ_from(order)
    p = check(occ)
    best = bfs_min_moves(occ, TARGET)
    assert len(p) == best == lower_bound_moves(occ, TARGET)


def test_random_shuffles_with_missing_and_unknown_are_minimal():
    rng = random.Random(7)
    for _ in range(300):
        boxes = rng.sample(["A", "B", "C", "D", "X"], k=rng.randint(1, 4))
        cells = boxes + [None] * (len(SLOTS) - len(boxes))
        rng.shuffle(cells)
        occ = occ_from(cells)
        p = check(occ)
        assert len(p) == bfs_min_moves(occ, TARGET) == lower_bound_moves(occ, TARGET)
