"""Tests for the square-root checkpointed solver.

Covers:
  * exact report equivalence with the original full-table DP, checked by a
    randomized differential fuzz against an embedded naive reference;
  * every forward reachable set is generated at most three times;
  * peak intermediate state slots grow like sqrt(shot count), not linearly.
"""

import json
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import continuity as cv  # noqa: E402
from continuity import Model, Prop, Shot, Take, analyze, solve_plan  # noqa: E402


def naive_analyze(model):
    """Verbatim structure of the original O(n*M) full-table solver."""
    prop_ids = [prop.id for prop in model.props]
    shots = model.shots
    shot_count = len(shots)
    initial = tuple([None] * len(prop_ids))
    allowed = [cv._allowed_takes(shot) for shot in shots]

    def apply(state, take):
        return cv._apply(state, take, prop_ids)

    reach = [set() for _ in range(shot_count + 1)]
    reach[0].add(initial)
    for index, takes in enumerate(allowed):
        for state in reach[index]:
            for take in takes:
                applied = apply(state, take)
                if applied is not None:
                    reach[index + 1].add(applied)

    valid = bool(reach[shot_count]) if shot_count else True
    good = [set() for _ in range(shot_count + 1)]
    good[shot_count] = set(reach[shot_count])
    for index in range(shot_count - 1, -1, -1):
        for state in reach[index]:
            for take in allowed[index]:
                applied = apply(state, take)
                if applied is not None and applied in good[index + 1]:
                    good[index].add(state)
                    break

    viable = [set() for _ in range(shot_count)]
    for index in range(shot_count):
        for take in allowed[index]:
            for state in reach[index]:
                applied = apply(state, take)
                if applied is not None and applied in good[index + 1]:
                    viable[index].add(take.id)
                    break

    selected = [None] * shot_count
    if valid:
        state = initial
        for index in range(shot_count):
            for take in allowed[index]:
                applied = apply(state, take)
                if applied is not None and applied in good[index + 1]:
                    selected[index] = take.id
                    state = applied
                    break
    return valid, viable, selected


def preserving_film(n, k_states):
    """Frontier saturates at exactly k_states after shot 1."""
    prop = Prop(id=1, name="灯", states=tuple(f"s{e}" for e in range(k_states)))
    shots = []
    tid = 1
    for i in range(n):
        takes = [
            Take(
                id=tid + e,
                label=f"{i}-{e}",
                position=e,
                locked=False,
                presence={1: (f"s{e}", f"s{e}")},
            )
            for e in range(k_states)
        ]
        tid += k_states
        shots.append(Shot(id=i + 1, title=f"镜头{i}", position=i, takes=takes))
    return Model(props=[prop], shots=shots)


def random_model(rng):
    n_props = rng.randint(1, 3)
    props = [
        Prop(id=100 + p, name=f"P{p}", states=tuple(f"s{j}" for j in range(rng.randint(1, 5))))
        for p in range(n_props)
    ]
    n_shots = rng.randint(0, 12)
    shots = []
    take_id = 1
    for si in range(n_shots):
        n_takes = rng.randint(0, 5)
        lock_mode = rng.random()
        take_kwargs = []
        for ti in range(n_takes):
            presence = {}
            for p in props:
                if rng.random() < 0.6:
                    presence[p.id] = (
                        rng.choice(p.states),
                        rng.choice(p.states),
                    )
            take_kwargs.append(
                dict(id=take_id, label=f"T{take_id}", position=ti, presence=presence)
            )
            take_id += 1
        # Decide locks once: none / one random / (rarely) a multi-lock clash.
        locked_ids = set()
        if take_kwargs and lock_mode < 0.22:
            locked_ids.add(rng.choice(take_kwargs)["id"])
        elif len(take_kwargs) >= 2 and lock_mode < 0.30:
            locked_ids.update(t["id"] for t in rng.sample(take_kwargs, 2))
        takes = [
            Take(locked=t["id"] in locked_ids, **t) for t in take_kwargs
        ]
        shots.append(Shot(id=200 + si, title=f"S{si}", position=si, takes=takes))
    return Model(props=props, shots=shots)


class EquivalenceFuzzTests(unittest.TestCase):
    def test_random_reports_match_naive_dp(self):
        rng = random.Random(20261127)
        for case in range(800):
            model = random_model(rng)
            valid, viable, selected = naive_analyze(model)
            report = analyze(model)
            self.assertEqual(report["valid"], valid, f"case {case}")
            selected_ids = [item["take_id"] for item in report["selection"]]
            expected_ids = [x for x in selected if x is not None]
            self.assertEqual(selected_ids, expected_ids, f"case {case}")
            for i, ids in enumerate(viable):
                self.assertEqual(
                    set(report["shots"][i]["viable_take_ids"]),
                    ids,
                    f"case {case} shot {i}",
                )
            if not valid:
                self.assertIsNotNone(report["reason"])

    def test_full_report_json_matches_embedded_oracle_shape(self):
        rng = random.Random(4242)
        for _ in range(150):
            model = random_model(rng)
            report = analyze(model)
            # JSON-serializable end to end (Flask jsonify uses the same data).
            json.dumps(report, ensure_ascii=False)
            self.assertEqual(
                set(report.keys()),
                {
                    "valid",
                    "reason",
                    "failing_shot_id",
                    "selection",
                    "locked_take_ids",
                    "shots",
                    "stats",
                },
            )


class GenerationLimitTests(unittest.TestCase):
    def test_no_boundary_generated_more_than_three_times(self):
        rng = random.Random(7)
        for _ in range(100):
            plan = solve_plan(random_model(rng))
            self.assertLessEqual(max(plan.meter.generations), 3)

    def test_solvable_long_film_generates_boundaries_three_times(self):
        model = preserving_film(300, 10)
        plan = solve_plan(model)
        self.assertTrue(plan.valid)
        self.assertEqual(plan.meter.generations[0], 1)
        self.assertTrue(all(g == 3 for g in plan.meter.generations[1:]))

    def test_forward_chokepoint_called_three_times_per_shot(self):
        model = preserving_film(60, 6)
        real = cv.forward_reachable
        calls = []

        def counting(states, takes, prop_ids):
            calls.append(len(takes))
            return real(states, takes, prop_ids)

        with mock.patch.object(cv, "forward_reachable", side_effect=counting):
            plan = solve_plan(model)
        self.assertTrue(plan.valid)
        # pass 1 + viability block recomputation + selection recomputation
        self.assertEqual(len(calls), 3 * 60)

    def test_unsolvable_film_stops_during_first_pass(self):
        model = Model(
            props=[Prop(id=1, name="p", states=("a", "b"))],
            shots=[
                Shot(1, "s1", 0, [Take(1, "t", 0, False, {1: ("a", "b")})]),
                Shot(2, "s2", 1, [Take(2, "t", 0, False, {1: ("a", "b")})]),
                Shot(3, "s3", 2, [Take(3, "t", 0, False, {1: ("b", "a")})]),
            ],
        )
        plan = solve_plan(model)
        self.assertFalse(plan.valid)
        self.assertEqual(plan.failing_index, 1)
        # Early return: no second/third generation after the failure.
        self.assertLessEqual(max(plan.meter.generations), 1)


class MemoryScalingTests(unittest.TestCase):
    def test_peak_state_slots_follow_sqrt(self):
        k = 12
        p100 = solve_plan(preserving_film(100, k)).meter.peak_resident_states
        p400 = solve_plan(preserving_film(400, k)).meter.peak_resident_states
        p1600 = solve_plan(preserving_film(1600, k)).meter.peak_resident_states
        r4 = p400 / p100
        r16 = p1600 / p400
        # 4x shots should roughly double the sqrt-shaped peak, never approach
        # the 4x linear ratio. Bounds are deliberately generous.
        self.assertGreater(r4, 1.4)
        self.assertLess(r4, 2.7, (p100, p400))
        self.assertLess(r16, 2.4, (p400, p1600))
        # And it is dramatically below the naive 2*n*M table storage.
        sqrt_bound = 6 * k * (1600 ** 0.5) + 10 * k
        self.assertLess(p1600, sqrt_bound)
        self.assertLess(p1600, 0.1 * 2 * 1600 * k)

    def test_explicit_block_size_is_honored(self):
        model = preserving_film(100, 5)
        plan = solve_plan(model, block_size=7)
        self.assertEqual(plan.meter.block_size, 7)
        self.assertLessEqual(max(plan.meter.generations), 3)
        report = analyze(model)
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["selection"]), 100)


if __name__ == "__main__":
    unittest.main()
