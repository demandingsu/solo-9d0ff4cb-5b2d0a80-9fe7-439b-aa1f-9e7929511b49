#!/usr/bin/env python3
"""Self-check: long-film state peak and forward-set regeneration count.

Run from the repository root:

    python3 scripts/long_film_check.py

It builds "state-preserving" films where every shot has K self-loop takes.
The forward frontier saturates at exactly K states after shot 1 and stays K
for every boundary, so K (the per-boundary maximum state count) is fixed
while the shot count n grows.

The script compares:
  * the checkpointed solver's metered peak of *intermediate* state slots
    (checkpoint tables + the block being recomputed; output arrays and the
    final report are not counted), against
  * the original full-table DP storage 2*n*K (reach + good tables).

Expected result: quadrupling n roughly doubles the peak (sqrt shape), the
per-boundary generation count never exceeds 3, and all semantic invariants
hold. Exits non-zero if a bound is violated.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from continuity import Model, Prop, Shot, Take, analyze, solve_plan  # noqa: E402
import continuity as cv  # noqa: E402


def preserving_film(n: int, k_states: int) -> Model:
    prop = Prop(id=1, name="灯", states=tuple(f"s{e}" for e in range(k_states)))
    shots = []
    take_id = 1
    for i in range(n):
        takes = []
        for e in range(k_states):
            takes.append(
                Take(
                    id=take_id,
                    label=f"shot{i}-{e}",
                    position=e,
                    locked=False,
                    presence={1: (f"s{e}", f"s{e}")},
                )
            )
            take_id += 1
        shots.append(Shot(id=i + 1, title=f"镜头 {i}", position=i, takes=takes))
    return Model(props=[prop], shots=shots)


def naive_table_slots(model: Model) -> int:
    """State slots retained by the original reach + good full tables."""
    prop_ids = [p.id for p in model.props]
    initial = (None,) * len(prop_ids)
    allowed = [[t for t in s.takes if not t.locked] for s in model.shots]
    n = len(model.shots)

    reach = [{initial}]
    current = {initial}
    for takes in allowed:
        current = cv.forward_reachable(current, takes, prop_ids)
        reach.append(current)

    good = [set() for _ in range(n + 1)]
    good[n] = set(reach[n])
    for i in range(n - 1, -1, -1):
        for state in reach[i]:
            for take in allowed[i]:
                applied = cv._apply(state, take, prop_ids)
                if applied is not None and applied in good[i + 1]:
                    good[i].add(state)
                    break
    return sum(len(s) for s in reach) + sum(len(s) for s in good)


def main() -> int:
    k = 12
    print(f"固定单边界最大状态量 K={k}（每镜 {k} 条自循环条次）")
    print(
        f"{'镜头数 n':>8} {'块宽 B':>6} {'前沿 M':>6} "
        f"{'优化峰值':>8} {'全表峰值':>9} {'省':>7} "
        f"{'最大生成次数':>12} {'耗时 s':>7}"
    )
    peaks: dict[int, int] = {}
    for n in (100, 400, 1600, 6400):
        model = preserving_film(n, k)
        started = time.perf_counter()
        plan = solve_plan(model)
        elapsed = time.perf_counter() - started
        meter = plan.meter
        naive = naive_table_slots(model)
        peaks[n] = meter.peak_resident_states

        assert plan.valid
        assert meter.frontier_max == k
        assert max(meter.generations) <= 3
        print(
            f"{n:>8} {meter.block_size:>6} {meter.frontier_max:>6} "
            f"{meter.peak_resident_states:>8} {naive:>9} "
            f"{naive / meter.peak_resident_states:>6.1f}x "
            f"{max(meter.generations):>12} {elapsed:>7.3f}"
        )

    r4 = peaks[400] / peaks[100]
    r16 = peaks[1600] / peaks[400]
    r64 = peaks[6400] / peaks[1600]
    print()
    print(f"n×4 时峰值比：{r4:.2f}, {r16:.2f}, {r64:.2f}（√n 预期≈2.0，线性预期=4.0）")
    ok = all(1.5 <= r <= 2.6 for r in (r4, r16, r64))

    # Semantic spot checks on a long film: complete selection + all marks.
    report = analyze(preserving_film(400, k))
    assert report["valid"]
    assert len(report["selection"]) == 400
    assert all(len(s["viable_take_ids"]) == k for s in report["shots"])
    print("长片选择完整、逐条可用标记齐全：OK")

    if ok:
        print("结论：中间状态峰值随镜头数呈平方根增长，且每边界最多生成 3 次。")
        return 0
    print("结论：峰值增长超出预期区间！")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
