"""Prop-continuity solver.

A film is a list of shots in screening order. Each shot has one or more
candidate takes. A take may show any subset of the tracked props, and for each
shown prop it records the state at which the prop enters and leaves the frame.

A selection picks exactly one take per shot. It is valid when every prop
appearance continues the prop's most recent on-screen exit state, even if the
prop skipped several shots in between. A prop's first appearance is
unconstrained.

The solver returns:
  * whether a complete selection exists,
  * one deterministic complete selection (lexicographic over take order),
  * for every take, whether it occurs in at least one complete selection,
  * a human-readable reason when no selection exists.

Memory strategy
---------------
The straightforward DP keeps ``reach[0..n]`` (one reachable-state set per shot
boundary), which is O(n * M) intermediate memory where M is the largest
frontier size. Long films with many alternate takes make that pile up.

This module instead uses square-root checkpointing. With block size
B = ceil(sqrt(n)):

  1. One forward pass stores reachable sets only at block boundaries
     (n/B + 1 checkpoints -> O(M * n/B)).
  2. Blocks are processed right-to-left. Each block's internal forward sets
     are recomputed from its checkpoint (B + 1 sets -> O(M * B)) and its
     takes' viability marks plus the block's left-boundary "good" set are
     computed backwards. Left-boundary good sets are retained as the second
     checkpoint table (another O(M * n/B)).
  3. For the deterministic example selection, blocks are walked
     left-to-right; each block's forward sets and local good sets are
     recomputed once more and the greedy path is reconstructed.

Peak intermediate memory is therefore O(M * (n/B + B)) = O(M * sqrt(n)).
Every boundary's forward reachable set is generated at most three times
(the initial checkpoint pass, the viability recomputation and the
selection recomputation). Unsolvable films stop during pass 1, so they cost
even less. The returned report is byte-for-byte the same structure as the
full-table solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isqrt
from typing import Optional


@dataclass(frozen=True)
class Prop:
    id: int
    name: str
    states: tuple[str, ...]


@dataclass(frozen=True)
class Take:
    id: int
    label: str
    position: int
    locked: bool
    # prop_id -> (entry state, exit state); a missing prop is absent from frame
    presence: dict[int, tuple[str, str]] = field(default_factory=dict)


@dataclass
class Shot:
    id: int
    title: str
    position: int
    takes: list[Take] = field(default_factory=list)


@dataclass
class Model:
    props: list[Prop] = field(default_factory=list)
    shots: list[Shot] = field(default_factory=list)


State = tuple[Optional[str], ...]


def _apply(state: State, take: Take, prop_ids: list[int]) -> Optional[State]:
    """Apply a take to the running prop-state vector.

    Returns the new state vector, or None when an appearance enters with a
    state that does not match the prop's last exit state.
    """
    new_state = list(state)
    for index, prop_id in enumerate(prop_ids):
        pair = take.presence.get(prop_id)
        if pair is None:
            continue
        entry, exit_state = pair
        previous = state[index]
        if previous is not None and previous != entry:
            return None
        new_state[index] = exit_state
    return tuple(new_state)


def _allowed_takes(shot: Shot) -> list[Take]:
    locked = [take for take in shot.takes if take.locked]
    if len(locked) == 1:
        return locked
    if len(locked) > 1:
        # Two takes locked in one shot is an immediate contradiction.
        return []
    return list(shot.takes)


def forward_reachable(
    states: set[State], takes: list[Take], prop_ids: list[int]
) -> set[State]:
    """Generate the next boundary's forward reachable-state set.

    This is the single chokepoint through which every forward reachable set
    is produced, so callers (and tests/instrumentation) can count how often
    each boundary is generated.
    """
    next_states: set[State] = set()
    for state in states:
        for take in takes:
            applied = _apply(state, take, prop_ids)
            if applied is not None:
                next_states.add(applied)
    return next_states


# Descriptive aliases for the same chokepoint.
advance_states = forward_reachable
_advance = forward_reachable


@dataclass
class Meter:
    """Instrumentation of the memory-efficient solve.

    ``generations[i]`` counts how often the forward reachable set at boundary
    ``i`` (states reachable after shots ``0..i-1``) was generated. It is 1
    for the initial boundary and at most 3 for every other boundary.

    ``peak_resident_states`` is the largest summed size of the intermediate
    reachable/good sets held simultaneously (checkpoint tables plus the block
    currently being recomputed). Output arrays (viability marks, selection
    and the final report) are not counted.
    """

    shot_count: int = 0
    block_size: int = 1
    frontier_max: int = 0
    generations: list[int] = field(default_factory=list)
    checkpoint_boundaries: int = 0
    peak_resident_states: int = 0
    forward_generations_total: int = 0

    def note_frontier(self, size: int) -> None:
        if size > self.frontier_max:
            self.frontier_max = size

    @property
    def max_generations(self) -> int:
        return max(self.generations) if self.generations else 0

    @property
    def peak_states(self) -> int:
        """Alias for :attr:`peak_resident_states`."""
        return self.peak_resident_states


@dataclass
class Plan:
    """Compact solver output before report rendering."""

    valid: bool
    failing_index: Optional[int]
    viable_ids: list[Optional[set[int]]]
    selected: list[Optional[int]]
    meter: Meter


class AnalysisReport(dict):
    """Plain report dict with the solving :class:`Meter` attached.

    JSON serialization and dict equality are exactly those of a normal dict;
    the attached meter is an optional side channel for memory/performance
    self-checks and never reaches the API payload.
    """

    meter: Optional[Meter] = None


# Concise alias for callers that think of the entry point as ``solve``.
def solve(model: Model, *, block_size: Optional[int] = None) -> Plan:
    return solve_plan(model, block_size=block_size)


# Descriptive alias for instrumentation consumers.
MemoryMeter = Meter


def _new_meter(shot_count: int, block_size: Optional[int]) -> tuple[int, Meter]:
    if block_size is None:
        # ceil(sqrt(n)): balances n/B stored checkpoints against B local sets.
        size = isqrt(shot_count)
        if size * size < shot_count:
            size += 1
        size = max(1, size)
    else:
        size = max(1, int(block_size))
    meter = Meter(shot_count=shot_count, block_size=size)
    meter.generations = [0] * (shot_count + 1)
    return size, meter


def solve_plan(model: Model, *, block_size: Optional[int] = None) -> Plan:
    """Solve continuity with square-root checkpointed DP.

    See the module docstring for the memory/generation guarantees. The
    returned :class:`Plan` carries the same semantic results that
    :func:`analyze` renders into the API/page report and a :class:`Meter`
    with memory/generation instrumentation.
    """
    prop_ids = [prop.id for prop in model.props]
    shots = model.shots
    n = len(shots)
    initial: State = tuple([None] * len(prop_ids))

    b, meter = _new_meter(n, block_size)

    # Note: allowed-take lists are built per pass/block on purpose. Keeping a
    # global ``[ _allowed_takes(s) for s in shots ]`` would retain O(n * takes)
    # reference copies; block-local lists are O(B * takes) and freed with the
    # block, preserving the O(M * sqrt(n)) peak story.

    # --- Pass 1: forward DP, retaining only block-boundary checkpoints. ---
    checkpoints: dict[int, set[State]] = {0: {initial}}
    meter.generations[0] = 1
    meter.checkpoint_boundaries = 1
    cp_total = 1  # summed len() of retained checkpoint sets
    meter.peak_resident_states = 1

    reachable: set[State] = {initial}
    for index in range(n):
        candidate_takes = _allowed_takes(shots[index])
        next_states = forward_reachable(reachable, candidate_takes, prop_ids)
        meter.generations[index + 1] += 1
        meter.forward_generations_total += 1
        reachable = next_states
        meter.note_frontier(len(reachable))

        if not reachable:
            # First non-empty -> empty transition is the diagnostic spot.
            # Stop early: every later frontier and every viability mark
            # stays empty, so there is nothing to reconstruct.
            empty_plan = Plan(
                valid=False,
                failing_index=index,
                viable_ids=[None] * n,
                selected=[None] * n,
                meter=meter,
            )
            meter.peak_resident_states = max(
                meter.peak_resident_states, cp_total
            )
            return empty_plan

        boundary = (index + 1) % b == 0 or index + 1 == n
        if boundary:
            checkpoints[index + 1] = reachable
            meter.checkpoint_boundaries += 1
            cp_total += len(reachable)

    if n == 0:
        # Nothing to reconstruct; the trivial film is valid.
        return Plan(
            valid=True,
            failing_index=None,
            viable_ids=[],
            selected=[],
            meter=meter,
        )

    # Block boundaries: 0 = b0 < b1 < ... < bK = n.
    boundaries = list(range(0, n, b))
    if boundaries[-1] != n:
        boundaries.append(n)

    # --- Pass 2: blocks right-to-left; viability + boundary good sets. ---
    # good_checkpoints[k] = good[boundaries[k]].
    good_checkpoints: dict[int, set[State]] = {n: set(reachable)}
    gcp_total = len(reachable)
    meter.peak_resident_states = max(
        meter.peak_resident_states, cp_total + gcp_total
    )

    viable_ids: list[Optional[set[int]]] = [None] * n

    for block in range(len(boundaries) - 2, -1, -1):
        left = boundaries[block]
        right = boundaries[block + 1]
        block_allowed = [
            _allowed_takes(shots[index]) for index in range(left, right)
        ]

        # Recompute this block's internal forward sets from its checkpoint.
        local_reach: list[set[State]] = [checkpoints[left]]
        loc_total = len(checkpoints[left])
        current = checkpoints[left]
        for offset in range(right - left):
            index = left + offset
            current = forward_reachable(current, block_allowed[offset], prop_ids)
            meter.generations[index + 1] += 1
            meter.forward_generations_total += 1
            local_reach.append(current)
            loc_total += len(current)
            meter.note_frontier(len(current))

        # Backward feasibility inside the block.
        good_next: set[State] = good_checkpoints[right]  # good[index + 1]
        for index in range(right - 1, left - 1, -1):
            offset = index - left
            reach_before = local_reach[offset]

            good_here: set[State] = set()
            for state in reach_before:
                for take in block_allowed[offset]:
                    applied = _apply(state, take, prop_ids)
                    if applied is not None and applied in good_next:
                        good_here.add(state)
                        break

            viable_here: set[int] = set()
            for take in block_allowed[offset]:
                for state in reach_before:
                    applied = _apply(state, take, prop_ids)
                    if applied is not None and applied in good_next:
                        viable_here.add(take.id)
                        break
            if viable_here:
                viable_ids[index] = viable_here

            meter.peak_resident_states = max(
                meter.peak_resident_states,
                cp_total
                + gcp_total
                + loc_total
                + len(good_next)
                + len(good_here),
            )
            good_next = good_here

        good_checkpoints[left] = good_next
        gcp_total += len(good_next)
        meter.peak_resident_states = max(
            meter.peak_resident_states, cp_total + gcp_total + loc_total
        )

    # --- Pass 3: reconstruct the deterministic greedy selection. ---
    selected: list[Optional[int]] = [None] * n
    state: State = initial
    path_intact = True
    for block in range(len(boundaries) - 1):
        left = boundaries[block]
        right = boundaries[block + 1]
        block_allowed = [
            _allowed_takes(shots[index]) for index in range(left, right)
        ]

        # Third and final generation of this block's forward sets.
        local_reach = [checkpoints[left]]
        loc_total = len(checkpoints[left])
        current = checkpoints[left]
        for offset in range(right - left):
            index = left + offset
            current = forward_reachable(current, block_allowed[offset], prop_ids)
            meter.generations[index + 1] += 1
            meter.forward_generations_total += 1
            local_reach.append(current)
            loc_total += len(current)

        # Materialize local good sets backwards so the forward greedy walk
        # sees exactly the same good[index + 1] as the full-table solver.
        local_good: list[set[State]] = [set()] * (right - left + 1)
        local_good[right - left] = good_checkpoints[right]
        lg_total = len(good_checkpoints[right])
        for offset in range(right - left - 1, -1, -1):
            index = left + offset
            good_here: set[State] = set()
            for candidate in local_reach[offset]:
                for take in block_allowed[offset]:
                    applied = _apply(candidate, take, prop_ids)
                    if (
                        applied is not None
                        and applied in local_good[offset + 1]
                    ):
                        good_here.add(candidate)
                        break
            local_good[offset] = good_here
            lg_total += len(good_here)

        meter.peak_resident_states = max(
            meter.peak_resident_states,
            cp_total + gcp_total + loc_total + lg_total,
        )

        for offset in range(right - left):
            index = left + offset
            for take in block_allowed[offset]:
                applied = _apply(state, take, prop_ids)
                if (
                    applied is not None
                    and applied in local_good[offset + 1]
                ):
                    selected[index] = take.id
                    state = applied
                    break
            if selected[index] is None:
                # Defensive; validity plus the good sets guarantee a path.
                path_intact = False
                break
        if not path_intact:
            break

    return Plan(
        valid=True,
        failing_index=None,
        viable_ids=viable_ids,
        selected=selected,
        meter=meter,
    )


def analyze(model: Model, *, block_size: Optional[int] = None, **_options) -> dict:
    prop_ids = [prop.id for prop in model.props]
    shots = model.shots
    shot_count = len(shots)

    plan = solve_plan(model, block_size=block_size)
    viable_ids = [ids if ids is not None else set() for ids in plan.viable_ids]
    selected = plan.selected
    valid = plan.valid
    failing_index = plan.failing_index

    reason: Optional[str] = None
    if not valid and failing_index is not None:
        shot = shots[failing_index]
        locked = [take for take in shot.takes if take.locked]
        quoted = f"镜头「{shot.title}」"
        if not shot.takes:
            reason = f"{quoted}还没有录入任何素材条次。"
        elif len(locked) > 1:
            labels = "、".join(take.label for take in locked)
            reason = (
                f"{quoted}有 {len(locked)} 条锁定条次（{labels}），"
                "但每个镜头只能选一条素材。"
            )
        elif locked:
            reason = (
                f"{quoted}锁定的条次「{locked[0].label}」无法接上前文："
                "道具入镜状态与上次离镜状态不一致。"
            )
        else:
            reason = (
                f"{quoted}的所有条次都无法接上前文：道具入镜状态与上次"
                "离镜状态不一致。"
            )
    elif not valid:
        reason = "全片无解。"

    shot_reports = []
    for index, shot in enumerate(shots):
        locked_ids = [take.id for take in shot.takes if take.locked]
        take_status = {}
        take_reports = []
        for take in shot.takes:
            status = {
                "take_id": take.id,
                "label": take.label,
                "locked": take.locked,
                "viable": take.id in viable_ids[index],
                "selected": take.id == selected[index],
            }
            take_status[take.id] = status
            take_reports.append(status)
        shot_reports.append(
            {
                "shot_id": shot.id,
                "title": shot.title,
                "position": shot.position,
                "locked_take_ids": locked_ids,
                "locked_take_id": locked_ids[0] if len(locked_ids) == 1 else None,
                "selected_take_id": selected[index],
                "viable_take_ids": sorted(viable_ids[index]),
                "failing": index == failing_index,
                "takes": take_reports,
                "take_status": take_status,
            }
        )

    selection = [
        {"shot_id": shots[index].id, "take_id": selected[index]}
        for index in range(shot_count)
        if selected[index] is not None
    ]

    report = AnalysisReport(
        valid=valid,
        reason=reason,
        failing_shot_id=(
            shots[failing_index].id if failing_index is not None else None
        ),
        selection=selection,
        locked_take_ids=sorted(
            take.id for shot in shots for take in shot.takes if take.locked
        ),
        shots=shot_reports,
        stats={
            "shot_count": shot_count,
            "take_count": sum(len(shot.takes) for shot in shots),
            "locked_take_count": sum(
                1 for shot in shots for take in shot.takes if take.locked
            ),
            "viable_take_count": sum(len(ids) for ids in viable_ids),
        },
    )
    report.meter = plan.meter
    return report
