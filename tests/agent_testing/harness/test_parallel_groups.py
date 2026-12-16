"""Parallel groups from monotonic sub-agent intervals."""

from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.recorder import Recorder, parallel_groups


def test_overlapping_intervals_share_a_group() -> None:
    assert parallel_groups([(1, 0.0, 5.0), (2, 3.0, 8.0)]) == {1: 1, 2: 1}


def test_sequential_intervals_do_not_share_a_group() -> None:
    assert parallel_groups([(1, 0.0, 5.0), (2, 5.0, 9.0)]) == {}


def test_a_chain_of_overlaps_is_one_group_and_a_later_pair_is_another() -> None:
    groups = parallel_groups([(1, 0.0, 4.0), (2, 3.0, 6.0), (3, 5.0, 7.0), (4, 10.0, 12.0),
                              (5, 11.0, 13.0)])  # fmt: skip
    assert groups == {1: 1, 2: 1, 3: 1, 4: 2, 5: 2}


def test_a_lone_interval_and_a_zero_length_interval_get_no_group() -> None:
    assert parallel_groups([(1, 0.0, 5.0), (2, 2.0, 2.0)]) == {}


def _recorder_run(spans: list[tuple[str, float, float]]) -> tuple[list[int | None], list[int]]:
    """Run sub-agent steps on a virtual clock. ``spans`` are (name, start_s, end_s): the recorder
    starts and finishes each step at those scripted times, in the order they are given."""
    clock = VirtualClock()
    rec = Recorder(clock, "trace-m5")
    events: list[tuple[float, str, str]] = []
    for name, start, end in spans:
        events.append((start, "start", name))
        events.append((end, "end", name))
    pending: dict[str, object] = {}
    now = 0.0
    for at, kind, name in sorted(events, key=lambda e: (e[0], 0 if e[1] == "start" else 1)):
        clock.advance(at - now)
        now = at
        if kind == "start":
            pending[name] = rec.start("subagent", name, {}, "write")
        else:
            rec.finish(pending[name])  # type: ignore[arg-type]
    rec.close("finished")
    run = rec.build_run()
    return [s.parallel_group for s in run.steps], [s.seq for s in run.steps]


def test_two_overlapping_sub_agents_share_a_group_through_the_recorder() -> None:
    groups, seqs = _recorder_run([("billing", 0.0, 4.0), ("support", 2.0, 6.0)])
    assert groups == [1, 1]
    assert seqs == [1, 2]


def test_sequential_sub_agents_do_not_share_a_group_through_the_recorder() -> None:
    groups, _ = _recorder_run([("billing", 0.0, 2.0), ("support", 2.0, 5.0)])
    assert groups == [None, None]


def test_tool_steps_never_take_a_parallel_group() -> None:
    clock = VirtualClock()
    rec = Recorder(clock, "trace-tools")
    a = rec.start("tool", "lookup", {}, "read")
    clock.advance(1.0)
    b = rec.start("tool", "lookup2", {}, "read")
    clock.advance(1.0)
    rec.finish(a)
    rec.finish(b)
    rec.close("finished")
    assert [s.parallel_group for s in rec.build_run().steps] == [None, None]


def test_a_wall_clock_jump_does_not_reorder_steps_or_invent_a_group() -> None:
    """A clock that jumps backwards (as a wall clock can) cannot reorder steps: order is the call
    sequence, and a negative elapsed time is clamped to zero, so no overlap is invented."""

    class JumpingClock:
        def __init__(self, readings: list[int]) -> None:
            self._readings = list(readings)

        def __call__(self) -> int:
            return self._readings.pop(0) if len(self._readings) > 1 else self._readings[0]

    clock = JumpingClock(
        [0, 1_000_000_000, 500_000_000, 2_000_000_000, 2_500_000_000, 2_600_000_000]
    )
    rec = Recorder(clock, "trace-jump")  # reads 0 for t0
    first = rec.start("subagent", "billing", {}, "write")  # ts 1.0 s
    second = rec.start("subagent", "support", {}, "write")  # ts 0.5 s: the clock jumped back
    rec.finish(first)
    rec.finish(second)
    rec.close("finished")
    run = rec.build_run()
    assert [s.seq for s in run.steps] == [1, 2]
    assert all(s.duration_ms is not None and s.duration_ms >= 0 for s in run.steps)
