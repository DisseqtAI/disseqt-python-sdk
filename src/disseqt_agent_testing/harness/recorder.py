"""The ``Recorder``: the only mutable trajectory, private to one run.

Steps are numbered when they start (``call-<seq>``), so order reflects call order even when a long
call finishes after a later short one. ``build_run`` produces the one frozen ``AgentRun``.
"""

import contextvars
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..models import (
    AgentRun,
    FrozenDict,
    JSONValue,
    Step,
    StepEvent,
    Usage,
    Violation,
    capture_json,
)
from .errors import RunAbandonedError, RunAbortedError

Listener = Callable[[StepEvent], None]
_NONE: Any = object()

_current_recorder: "contextvars.ContextVar[Recorder | None]" = contextvars.ContextVar(
    "disseqt_agent_testing_recorder", default=None
)


def current_recorder() -> "Recorder | None":
    """The recorder of the run the current context belongs to (secondary routing route)."""
    return _current_recorder.get()


# The sub-agent whose code is running in this context, or None for the top-level
# agent. The harness sets it (``agent_scope``) while a fake of kind ``subagent`` runs its handler;
# every step started inside that handler, including model calls, is stamped with its name. The
# variable is per context, so concurrent runs and threads never see each other's identity.
current_agent: "contextvars.ContextVar[str | None]" = contextvars.ContextVar(
    "disseqt_agent_testing_agent", default=None
)


@contextmanager
def agent_scope(name: str) -> Iterator[None]:
    """Run the enclosed block as sub-agent ``name`` (restored on exit, also when it raises)."""
    token = current_agent.set(name)
    try:
        yield
    finally:
        current_agent.reset(token)


def parallel_groups(intervals: Sequence[tuple[int, float, float]]) -> dict[int, int]:
    """``{seq: group}`` for intervals ``(seq, start, end)`` that
    overlap. Two intervals overlap when each starts before the other ends; a chain of overlapping
    intervals shares one group. Groups are numbered from 1 in order of their first start. An
    interval that overlaps nothing gets no group, and so does a zero-length interval. The times
    must come from the monotonic clock, so a wall-clock jump cannot create or split a group."""
    items = sorted(
        (item for item in intervals if item[2] > item[1]), key=lambda item: (item[1], item[0])
    )
    out: dict[int, int] = {}
    group_id = 0
    members: list[int] = []
    reach = 0.0  # the latest end among the members of the current chain

    def close_chain() -> None:
        nonlocal group_id
        if len(members) >= 2:
            group_id += 1
            for seq in members:
                out[seq] = group_id

    for seq, start, end in items:
        if members and start < reach:
            members.append(seq)
            reach = max(reach, end)
            continue
        close_chain()
        members = [seq]
        reach = end
    close_chain()
    return out


@dataclass(slots=True)
class _Pending:
    seq: int
    call_id: str
    kind: str
    name: str
    args: "FrozenDict[str, Any]"
    lossy: bool
    effect: str | None
    ts: float
    turn: int
    result: JSONValue = None
    error: str | None = None
    duration_ms: float | None = None
    usage: Usage | None = None
    extra: "dict[str, Any] | None" = None
    agent: str | None = None


class _ListenerSlot:
    __slots__ = ("fn", "enabled")

    def __init__(self, fn: Listener):
        self.fn = fn
        self.enabled = True


class Recorder:
    def __init__(
        self,
        clock: Callable[[], int],
        trace_id: str,
        listeners: Sequence[Listener] = (),
        max_steps: int = 10_000,
    ):
        self._lock = threading.Lock()
        self._clock = clock
        self._t0 = clock()
        self._seq = 0
        self._open: dict[int, _Pending] = {}
        self._done: list[_Pending] = []
        self._closed: str | None = None
        self._closed_event = threading.Event()
        self._max_steps = max_steps
        self.deadline: float | None = None  # time.monotonic() value the run must end by
        self._violations: list[Violation] = []
        self._listeners = [_ListenerSlot(fn) for fn in listeners]
        self.trace_id = trace_id
        self.turn = 0

    # ------------------------------------------------------------------ time and state

    def now_ms(self) -> float:
        """Milliseconds since the run started (monotonic, never negative)."""
        return max(0.0, (self._clock() - self._t0) / 1e6)

    @property
    def closed(self) -> str | None:
        return self._closed

    @property
    def violations(self) -> tuple[Violation, ...]:
        with self._lock:
            return tuple(self._violations)

    def violation(
        self, code: str, message: str, *, fake: str | None = None, call_id: str | None = None
    ) -> None:
        with self._lock:
            if self._closed is None:
                self._violations.append(Violation(code, message, fake=fake, call_id=call_id))

    # ------------------------------------------------------------------ steps

    def start(self, kind: str, name: str, args: object, effect: str | None) -> _Pending:
        """Open a step. Raises ``RunAbandonedError`` if the run already ended."""
        captured, lossy = capture_json(args)
        assert isinstance(captured, FrozenDict)
        with self._lock:
            if self._closed == "aborted":
                raise RunAbortedError(self.trace_id, self._max_steps)
            if self._closed is not None:
                raise RunAbandonedError(self.trace_id, self._closed, name)
            if self._seq >= self._max_steps:
                self._violations.append(
                    Violation(
                        "steps_cap_exceeded",
                        f"run aborted: more than {self._max_steps} recorded steps "
                        f"(started '{name}' as step {self._seq + 1})",
                    )
                )
                self._close_locked("aborted")
                raise RunAbortedError(self.trace_id, self._max_steps)
            self._seq += 1
            pending = _Pending(
                seq=self._seq,
                call_id=f"call-{self._seq}",
                kind=kind,
                name=name,
                args=captured,
                lossy=lossy,
                effect=effect,
                ts=self.now_ms(),
                turn=self.turn,
                agent=current_agent.get(),
            )
            self._open[pending.seq] = pending
        self._emit("start", pending)
        return pending

    def finish(
        self,
        pending: _Pending,
        result: Any = _NONE,
        error: str | None = None,
        usage: Usage | None = None,
        extra: "Mapping[str, Any] | None" = None,
        duration_ms: float | None = None,
    ) -> None:
        """Close a step. A late finish after the run ended is dropped. ``extra`` is JSON data for
        the step's ``extra`` field, which holds per-attempt records of a provider call.
        ``duration_ms``, when given, is the step's own duration (a scripted call latency); otherwise
        it is the run clock's elapsed time since the step opened."""
        captured: JSONValue = None
        lossy = False
        if result is not _NONE:
            captured, lossy = capture_json(result)
        extra_captured: dict[str, Any] | None = None
        if extra is not None:
            extra_value, _ = capture_json(dict(extra))
            assert isinstance(extra_value, FrozenDict)
            extra_captured = dict(extra_value)
        with self._lock:
            if self._closed is not None or pending.seq not in self._open:
                return
            elapsed = self.now_ms() - pending.ts if duration_ms is None else duration_ms
            pending.duration_ms = max(0.0, elapsed)
            pending.result = captured
            pending.lossy = pending.lossy or lossy
            pending.error = error
            pending.usage = usage
            pending.extra = extra_captured
            self._done.append(self._open.pop(pending.seq))
        self._emit("end", pending)

    def close(self, status: str) -> None:
        """End the run (idempotent). Steps still open are finalized as abandoned, not dropped."""
        with self._lock:
            self._close_locked(status)

    def _close_locked(self, status: str) -> None:
        if self._closed is not None:
            return
        self._closed = status
        note = "Abandoned: run timed out" if status == "timed_out" else "Abandoned: run ended"
        for pending in self._open.values():
            pending.error = note
            pending.duration_ms = None
            self._done.append(pending)
        self._open.clear()
        self._closed_event.set()

    def advance(self, seconds: float) -> None:
        """Move the injected clock forward when it is a ``VirtualClock``. Any other
        clock is left alone: real time is never advanced by the harness."""
        step = getattr(self._clock, "advance", None)
        if callable(step):
            step(seconds)

    def advance_to_ms(self, ms: float) -> None:
        """Move the injected clock to ``ms`` after the run started (a ``VirtualClock`` only, and
        never backward). Used when a call ends at a known time."""
        step = getattr(self._clock, "advance_to", None)
        if callable(step):
            step(self._t0 + round(ms * 1e6))

    def stop_for_budget(self, message: str) -> None:
        """End the run as ``aborted`` because a model call would exceed the token budget.
        The violation is what the report shows; the stop mirrors the step cap."""
        with self._lock:
            if self._closed is not None:
                return
            self._violations.append(Violation("budget.exceeded", message))
            self._close_locked("aborted")

    def wait_closed(self, timeout: float) -> bool:
        """Block up to ``timeout`` seconds; True when the run closed meanwhile."""
        return self._closed_event.wait(max(0.0, timeout))

    def usage_totals(self) -> Usage:
        """Summed token usage of the finished model calls (no run is built). A total is ``None``
        when any model call's count is unknown: a partial sum is never reported as the total."""
        with self._lock:
            done = list(self._done)
        usages = [p.usage for p in done if p.kind == "model"]
        known = [u for u in usages if u is not None]
        complete = len(known) == len(usages)

        def total(name: str) -> int | None:
            if not complete:
                return None
            values = [getattr(u, name) for u in known]
            return None if any(v is None for v in values) else sum(values)

        return Usage(
            input_tokens=total("input_tokens"),
            output_tokens=total("output_tokens"),
            latency_s=self.now_ms() / 1000.0,
        )

    def build_run(self, **fields: Any) -> AgentRun:
        """Return the frozen ``AgentRun`` (call after ``close``)."""
        with self._lock:
            records = sorted(self._done, key=lambda p: p.seq)
        # Sub-agent intervals on the run clock (monotonic) decide the parallel groups.
        groups = parallel_groups(
            [
                (p.seq, p.ts, p.ts + p.duration_ms)
                for p in records
                if p.kind == "subagent" and p.duration_ms is not None
            ]
        )
        steps = tuple(
            Step(
                p.seq,
                p.kind,
                p.name,
                call_id=p.call_id,
                args=p.args,
                result=p.result,
                error=p.error,
                effect=p.effect,  # type: ignore[arg-type]
                ts=p.ts,
                duration_ms=p.duration_ms,
                turn=p.turn,
                usage=p.usage,
                lossy=p.lossy,
                parallel_group=groups.get(p.seq),
                agent=p.agent,
                **({"extra": p.extra} if p.extra is not None else {}),  # type: ignore[arg-type]
            )
            for p in records
        )
        return AgentRun(steps=steps, **fields)

    # ------------------------------------------------------------------ listeners

    def _emit(self, phase: str, pending: _Pending) -> None:
        if not self._listeners:
            return
        event = StepEvent(
            phase,
            self.trace_id,
            pending.seq,
            pending.call_id,
            pending.kind,
            pending.name,
            pending.turn,
            args=pending.args,
            result=pending.result if phase == "end" else None,
            error=pending.error if phase == "end" else None,
            duration_ms=pending.duration_ms if phase == "end" else None,
        )
        for slot in self._listeners:
            if not slot.enabled:
                continue
            try:
                slot.fn(event)
            except Exception as exc:  # a broken listener must never break the run
                slot.enabled = False
                self.violation(
                    "listener_error",
                    f"step listener raised {type(exc).__name__}: {exc}; "
                    "listener disabled for this run",
                )
