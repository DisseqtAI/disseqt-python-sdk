"""A neutral, scripted fake LLM: the only source of MODEL steps in phase 1a.

``FakeLLM`` is the (frozen) script; ``FakeLLMClient`` is the per-run object the agent receives
as ``llm``, bound to that run's recorder. Framework translations (a LangChain chat model, an
OpenAI ``Model``, ...) are phase 1b; they wrap the same script so one script works everywhere.
"""

import inspect
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from ..models import (
    FrozenDict,
    Message,
    Usage,
    from_dict,
    to_dict,
)
from ..models._frozen import JSONObject, freeze_mapping
from .errors import (
    E_LLM_SCRIPT,
    E_LLM_SCRIPT_ROLE,
    BudgetStopError,
    HarnessConfigError,
    ScriptExhaustedError,
)
from .recorder import Recorder


@dataclass(slots=True, frozen=True)
class FakeReply:
    """One scripted reply, optionally with token usage (read by the ``max_tokens`` budget)."""

    message: Message
    _: KW_ONLY
    usage: Usage | None = None
    extra: JSONObject = field(default_factory=FrozenDict)
    # Scripted call latency in seconds, applied to the run's virtual clock. ``None``
    # leaves the clock alone and is omitted from the encoding.
    latency_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.message, Message) or self.message.role != "assistant":
            raise HarnessConfigError("FakeReply.message must be an assistant Message")
        if self.usage is not None and not isinstance(self.usage, Usage):
            raise HarnessConfigError("FakeReply.usage must be a Usage")
        if self.latency_s is not None and not (
            isinstance(self.latency_s, (int, float))
            and not isinstance(self.latency_s, bool)
            and math.isfinite(self.latency_s)
            and self.latency_s >= 0
        ):
            raise HarnessConfigError("FakeReply.latency_s must be a finite number, 0 or more")
        object.__setattr__(self, "extra", freeze_mapping(self.extra, "FakeReply.extra"))


def _as_reply(entry: Any) -> FakeReply:
    if isinstance(entry, FakeReply):
        return entry
    if isinstance(entry, str):
        return FakeReply(Message("assistant", entry))
    if isinstance(entry, Message):
        return FakeReply(entry)
    raise HarnessConfigError(
        f"FakeLLM replies must be str, Message or FakeReply, got {type(entry).__name__}"
    )


@dataclass(slots=True, frozen=True)
class FakeLLM:
    """The script of replies (one per model call) or a handler function, never both."""

    _: KW_ONLY
    script: "tuple[Message | str | FakeReply, ...]" = ()
    handler: Callable[..., Any] | None = None
    on_exhaust: Literal["raise", "repeat_last"] = "raise"
    name: str = "fake-llm"
    extra: JSONObject = field(default_factory=FrozenDict)
    # The run's token budget (``Expect.max_tokens``), set by the runner. Opt-in.
    max_tokens_budget: int | None = None

    def __post_init__(self) -> None:
        budget = self.max_tokens_budget
        if budget is not None and (
            isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        ):
            raise HarnessConfigError("FakeLLM.max_tokens_budget must be an integer of 1 or more")
        script = tuple(self.script)
        if bool(script) == (self.handler is not None):
            raise HarnessConfigError(E_LLM_SCRIPT)
        if self.handler is not None and not callable(self.handler):
            raise HarnessConfigError("FakeLLM.handler must be callable")
        replies: list[FakeReply] = []
        for index, entry in enumerate(script, start=1):
            message = entry.message if isinstance(entry, FakeReply) else entry
            if isinstance(message, Message) and message.role != "assistant":
                raise HarnessConfigError(E_LLM_SCRIPT_ROLE.format(index=index, role=message.role))
            replies.append(_as_reply(entry))
        object.__setattr__(self, "script", tuple(replies))
        if self.on_exhaust not in ("raise", "repeat_last"):
            raise HarnessConfigError("FakeLLM.on_exhaust must be 'raise' or 'repeat_last'")
        if not isinstance(self.name, str) or not self.name.strip():
            raise HarnessConfigError("FakeLLM.name must be a non-empty string")
        object.__setattr__(self, "extra", freeze_mapping(self.extra, "FakeLLM.extra"))


def _messages(items: Any) -> tuple[Message, ...]:
    if isinstance(items, (str, Message, Mapping)) or not isinstance(items, Sequence):
        raise HarnessConfigError("llm.complete() needs a sequence of messages")
    out: list[Message] = []
    for item in items:
        if isinstance(item, Message):
            out.append(item)
        elif isinstance(item, str):
            out.append(Message("user", item))
        elif isinstance(item, Mapping):
            out.append(from_dict(Message, item))
        else:
            raise HarnessConfigError(f"unsupported message type {type(item).__name__}")
    return tuple(out)


def _tool_names(tools: Any) -> tuple[str, ...]:
    if tools is None:
        return ()
    names: list[str] = []
    for tool in tools:
        if isinstance(tool, str):
            names.append(tool)
        elif isinstance(tool, Mapping) and isinstance(tool.get("name"), str):
            names.append(tool["name"])
        elif isinstance(getattr(tool, "name", None), str):
            names.append(tool.name)
        else:
            raise HarnessConfigError(f"unsupported tool description {type(tool).__name__}")
    return tuple(names)


class FakeLLMClient:
    """Fresh per run. ``complete`` / ``acomplete`` return the next scripted assistant message.

    Token budget. Before each call, when ``FakeLLM.max_tokens_budget`` is set and the projection is
    known, the projection is the previous call's input tokens plus its output tokens (that output
    becomes part of this call's input) plus this call's ``max_tokens``. It bounds this call's own
    input plus output. If the tokens spent so far plus the projection exceed the budget, the call
    is refused: a ``budget.exceeded`` violation is recorded, the run ends as ``aborted``, and
    ``BudgetStopError`` is raised. The projection is unknown when the call has no ``max_tokens``,
    when no earlier call has usage, when the previous call's input or output count is unknown, or
    when the spent total is unknown; then no pre-call check is made and the call proceeds. The
    run's max_tokens metric still judges the recorded totals, and an unknown total is skipped
    there, never passed.
    """

    def __init__(self, llm: FakeLLM, recorder: Recorder):
        self._llm = llm
        self._replies = tuple(_as_reply(entry) for entry in llm.script)
        self._rec = recorder
        self._lock = threading.RLock()
        self._calls = 0
        self._requests: list[tuple[Message, ...]] = []
        self._last_request: tuple[Message, ...] = ()
        self._last_reply: Message | None = None
        self._last_usage: Usage | None = None
        self._spent_tokens: int | None = 0  # None once any call's token total is unknown
        self._reserved = 0  # max_tokens of calls opened and not yet closed
        self._reserved_by_call: dict[int, int] = {}

    @property
    def requests(self) -> tuple[tuple[Message, ...], ...]:
        with self._lock:
            return tuple(self._requests)

    @property
    def last_exchange(self) -> tuple[Message, ...]:
        """The last request followed by its reply (empty before the first call)."""
        with self._lock:
            return (*self._last_request, self._last_reply) if self._last_reply else ()

    def _projection(self, max_tokens: int | None) -> int | None:
        """Previous call's input plus output tokens plus this call's ``max_tokens``; ``None`` when
        any of those is unknown. Bounds this call's own input plus output."""
        if max_tokens is None or self._last_usage is None:
            return None
        if self._last_usage.input_tokens is None or self._last_usage.output_tokens is None:
            return None
        return self._last_usage.input_tokens + self._last_usage.output_tokens + max_tokens

    def _check_cap(self, max_tokens: int | None, msgs: tuple[Message, ...]) -> None:
        """Refuse the call about to be made when its projection breaks the token budget. Called
        under the lock, before the step is recorded, so a refused call leaves no step."""
        budget = self._llm.max_tokens_budget
        if budget is None:
            return
        projection = self._projection(max_tokens)
        if projection is None or self._spent_tokens is None:
            return  # unknown projection: no pre-call check; the max_tokens metric still judges
        projection += self._new_input_estimate(msgs) + self._reserved
        if self._spent_tokens + projection > budget:
            number = self._calls + 1
            message = (
                f"call #{number} refused: spent {self._spent_tokens} tokens plus projected "
                f"{projection} tokens exceeds max_tokens {budget}"
            )
            self._rec.stop_for_budget(message)
            raise BudgetStopError(self._rec.trace_id, message)

    def _new_input_estimate(self, msgs: tuple[Message, ...]) -> int:
        """A rough token count of the messages added since the last exchange (about four
        characters per token), so a large tool result is counted before the call that reads it."""
        added = msgs[len(self._last_request) + 1 :] if self._last_reply is not None else msgs
        chars = sum(len(m.content) for m in added)
        return -(-chars // 4)

    def _release(self, pending: Any) -> None:
        with self._lock:
            self._reserved -= self._reserved_by_call.pop(pending.seq, 0)

    def _open(
        self, messages: Any, tools: Any, max_tokens: int | None = None
    ) -> tuple[tuple[Message, ...], tuple[str, ...], Any, int]:
        msgs = _messages(messages)
        names = _tool_names(tools)
        args = {"messages": [to_dict(m) for m in msgs], "tools": list(names)}
        # One critical section for the call number (which picks the scripted reply) and the step
        # number, so that among concurrent calls the earlier step always gets the earlier reply.
        with self._lock:
            self._check_cap(max_tokens, msgs)
            pending = self._rec.start("model", self._llm.name, args, None)
            self._calls += 1
            self._requests.append(msgs)
            if max_tokens is not None:
                self._reserved += max_tokens
                self._reserved_by_call[pending.seq] = max_tokens
            return msgs, names, pending, self._calls

    def _scripted(self, msgs: tuple[Message, ...], calls: int) -> FakeReply:
        script = self._replies
        if calls <= len(script):
            return script[calls - 1]
        if self._llm.on_exhaust == "repeat_last" and script:
            return script[-1]
        last_user = next((m.content for m in reversed(msgs) if m.role == "user"), None)
        tail = f" (last user: {last_user[:60]!r})" if last_user is not None else ""
        raise ScriptExhaustedError(
            f"FakeLLM script exhausted after {len(script)} responses; "
            f"call #{calls} received {len(msgs)} messages{tail}"
        )

    def _close(self, pending: Any, msgs: tuple[Message, ...], reply: FakeReply) -> Message:
        usage = reply.usage
        with self._lock:
            self._last_request, self._last_reply = msgs, reply.message
            self._last_usage = usage
            if usage is None or usage.input_tokens is None or usage.output_tokens is None:
                self._spent_tokens = None
            elif self._spent_tokens is not None:
                self._spent_tokens += usage.input_tokens + usage.output_tokens
            self._reserved -= self._reserved_by_call.pop(pending.seq, 0)
        # The call's own duration is its scripted latency, whatever other calls ran alongside it.
        # The shared clock only moves to this call's end, so parallel calls do not add up.
        duration_ms = None if not reply.latency_s else reply.latency_s * 1000.0
        if duration_ms is not None:
            self._rec.advance_to_ms(pending.ts + duration_ms)
        self._rec.finish(
            pending, result=to_dict(reply.message), usage=usage, duration_ms=duration_ms
        )
        return reply.message

    def _failed(self, pending: Any, exc: BaseException) -> None:
        with self._lock:
            self._spent_tokens = None  # a failed call may still have been billed
            self._reserved -= self._reserved_by_call.pop(pending.seq, 0)
        self._rec.finish(pending, error=f"{type(exc).__name__}: {exc}")

    def complete(
        self, messages: Any, tools: Any = None, *, max_tokens: int | None = None
    ) -> Message:
        msgs, names, pending, calls = self._open(messages, tools, max_tokens)
        try:
            if self._llm.handler is not None:
                value = self._llm.handler(msgs, names)
                if inspect.isawaitable(value):
                    raise HarnessConfigError(
                        "the FakeLLM handler is async; call acomplete() or use a sync handler"
                    )
                reply = _as_reply(value)
            else:
                reply = self._scripted(msgs, calls)
        except BaseException as exc:
            self._failed(pending, exc)
            raise
        return self._close(pending, msgs, reply)

    async def acomplete(
        self, messages: Any, tools: Any = None, *, max_tokens: int | None = None
    ) -> Message:
        msgs, names, pending, calls = self._open(messages, tools, max_tokens)
        try:
            if self._llm.handler is not None:
                value = self._llm.handler(msgs, names)
                if inspect.isawaitable(value):
                    value = await value
                reply = _as_reply(value)
            else:
                reply = self._scripted(msgs, calls)
        except BaseException as exc:
            self._failed(pending, exc)
            raise
        return self._close(pending, msgs, reply)
