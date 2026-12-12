"""Integration level 1: ``client = artiik.wrap(client, ctx)``, and the agent's loop stays as it is.

The wrapped client intercepts the call that matches the context's format and
passes everything else through to the real client:

- ``messages.create`` and ``beta.messages.create`` for ``anthropic-messages``;
- ``responses.create`` for ``openai-responses``;
- ``chat.completions.create`` for ``openai-chat``.

Sync and async clients both work, and so does ``stream=True``: the caller gets
the provider's events as they arrive, and the context records the response
they add up to (:mod:`artiik.streams`) once the stream ends.

**History reconciliation.** The caller keeps sending its whole history, as a
raw loop does. On each call the wrapper compares it with what it has seen,
by a hash of each message: messages past the known prefix are new and go to
the context with :meth:`~artiik.context.Context.add`; the model's reply,
which the context recorded already, is recognized when the caller appends it
in any shape (the SDK object, its ``content``, or plain text with the same
tool calls), so it isn't added twice. The request sent is the context's
managed history, not the caller's: compacted, cleared and trimmed. If the
caller edits, reorders or drops earlier messages, the wrapper logs a warning
and rebuilds the context from the caller's history
(:meth:`~artiik.context.Context.reset`).

**artiik's own tools.** When the context offers ``artiik_fetch`` (clearing)
or the memory tool, the wrapper answers their calls itself. A reply that
calls only those tools is answered and sent again, so the caller gets the
next reply instead; in a stream, or when the reply also calls the caller's
tools, the answers go into the caller's next turn, replacing whatever the
caller's loop returned for those calls.

L2 (``prepare``/``record``) stays the documented default; ``wrap`` is the
lighter integration for code that shouldn't change.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from typing import Any, TypeVar, cast

from artiik.clearing import FETCH_TOOL, Clearing
from artiik.context import Context, _parse_entry, _replies  # pyright: ignore[reportPrivateUsage]
from artiik.formats._json import plain, to_object
from artiik.messages import Format, JSONObject, JSONValue, Message, ToolResult, ToolUse
from artiik.streams import Accumulator, accumulator

logger = logging.getLogger("artiik")

T = TypeVar("T")

INTERCEPTED: Mapping[tuple[str, ...], Format] = {
    ("messages", "create"): Format.ANTHROPIC_MESSAGES,
    ("beta", "messages", "create"): Format.ANTHROPIC_MESSAGES,
    ("responses", "create"): Format.OPENAI_RESPONSES,
    ("chat", "completions", "create"): Format.OPENAI_CHAT,
}
"""The calls the wrapper manages, and the format each one speaks."""

REFUSED: Mapping[tuple[str, ...], str] = {
    ("messages", "stream"): "messages.create(stream=True)",
    ("beta", "messages", "stream"): "beta.messages.create(stream=True)",
    ("responses", "stream"): "responses.create(stream=True)",
    ("chat", "completions", "stream"): "chat.completions.create(stream=True)",
}
"""Stream helpers the wrapper doesn't manage, and the call to use instead."""

MAX_INTERNAL_ROUNDS = 8
"""Without ``max_internal_rounds``, how many replies in a row that call only artiik's tools
the wrapper answers before it hands one to the caller."""

_HISTORY_KEY: Mapping[Format, str] = {
    Format.ANTHROPIC_MESSAGES: "messages",
    Format.OPENAI_RESPONSES: "input",
    Format.OPENAI_CHAT: "messages",
}


def wrap(client: T, context: Context, *, max_internal_rounds: int = MAX_INTERNAL_ROUNDS) -> T:
    """Wrap an Anthropic or OpenAI client so that its calls go through ``context``.

    The context must be new: the wrapper fills it from the caller's history.
    It returns an object that behaves like ``client``: attributes and calls
    the wrapper doesn't manage go straight to the client.
    """
    if context.history:
        raise ValueError("wrap() needs a context with no history yet: it fills it from your calls")
    if max_internal_rounds < 0:
        raise ValueError(f"max_internal_rounds must be 0 or more, got {max_internal_rounds}")
    return cast(T, _Proxy(client, (), _Wrapper(client, context, max_internal_rounds)))


class _Proxy:
    """Passes attributes through to the client, except the calls on the managed paths."""

    __slots__ = ("_path", "_target", "_wrapper")
    _target: object
    _path: tuple[str, ...]
    _wrapper: _Wrapper

    def __init__(self, target: object, path: tuple[str, ...], wrapper: _Wrapper) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_wrapper", wrapper)

    def __getattr__(self, name: str) -> object:
        path = (*self._path, name)
        if path in INTERCEPTED:
            return self._wrapper.endpoint(path)
        if path in REFUSED:
            return _refused(".".join(path), REFUSED[path])
        value = getattr(self._target, name)
        if any(known[: len(path)] == path for known in (*INTERCEPTED, *REFUSED)):
            return _Proxy(value, path, self._wrapper)
        return value

    def __setattr__(self, name: str, value: object) -> None:
        setattr(self._target, name, value)

    def __repr__(self) -> str:
        return f"artiik.wrap({self._target!r})"


def _refused(name: str, instead: str) -> Callable[..., object]:
    def call(*_: object, **__: object) -> object:
        raise TypeError(f"artiik.wrap doesn't manage {name}(); use {instead} instead")

    return call


@dataclasses.dataclass
class _Call:
    """One intercepted call: the request parameters other than the history."""

    api: Format
    params: dict[str, Any]
    stream: bool


class _Wrapper:
    def __init__(self, client: object, context: Context, max_internal_rounds: int) -> None:
        self.client = client
        self.context = context
        self.max_internal_rounds = max_internal_rounds
        self._absorbed: list[str] = []
        """The caller's messages the context has, by strict key, in the caller's order."""
        self._pending: list[tuple[str, bool]] = []
        """The model's last reply, by loose key and whether it says nothing visible."""

    def endpoint(self, path: tuple[str, ...]) -> Callable[..., Any]:
        api = INTERCEPTED[path]

        def create(**kwargs: Any) -> Any:
            return self.create(api, ".".join(path), kwargs)

        return create

    # A call

    def create(self, api: Format, name: str, kwargs: dict[str, Any]) -> Any:
        context = self.context
        if api is not context.api:
            raise TypeError(
                f"{name}() speaks {api.value}, but the wrapped context manages {context.api.value}"
            )
        call = self._read(api, dict(kwargs))
        request = self._prepare(call)
        result = self._send(api, request)
        if inspect.isawaitable(result):
            return self._finish_async(call, cast("Awaitable[object]", result))
        return self._finish(call, result)

    def _read(self, api: Format, params: dict[str, Any]) -> _Call:
        """Take the history out of the parameters, and absorb it."""
        key = _HISTORY_KEY[api]
        if key not in params:
            raise TypeError(f"the call needs {key}=")
        if api is Format.OPENAI_RESPONSES:
            for state in ("previous_response_id", "conversation"):
                if params.get(state) is not None:
                    raise TypeError(
                        f"artiik.wrap sends the whole conversation itself; drop {state}="
                    )
                params.pop(state, None)
        entries = params.pop(key)
        if isinstance(entries, str):
            entries = [{"role": "user", "content": entries}]
        entries = list(cast("Sequence[object]", entries))
        if api is Format.OPENAI_CHAT and entries:
            first = plain(entries[0])
            if isinstance(first, dict):
                head = cast("dict[str, object]", first)
                if head.get("role") == "system":
                    params.setdefault("system", head.get("content"))
                    entries = entries[1:]
        stream = bool(params.get("stream"))
        if api is Format.OPENAI_CHAT and stream:
            options = dict(params.get("stream_options") or {})
            options.setdefault("include_usage", True)
            params["stream_options"] = options
        self._absorb(api, entries)
        return _Call(api=api, params=params, stream=stream)

    def _prepare(self, call: _Call) -> dict[str, Any]:
        return self.context.prepare(**call.params)

    def _send(self, api: Format, request: dict[str, Any]) -> object:
        client: Any = self.client
        match api:
            case Format.ANTHROPIC_MESSAGES:
                target = client.beta.messages if "betas" in request else client.messages
            case Format.OPENAI_RESPONSES:
                target = client.responses
            case Format.OPENAI_CHAT:
                target = client.chat.completions
        return target.create(**request)

    def _finish(self, call: _Call, result: object) -> object:
        if call.stream:
            return _Stream(result, accumulator(call.api), self._streamed)
        self._record(result)
        for _ in range(self.max_internal_rounds):
            if not self._answer_internal():
                break
            result = self._send(call.api, self._prepare(call))
            self._record(result)
        return result

    async def _finish_async(self, call: _Call, pending: Awaitable[object]) -> object:
        result = await pending
        if call.stream:
            return _AsyncStream(result, accumulator(call.api), self._streamed)
        self._record(result)
        for _ in range(self.max_internal_rounds):
            if not self._answer_internal():
                break
            sent = self._send(call.api, self._prepare(call))
            result = await cast("Awaitable[object]", sent)
            self._record(result)
        return result

    def _record(self, response: object) -> None:
        context = self.context
        context.record(response)
        replies = _replies(context.api, to_object(plain(response), "response"))
        self._pending = [(_loose(reply), _invisible(reply)) for reply in replies]

    def _streamed(self, response: JSONObject | None) -> None:
        if response is None:
            self.context.trace.emit("wrap", self.context.requests, action="stream unfinished")
            return
        self._record(response)

    # artiik's own tools

    def _internal(self, call: ToolUse) -> bool:
        context = self.context
        if call.name == FETCH_TOOL:
            return isinstance(context.clearing, Clearing) and context.clearing.fetch
        return context.is_memory_call(call)

    def _answer(self, call: ToolUse) -> JSONObject:
        if call.name == FETCH_TOOL:
            return self.context.fetch_result(call)
        return self.context.memory_result(call)

    def _answer_internal(self) -> bool:
        """Answer a reply that calls only artiik's tools. Returns whether there was one."""
        calls = self.context.pending_tool_calls()
        if not calls or not all(self._internal(call) for call in calls):
            return False
        self.context.add(*self._answer_messages(calls))
        self.context.trace.emit("wrap", self.context.requests, action="answered", calls=len(calls))
        return True

    def _answer_messages(self, calls: Sequence[ToolUse]) -> list[Message]:
        api = self.context.api
        answers = [self._answer(call) for call in calls]
        if api is Format.ANTHROPIC_MESSAGES:
            content = cast("list[JSONValue]", answers)
            return [_parse_entry(api, {"role": "user", "content": content}, "answers")]
        return [_parse_entry(api, answer, "answer") for answer in answers]

    def _with_answers(self, new: list[Message]) -> list[Message]:
        """The caller's new messages, with artiik's answers in place of the caller's for its tools.

        The caller's loop doesn't know artiik's tools, so what it returned for
        them is dropped.
        """
        if not new:
            return new
        calls = [call for call in self.context.pending_tool_calls() if self._internal(call)]
        if not calls:
            return new
        ids = {call.id for call in calls}
        kept: list[Message] = []
        for message in new:
            blocks = tuple(
                block
                for block in message.blocks
                if not (isinstance(block, ToolResult) and block.tool_use_id in ids)
            )
            if not blocks:
                continue
            kept.append(
                message if len(blocks) == len(message.blocks) else _with_blocks(message, blocks)
            )
        answers = self._answer_messages(calls)
        self.context.trace.emit("wrap", self.context.requests, action="answered", calls=len(calls))
        if self.context.api is not Format.ANTHROPIC_MESSAGES:
            return [*answers, *kept]
        blocks = answers[0].blocks
        if kept and kept[0].role == "user":
            first = kept[0]
            results = [block for block in first.blocks if isinstance(block, ToolResult)]
            others = [block for block in first.blocks if not isinstance(block, ToolResult)]
            return [_with_blocks(first, (*blocks, *results, *others)), *kept[1:]]
        return [answers[0], *kept]

    # History reconciliation

    def _absorb(self, api: Format, entries: Sequence[object]) -> None:
        context = self.context
        messages = [
            _parse_entry(api, plain(entry), f"{_HISTORY_KEY[api]}[{index}]")
            for index, entry in enumerate(entries)
        ]
        keys = [_strict(api, message) for message in messages]
        known = len(self._absorbed)
        if keys[:known] != self._absorbed:
            self._rebuild(
                messages, keys, "the caller changed, reordered or dropped earlier messages"
            )
            return
        suffix = messages[known:]
        position = 0
        for reply, invisible in self._pending:
            while (
                position < len(suffix)
                and _invisible(suffix[position])
                and _loose(suffix[position]) != reply
            ):
                position += 1  # a reasoning item the context doesn't keep
            if position < len(suffix) and _loose(suffix[position]) == reply:
                position += 1
            elif not invisible:
                self._rebuild(messages, keys, "the caller's history doesn't continue the reply")
                return
        new = self._with_answers(list(suffix[position:]))
        if new:
            context.add(*new)
            context.trace.emit("wrap", context.requests, action="absorbed", messages=len(new))
        self._absorbed = keys
        self._pending = []

    def _rebuild(self, messages: list[Message], keys: list[str], reason: str) -> None:
        logger.warning("artiik.wrap: %s; rebuilding the context from the caller's history", reason)
        self.context.trace.emit(
            "wrap", self.context.requests, action="rebuilt", reason=reason, messages=len(keys)
        )
        self.context.reset(*messages)
        self._absorbed = keys
        self._pending = []


class _Stream:
    """The provider's stream, passed through event by event; the context records it at the end."""

    def __init__(
        self,
        stream: object,
        accumulator: Accumulator,
        done: Callable[[JSONObject | None], None],
    ) -> None:
        self._stream = stream
        self._accumulator = accumulator
        self._done = done
        self._finished = False

    def __iter__(self) -> Iterator[object]:
        try:
            for event in cast("Iterator[object]", iter(cast(Any, self._stream))):
                self._accumulator.add(event)
                yield event
        finally:
            self._finish()

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            self._done(self._accumulator.response())

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *_: object) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()
        self._finish()

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


class _AsyncStream:
    """The async version of :class:`_Stream`."""

    def __init__(
        self,
        stream: object,
        accumulator: Accumulator,
        done: Callable[[JSONObject | None], None],
    ) -> None:
        self._stream = stream
        self._accumulator = accumulator
        self._done = done
        self._finished = False

    def __aiter__(self) -> AsyncIterator[object]:
        return self._events()

    async def _events(self) -> AsyncIterator[object]:
        try:
            async for event in cast("AsyncIterator[object]", self._stream):
                self._accumulator.add(event)
                yield event
        finally:
            self._finish()

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            self._done(self._accumulator.response())

    async def __aenter__(self) -> _AsyncStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
        self._finish()

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


def _with_blocks(message: Message, blocks: Sequence[Any]) -> Message:
    return dataclasses.replace(message, blocks=tuple(blocks), text_shorthand=False)


def _strict(api: Format, message: Message) -> str:
    """A key for a message exactly as the caller sent it."""
    from artiik.formats import anthropic_messages, openai_chat, openai_responses

    match api:
        case Format.ANTHROPIC_MESSAGES:
            data: JSONValue = anthropic_messages.dump_message(message)
        case Format.OPENAI_RESPONSES:
            data = openai_responses.dump_item(message)
        case Format.OPENAI_CHAT:
            data = openai_chat.dump_message(message)
    return json.dumps(_without_nulls(data), sort_keys=True, ensure_ascii=False)


def _loose(message: Message) -> str:
    """A key for what a message says: role, text and tool calls, whatever its shape."""
    return json.dumps(
        [
            message.role,
            message.text.strip(),
            [[use.id, use.name] for use in message.tool_uses],
            [result.tool_use_id for result in message.tool_results],
        ]
    )


def _invisible(message: Message) -> bool:
    return not message.text.strip() and not message.tool_uses and not message.tool_results


def _without_nulls(value: JSONValue) -> JSONValue:
    if isinstance(value, dict):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value
