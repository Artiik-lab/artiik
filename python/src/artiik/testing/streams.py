"""Streaming and async for the fake clients.

``create(stream=True)`` on a fake client returns a :class:`FakeStream` of the
events the provider would send for the same response: text and tool
arguments arrive in pieces, so a consumer has to put them back together.
:func:`async_client` makes an async client of a fake one, the way
``anthropic.AsyncAnthropic`` and ``openai.AsyncOpenAI`` mirror the sync ones.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, cast

from artiik.messages import Format, JSONObject, JSONValue
from artiik.testing.objects import FakeObject


class FakeStream:
    """A stream of events, like the SDKs' ``Stream``: iterate it, or use it in a ``with``."""

    def __init__(self, events: list[JSONObject]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self) -> Iterator[FakeObject]:
        for event in self._events:
            if self.closed:
                return
            yield FakeObject(copy.deepcopy(event))

    def close(self) -> None:
        """Stop the stream early."""
        self.closed = True

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class FakeAsyncStream:
    """An async stream of events, like the SDKs' ``AsyncStream``."""

    def __init__(self, stream: FakeStream) -> None:
        self._stream = stream

    def __aiter__(self) -> AsyncIterator[FakeObject]:
        return self._events()

    async def _events(self) -> AsyncIterator[FakeObject]:
        for event in self._stream:
            yield event

    async def close(self) -> None:
        """Stop the stream early."""
        self._stream.close()

    async def __aenter__(self) -> FakeAsyncStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


def stream_of(fmt: Format, response: JSONObject, request: JSONObject) -> FakeStream:
    """The events the provider streams for a response."""
    match fmt:
        case Format.ANTHROPIC_MESSAGES:
            return FakeStream(anthropic_events(response))
        case Format.OPENAI_RESPONSES:
            return FakeStream(responses_events(response))
        case Format.OPENAI_CHAT:
            options = request.get("stream_options")
            usage = isinstance(options, dict) and options.get("include_usage") is True
            return FakeStream(chat_chunks(response, include_usage=usage))


def anthropic_events(message: JSONObject) -> list[JSONObject]:
    """A Messages response as stream events, with text, thinking and tool input in pieces."""
    usage = message.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    start: JSONObject = {
        **copy.deepcopy(message),
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {**usage, "output_tokens": 1},
    }
    events: list[JSONObject] = [{"type": "message_start", "message": start}]
    content = message.get("content")
    for index, block in enumerate(content if isinstance(content, list) else []):
        if not isinstance(block, dict):
            continue
        events += _block_events(index, block)
    events.append(
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": message.get("stop_reason"),
                "stop_sequence": message.get("stop_sequence"),
            },
            "usage": {"output_tokens": usage.get("output_tokens", 0)},
        }
    )
    events.append({"type": "message_stop"})
    return events


def _block_events(index: int, block: JSONObject) -> list[JSONObject]:
    kind = block.get("type")
    deltas: list[JSONObject] = []
    if kind == "text" and isinstance(block.get("text"), str):
        start = {**block, "text": ""}
        deltas = [{"type": "text_delta", "text": part} for part in _halves(str(block["text"]))]
    elif kind == "thinking":
        start = {**block, "thinking": "", "signature": ""}
        deltas = [
            {"type": "thinking_delta", "thinking": part}
            for part in _halves(str(block.get("thinking", "")))
        ]
        deltas.append({"type": "signature_delta", "signature": str(block.get("signature", ""))})
    elif kind == "tool_use":
        start = {**block, "input": {}}
        text = json.dumps(block.get("input", {}), ensure_ascii=False)
        deltas = [{"type": "input_json_delta", "partial_json": part} for part in _halves(text)]
    else:
        start = dict(block)
    return [
        {"type": "content_block_start", "index": index, "content_block": copy.deepcopy(start)},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    ]


def responses_events(response: JSONObject) -> list[JSONObject]:
    """A Responses response as stream events: created, each output item, then completed."""
    created = {**copy.deepcopy(response), "status": "in_progress", "output": []}
    events: list[JSONObject] = [{"type": "response.created", "response": created}]
    output = response.get("output")
    for index, item in enumerate(output if isinstance(output, list) else []):
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": "response.completed", "response": copy.deepcopy(response)})
    return events


def chat_chunks(completion: JSONObject, *, include_usage: bool) -> list[JSONObject]:
    """A chat completion as chunks: role, content in pieces, tool calls in pieces, finish."""
    head: JSONObject = {
        key: completion[key] for key in ("id", "model", "created") if key in completion
    }
    head["object"] = "chat.completion.chunk"
    choices = completion.get("choices")
    first: JSONValue = choices[0] if isinstance(choices, list) and choices else None
    choice: JSONObject = first if isinstance(first, dict) else {}
    message = choice.get("message")
    message = message if isinstance(message, dict) else {}

    def chunk(delta: JSONObject, finish: JSONValue = None) -> JSONObject:
        return {
            **head,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    chunks = [chunk({"role": "assistant", "content": ""})]
    content = message.get("content")
    if isinstance(content, str):
        chunks += [chunk({"content": part}) for part in _halves(content)]
    if isinstance(message.get("refusal"), str):
        chunks.append(chunk({"refusal": message["refusal"]}))
    calls = message.get("tool_calls")
    for index, call in enumerate(calls if isinstance(calls, list) else []):
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        function = function if isinstance(function, dict) else {}
        first, second = _halves(str(function.get("arguments", "")))
        chunks.append(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call.get("id"),
                            "type": call.get("type", "function"),
                            "function": {"name": function.get("name"), "arguments": first},
                        }
                    ]
                }
            )
        )
        chunks.append(chunk({"tool_calls": [{"index": index, "function": {"arguments": second}}]}))
    chunks.append(chunk({}, choice.get("finish_reason")))
    if include_usage:
        chunks.append({**head, "choices": [], "usage": completion.get("usage")})
    return chunks


def _halves(text: str) -> tuple[str, str]:
    middle = len(text) // 2
    return text[:middle], text[middle:]


def async_client(client: object) -> Any:
    """An async version of a fake client: every ``create`` is a coroutine, streams are async."""
    return _Async(client)


class _Async:
    __slots__ = ("_target",)

    def __init__(self, target: object) -> None:
        self._target = target

    def __getattr__(self, name: str) -> object:
        value = getattr(self._target, name)
        if callable(value) and name in ("create", "count_tokens", "compact", "retrieve"):
            return _coroutine(value)
        if callable(value) or isinstance(value, list | dict | int | str | float | bool):
            return cast(object, value)
        return value if value is None else _Async(value)


def _coroutine(method: Callable[..., object]) -> Callable[..., Any]:
    async def call(*args: object, **kwargs: object) -> object:
        result = method(*args, **kwargs)
        return FakeAsyncStream(result) if isinstance(result, FakeStream) else result

    return call
