"""Streamed responses, put back together as the response a non-streaming call returns.

:func:`artiik.wrap` passes a stream's events through to the caller as they
arrive, and feeds each one to an accumulator; when the stream ends, the
accumulator's :meth:`~Accumulator.response` is what the context records, so a
streamed call and a plain one leave the same managed history.

- Anthropic Messages: ``message_start``, then for each block
  ``content_block_start``, its ``content_block_delta`` events and
  ``content_block_stop``, then ``message_delta`` and ``message_stop``
  (https://platform.claude.com/docs/en/build-with-claude/streaming).
- OpenAI Responses: the ``response.completed`` event (or
  ``response.incomplete``) carries the whole response
  (https://platform.openai.com/docs/api-reference/responses-streaming).
- OpenAI Chat Completions: ``chat.completion.chunk`` objects whose deltas add
  up to the message; usage comes in a last chunk when
  ``stream_options.include_usage`` is set
  (https://platform.openai.com/docs/api-reference/chat-streaming).
"""

from __future__ import annotations

import json
from typing import Protocol, cast

from artiik.formats._json import plain
from artiik.messages import Format, JSONObject, JSONValue


class Accumulator(Protocol):
    """Takes a stream's events one by one and gives the whole response at the end."""

    def add(self, event: object) -> None:
        """Take one event, an SDK object or its dict."""
        ...

    def response(self) -> JSONObject | None:
        """The response the events add up to, or ``None`` when the stream didn't finish."""
        ...


def accumulator(api: Format) -> Accumulator:
    """A new accumulator for a stream in the API's format."""
    match api:
        case Format.ANTHROPIC_MESSAGES:
            return AnthropicAccumulator()
        case Format.OPENAI_RESPONSES:
            return ResponsesAccumulator()
        case Format.OPENAI_CHAT:
            return ChatAccumulator()


def _event(event: object) -> JSONObject:
    data = plain(event)
    return cast("JSONObject", data) if isinstance(data, dict) else {}


class AnthropicAccumulator:
    """Builds a Messages response from its stream events."""

    def __init__(self) -> None:
        self._message: JSONObject | None = None
        self._blocks: dict[int, JSONObject] = {}
        self._json: dict[int, str] = {}
        self._stopped = False

    def add(self, event: object) -> None:
        data = _event(event)
        kind = data.get("type")
        if kind == "message_start":
            message = data.get("message")
            self._message = dict(message) if isinstance(message, dict) else {}
        elif kind == "content_block_start":
            index, block = data.get("index"), data.get("content_block")
            if isinstance(index, int) and isinstance(block, dict):
                self._blocks[index] = dict(block)
                if block.get("type") in _JSON_INPUT and block.get("input") in ({}, None):
                    self._json[index] = ""
        elif kind == "content_block_delta":
            self._delta(data)
        elif kind == "content_block_stop":
            index = data.get("index")
            if isinstance(index, int) and index in self._json:
                text = self._json.pop(index)
                self._blocks[index]["input"] = json.loads(text) if text.strip() else {}
        elif kind == "message_delta" and self._message is not None:
            delta = data.get("delta")
            if isinstance(delta, dict):
                self._message.update(delta)
            usage = data.get("usage")
            if isinstance(usage, dict):
                merged = self._message.get("usage")
                merged = dict(merged) if isinstance(merged, dict) else {}
                merged.update({key: value for key, value in usage.items() if value is not None})
                self._message["usage"] = merged
        elif kind == "message_stop":
            self._stopped = True

    def _delta(self, data: JSONObject) -> None:
        index, delta = data.get("index"), data.get("delta")
        if not isinstance(index, int) or not isinstance(delta, dict) or index not in self._blocks:
            return
        block = self._blocks[index]
        match delta.get("type"):
            case "input_json_delta":
                self._json[index] = self._json.get(index, "") + str(delta.get("partial_json", ""))
            case "citations_delta":
                citations = block.get("citations")
                citations = list(citations) if isinstance(citations, list) else []
                citations.append(delta.get("citation"))
                block["citations"] = citations
            case _:
                # text_delta, thinking_delta, signature_delta and any later kind
                # that streams string fields: append each field to the block's.
                for key, value in delta.items():
                    if key == "type" or not isinstance(value, str):
                        continue
                    current = block.get(key)
                    block[key] = (current if isinstance(current, str) else "") + value

    def response(self) -> JSONObject | None:
        if self._message is None or not self._stopped:
            return None
        message = dict(self._message)
        message["content"] = [self._blocks[index] for index in sorted(self._blocks)]
        return message


_JSON_INPUT = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})
"""Block types whose ``input`` streams as ``input_json_delta`` events."""


class ResponsesAccumulator:
    """Takes the whole response from the Responses stream's final event."""

    def __init__(self) -> None:
        self._response: JSONObject | None = None

    def add(self, event: object) -> None:
        data = _event(event)
        if data.get("type") in ("response.completed", "response.incomplete"):
            response = data.get("response")
            if isinstance(response, dict):
                self._response = response

    def response(self) -> JSONObject | None:
        return self._response


class ChatAccumulator:
    """Adds up Chat Completions chunks into a completion."""

    def __init__(self) -> None:
        self._head: JSONObject = {}
        self._role = "assistant"
        self._content: list[str] = []
        self._refusal: list[str] = []
        self._calls: dict[int, JSONObject] = {}
        self._finish: JSONValue = None
        self._usage: JSONValue = None
        self._seen = False

    def add(self, event: object) -> None:
        data = _event(event)
        if not data:
            return
        self._seen = True
        for key in ("id", "model", "created", "system_fingerprint", "service_tier"):
            if key in data and key not in self._head:
                self._head[key] = data[key]
        if data.get("usage") is not None:
            self._usage = data["usage"]
        choices = data.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason") is not None:
                self._finish = choice["finish_reason"]
            delta = choice.get("delta")
            if isinstance(delta, dict):
                self._delta(delta)

    def _delta(self, delta: JSONObject) -> None:
        role = delta.get("role")
        if isinstance(role, str):
            self._role = role
        content = delta.get("content")
        if isinstance(content, str):
            self._content.append(content)
        refusal = delta.get("refusal")
        if isinstance(refusal, str):
            self._refusal.append(refusal)
        calls = delta.get("tool_calls")
        for call in calls if isinstance(calls, list) else []:
            if not isinstance(call, dict):
                continue
            index = call.get("index", 0)
            index = index if isinstance(index, int) else 0
            entry = self._calls.setdefault(
                index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
            if isinstance(call.get("id"), str):
                entry["id"] = call["id"]
            if isinstance(call.get("type"), str):
                entry["type"] = call["type"]
            function = call.get("function")
            target = entry["function"]
            if isinstance(function, dict) and isinstance(target, dict):
                for key in ("name", "arguments"):
                    part = function.get(key)
                    if isinstance(part, str):
                        current = target.get(key)
                        target[key] = (current if isinstance(current, str) else "") + part

    def response(self) -> JSONObject | None:
        if not self._seen or self._finish is None:
            return None
        # A non-streamed message always has content and refusal, null when empty.
        message: JSONObject = {
            "role": self._role,
            "content": "".join(self._content) or None,
            "refusal": "".join(self._refusal) if self._refusal else None,
        }
        if self._calls:
            message["tool_calls"] = [self._calls[index] for index in sorted(self._calls)]
        completion: JSONObject = {
            **self._head,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": self._finish}],
        }
        if self._usage is not None:
            completion["usage"] = self._usage
        return completion
