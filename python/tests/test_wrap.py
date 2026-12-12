"""``artiik.wrap``: a drop-in on raw loops, sync or async, streamed or not, whatever the
caller does to its history."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Callable
from typing import Any, cast

import pytest

from artiik import (
    Clearing,
    Context,
    Format,
    Memory,
    MemoryStore,
    Message,
    Trace,
    ValidationError,
    wrap,
)
from artiik.formats._json import plain
from artiik.messages import JSONObject, JSONValue
from artiik.streams import accumulator
from artiik.testing import (
    Environment,
    FakeAnthropic,
    FakeAPIError,
    FakeOpenAI,
    Reply,
    ScriptedPolicy,
    ToolCall,
    ToolLoopPolicy,
    assert_holds,
    async_client,
    check_all,
    check_tool_pairs,
    default_request,
)

ANTHROPIC = Format.ANTHROPIC_MESSAGES
RESPONSES = Format.OPENAI_RESPONSES
CHAT = Format.OPENAI_CHAT
MODEL = "fake-model"
SYSTEM = "You are a log analyst."
TOOLS = {fmt: cast(list[JSONValue], default_request(fmt)["tools"]) for fmt in Format}


# Raw loops, written against the plain SDKs, as an application has them


class Loop:
    """A raw agent loop for one format. ``history`` is the caller's own list."""

    def __init__(self, fmt: Format, client: Any, *, stream: bool = False) -> None:
        self.fmt = fmt
        self.client = client
        self.stream = stream
        self.environment = Environment(output_tokens=300)
        self.history: list[Any] = []
        if fmt is CHAT:
            self.history.append({"role": "system", "content": SYSTEM})

    def kwargs(self) -> dict[str, Any]:
        match self.fmt:
            case Format.ANTHROPIC_MESSAGES:
                base = {"system": SYSTEM, "max_tokens": 1024, "messages": self.history}
            case Format.OPENAI_RESPONSES:
                base = {"instructions": SYSTEM, "input": self.history}
            case Format.OPENAI_CHAT:
                base = {"messages": self.history}
        extra: dict[str, Any] = {"stream": True} if self.stream else {}
        return {"model": MODEL, "tools": TOOLS[self.fmt], **base, **extra}

    def call(self) -> JSONObject:
        method = self._method()
        result = method(**self.kwargs())
        return self._read(result)

    async def acall(self) -> JSONObject:
        method = self._method()
        result = await method(**self.kwargs())
        if self.stream:
            events = [event async for event in result]
            return self._accumulate(events)
        return cast(JSONObject, plain(result))

    def _method(self) -> Callable[..., Any]:
        match self.fmt:
            case Format.ANTHROPIC_MESSAGES:
                return self.client.messages.create
            case Format.OPENAI_RESPONSES:
                return self.client.responses.create
            case Format.OPENAI_CHAT:
                return self.client.chat.completions.create

    def _read(self, result: Any) -> JSONObject:
        if self.stream:
            return self._accumulate(list(result))
        return cast(JSONObject, plain(result))

    def _accumulate(self, events: list[Any]) -> JSONObject:
        acc = accumulator(self.fmt)
        for event in events:
            acc.add(event)
        response = acc.response()
        assert response is not None
        return response

    def user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})

    def take(self, response: JSONObject) -> bool:
        """Append the reply and the tool results. Returns whether the turn goes on."""
        match self.fmt:
            case Format.ANTHROPIC_MESSAGES:
                content = cast(list[JSONObject], response["content"])
                self.history.append({"role": "assistant", "content": content})
                calls = [block for block in content if block["type"] == "tool_use"]
                if calls:
                    results: list[JSONValue] = [
                        {
                            "type": "tool_result",
                            "tool_use_id": call["id"],
                            "content": self.environment.run(str(call["name"]), call["input"]),
                        }
                        for call in calls
                    ]
                    self.history.append({"role": "user", "content": results})
            case Format.OPENAI_RESPONSES:
                output = cast(list[JSONObject], response["output"])
                self.history.extend(output)
                calls = [item for item in output if item["type"] == "function_call"]
                for call in calls:
                    arguments = json.loads(str(call["arguments"]))
                    self.history.append(
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": self.environment.run(str(call["name"]), arguments),
                        }
                    )
            case Format.OPENAI_CHAT:
                choices = cast(list[JSONObject], response["choices"])
                message = cast(JSONObject, choices[0]["message"])
                self.history.append(message)
                calls = cast(list[JSONObject], message.get("tool_calls") or [])
                for call in calls:
                    function = cast(JSONObject, call["function"])
                    arguments = json.loads(str(function["arguments"]))
                    self.history.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": self.environment.run(str(function["name"]), arguments),
                        }
                    )
        return bool(calls)

    def run(self, turns: list[str], *, max_steps: int = 20) -> None:
        for text in turns:
            self.user(text)
            for _ in range(max_steps):
                if not self.take(self.call()):
                    break

    async def arun(self, turns: list[str], *, max_steps: int = 20) -> None:
        for text in turns:
            self.user(text)
            for _ in range(max_steps):
                if not self.take(await self.acall()):
                    break


def fake_for(fmt: Format, policy: Any = None) -> FakeAnthropic | FakeOpenAI:
    policy = policy if policy is not None else ToolLoopPolicy(calls_per_step=2)
    return FakeAnthropic(policy=policy) if fmt is ANTHROPIC else FakeOpenAI(policy=policy)


def context_for(fmt: Format, **options: Any) -> Context:
    return Context(fmt, model=MODEL, **options)


TURNS = [f"Turn {n}: check the logs." for n in range(4)]


# A drop-in


@pytest.mark.parametrize("fmt", list(Format))
def test_wrap_is_a_drop_in_on_a_raw_loop(fmt: Format) -> None:
    plain_fake = fake_for(fmt)
    Loop(fmt, plain_fake).run(TURNS)

    wrapped_fake = fake_for(fmt)
    ctx = context_for(fmt)
    loop = Loop(fmt, wrap(wrapped_fake, ctx))
    loop.run(TURNS)

    assert wrapped_fake.requests == plain_fake.requests
    assert len(ctx.history) == len(loop.history) - (1 if fmt is CHAT else 0)
    assert [event.data["action"] for event in ctx.trace.of("wrap")].count("rebuilt") == 0


@pytest.mark.parametrize("fmt", list(Format))
def test_wrap_manages_a_long_session_within_every_invariant(fmt: Format) -> None:
    fake = fake_for(fmt)
    budget = 12_000
    ctx = context_for(fmt, budget=budget, clearing=Clearing(store=MemoryStore()))
    loop = Loop(fmt, wrap(fake, ctx))
    loop.run([f"Turn {n}: check the logs." for n in range(30)])
    # One call per prepared request, so request numbers are call numbers.
    assert len(fake.calls) == ctx.requests >= 60
    managed = {event.request for event in ctx.trace.events if event.kind in ("clearing", "guard")}
    assert managed
    assert_holds(check_all(fake.calls, budget=budget, allowed_rewrites=managed))
    assert not [e for e in ctx.trace.of("wrap") if e.data["action"] == "rebuilt"]


# Streaming and async


def history_of(fmt: Format, *, stream: bool, run_async: bool) -> tuple[Message, ...]:
    policy = ScriptedPolicy(
        [
            Reply(
                text="Let me look.",
                tool_calls=(ToolCall(name="read_log", arguments={"path": "a.log"}),),
            ),
            Reply(text="Found one error."),
            Reply(
                tool_calls=(
                    ToolCall(name="read_log", arguments={"path": "b.log"}),
                    ToolCall(name="read_log", arguments={"path": "c.log"}),
                )
            ),
            Reply(text="All clear."),
        ]
    )
    fake = fake_for(fmt, policy)
    ctx = context_for(fmt)
    client = wrap(async_client(fake) if run_async else fake, ctx)
    loop = Loop(fmt, client, stream=stream)
    turns = ["Check a.log.", "Now b.log and c.log."]
    if run_async:
        asyncio.run(loop.arun(turns))
    else:
        loop.run(turns)
    assert not [e for e in ctx.trace.of("wrap") if e.data["action"] == "rebuilt"]
    return ctx.history


@pytest.mark.parametrize("fmt", list(Format))
def test_streamed_and_plain_calls_give_the_same_managed_history(fmt: Format) -> None:
    expected = history_of(fmt, stream=False, run_async=False)
    assert history_of(fmt, stream=True, run_async=False) == expected
    assert history_of(fmt, stream=False, run_async=True) == expected
    assert history_of(fmt, stream=True, run_async=True) == expected


def test_an_unfinished_stream_records_nothing() -> None:
    fake = FakeAnthropic(policy=ScriptedPolicy([Reply(text="A long answer.")]))
    ctx = context_for(ANTHROPIC)
    client: Any = wrap(fake, ctx)
    stream = client.messages.create(
        model=MODEL, max_tokens=64, messages=[{"role": "user", "content": "Hi."}], stream=True
    )
    with stream as events:
        next(iter(events))
    assert [message.role for message in ctx.history] == ["user"]
    assert ctx.trace.of("wrap")[-1].data["action"] == "stream unfinished"


def test_chat_streams_ask_for_usage() -> None:
    fake = FakeOpenAI(policy=ScriptedPolicy([Reply(text="Hi.")]))
    ctx = context_for(CHAT)
    client: Any = wrap(fake, ctx)
    stream = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "Hi."}], stream=True
    )
    list(stream)
    assert ctx.last_usage is not None and ctx.last_usage.input_tokens > 0


# History reconciliation


@pytest.mark.parametrize("fmt", list(Format))
def test_a_reply_appended_in_another_shape_is_recognized(fmt: Format) -> None:
    fake = fake_for(fmt, ScriptedPolicy([Reply(text="First."), Reply(text="Second.")]))
    ctx = context_for(fmt)
    loop = Loop(fmt, wrap(fake, ctx))
    loop.user("One?")
    loop.call()
    # The caller keeps only the text, in the simplest shape.
    if fmt is RESPONSES:
        loop.history.append({"role": "assistant", "content": "First."})
    else:
        loop.history.append({"role": "assistant", "content": "First."})
    loop.user("Two?")
    loop.call()
    assert not [e for e in ctx.trace.of("wrap") if e.data["action"] == "rebuilt"]
    assert [message.text for message in ctx.history] == ["One?", "First.", "Two?", "Second."]


@pytest.mark.parametrize("fmt", list(Format))
def test_a_rewritten_history_is_rebuilt_with_a_warning(
    fmt: Format, caplog: pytest.LogCaptureFixture
) -> None:
    fake = fake_for(fmt, ScriptedPolicy([Reply(text="First."), Reply(text="Second.")]))
    trace = Trace()
    ctx = context_for(fmt, trace=trace)
    loop = Loop(fmt, wrap(fake, ctx))
    loop.user("One?")
    loop.take(loop.call())
    start = 1 if fmt is CHAT else 0
    loop.history[start] = {"role": "user", "content": "One, rephrased?"}
    loop.user("Two?")
    with caplog.at_level(logging.WARNING, logger="artiik"):
        loop.call()
    assert "rebuilding the context" in caplog.text
    assert [e.data["action"] for e in trace.of("wrap")].count("rebuilt") == 1
    assert ctx.history[0].text == "One, rephrased?"
    assert check_tool_pairs(fake.calls) == []


# Fuzz: edits, reorders and truncations never produce an invalid request


def mutate(rng: random.Random, history: list[Any], fmt: Format) -> None:
    start = 1 if fmt is CHAT else 0
    users = [
        index
        for index in range(start, len(history))
        if isinstance(history[index], dict)
        and history[index].get("role") == "user"
        and isinstance(history[index].get("content"), str)
    ]
    choice = rng.randrange(5)
    if choice == 0 and users:
        index = rng.choice(users)
        history[index] = {"role": "user", "content": f"Edited {rng.random():.3f}"}
    elif choice == 1 and len(users) >= 2:
        first, second = rng.sample(users, 2)
        history[first], history[second] = history[second], history[first]
    elif choice == 2 and len(history) > start + 1:
        del history[rng.randrange(start, len(history)) :]
    elif choice == 3 and len(history) > start + 1:
        del history[rng.randrange(start, len(history))]
    # choice 4: leave the history alone


@pytest.mark.parametrize("fmt", list(Format))
@pytest.mark.parametrize("seed", range(8))
def test_fuzzed_histories_never_produce_an_invalid_request(fmt: Format, seed: int) -> None:
    rng = random.Random(seed)
    fake = fake_for(fmt)
    ctx = context_for(fmt, budget=20_000)
    loop = Loop(fmt, wrap(fake, ctx))
    refused = 0
    for step in range(25):
        if rng.random() < 0.3:
            mutate(rng, loop.history, fmt)
        if not loop.history or rng.random() < 0.4:
            loop.user(f"Step {step}.")
        try:
            response = loop.call()
        except ValidationError:
            refused += 1  # the caller's own history is invalid: nothing was sent
            loop.user(f"Recover {step}.")
            continue
        except FakeAPIError as error:  # pragma: no cover - the failure this test looks for
            pytest.fail(f"step {step}: the wrapper sent an invalid request: {error}")
        loop.take(response)
    assert all(call.error is None for call in fake.calls)
    assert check_tool_pairs(fake.calls) == []
    assert len(fake.calls) + refused >= 25


# artiik's own tools


def test_memory_tool_calls_are_answered_without_the_caller() -> None:
    store = MemoryStore()
    policy = ScriptedPolicy(
        [
            Reply(
                tool_calls=(
                    ToolCall(
                        name="memory",
                        arguments={
                            "command": "create",
                            "path": "/memories/prefs.md",
                            "file_text": "Likes tables.",
                        },
                    ),
                )
            ),
            Reply(text="Noted."),
            Reply(text="Sure."),
        ]
    )
    fake = FakeAnthropic(policy=policy)
    memory = Memory(store)
    ctx = context_for(ANTHROPIC, memory=memory)
    loop = Loop(ANTHROPIC, wrap(fake, ctx))
    loop.run(["Remember that I like tables.", "Thanks."])
    assert memory.get("prefs.md") is not None
    assert len(fake.calls) == 3
    caller_texts = [m["content"] for m in loop.history if m["role"] == "assistant"]
    assert [[block["text"] for block in content] for content in caller_texts] == [
        ["Noted."],
        ["Sure."],
    ]
    assert not [e for e in ctx.trace.of("wrap") if e.data["action"] == "rebuilt"]
    assert_holds(check_all(fake.calls))


def test_artiik_tools_called_with_the_callers_get_artiiks_answers() -> None:
    policy = ScriptedPolicy(
        [
            Reply(
                tool_calls=(
                    ToolCall(name="read_log", arguments={"path": "a.log"}),
                    ToolCall(name="memory", arguments={"command": "view", "path": "/memories"}),
                )
            ),
            Reply(text="Done."),
        ]
    )
    fake = FakeAnthropic(policy=policy)
    ctx = context_for(ANTHROPIC, memory=Memory(MemoryStore()))
    loop = Loop(ANTHROPIC, wrap(fake, ctx))
    loop.run(["Check a.log."])
    second = cast(list[JSONObject], fake.requests[1]["messages"])
    results = cast(list[JSONObject], second[-1]["content"])
    by_tool = {str(block["content"])[:10]: block for block in results}
    assert any(text.startswith("Here're") for text in by_tool)  # the memory tool's own answer
    assert any(text.startswith("read_log") for text in by_tool)


# Guard rails


def test_wrap_needs_a_fresh_context() -> None:
    ctx = context_for(ANTHROPIC)
    ctx.add({"role": "user", "content": "Hi."})
    with pytest.raises(ValueError, match="no history yet"):
        wrap(FakeAnthropic(), ctx)


def test_the_endpoint_must_match_the_context() -> None:
    client = wrap(FakeOpenAI(), context_for(RESPONSES))
    with pytest.raises(TypeError, match="speaks openai-chat"):
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "Hi"}])


def test_stream_helpers_and_server_state_are_refused() -> None:
    anthropic: Any = wrap(FakeAnthropic(), context_for(ANTHROPIC))
    with pytest.raises(TypeError, match=r"use messages.create\(stream=True\)"):
        anthropic.messages.stream(model=MODEL, messages=[])
    responses = wrap(FakeOpenAI(), context_for(RESPONSES))
    with pytest.raises(TypeError, match="drop previous_response_id"):
        responses.responses.create(model=MODEL, input="Hi", previous_response_id="resp_1")


def test_everything_else_passes_through() -> None:
    fake = FakeAnthropic(policy=ScriptedPolicy([Reply(text="Hi.")]))
    client: Any = wrap(fake, context_for(ANTHROPIC))
    client.messages.create(model=MODEL, max_tokens=8, messages=[{"role": "user", "content": "Hi"}])
    assert client.calls is fake.calls
    assert (
        client.messages.count_tokens(
            model=MODEL, messages=[{"role": "user", "content": "Hi"}]
        ).input_tokens
        > 0
    )


def test_a_responses_string_input_is_a_user_message() -> None:
    fake = FakeOpenAI(policy=ScriptedPolicy([Reply(text="Hello.")]))
    ctx = context_for(RESPONSES)
    wrap(fake, ctx).responses.create(model=MODEL, input="Hi there")
    assert [message.text for message in ctx.history] == ["Hi there", "Hello."]
