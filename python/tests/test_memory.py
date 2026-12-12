"""File memory: scopes filtered before every read, BM25 recall and the memory tool."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from artiik import Context, FileStore, Format, Memory, MemoryStore, Message, ToolUse, Trace
from artiik.clearing import answer
from artiik.formats._json import expect_list, expect_object
from artiik.memory import ANTHROPIC_TOOL, MEMORY_TOOL, visible
from artiik.messages import JSONObject, JSONValue
from artiik.store import ListingStore
from artiik.testing import (
    FakeAnthropic,
    FakeOpenAI,
    Recall,
    Reply,
    ScriptedPolicy,
    ToolCall,
    ToolLoopPolicy,
    assert_holds,
    check_all,
    check_scopes,
    default_request,
    run_context,
)
from artiik.testing.driver import Create

START = datetime(2026, 12, 1, tzinfo=UTC)


class Clock:
    """A clock the tests move by hand."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, days: float) -> None:
        self.now += timedelta(days=days)


def make_store(kind: str, tmp_path: Path) -> ListingStore:
    return MemoryStore() if kind == "memory" else FileStore(tmp_path / "store")


STORES = pytest.mark.parametrize("kind", ["memory", "file"])


def recalls_of(trace: Trace) -> list[Recall]:
    """The recalls a trace saw, for the Tier 0 scope check."""
    found: list[Recall] = []
    for number, event in enumerate(trace.of("memory")):
        if event.data.get("action") != "recall":
            continue
        scope = event.data["scope"]
        returned = event.data["returned"]
        assert isinstance(scope, dict) and isinstance(returned, list)
        found.append(
            Recall(
                call=number,
                scope={key: str(value) for key, value in scope.items()},
                returned=[
                    {key: str(value) for key, value in item.items()}
                    for item in returned
                    if isinstance(item, dict)
                ],
            )
        )
    return found


# The store lists and deletes


@STORES
def test_a_store_lists_and_deletes_files(kind: str, tmp_path: Path) -> None:
    store = make_store(kind, tmp_path)
    for path in ("memories/0/a.md", "memories/0/dir/b.md", "offload/x.json"):
        store.write(path, b"data")
    assert store.list() == ["memories/0/a.md", "memories/0/dir/b.md", "offload/x.json"]
    assert store.list("memories") == ["memories/0/a.md", "memories/0/dir/b.md"]
    assert store.list("memories/0/dir") == ["memories/0/dir/b.md"]
    assert store.list("missing") == []
    assert store.list("memories/0/a.m") == []
    assert store.delete("memories/0/a.md") is True
    assert store.delete("memories/0/a.md") is False
    assert store.read("memories/0/a.md") is None
    with pytest.raises(ValueError, match="invalid store path"):
        store.list("../outside")


def test_a_file_store_lists_no_hidden_files(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.write("memories/a.md", b"x")
    (tmp_path / "memories" / ".a.md.123.tmp").write_bytes(b"half")
    assert store.list() == ["memories/a.md"]


# Saving, reloading, deleting and recalling


@STORES
def test_save_reload_delete_recall(kind: str, tmp_path: Path) -> None:
    store = make_store(kind, tmp_path)
    clock = Clock()
    memory = Memory(store, scope={"user": "ana"}, now=clock)
    memory.save("Ana prefers short answers in French.", name="prefs.md", importance=0.9)
    memory.save("The billing service deploys on Fridays.", name="billing.md")
    memory.save("Staging runs on port 8443.", name="ops/staging.md")

    reloaded = Memory(store, scope={"user": "ana"}, now=clock)
    record = reloaded.get("prefs.md")
    assert record is not None
    assert record.text == "Ana prefers short answers in French."
    assert record.importance == 0.9
    assert record.scope == {"user": "ana"}
    assert record.created == START
    assert [hit.memory.name for hit in reloaded.recall("billing deploys")] == ["billing.md"]

    assert reloaded.delete("billing.md") is True
    assert reloaded.delete("billing.md") is False
    assert reloaded.recall("billing deploys") == []
    assert [record.name for record in reloaded.list()] == ["ops/staging.md", "prefs.md"]
    assert [hit.memory.name for hit in reloaded.recall("which port does staging use")] == [
        "ops/staging.md"
    ]


def test_saving_again_keeps_the_creation_time() -> None:
    clock = Clock()
    memory = Memory(MemoryStore(), now=clock)
    memory.save("First version.", name="note.md")
    clock.advance(2)
    record = memory.save("Second version.", name="note.md")
    assert (record.created, record.updated) == (START, START + timedelta(days=2))
    loaded = memory.get("note.md")
    assert loaded == record


def test_a_memory_gets_a_name_when_it_has_none() -> None:
    memory = Memory(MemoryStore(), now=Clock())
    record = memory.save("Something worth keeping.")
    assert record.name.startswith("memory-") and record.name.endswith(".md")
    assert memory.get(record.name) == record


@pytest.mark.parametrize("k", [1, 3, 10, 100])
def test_recall_returns_at_most_n_without_duplicates(k: int) -> None:
    memory = Memory(MemoryStore(), now=Clock())
    for index in range(3):
        memory.save(f"Deploy note {index}: deploy with care.", name=f"deploy-{index}.md")
    memory.save("Nothing related at all.", name="other.md")
    hits = memory.recall("deploy", k=k)
    names = [hit.memory.name for hit in hits]
    assert len(names) == min(k, 3)
    assert len(set(names)) == len(names)
    assert memory.recall("deploy", k=0) == []
    assert memory.recall("", k=5) == []


def test_importance_and_recency_weigh_the_ranking() -> None:
    clock = Clock()
    memory = Memory(MemoryStore(), now=clock, half_life_days=10)
    memory.save("The deploy key rotates monthly.", name="old.md", importance=0.5)
    clock.advance(60)
    memory.save("The deploy key rotates weekly.", name="new.md", importance=0.5)
    assert [hit.memory.name for hit in memory.recall("deploy key")] == ["new.md", "old.md"]

    memory.save("The deploy key rotates monthly.", name="old.md", importance=1.0)
    memory.save("The deploy key rotates weekly.", name="new.md", importance=0.0)
    assert [hit.memory.name for hit in memory.recall("deploy key")] == ["old.md", "new.md"]


def test_a_file_without_front_matter_is_all_text() -> None:
    store = MemoryStore()
    store.write("memories/1/user/ana/hand-written.md", b"Written by hand.\n")
    memory = Memory(store, scope={"user": "ana"}, now=Clock())
    record = memory.get("hand-written.md")
    assert record is not None
    assert (record.text, record.importance, record.source) == (
        "Written by hand.\n",
        0.5,
        "operator",
    )


def test_the_front_matter_is_readable_markdown() -> None:
    store = MemoryStore()
    Memory(store, scope={"user": "ana"}, now=Clock()).save(
        "Ana prefers short answers.", name="prefs.md", source="user"
    )
    data = store.read("memories/1/user/ana/prefs.md")
    assert data is not None
    assert data.decode() == (
        "---\n"
        'scope: {"user": "ana"}\n'
        "created: 2026-12-01T00:00:00+00:00\n"
        "updated: 2026-12-01T00:00:00+00:00\n"
        "importance: 0.5\n"
        'source: "user"\n'
        "---\n"
        "Ana prefers short answers."
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"scope": {"user": "a/b"}}, "invalid scope"),
        ({"scope": {"user": ".."}}, "invalid scope"),
        ({"scope": {"user": "ana"}, "tool_scope": {"user": "bob"}}, "isn't visible"),
        ({"half_life_days": 0}, "half_life_days"),
        ({"max_file_chars": 0}, "max_file_chars"),
    ],
)
def test_bad_options_say_what_to_fix(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Memory(MemoryStore(), **options)  # pyright: ignore[reportArgumentType]


def test_saving_is_checked() -> None:
    memory = Memory(MemoryStore(), scope={"user": "ana"}, max_file_chars=10, now=Clock())
    with pytest.raises(ValueError, match="isn't visible"):
        memory.save("Hi.", scope={"user": "bob"})
    with pytest.raises(ValueError, match="importance"):
        memory.save("Hi.", importance=2)
    with pytest.raises(ValueError, match="at most 10"):
        memory.save("Far too long for this memory.")
    with pytest.raises(ValueError, match="invalid memory name"):
        memory.save("Hi.", name="../escape.md")
    with pytest.raises(ValueError, match="start with a dot"):
        memory.save("Hi.", name=".hidden.md")


# Scopes (Tier 0)


def test_a_scope_sees_its_own_and_wider_memories() -> None:
    store = MemoryStore()
    clock = Clock()
    writer = Memory(store, scope={"user": "ana", "session": "s1"}, now=clock)
    writer.save("Everyone uses UTC for deploys.", name="utc.md", scope={})
    writer.save("Ana deploys from the CLI.", name="ana.md", scope={"user": "ana"})
    writer.save("Session one deploys staging.", name="s1.md")
    Memory(store, scope={"user": "bob"}, now=clock).save("Bob deploys by hand.", name="bob.md")

    session_two = Memory(store, scope={"user": "ana", "session": "s2"}, now=clock)
    assert sorted(hit.memory.name for hit in session_two.recall("deploys", k=10)) == [
        "ana.md",
        "utc.md",
    ]
    assert session_two.get("s1.md", scope={"user": "ana", "session": "s1"}) is None
    assert session_two.delete("bob.md", scope={"user": "bob"}) is False
    assert store.read("memories/1/user/bob/bob.md") is not None


def test_other_scopes_are_never_read() -> None:
    class Spy(MemoryStore):
        def __init__(self) -> None:
            super().__init__()
            self.reads: list[str] = []

        def read(self, path: str) -> bytes | None:
            self.reads.append(path)
            return super().read(path)

    store = Spy()
    Memory(store, scope={"user": "bob"}, now=Clock()).save("Bob's secret plan.", name="plan.md")
    Memory(store, scope={"user": "ana"}, now=Clock()).save("Ana's plan.", name="plan.md")
    store.reads.clear()
    ana = Memory(store, scope={"user": "ana"}, now=Clock())
    ana.recall("plan", k=10)
    ana.list()
    ana.run({"command": "view", "path": "/memories"})
    assert store.reads and all("/bob/" not in path for path in store.reads)


@pytest.mark.parametrize("seed", range(5))
def test_scopes_hold_when_stores_are_shared(seed: int) -> None:
    rng = random.Random(seed)
    store = MemoryStore()
    clock = Clock()
    trace = Trace()
    users, sessions = ["ana", "bob", "cy"], ["s1", "s2"]
    words = ["deploy", "billing", "plan", "port", "key"]

    def random_scope() -> dict[str, str]:
        scope: dict[str, str] = {}
        if rng.random() < 0.8:
            scope["user"] = rng.choice(users)
            if rng.random() < 0.5:
                scope["session"] = rng.choice(sessions)
        return scope

    for index in range(60):
        scope = random_scope()
        Memory(store, scope=scope, now=clock).save(
            " ".join(rng.choices(words, k=4)), name=f"m{index}.md"
        )
    for _ in range(40):
        reader = Memory(store, scope=random_scope(), trace=trace, now=clock)
        reader.recall(rng.choice(words), k=rng.randint(1, 80))
        for record in reader.list():
            assert visible(record.scope, reader.scope)
    recalls = recalls_of(trace)
    assert len(recalls) == 40
    assert_holds(check_scopes(recalls))


# The memory tool


def make_tool(**options: object) -> tuple[Memory, Callable[..., tuple[str, bool]]]:
    memory = Memory(MemoryStore(), scope={"user": "ana"}, now=Clock(), **options)  # pyright: ignore[reportArgumentType]

    def run(command: str, **arguments: JSONValue) -> tuple[str, bool]:
        return memory.run({"command": command, **arguments})

    return memory, run


def test_viewing_an_empty_memory_is_not_an_error() -> None:
    _, run = make_tool()
    assert run("view", path="/memories") == (
        "Here're the files and directories up to 2 levels deep in /memories, "
        "excluding hidden items and node_modules:\n0\t/memories",
        False,
    )


def test_the_tool_creates_views_and_edits_files() -> None:
    memory, run = make_tool()
    assert run("create", path="/memories/notes.md", file_text="one\ntwo\nthree") == (
        "File created successfully at: /memories/notes.md",
        False,
    )
    run("create", path="/memories/projects/x/plan.md", file_text="x" * 2048)
    text, error = run("view", path="/memories")
    assert not error
    assert text.split("\n")[1:] == [
        "2.0K\t/memories",
        "13\t/memories/notes.md",
        "2.0K\t/memories/projects",
        "2.0K\t/memories/projects/x",
    ]
    assert run("view", path="/memories/notes.md") == (
        "Here's the content of /memories/notes.md with line numbers:\n"
        "     1\tone\n     2\ttwo\n     3\tthree",
        False,
    )
    assert run("view", path="/memories/notes.md", view_range=[2, -1])[0].endswith(
        "     2\ttwo\n     3\tthree"
    )
    assert run("view", path="/memories/notes.md", view_range=[3, 9])[1] is True

    text, error = run("str_replace", path="/memories/notes.md", old_str="two", new_str="2")
    assert not error and text.startswith("The memory file has been edited.\n")
    assert "     2\t2" in text
    assert run("str_replace", path="/memories/notes.md", old_str="zzz", new_str="")[0] == (
        "No replacement was performed, old_str `zzz` did not appear verbatim in /memories/notes.md."
    )
    run("create", path="/memories/dupes.md", file_text="a\nb a\n")
    assert run("str_replace", path="/memories/dupes.md", old_str="a", new_str="c")[0] == (
        "No replacement was performed. Multiple occurrences of old_str `a` in lines: 1, 2. "
        "Please ensure it is unique"
    )
    assert run("insert", path="/memories/notes.md", insert_line=0, insert_text="zero") == (
        "The file /memories/notes.md has been edited.",
        False,
    )
    assert run("insert", path="/memories/notes.md", insert_line=9, insert_text="x")[0] == (
        "Error: Invalid `insert_line` parameter: 9. It should be within the range of lines "
        "of the file: [0, 4]"
    )
    record = memory.get("notes.md")
    assert record is not None
    assert (record.text, record.source) == ("zero\none\n2\nthree", "tool")


def test_the_tool_renames_and_deletes() -> None:
    memory, run = make_tool()
    run("create", path="/memories/a/one.md", file_text="1")
    run("create", path="/memories/a/sub/two.md", file_text="2")
    run("create", path="/memories/b.md", file_text="b")
    assert run("rename", old_path="/memories/a", new_path="/memories/c") == (
        "Successfully renamed /memories/a to /memories/c",
        False,
    )
    assert [record.name for record in memory.list()] == ["b.md", "c/one.md", "c/sub/two.md"]
    assert run("rename", old_path="/memories/b.md", new_path="/memories/c/one.md")[0] == (
        "Error: The destination /memories/c/one.md already exists"
    )
    assert run("rename", old_path="/memories/nope.md", new_path="/memories/x.md")[0] == (
        "Error: The path /memories/nope.md does not exist"
    )
    assert run("rename", old_path="/memories/c", new_path="/memories/c/d")[1] is True
    assert run("delete", path="/memories/c") == ("Successfully deleted /memories/c", False)
    assert run("delete", path="/memories/b.md") == ("Successfully deleted /memories/b.md", False)
    assert (
        run("delete", path="/memories/b.md")[0] == "Error: The path /memories/b.md does not exist"
    )
    assert run("delete", path="/memories")[1] is True
    assert memory.list() == []


@pytest.mark.parametrize(
    "path",
    [
        "/memories/../escape.md",
        "/memories/a/../../escape.md",
        "/memories/%2e%2e/escape.md",
        "/memories/..%2fescape.md",
        "/memories\\..\\escape.md",
        "/memories/a\\..\\..\\escape.md",
        "/etc/passwd",
        "/memoriesx/escape.md",
        "memories/escape.md",
        "/memories/.hidden",
        "/memories/./escape.md",
        "/memories/a//b.md",
    ],
)
def test_path_traversal_is_blocked(path: str, tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    memory = Memory(store, scope={"user": "ana"}, now=Clock())
    commands: list[JSONObject] = [
        {"command": "create", "path": path, "file_text": "pwned"},
        {"command": "view", "path": path},
        {"command": "delete", "path": path},
        {"command": "rename", "old_path": "/memories/x.md", "new_path": path},
    ]
    for command in commands:
        _, error = memory.run(command)
        assert error, command
    assert store.list() == []
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) in ([], ["store"])


def test_links_out_of_the_store_are_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret")
    store = FileStore(tmp_path / "store")
    memory = Memory(store, scope={"user": "ana"}, now=Clock())
    memory.run({"command": "create", "path": "/memories/ok.md", "file_text": "fine"})
    scope_dir = tmp_path / "store" / "memories" / "1" / "user" / "ana"
    (scope_dir / "leak.md").symlink_to(outside / "secret.txt")
    (scope_dir / "linked").symlink_to(outside, target_is_directory=True)

    text, error = memory.run({"command": "view", "path": "/memories/leak.md"})
    assert error and "top secret" not in text
    assert memory.run({"command": "view", "path": "/memories/linked/secret.txt"})[1] is True
    created = memory.run(
        {"command": "create", "path": "/memories/linked/new.md", "file_text": "escape"}
    )
    assert created[1] is True
    listing, _ = memory.run({"command": "view", "path": "/memories"})
    assert "ok.md" in listing and "leak.md" not in listing and "secret" not in listing
    assert [record.name for record in memory.list()] == ["ok.md"]
    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]
    with pytest.raises(ValueError, match="outside the store"):
        store.read("memories/1/user/ana/leak.md")


def test_the_tool_scope_is_its_own_directory() -> None:
    store = MemoryStore()
    clock = Clock()
    Memory(store, scope={"user": "bob"}, now=clock).run(
        {"command": "create", "path": "/memories/bob.md", "file_text": "Bob's."}
    )
    ana = Memory(
        store, scope={"user": "ana", "session": "s1"}, tool_scope={"user": "ana"}, now=clock
    )
    ana.run({"command": "create", "path": "/memories/ana.md", "file_text": "Ana's."})
    assert store.list() == ["memories/1/user/ana/ana.md", "memories/1/user/bob/bob.md"]
    text, _ = ana.run({"command": "view", "path": "/memories"})
    assert "ana.md" in text and "bob.md" not in text
    assert ana.run({"command": "view", "path": "/memories/bob.md"})[1] is True


def test_the_tool_caps_file_size() -> None:
    _, run = make_tool(max_file_chars=10)
    assert run("create", path="/memories/a.md", file_text="x" * 11)[0].startswith(
        "Error: A memory file holds at most 10 characters"
    )
    run("create", path="/memories/a.md", file_text="x" * 10)
    assert run("insert", path="/memories/a.md", insert_line=1, insert_text="y")[1] is True


@pytest.mark.parametrize(
    "command",
    [
        "not an object",
        {"command": "explode", "path": "/memories"},
        {"command": "create", "path": "/memories/a.md"},
        {"command": "view"},
        {"command": "create", "path": "/memories", "file_text": "x"},
    ],
)
def test_bad_commands_get_errors_the_model_can_read(command: JSONValue) -> None:
    memory, _ = make_tool()
    text, error = memory.run(command)
    assert error and text


# Tool definitions and results


def test_the_tool_definitions() -> None:
    memory = Memory(MemoryStore())
    assert memory.tool("anthropic-messages") == ANTHROPIC_TOOL
    custom = memory.tool(Format.ANTHROPIC_MESSAGES, native=False)
    assert custom["name"] == MEMORY_TOOL and "input_schema" in custom
    responses = memory.tool("openai-responses")
    assert (responses["type"], responses["name"]) == ("function", MEMORY_TOOL)
    chat = memory.tool("openai-chat")
    function = chat["function"]
    assert isinstance(function, dict) and function["name"] == MEMORY_TOOL


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        (
            Format.ANTHROPIC_MESSAGES,
            {
                "type": "tool_result",
                "tool_use_id": "c1",
                "content": "Error: The path /memories/a.md does not exist",
                "is_error": True,
            },
        ),
        (
            Format.OPENAI_RESPONSES,
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": "Error: The path /memories/a.md does not exist",
            },
        ),
        (
            Format.OPENAI_CHAT,
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "Error: The path /memories/a.md does not exist",
            },
        ),
    ],
)
def test_tool_results_come_in_the_provider_format(fmt: Format, expected: JSONObject) -> None:
    trace = Trace()
    memory = Memory(MemoryStore(), trace=trace)
    call = ToolUse(id="c1", name="memory", input={"command": "delete", "path": "/memories/a.md"})
    assert memory.is_tool_call(call, Format.ANTHROPIC_MESSAGES)
    assert not memory.is_tool_call(call, fmt) or fmt is Format.ANTHROPIC_MESSAGES
    assert memory.tool_result(fmt, call) == expected
    assert [event.data for event in trace.of("memory")] == [
        {"action": "tool", "command": "delete", "error": True}
    ]


# Memory in a context


def context_for(fmt: Format, memory: Memory, **options: Any) -> Context:
    base = default_request(fmt)
    params = {key: value for key, value in base.items() if key not in ("model", "tools")}
    tools = cast(list[JSONValue], base["tools"])
    return Context(fmt, model="fake-model", tools=tools, params=params, memory=memory, **options)


def fake_for(fmt: Format, policy: Any) -> Create:
    if fmt is Format.ANTHROPIC_MESSAGES:
        return FakeAnthropic(policy=policy).messages.create
    openai = FakeOpenAI(policy=policy)
    if fmt is Format.OPENAI_RESPONSES:
        return openai.responses.create
    return openai.chat.completions.create


def sent_texts(fmt: Format, request: Mapping[str, Any]) -> list[str]:
    entries = request["input"] if fmt is Format.OPENAI_RESPONSES else request["messages"]
    texts: list[str] = []
    for entry in expect_list(entries, "entries"):
        item = expect_object(entry, "entry")
        content = item.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            parts = [part for part in content if isinstance(part, dict)]
            texts.append("".join(str(part.get("text", "")) for part in parts))
    return texts


def tool_names(fmt: Format, request: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for tool in expect_list(request["tools"], "tools"):
        item = expect_object(tool, "tool")
        function = item.get("function")
        name = function.get("name") if isinstance(function, dict) else item.get("name")
        names.append(str(name))
    return names


def seeded_memory(trace: Trace | None = None) -> Memory:
    store = MemoryStore()
    clock = Clock()
    Memory(store, scope={"user": "ana"}, now=clock).save(
        "Billing deploys only on Fridays.", name="billing.md"
    )
    Memory(store, scope={"user": "bob"}, now=clock).save("Bob's billing secret.", name="secret.md")
    Memory(store, scope={"user": "ana"}, now=clock).save("Ana answers in French.", name="lang.md")
    return Memory(store, scope={"user": "ana", "session": "s1"}, trace=trace, now=clock)


@pytest.mark.parametrize("fmt", list(Format))
def test_recalled_memories_go_after_the_user_message_once(fmt: Format) -> None:
    memory = seeded_memory()
    ctx = context_for(fmt, memory)
    ctx.add(Message.from_text("user", "When can billing deploy?"))
    first = ctx.prepare()
    texts = sent_texts(fmt, first)
    assert texts[-2] == "When can billing deploy?"
    assert "billing.md: Billing deploys only on Fridays." in texts[-1]
    assert "secret" not in "\n".join(texts)
    assert ctx.prepare() == first  # a retry sends the same memories

    policy = ScriptedPolicy(
        [Reply(tool_calls=(ToolCall(name="read_log", arguments={"path": "a.log"}),))]
    )
    ctx.record(fake_for(fmt, policy)(**first))
    ctx.add(*_tool_answers(ctx))
    second = ctx.prepare()
    assert sum("Billing deploys" in text for text in sent_texts(fmt, second)) == 1

    ctx.record(fake_for(fmt, ScriptedPolicy([Reply(text="Fridays.")]))(**second))
    ctx.add(Message.from_text("user", "And does billing deploy in French?"))
    third = sent_texts(fmt, ctx.prepare())
    assert "lang.md: Ana answers in French." in third[-1]
    assert sum("Billing deploys" in text for text in third) == 1  # not sent again


@pytest.mark.parametrize("fmt", list(Format))
def test_memory_sessions_keep_every_invariant(fmt: Format) -> None:
    trace = Trace()
    memory = seeded_memory(trace)
    if fmt is Format.ANTHROPIC_MESSAGES:
        fake = FakeAnthropic(policy=ToolLoopPolicy(calls_per_step=2))
        create: Create = fake.messages.create
    else:
        fake = FakeOpenAI(policy=ToolLoopPolicy(calls_per_step=2))
        create = (
            fake.responses.create
            if fmt is Format.OPENAI_RESPONSES
            else fake.chat.completions.create
        )
    ctx = context_for(fmt, memory, budget=100_000)
    run_context(ctx, create, [f"Turn {n}: check billing deploys." for n in range(4)])
    recalls = recalls_of(trace)
    assert recalls and all(event.request >= 0 for event in trace.of("memory"))
    assert_holds(check_all(fake.calls, budget=100_000, recalls=recalls))


@pytest.mark.parametrize("fmt", list(Format))
def test_the_memory_tool_joins_the_tools(fmt: Format) -> None:
    ctx = context_for(fmt, Memory(MemoryStore()))
    ctx.add(Message.from_text("user", "Hi."))
    names = tool_names(fmt, ctx.prepare())
    assert names[-1] == ("memory" if fmt is Format.ANTHROPIC_MESSAGES else MEMORY_TOOL)
    plain = context_for(fmt, Memory(MemoryStore()), memory_tool=False)
    plain.add(Message.from_text("user", "Hi."))
    assert "memory" not in tool_names(fmt, plain.prepare())


def test_the_model_keeps_memories_through_the_tool() -> None:
    store = MemoryStore()
    memory = Memory(store, scope={"user": "ana"}, now=Clock())
    ctx = context_for(Format.ANTHROPIC_MESSAGES, memory)
    policy = ScriptedPolicy(
        [
            Reply(
                tool_calls=(
                    ToolCall(
                        name="memory",
                        arguments={
                            "command": "create",
                            "path": "/memories/prefs.md",
                            "file_text": "Ana likes tables.",
                        },
                    ),
                )
            ),
            Reply(text="Noted."),
        ]
    )
    run_context(ctx, FakeAnthropic(policy=policy).messages.create, ["Remember I like tables."])
    record = memory.get("prefs.md")
    assert record is not None and record.text == "Ana likes tables."
    later = context_for(Format.ANTHROPIC_MESSAGES, Memory(store, scope={"user": "ana"}))
    later.add(Message.from_text("user", "Show it as tables?"))
    assert (
        "prefs.md: Ana likes tables." in sent_texts(Format.ANTHROPIC_MESSAGES, later.prepare())[-1]
    )


@pytest.mark.parametrize("fmt", [Format.OPENAI_RESPONSES, Format.OPENAI_CHAT])
def test_a_caller_tool_named_memory_stays_the_callers_on_openai(fmt: Format) -> None:
    caller_tool: JSONObject = (
        {"type": "function", "name": "memory", "parameters": {"type": "object"}}
        if fmt is Format.OPENAI_RESPONSES
        else {"type": "function", "function": {"name": "memory", "parameters": {"type": "object"}}}
    )
    ctx = Context(fmt, model="fake-model", tools=[caller_tool], memory=Memory(MemoryStore()))
    ctx.add(Message.from_text("user", "Hi."))
    assert tool_names(fmt, ctx.prepare()) == ["memory", MEMORY_TOOL]
    assert not ctx.is_memory_call(ToolUse(id="c", name="memory", input={}))
    assert ctx.is_memory_call(ToolUse(id="c", name=MEMORY_TOOL, input={}))
    with pytest.raises(ValueError, match="isn't a call to this context's memory tool"):
        ctx.memory_result(ToolUse(id="c", name="memory", input={}))


def test_a_name_collision_with_the_memory_tool_is_refused() -> None:
    tool: JSONObject = {"name": "memory", "input_schema": {"type": "object"}}
    ctx = Context(
        "anthropic-messages", model="fake-model", tools=[tool], memory=Memory(MemoryStore())
    )
    ctx.add(Message.from_text("user", "Hi."))
    with pytest.raises(ValueError, match="memory_tool=False"):
        ctx.prepare()
    same = Context(
        "anthropic-messages",
        model="fake-model",
        tools=[dict(ANTHROPIC_TOOL)],
        memory=Memory(MemoryStore()),
    )
    same.add(Message.from_text("user", "Hi."))
    assert tool_names(Format.ANTHROPIC_MESSAGES, same.prepare()) == ["memory"]
    off = Context(
        "anthropic-messages",
        model="fake-model",
        tools=[tool],
        memory=Memory(MemoryStore()),
        memory_tool=False,
    )
    off.add(Message.from_text("user", "Hi."))
    off.prepare()
    assert not off.is_memory_call(ToolUse(id="c", name="memory", input={}))


def test_recall_stays_within_its_budget() -> None:
    memory = Memory(MemoryStore(), now=Clock())
    for index in range(5):
        memory.save(f"Deploy rule {index}: " + "words " * 60, name=f"rule-{index}.md")
    ctx = context_for(Format.ANTHROPIC_MESSAGES, memory, recall_k=5, recall_budget=200)
    ctx.add(Message.from_text("user", "Which deploy rule applies?"))
    recalled = sent_texts(Format.ANTHROPIC_MESSAGES, ctx.prepare())[-1]
    assert 0 < recalled.count("Deploy rule") < 5
    assert len(recalled) <= 200 * 4


def test_memory_options_are_checked() -> None:
    with pytest.raises(ValueError, match="recall_k"):
        Context("anthropic-messages", memory=Memory(MemoryStore()), recall_k=-1)
    with pytest.raises(ValueError, match="recall_budget"):
        Context("anthropic-messages", memory=Memory(MemoryStore()), recall_budget=0)
    ctx = Context("anthropic-messages")
    with pytest.raises(ValueError, match="needs a context with a memory"):
        ctx.memory_result(ToolUse(id="c", name="memory", input={}))


def _tool_answers(ctx: Context) -> list[JSONObject]:
    results = [answer(ctx.api, call.id, "ok") for call in ctx.pending_tool_calls()]
    if ctx.api is Format.ANTHROPIC_MESSAGES:
        return [{"role": "user", "content": list[JSONValue](results)}]
    return results
