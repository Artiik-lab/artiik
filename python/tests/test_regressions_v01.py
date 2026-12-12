"""Named regression tests for the defects found in artiik 0.1.

Each test states a 0.1 defect and the behavior that must hold instead. They're
skipped until the feature they cover lands, and the skip reason names the issue
that brings it. The 0.1 code is at the ``v0.1.1`` tag.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from artiik import Context, FileStore, Memory, MemoryStore, Message, Trace
from artiik.testing import Recall, assert_holds, check_scopes

COMPACTION = "needs compaction (#19)"


def _now() -> datetime:
    return datetime(2026, 12, 1, tzinfo=UTC)


def _recalls(trace: Trace) -> list[Recall]:
    found: list[Recall] = []
    for number, event in enumerate(trace.of("memory")):
        scope, returned = event.data.get("scope"), event.data.get("returned")
        if event.data.get("action") != "recall":
            continue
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


def pending() -> None:
    pytest.fail("write this regression test together with the feature it covers")


@pytest.mark.skip(reason=COMPACTION)
def test_v01_the_summary_path_runs() -> None:
    """0.1 evicted old turns to stay under the short-term capacity before it
    checked whether that capacity was exceeded, so it never summarized and
    dropped old turns silently (``ContextManager.observe``).

    A session that outgrows its budget must compact, and every turn that
    leaves the context must be covered by a summary.
    """
    pending()


def test_v01_no_duplicate_hits_when_k_exceeds_the_memory_count() -> None:
    """0.1 read FAISS's ``-1`` padding as a list index when ``k`` was larger
    than the number of memories, so the last memory came back several times
    (``LongTermMemory.search``).

    A lookup returns each memory at most once, and at most as many hits as
    there are visible memories.
    """
    memory = Memory(MemoryStore(), now=_now)
    for index in range(3):
        memory.save(f"Deploy note {index}.", name=f"deploy-{index}.md")
    names = [hit.memory.name for hit in memory.recall("deploy note", k=10)]
    assert sorted(names) == ["deploy-0.md", "deploy-1.md", "deploy-2.md"]


def test_v01_deleting_after_a_load_keeps_the_other_memories(tmp_path: Path) -> None:
    """0.1 loaded entries with zero vectors as placeholders, and a delete
    rebuilt the index from them, so every memory became unreachable
    (``LongTermMemory.load`` then ``delete_memory``).

    After a save, a load and a delete, every other memory is still found by
    the lookups that found it before.
    """
    memory = Memory(FileStore(tmp_path), now=_now)
    memory.save("Billing deploys on Fridays.", name="billing.md")
    memory.save("Staging runs on port 8443.", name="staging.md")
    memory.save("Old note about billing.", name="old.md")
    loaded = Memory(FileStore(tmp_path), now=_now)
    assert loaded.delete("old.md")
    assert [hit.memory.name for hit in loaded.recall("Fridays")] == ["billing.md"]
    assert [hit.memory.name for hit in loaded.recall("staging port")] == ["staging.md"]


def test_v01_scope_filtering_happens_before_ranking() -> None:
    """0.1 took the top ``k`` hits across all scopes and filtered them by
    scope afterwards, so a scope whose memories ranked lower got nothing
    (``ContextManager.build_context``).

    A lookup ranks only the memories visible in its scope: with many better
    matches in other scopes, it still returns the scope's own memories.
    """
    store = MemoryStore()
    for index in range(20):
        Memory(store, scope={"user": "bob"}, now=_now).save(
            "deploy deploy deploy checklist", name=f"bob-{index}.md", importance=1.0
        )
    Memory(store, scope={"user": "ana"}, now=_now).save(
        "A long note that mentions deploy once among many other words.",
        name="ana.md",
        importance=0.0,
    )
    hits = Memory(store, scope={"user": "ana"}, now=_now).recall("deploy checklist", k=3)
    assert [hit.memory.name for hit in hits] == ["ana.md"]


def test_v01_every_lookup_path_applies_the_scope() -> None:
    """0.1 applied scopes in ``build_context`` but not in ``query_memory``,
    which returned memories from every session and task.

    Every way to read memories (automatic recall, direct queries, the memory
    tool) passes :func:`artiik.testing.check_scopes`.
    """
    store = MemoryStore()
    for user in ("ana", "bob"):
        for session in ("s1", "s2"):
            Memory(store, scope={"user": user, "session": session}, now=_now).save(
                f"{user} {session} deploy note", name="note.md"
            )
        Memory(store, scope={"user": user}, now=_now).save(f"{user} deploy prefs", name="p.md")
    trace = Trace()
    scope = {"user": "ana", "session": "s1"}
    memory = Memory(store, scope=scope, trace=trace, now=_now)

    memory.recall("deploy", k=10)  # a direct query
    ctx = Context("anthropic-messages", model="fake-model", memory=memory)
    ctx.add(Message.from_text("user", "How do I deploy?"))
    ctx.prepare()  # automatic recall
    assert_holds(check_scopes(_recalls(trace)))
    assert len(_recalls(trace)) == 2

    listed = [(record.scope, record.name) for record in memory.list()]
    assert listed == [({"user": "ana"}, "p.md"), (scope, "note.md")]
    assert_holds(check_scopes([Recall(call=0, scope=scope, returned=[s for s, _ in listed])]))
    text, error = memory.run({"command": "view", "path": "/memories"})  # the memory tool
    assert not error and "note.md" in text and "p.md" not in text
    assert memory.get("note.md", scope={"user": "bob", "session": "s1"}) is None
