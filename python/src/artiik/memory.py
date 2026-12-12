"""File memory: notes an agent keeps between sessions, recalled by scope.

A :class:`Memory` keeps each memory as a Markdown file with front matter in a
:class:`~artiik.store.ListingStore`, under ``memories/`` (``.artiik/memories``
with the default :class:`~artiik.store.FileStore`)::

    ---
    scope: {"user": "ana"}
    created: 2026-12-06T16:44:13+00:00
    updated: 2026-12-06T16:44:13+00:00
    importance: 0.5
    source: tool
    ---
    Ana prefers short answers.

**Scopes.** A scope is a mapping such as ``{"user": "ana", "session": "s1"}``;
the usual keys are ``user``, ``agent``, ``session`` and ``task``. A memory is
visible to a :class:`Memory` when every key of the memory's scope has the same
value in the memory's own scope, so a memory scoped to ``{"user": "ana"}`` is
visible in every session of Ana's, and one with an empty scope everywhere. The
scope is part of the file's path, and every read path (:meth:`Memory.recall`,
:meth:`Memory.list`, :meth:`Memory.get` and the tool) filters on it before it
reads a file, so a memory from another scope is never read, let alone ranked.

**Recall** ranks the visible memories against a query with BM25, then weighs
each score by the memory's importance and by its age, with a half-life
(:meth:`Memory.recall`).

**The memory tool.** :meth:`Memory.tool` is Anthropic's memory tool
(``memory_20250818``) for the Messages API, and an ``artiik_memory`` function
tool with the same commands for the OpenAI APIs. :meth:`Memory.tool_result`
runs a call and answers it in the provider's format. The tool sees a
``/memories`` directory: the files of one scope, ``tool_scope``.

See https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
for the commands and the answers the model expects.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from artiik.clearing import answer
from artiik.messages import Format, JSONObject, JSONValue, ToolUse
from artiik.store import FileStore, ListingStore, check_path
from artiik.trace import Trace

ROOT = "memories"
"""The store directory memories are kept under."""

TOOL_ROOT = "/memories"
"""The directory the memory tool shows the model."""

ANTHROPIC_TOOL: JSONObject = {"type": "memory_20250818", "name": "memory"}
"""Anthropic's memory tool. It needs no beta header."""

MEMORY_TOOL = "artiik_memory"
"""The name of the memory function tool, for the APIs without a native memory tool."""

HALF_LIFE_DAYS = 30.0
"""Without ``half_life_days``, a memory's recency weight halves every 30 days."""

MAX_FILE_CHARS = 100_000
"""Without ``max_file_chars``, the most characters a memory file's text may hold."""

VIEW_CHARS = 16_000
"""The most characters a ``view`` returns before it says to page with ``view_range``."""

_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_WORD = re.compile(r"\w+")
_K1 = 1.2
_B = 0.75

Scope = Mapping[str, str]
"""Where a memory belongs, such as ``{"user": "ana", "session": "s1"}``."""


@dataclass(frozen=True)
class MemoryRecord:
    """One memory: its ``name`` within its ``scope``, its text and its front matter."""

    name: str
    scope: Mapping[str, str]
    text: str
    created: datetime
    updated: datetime
    importance: float = 0.5
    source: str = "operator"


@dataclass(frozen=True)
class MemoryHit:
    """A recalled memory and its score: BM25, weighed by importance and recency."""

    memory: MemoryRecord
    score: float


@dataclass(frozen=True)
class _Entry:
    path: str
    scope: dict[str, str]
    name: str


class Memory:
    """The memories one agent can see, and the tool that lets the model keep them.

    - ``store`` holds the files: a :class:`~artiik.store.FileStore` under
      ``.artiik`` by default.
    - ``scope`` is what this memory sees: memories whose scope it contains.
    - ``tool_scope`` is the scope of the files the memory tool shows and
      writes; ``scope`` by default. It must be visible from ``scope``.
    - ``half_life_days`` is how fast recency weighs less in recall.
    - ``max_file_chars`` caps the text of one memory.
    - ``trace`` receives a ``memory`` event for every recall and tool command,
      numbered with ``request``. A :class:`~artiik.context.Context` given this
      memory sets both: its own trace when there is none, and the number of
      the request it's preparing.
    - ``now`` gives the current time, for tests.
    """

    def __init__(
        self,
        store: ListingStore | None = None,
        *,
        scope: Scope | None = None,
        tool_scope: Scope | None = None,
        half_life_days: float = HALF_LIFE_DAYS,
        max_file_chars: int = MAX_FILE_CHARS,
        trace: Trace | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.store: ListingStore = store if store is not None else FileStore()
        self.scope = _check_scope(scope or {}, "scope")
        self.tool_scope = _check_scope(
            tool_scope if tool_scope is not None else self.scope, "tool_scope"
        )
        if not visible(self.tool_scope, self.scope):
            raise ValueError(
                f"tool_scope {self.tool_scope} isn't visible from scope {self.scope}: "
                "each of its keys must have the same value in scope"
            )
        if half_life_days <= 0:
            raise ValueError(f"half_life_days must be positive, got {half_life_days}")
        if max_file_chars <= 0:
            raise ValueError(f"max_file_chars must be positive, got {max_file_chars}")
        self.half_life_days = half_life_days
        self.max_file_chars = max_file_chars
        self.trace = trace
        self._now = now if now is not None else _utc_now
        self.request = 0
        """The request number memory events carry."""

    # The library API

    def save(
        self,
        text: str,
        *,
        name: str | None = None,
        scope: Scope | None = None,
        importance: float = 0.5,
        source: str = "operator",
    ) -> MemoryRecord:
        """Keep a memory, or replace the one with the same name and scope.

        ``scope`` defaults to this memory's own scope and must be visible from
        it, so an agent can save for the user across sessions, but not for
        another user. ``name`` is a file name such as ``prefs.md``; one is made
        from the time when it's left out. ``importance`` is between 0 and 1.
        """
        target = _check_scope(scope if scope is not None else self.scope, "scope")
        if not visible(target, self.scope):
            raise ValueError(f"scope {target} isn't visible from this memory's scope {self.scope}")
        if not 0 <= importance <= 1:
            raise ValueError(f"importance must be between 0 and 1, got {importance}")
        self._check_size(text)
        now = self._now()
        if name is None:
            name = f"memory-{now.strftime('%Y%m%dT%H%M%S%f')}.md"
        _check_name(name)
        path = _path(target, name)
        previous = self._load(_Entry(path, dict(target), name))
        record = MemoryRecord(
            name=name,
            scope=dict(target),
            text=text,
            created=previous.created if previous is not None else now,
            updated=now,
            importance=importance,
            source=source,
        )
        self.store.write(path, _render(record))
        return record

    def get(self, name: str, *, scope: Scope | None = None) -> MemoryRecord | None:
        """The memory with this name and scope (this memory's own by default), if visible."""
        target = _check_scope(scope if scope is not None else self.scope, "scope")
        _check_name(name)
        if not visible(target, self.scope):
            return None
        return self._load(_Entry(_path(target, name), dict(target), name))

    def delete(self, name: str, *, scope: Scope | None = None) -> bool:
        """Delete a memory of a visible scope. Returns whether there was one."""
        target = _check_scope(scope if scope is not None else self.scope, "scope")
        _check_name(name)
        if not visible(target, self.scope):
            return False
        return self.store.delete(_path(target, name))

    def list(self) -> list[MemoryRecord]:
        """Every visible memory, by scope and name."""
        records = [self._load(entry) for entry in self._visible()]
        return [record for record in records if record is not None]

    def recall(self, query: str, k: int = 5) -> list[MemoryHit]:
        """The ``k`` visible memories that best match ``query``, best first.

        Each memory's BM25 score over its name and text is multiplied by
        ``0.5 + importance`` and by ``0.5 + 0.5 * 2 ** (-age / half_life)``,
        where ``age`` counts from its last update. Memories that share no word
        with the query aren't returned.
        """
        if k <= 0:
            return []
        records = self.list()
        terms = set(_words(query))
        documents = [_words(f"{record.name} {record.text}") for record in records]
        hits: list[MemoryHit] = []
        if terms and records:
            average = sum(len(words) for words in documents) / len(documents) or 1.0
            frequency = Counter(word for words in documents for word in set(words))
            now = self._now()
            for record, words in zip(records, documents, strict=True):
                counts = Counter(words)
                relevance = 0.0
                for term in terms:
                    if counts[term] == 0:
                        continue
                    idf = math.log(
                        1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5)
                    )
                    tf = counts[term]
                    relevance += (
                        idf * tf * (_K1 + 1) / (tf + _K1 * (1 - _B + _B * len(words) / average))
                    )
                if relevance <= 0:
                    continue
                age = max((now - record.updated).total_seconds(), 0.0) / 86_400
                recency = 0.5 + 0.5 * 0.5 ** (age / self.half_life_days)
                hits.append(MemoryHit(record, relevance * (0.5 + record.importance) * recency))
        hits.sort(key=lambda hit: (-hit.score, _scope_key(hit.memory.scope), hit.memory.name))
        hits = hits[:k]
        self._emit(
            action="recall",
            scope=dict(self.scope),
            k=k,
            returned=[_scope_json(hit.memory.scope) for hit in hits],
        )
        return hits

    # The memory tool

    def tool(self, api: Format | str, *, native: bool = True) -> JSONObject:
        """The memory tool definition, in the API's format.

        For the Messages API it's Anthropic's ``memory_20250818`` tool, unless
        ``native`` is false; otherwise it's the ``artiik_memory`` function tool,
        which takes the same commands.
        """
        fmt = Format(api)
        if fmt is Format.ANTHROPIC_MESSAGES and native:
            return dict(ANTHROPIC_TOOL)
        schema = _tool_schema()
        match fmt:
            case Format.ANTHROPIC_MESSAGES:
                return {"name": MEMORY_TOOL, "description": _DESCRIPTION, "input_schema": schema}
            case Format.OPENAI_RESPONSES:
                return {
                    "type": "function",
                    "name": MEMORY_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": schema,
                }
            case Format.OPENAI_CHAT:
                function: JSONObject = {
                    "name": MEMORY_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": schema,
                }
                return {"type": "function", "function": function}

    def tool_name(self, api: Format | str, *, native: bool = True) -> str:
        """The name of the memory tool :meth:`tool` gives for the API."""
        definition = self.tool(api, native=native)
        function = definition.get("function")
        name = function.get("name") if isinstance(function, dict) else definition.get("name")
        assert isinstance(name, str)
        return name

    def is_tool_call(self, call: ToolUse, api: Format | str, *, native: bool = True) -> bool:
        """Whether a call is for the memory tool :meth:`tool` gives for the API.

        Only that tool's name counts: ``memory`` for Anthropic's native tool,
        ``artiik_memory`` otherwise, so a tool of the caller's named ``memory``
        in an OpenAI request stays the caller's.
        """
        return call.name == self.tool_name(api, native=native)

    def tool_result(self, api: Format | str, call: ToolUse) -> JSONObject:
        """Run a memory tool call and answer it in the API's format, as :meth:`run` does."""
        text, error = self.run(call.input)
        return answer(Format(api), call.id, text, error=error)

    def run(self, command: JSONValue) -> tuple[str, bool]:
        """Run one memory tool command. Returns the text for the model, and whether it's an error.

        Commands are ``view``, ``create``, ``str_replace``, ``insert``,
        ``delete`` and ``rename``, on paths under ``/memories``. A path that
        leaves ``/memories``, or names a hidden file, is refused.
        """
        if not isinstance(command, dict):
            return self._done("invalid", "Error: The memory tool needs a JSON object.", True)
        name = command.get("command")
        try:
            match name:
                case "view":
                    result = self._view(command)
                case "create":
                    result = self._create(command)
                case "str_replace":
                    result = self._str_replace(command)
                case "insert":
                    result = self._insert(command)
                case "delete":
                    result = self._delete(command)
                case "rename":
                    result = self._rename(command)
                case _:
                    result = (
                        f"Error: Unknown command {name!r}. Use view, create, str_replace, "
                        "insert, delete or rename.",
                        True,
                    )
        except _ToolError as error:
            result = (str(error), True)
        except ValueError as error:
            # The store refused a path, such as one that leads outside it through a link.
            result = (f"Error: {error}", True)
        return self._done(name if isinstance(name, str) else "invalid", *result)

    # Tool commands

    def _view(self, command: JSONObject) -> tuple[str, bool]:
        path = _argument(command, "path")
        relative = _tool_path(path)
        file = self._tool_file(relative)
        if file is not None:
            text = file.text
            lines = text.split("\n")
            if len(lines) > 999_999:
                return f"File {path} exceeds maximum line limit of 999,999 lines.", True
            start, end = 1, len(lines)
            view_range = command.get("view_range")
            if view_range is not None:
                if (
                    not isinstance(view_range, list)
                    or len(view_range) != 2
                    or not all(isinstance(n, int) and not isinstance(n, bool) for n in view_range)
                ):
                    raise _ToolError("Error: view_range must be two line numbers, [start, end].")
                first, last = _ints(view_range)
                end = len(lines) if last == -1 else last
                start = first
                if not 1 <= start <= max(end, 1) or end > len(lines):
                    raise _ToolError(
                        f"Error: Invalid view_range {view_range}: lines run from 1 to {len(lines)}."
                    )
            numbered = "\n".join(
                f"{number:>6}\t{line}" for number, line in enumerate(lines[start - 1 : end], start)
            )
            if len(numbered) > VIEW_CHARS:
                numbered = (
                    numbered[:VIEW_CHARS]
                    + "\n[Truncated: view fewer lines at a time with view_range.]"
                )
            return f"Here's the content of {path} with line numbers:\n{numbered}", False
        files = self._tool_files(relative)
        if relative and not files:
            raise _ToolError(f"The path {path} does not exist. Please provide a valid path.")
        sizes: dict[str, int] = {"": 0}
        for name, size in files.items():
            parts = name[len(relative) + 1 :].split("/") if relative else name.split("/")
            sizes[""] += size
            for depth in range(1, min(len(parts), 2) + 1):
                key = "/".join(parts[:depth])
                sizes[key] = sizes.get(key, 0) + size
        shown = "/".join(part for part in (TOOL_ROOT, relative) if part)
        lines = [f"{_human(sizes[''])}\t{shown}"]
        lines += [f"{_human(size)}\t{shown}/{key}" for key, size in sorted(sizes.items()) if key]
        return (
            f"Here're the files and directories up to 2 levels deep in {shown}, "
            "excluding hidden items and node_modules:\n" + "\n".join(lines),
            False,
        )

    def _create(self, command: JSONObject) -> tuple[str, bool]:
        path = _argument(command, "path")
        relative = _tool_path(path)
        if not relative:
            raise _ToolError(f"Error: {path} is a directory; give a file path under it.")
        text = _argument(command, "file_text", allow_empty=True)
        if self._tool_files(relative):
            raise _ToolError(f"Error: {path} is a directory.")
        self._check_tool_size(text)
        self._write_tool_file(relative, text)
        return f"File created successfully at: {path}", False

    def _str_replace(self, command: JSONObject) -> tuple[str, bool]:
        path = _argument(command, "path")
        old = _argument(command, "old_str", allow_empty=True)
        new = command.get("new_str", "")
        if not isinstance(new, str):
            raise _ToolError("Error: new_str must be a string.")
        file = self._tool_file(_tool_path(path))
        if file is None:
            raise _ToolError(f"Error: The path {path} does not exist. Please provide a valid path.")
        count = file.text.count(old) if old else 0
        if count == 0:
            raise _ToolError(
                f"No replacement was performed, old_str `{old}` did not appear verbatim in {path}."
            )
        if count > 1:
            lines = [
                str(number)
                for number, line in enumerate(file.text.split("\n"), 1)
                if old.split("\n")[0] in line
            ]
            raise _ToolError(
                f"No replacement was performed. Multiple occurrences of old_str `{old}` in lines: "
                f"{', '.join(lines)}. Please ensure it is unique"
            )
        text = file.text.replace(old, new, 1)
        self._check_tool_size(text)
        self._write_tool_file(file.name, text, previous=file)
        line = file.text[: file.text.index(old)].count("\n")
        lines = text.split("\n")
        start = max(line - 4, 0)
        snippet = "\n".join(
            f"{number:>6}\t{content}"
            for number, content in enumerate(lines[start : line + new.count("\n") + 5], start + 1)
        )
        return f"The memory file has been edited.\n{snippet}", False

    def _insert(self, command: JSONObject) -> tuple[str, bool]:
        path = _argument(command, "path")
        text = _argument(command, "insert_text", allow_empty=True)
        line = command.get("insert_line")
        file = self._tool_file(_tool_path(path))
        if file is None:
            raise _ToolError(f"Error: The path {path} does not exist")
        lines = file.text.split("\n")
        if not isinstance(line, int) or isinstance(line, bool) or not 0 <= line <= len(lines):
            raise _ToolError(
                f"Error: Invalid `insert_line` parameter: {line}. It should be within the range "
                f"of lines of the file: [0, {len(lines)}]"
            )
        updated = "\n".join([*lines[:line], *text.split("\n"), *lines[line:]])
        self._check_tool_size(updated)
        self._write_tool_file(file.name, updated, previous=file)
        return f"The file {path} has been edited.", False

    def _delete(self, command: JSONObject) -> tuple[str, bool]:
        path = _argument(command, "path")
        relative = _tool_path(path)
        if not relative:
            raise _ToolError(f"Error: Cannot delete the {TOOL_ROOT} directory itself.")
        if self._tool_file(relative) is not None:
            self.store.delete(_path(self.tool_scope, relative))
        else:
            files = self._tool_files(relative)
            if not files:
                raise _ToolError(f"Error: The path {path} does not exist")
            for name in files:
                self.store.delete(_path(self.tool_scope, name))
        return f"Successfully deleted {path}", False

    def _rename(self, command: JSONObject) -> tuple[str, bool]:
        old_path = _argument(command, "old_path")
        new_path = _argument(command, "new_path")
        old, new = _tool_path(old_path), _tool_path(new_path)
        if not old:
            raise _ToolError(f"Error: Cannot rename the {TOOL_ROOT} directory itself.")
        if not new:
            raise _ToolError(f"Error: The destination {new_path} already exists")
        file = self._tool_file(old)
        moves = [old] if file is not None else list(self._tool_files(old))
        if not moves:
            raise _ToolError(f"Error: The path {old_path} does not exist")
        if new == old or new.startswith(f"{old}/"):
            raise _ToolError(f"Error: Cannot move {old_path} into itself.")
        if self._tool_file(new) is not None or self._tool_files(new):
            raise _ToolError(f"Error: The destination {new_path} already exists")
        for name in moves:
            target = new if file is not None else new + name[len(old) :]
            data = self.store.read(_path(self.tool_scope, name))
            if data is None:
                continue
            self.store.write(_path(self.tool_scope, target), data)
            self.store.delete(_path(self.tool_scope, name))
        return f"Successfully renamed {old_path} to {new_path}", False

    # Helpers

    def _visible(self) -> list[_Entry]:
        entries: list[_Entry] = []
        for path in self.store.list(ROOT):
            entry = _parse_path(path)
            if entry is not None and visible(entry.scope, self.scope):
                entries.append(entry)
        return entries

    def _load(self, entry: _Entry) -> MemoryRecord | None:
        data = self.store.read(entry.path)
        if data is None:
            return None
        return _parse(data.decode("utf-8", errors="replace"), entry, self._now())

    def _tool_file(self, relative: str) -> MemoryRecord | None:
        if not relative:
            return None
        return self._load(_Entry(_path(self.tool_scope, relative), dict(self.tool_scope), relative))

    def _tool_files(self, relative: str) -> dict[str, int]:
        """The tool scope's files under a directory, or all of them, with their sizes."""
        base = _scope_dir(self.tool_scope)
        prefix = f"{base}/{relative}" if relative else base
        files: dict[str, int] = {}
        for path in self.store.list(prefix):
            entry = _parse_path(path)
            if entry is None or entry.scope != dict(self.tool_scope):
                continue
            record = self._load(entry)
            if record is not None:
                files[entry.name] = len(record.text.encode())
        return files

    def _write_tool_file(
        self, relative: str, text: str, *, previous: MemoryRecord | None = None
    ) -> None:
        now = self._now()
        record = MemoryRecord(
            name=relative,
            scope=dict(self.tool_scope),
            text=text,
            created=previous.created if previous is not None else now,
            updated=now,
            importance=previous.importance if previous is not None else 0.5,
            source=previous.source if previous is not None else "tool",
        )
        self.store.write(_path(self.tool_scope, relative), _render(record))

    def _check_size(self, text: str) -> None:
        if len(text) > self.max_file_chars:
            raise ValueError(
                f"a memory holds at most {self.max_file_chars} characters, got {len(text)}"
            )

    def _check_tool_size(self, text: str) -> None:
        if len(text) > self.max_file_chars:
            raise _ToolError(
                f"Error: A memory file holds at most {self.max_file_chars} characters; "
                f"this one would have {len(text)}. Keep memories short."
            )

    def _done(self, command: str, text: str, error: bool) -> tuple[str, bool]:
        self._emit(action="tool", command=command, error=error)
        return text, error

    def _emit(self, **data: JSONValue) -> None:
        if self.trace is not None:
            self.trace.emit("memory", self.request, **data)


def visible(memory_scope: Scope, scope: Scope) -> bool:
    """Whether a memory with ``memory_scope`` is visible from ``scope``."""
    return all(scope.get(key) == value for key, value in memory_scope.items())


class _ToolError(Exception):
    """A memory tool command that can't run: the message goes to the model."""


def _ints(values: Sequence[JSONValue]) -> tuple[int, int]:
    first, last = values
    assert isinstance(first, int) and isinstance(last, int)
    return first, last


_DESCRIPTION = (
    "Your memory: a /memories directory of files that persist between sessions. "
    "Check it before you start a task, and keep progress, decisions and what you learn there. "
    "Commands: view (path, optional view_range [start, end]), create (path, file_text), "
    "str_replace (path, old_str, new_str), insert (path, insert_line, insert_text), "
    "delete (path) and rename (old_path, new_path). Paths start with /memories."
)


def _tool_schema() -> JSONObject:
    string: JSONObject = {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "enum": ["view", "create", "str_replace", "insert", "delete", "rename"],
            },
            "path": dict(string),
            "view_range": {"type": "array", "items": {"type": "integer"}},
            "file_text": dict(string),
            "old_str": dict(string),
            "new_str": dict(string),
            "insert_line": {"type": "integer"},
            "insert_text": dict(string),
            "old_path": dict(string),
            "new_path": dict(string),
        },
        "required": ["command"],
        "additionalProperties": False,
    }


def _argument(command: JSONObject, key: str, *, allow_empty: bool = False) -> str:
    value = command.get(key)
    if not isinstance(value, str) or (not value and not allow_empty):
        raise _ToolError(f"Error: The {command.get('command')} command needs a {key} string.")
    return value


def _tool_path(path: str) -> str:
    """The path under ``/memories``, or ``""`` for the directory itself. Refuses any other path."""
    if path != TOOL_ROOT and not path.startswith(f"{TOOL_ROOT}/"):
        raise _ToolError(
            f"Error: The path {path} is outside {TOOL_ROOT}. Paths start with {TOOL_ROOT}."
        )
    relative = path[len(TOOL_ROOT) :].strip("/")
    if not relative:
        return ""
    parts = relative.split("/")
    if any(
        not _NAME.fullmatch(part) or part in (".", "..") or part.startswith(".") for part in parts
    ):
        raise _ToolError(
            f"Error: Invalid path {path}: use names of letters, digits, _, . and -, "
            "separated by /, that don't start with a dot."
        )
    return relative


def _check_scope(scope: Scope, label: str) -> dict[str, str]:
    checked: dict[str, str] = {}
    for key, value in scope.items():
        for part in (key, value):
            if (
                not isinstance(part, str)  # pyright: ignore[reportUnnecessaryIsInstance]
                or not _NAME.fullmatch(part)
                or part in (".", "..")
            ):
                raise ValueError(
                    f"invalid {label} {dict(scope)!r}: keys and values are names of letters, "
                    "digits, _, . and -"
                )
        checked[key] = value
    return dict(sorted(checked.items()))


def _check_name(name: str) -> None:
    try:
        check_path(name)
    except ValueError:
        raise ValueError(
            f"invalid memory name {name!r}: use a relative path such as notes/prefs.md"
        ) from None
    if any(part.startswith(".") for part in name.split("/")):
        raise ValueError(f"invalid memory name {name!r}: names can't start with a dot")


def _scope_dir(scope: Scope) -> str:
    """``memories/<n>/<key>/<value>/...``: the number of keys, then each key and value, sorted."""
    parts = [ROOT, str(len(scope))]
    for key, value in sorted(scope.items()):
        parts += [key, value]
    return "/".join(parts)


def _path(scope: Scope, name: str) -> str:
    return check_path(f"{_scope_dir(scope)}/{name}")


def _parse_path(path: str) -> _Entry | None:
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != ROOT or not parts[1].isdigit():
        return None
    count = int(parts[1])
    if len(parts) < 3 + 2 * count:
        return None
    pairs = parts[2 : 2 + 2 * count]
    scope = {pairs[index]: pairs[index + 1] for index in range(0, len(pairs), 2)}
    return _Entry(path=path, scope=scope, name="/".join(parts[2 + 2 * count :]))


def _scope_key(scope: Mapping[str, str]) -> str:
    return json.dumps(dict(sorted(scope.items())))


def _scope_json(scope: Mapping[str, str]) -> JSONObject:
    return {key: value for key, value in sorted(scope.items())}


def _render(record: MemoryRecord) -> bytes:
    front = [
        "---",
        f"scope: {json.dumps(_scope_json(record.scope), ensure_ascii=False)}",
        f"created: {record.created.isoformat()}",
        f"updated: {record.updated.isoformat()}",
        f"importance: {record.importance:g}",
        f"source: {json.dumps(record.source, ensure_ascii=False)}",
        "---",
    ]
    return ("\n".join(front) + "\n" + record.text).encode()


def _parse(content: str, entry: _Entry, now: datetime) -> MemoryRecord:
    """Read a memory file. The path's scope counts; without front matter, it's all text."""
    fields: dict[str, str] = {}
    text = content
    if content.startswith("---\n"):
        end = content.find("\n---\n", 3)
        if end == -1 and content.endswith("\n---"):
            end = len(content) - 4
        if end != -1:
            for line in content[4:end].split("\n"):
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            text = content[end + 5 :]
    created = _time(fields.get("created"), now)
    try:
        importance = min(max(float(fields.get("importance", "0.5")), 0.0), 1.0)
    except ValueError:
        importance = 0.5
    source = fields.get("source", '"operator"')
    try:
        parsed = json.loads(source)
        source = parsed if isinstance(parsed, str) else source
    except json.JSONDecodeError:
        pass
    return MemoryRecord(
        name=entry.name,
        scope=entry.scope,
        text=text,
        created=created,
        updated=_time(fields.get("updated"), created),
        importance=importance,
        source=source,
    )


def _time(value: str | None, default: datetime) -> datetime:
    if value is None:
        return default
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return default
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text)]


def _human(size: int) -> str:
    """A size the way ``du -h`` shows it: ``512``, ``5.5K``, ``1.2M``."""
    if size < 1024:
        return str(size)
    value = float(size)
    for unit in ("K", "M"):
        value /= 1024
        if value < 1024:
            return f"{value:.1f}{unit}"
    return f"{value / 1024:.1f}G"


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "ANTHROPIC_TOOL",
    "MEMORY_TOOL",
    "Memory",
    "MemoryHit",
    "MemoryRecord",
    "Scope",
    "visible",
]
