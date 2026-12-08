from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from articraft.agent.tools._core import (
    SDK_DOCS_ROOT,
    Tool,
    ToolContext,
    display_path,
    listed,
    readable_path,
    schema,
    with_note,
)

MAX_MATCHES = 60
MAX_CONTEXT = 10
MAX_LINE_CHARS = 240
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}


async def run(context: ToolContext, args: dict[str, Any]) -> str:
    raw = str(args.get("pattern") or "")
    if not raw:
        raise ValueError("pattern is required")
    flags = re.IGNORECASE if args.get("ignore_case") else 0
    try:
        pattern = re.compile(raw, flags)
        literal = False
    except re.error:
        # `section_loft(` is a search, not a broken regex: look for the text itself.
        pattern = re.compile(re.escape(raw), flags)
        literal = True
    around = max(0, min(int(args.get("context") or 0), MAX_CONTEXT))

    shown: list[str] = []
    per_file: dict[str, int] = {}
    for file in _scope(context, args.get("path")):
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [index for index, line in enumerate(lines) if pattern.search(line)]
        if not hits:
            continue
        label = display_path(context.workspace, file)
        room = MAX_MATCHES - sum(per_file.values())
        per_file[label] = len(hits)
        if room > 0:
            shown += _render(label, lines, hits[:room], around)

    total = sum(per_file.values())
    notes = []
    if literal:
        notes.append("The pattern is not a valid regular expression, so it was matched as text.")
    if not total:
        notes.append("No matches. Try a shorter pattern or ignore_case.")
    elif total > MAX_MATCHES:
        counts = ", ".join(f"{label} ({count})" for label, count in list(per_file.items())[:30])
        notes.append(
            f"Showing the first {MAX_MATCHES} of {total} matches. Narrow the pattern or pass "
            f"path. Matches by file: {counts}"
        )
    return with_note("\n".join(shown), " ".join(notes))


def _scope(context: ToolContext, raw_path: object) -> Iterator[Path]:
    """Files to search: one named file or folder, or the workspace then the SDK docs.

    The articraft pages come before the much larger vendored build123d reference,
    so a capped result shows this SDK's own answer first.
    """
    if raw_path:
        root = readable_path(context.workspace, str(raw_path))
        if not root.exists():
            raise ValueError(f"{display_path(context.workspace, root)} does not exist")
        yield from _files(root)
        return
    yield from _files(context.workspace.resolve())
    docs = SDK_DOCS_ROOT.resolve()
    yield from sorted(
        _files(docs),
        key=lambda file: (file.relative_to(docs).parts[0] == "build123d", file),
    )


def _files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for directory, folders, names in os.walk(root):
        folders[:] = sorted(name for name in folders if listed(Path(name)))
        for name in sorted(names):
            if listed(Path(name)) and Path(name).suffix.lower() in TEXT_SUFFIXES:
                yield Path(directory, name)


def _render(label: str, lines: list[str], hits: list[int], around: int) -> list[str]:
    """Format matches like grep: `path:12: text`, and `path-13- text` for context."""
    matched = set(hits)
    wanted = sorted(
        {
            index
            for hit in hits
            for index in range(max(0, hit - around), min(len(lines), hit + around + 1))
        }
    )
    rendered: list[str] = []
    previous: int | None = None
    for index in wanted:
        if around and previous is not None and index > previous + 1:
            rendered.append("--")
        mark = ":" if index in matched else "-"
        rendered.append(f"{label}{mark}{index + 1}{mark} {lines[index][:MAX_LINE_CHARS]}")
        previous = index
    return rendered


TOOL = Tool(
    "grep",
    schema(
        "grep",
        "Search file contents with a regular expression and return matching lines as "
        "`path:line: text`. Without a path it searches the run workspace and the SDK docs "
        "under docs/sdk, so use it to find a signature, a parameter, or an example before "
        f"reading a whole page. At most {MAX_MATCHES} matches are shown.",
        {
            "pattern": {
                "type": "string",
                "description": "Python regular expression. Text that is not a valid expression is matched literally.",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search, such as main.py or docs/sdk/mesh. Defaults to the workspace and docs/sdk.",
            },
            "context": {
                "type": "integer",
                "description": f"Lines to show before and after each match. Defaults to 0; capped at {MAX_CONTEXT}.",
            },
            "ignore_case": {
                "type": "boolean",
                "description": "Match letters regardless of case. Defaults to false.",
            },
        },
        ["pattern"],
    ),
    run,
    supports_parallel=True,
)
