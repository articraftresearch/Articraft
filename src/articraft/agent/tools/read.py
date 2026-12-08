from __future__ import annotations

import difflib
import mimetypes
from pathlib import Path
from typing import Any

from articraft.agent.tools._core import (
    Tool,
    ToolContext,
    display_path,
    listed,
    readable_path,
    schema,
    with_note,
)

MAX_LINES = 2000
MAX_ENTRIES = 200


async def run(context: ToolContext, args: dict[str, Any]) -> str:
    path = readable_path(context.workspace, str(args["path"]))
    label = display_path(context.workspace, path)
    if path.is_dir():
        names = _entries(path)
        more = f"Showing {MAX_ENTRIES} of {len(names)} entries." if len(names) > MAX_ENTRIES else ""
        return with_note("\n".join(names[:MAX_ENTRIES]), more) or f"[{label} is empty]"
    if not path.is_file():
        raise ValueError(_missing(context, path, label))
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if mime_type.startswith("image/"):
        raise ValueError(f"{label} is an image; use view_image")

    offset = int(args.get("offset") or 1)
    limit = args.get("limit")
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be >= 1")

    lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
    if offset > max(len(lines), 1):
        raise ValueError(f"offset {offset} is past the end of {label} ({len(lines)} lines)")
    if not lines:
        return f"[{label} is empty]"
    selected = lines[offset - 1 : offset - 1 + min(int(limit or MAX_LINES), MAX_LINES)]
    end = offset - 1 + len(selected)
    # The text is the file as written, with no line prefixes, so it can be copied into an
    # edit as it is. A partial read says where it stops, so it is never taken for the whole.
    return with_note(
        "\n".join(selected),
        f"Showing lines {offset}-{end} of {len(lines)}. Use offset={end + 1} to continue."
        if end < len(lines)
        else "",
    )


def _entries(directory: Path) -> list[str]:
    """Names in a directory, folders first, so one read answers what `ls` would."""
    children = sorted(
        (child for child in directory.iterdir() if listed(child)),
        key=lambda child: (not child.is_dir(), child.name),
    )
    return [f"{child.name}/" if child.is_dir() else child.name for child in children]


def _missing(context: ToolContext, path: Path, label: str) -> str:
    """Name what is there instead: the closest names, or the folder's contents."""
    parent = path.parent
    while not parent.is_dir():
        parent = parent.parent
    names = _entries(parent)[:MAX_ENTRIES]
    close = difflib.get_close_matches(path.name, names, n=3, cutoff=0.7)
    parent_label = display_path(context.workspace, parent)
    prefix = "" if parent_label == "." else f"{parent_label}/"
    if close:
        return f"{label} does not exist. Did you mean {' or '.join(prefix + n for n in close)}?"
    where = "The workspace" if parent_label == "." else parent_label
    return f"{label} does not exist. {where} contains: {', '.join(names[:40]) or 'nothing'}"


TOOL = Tool(
    "read",
    schema(
        "read",
        "Read a text file or list a directory in the run workspace or the read-only SDK docs "
        "under docs/sdk. Text files return their text as written, from line offset for up to "
        f"limit lines; at most {MAX_LINES} lines are returned per call, with a bracketed note "
        "when more remain. Use view_image for images.",
        {
            "path": {
                "type": "string",
                "description": "Path to a file or directory inside the run workspace. Relative paths are resolved against the workspace.",
            },
            "offset": {
                "type": "integer",
                "description": "1-based line offset for text reads. Defaults to 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of text lines to return. Omit to read from offset to EOF.",
            },
        },
        ["path"],
    ),
    run,
    supports_parallel=True,
)
