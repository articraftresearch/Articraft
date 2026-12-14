from __future__ import annotations

from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema
from articraft.agent.tools._exec import (
    DEFAULT_WRITE_YIELD_MS,
    DEFAULT_YIELD_TIME_MS,
    MAX_EMPTY_POLL_MS,
    MAX_OUTPUT_TOKENS_PROPERTY,
    MAX_YIELD_TIME_MS,
    MIN_EMPTY_POLL_MS,
    parse_session_id,
    yield_ms,
)


async def run(context: ToolContext, args: dict[str, Any]) -> str:
    session = context.exec_sessions.get(parse_session_id(args.get("session_id")))
    chars = str(args.get("chars") or "")
    await session.write(chars)
    if chars:
        wait = yield_ms(args, DEFAULT_WRITE_YIELD_MS, 0, MAX_YIELD_TIME_MS)
    else:
        wait = yield_ms(args, DEFAULT_YIELD_TIME_MS, MIN_EMPTY_POLL_MS, MAX_EMPTY_POLL_MS)
    return await context.exec_sessions.poll(session, args, yield_ms=wait)


TOOL = Tool(
    "write_stdin",
    schema(
        "write_stdin",
        "Writes characters to an existing exec_command session and returns recent output. "
        "Use empty chars to poll without writing. An empty poll waits for the command to exit, "
        f"for at least {MIN_EMPTY_POLL_MS} ms, so one poll usually finishes a running script. "
        'Send "\\u0003" alone to interrupt the command, or "\\u0004" alone to end its input.',
        {
            "session_id": {
                "type": "integer",
                "description": "Identifier of the running exec_command session.",
            },
            "chars": {
                "type": "string",
                "description": "Bytes to write to stdin. Defaults to empty, which polls without writing.",
            },
            "yield_time_ms": {
                "type": "integer",
                "description": (
                    "Longest wait before returning; the call returns sooner when the command "
                    f"exits. A write defaults to {DEFAULT_WRITE_YIELD_MS} ms and is capped at "
                    f"{MAX_YIELD_TIME_MS} ms. An empty poll defaults to {DEFAULT_YIELD_TIME_MS} ms "
                    f"and stays within {MIN_EMPTY_POLL_MS} to {MAX_EMPTY_POLL_MS} ms."
                ),
            },
            "max_output_tokens": MAX_OUTPUT_TOKENS_PROPERTY,
        },
        ["session_id"],
    ),
    run,
)
