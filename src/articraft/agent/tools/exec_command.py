from __future__ import annotations

from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema
from articraft.agent.tools._exec import (
    DEFAULT_YIELD_TIME_MS,
    MAX_OUTPUT_TOKENS_PROPERTY,
    MAX_YIELD_TIME_MS,
    YIELD_TIME_MS_PROPERTY,
    yield_ms,
)


async def run(context: ToolContext, args: dict[str, Any]) -> str:
    session = await context.exec_sessions.start(context.run_dir, context.workspace, args)
    wait = yield_ms(args, DEFAULT_YIELD_TIME_MS, 0, MAX_YIELD_TIME_MS)
    return await context.exec_sessions.poll(session, args, yield_ms=wait)


TOOL = Tool(
    "exec_command",
    schema(
        "exec_command",
        "Runs a command in the run directory, returning output or a session ID for ongoing "
        "interaction. The call returns as soon as the command exits. Stdout and stderr come "
        "back as one stream in the order they were written. Python commands can import the "
        "public articraft SDK through `$ARTICRAFT_PYTHON`. A command that is still running "
        "after the yield returns a session ID; call write_stdin to wait for it or send input.",
        {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
            "cwd": {
                "type": "string",
                "description": "Working directory for the command. Defaults to the run workspace. Relative paths are resolved against the workspace; absolute paths must stay inside it.",
            },
            "shell": {
                "type": "string",
                "description": "Shell binary to launch. Defaults to the user's default shell.",
            },
            "login": {
                "type": "boolean",
                "description": "True runs the shell with -lc; false uses -c. Defaults to true.",
            },
            "timeout": {
                "type": "number",
                "description": "Hard timeout in seconds. The call waits this long for the command to exit, then kills its process group.",
            },
            "yield_time_ms": YIELD_TIME_MS_PROPERTY,
            "max_output_tokens": MAX_OUTPUT_TOKENS_PROPERTY,
        },
        ["command"],
    ),
    run,
)
