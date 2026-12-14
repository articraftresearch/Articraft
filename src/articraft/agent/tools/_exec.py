"""Interactive subprocess sessions for exec_command and write_stdin."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from articraft import package_dir
from articraft.agent._child_process import child_environment
from articraft.agent.tools._paths import scoped_path

DEFAULT_YIELD_TIME_MS = 10_000
MAX_YIELD_TIME_MS = 30_000
# After a write the caller wants the reply, not the end of the command.
DEFAULT_WRITE_YIELD_MS = 250
# An empty poll means "I am waiting for this to finish". Waiting at least this
# long costs nothing when the command exits sooner, and stops a short yield from
# turning one slow command into a turn per second.
MIN_EMPTY_POLL_MS = 5_000
MAX_EMPTY_POLL_MS = 300_000
MAX_OUTPUT_TOKENS = 10_000
MAX_OUTPUT_BYTES = 1024 * 1024
SESSION_CLOSE_TIMEOUT = 5.0
INTERRUPT = "\x03"
END_OF_INPUT = "\x04"

LOGGER = logging.getLogger(__name__)

YIELD_TIME_MS_PROPERTY = {
    "type": "integer",
    "description": (
        "Longest wait for a command that is still running. The call returns as soon as "
        f"the command exits, so leave this unset for scripts. Defaults to "
        f"{DEFAULT_YIELD_TIME_MS} ms; values above {MAX_YIELD_TIME_MS} ms are capped."
    ),
}
MAX_OUTPUT_TOKENS_PROPERTY = {
    "type": "integer",
    "description": (
        f"Output token budget. Defaults to {MAX_OUTPUT_TOKENS} tokens; "
        "larger requests may be capped by policy."
    ),
}


class OutputBuffer:
    """Head/tail byte buffer with a fixed budget.

    Keeps the first ``head_budget`` bytes and the last ``tail_budget`` bytes,
    counting whatever falls out of the middle as ``omitted``. One writer (the
    stream pump) and one reader (poll) share it on a single event loop, so it
    needs no lock.
    """

    def __init__(self) -> None:
        self._head_budget = MAX_OUTPUT_BYTES // 2
        self._tail_budget = MAX_OUTPUT_BYTES - self._head_budget
        self._head = bytearray()
        self._tail = bytearray()
        self._omitted = 0

    def append(self, chunk: bytes) -> None:
        if len(self._head) < self._head_budget:
            head = chunk[: self._head_budget - len(self._head)]
            self._head.extend(head)
            chunk = chunk[len(head) :]
        if not chunk:
            return
        if len(chunk) >= self._tail_budget:
            self._omitted += len(self._tail) + len(chunk) - self._tail_budget
            self._tail = bytearray(chunk[-self._tail_budget :])
            return
        self._tail.extend(chunk)
        overflow = len(self._tail) - self._tail_budget
        if overflow > 0:
            del self._tail[:overflow]
            self._omitted += overflow

    def drain(self) -> tuple[bytes, bytes, int]:
        """Take the head, the tail, and the count of bytes dropped between them."""
        drained = bytes(self._head), bytes(self._tail), self._omitted
        self._head.clear()
        self._tail.clear()
        self._omitted = 0
        return drained


@dataclass
class ExecSession:
    """A running subprocess plus its output pump.

    Stdout and stderr share one pipe, so output is kept in the order the command
    wrote it. The session owns its own lifecycle: its tasks are stored (not
    fire-and-forget) so ``aclose`` can cancel them, and stdin is closed on
    teardown. A finished session tears itself down from ``poll`` while the loop
    is still alive.
    """

    session_id: int
    proc: asyncio.subprocess.Process
    workspace: Path
    output: OutputBuffer = field(default_factory=OutputBuffer)
    output_event: asyncio.Event = field(default_factory=asyncio.Event)
    _readers: list[asyncio.Task[None]] = field(default_factory=list)
    _closed: bool = False

    @property
    def alive(self) -> bool:
        return self.proc.returncode is None

    @property
    def _streams_closed(self) -> bool:
        return bool(self._readers) and all(task.done() for task in self._readers)

    async def write(self, chars: str) -> None:
        """Send input the way a terminal would: Ctrl-C interrupts, Ctrl-D ends the input."""
        if not chars:
            return
        stdin = self.proc.stdin
        if not self.alive or stdin is None:
            raise ValueError(f"session {self.session_id} has exited and takes no more input")
        if chars == INTERRUPT:
            _signal_process_group(self.proc, signal.SIGINT)
        elif stdin.is_closing():
            raise ValueError(f"stdin is closed for session {self.session_id}")
        elif chars == END_OF_INPUT:
            stdin.close()
        else:
            stdin.write(chars.encode("utf-8"))
            await stdin.drain()

    async def poll(
        self,
        *,
        yield_time: float,
        timeout: float | None,
        max_output_tokens: int,
    ) -> str:
        """Wait for the command to exit or the yield to pass, then report what it printed."""
        started = time.perf_counter()
        deadline = started + yield_time
        while True:
            # Clear before checking: nothing can finish between the two, and anything
            # that finishes afterwards sets the event again.
            self.output_event.clear()
            if not self.alive and self._streams_closed:
                break
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.output_event.wait(), timeout=remaining)

        timed_out = self.alive and timeout is not None and time.perf_counter() - started >= timeout
        if timed_out:
            _signal_process_group(self.proc, signal.SIGKILL)
            await self.proc.wait()
        if not self.alive:
            await self.aclose()

        if self.alive:
            state = f"Process running with session ID {self.session_id}"
        elif timed_out:
            state = f"Process killed after the {timeout:g} second timeout"
        else:
            state = f"Process exited with code {_exit_code(self.proc.returncode)}"
        output, warning = _fit(*self.output.drain(), max_output_tokens)
        lines = [f"Wall time: {time.perf_counter() - started:.4f} seconds", state]
        if warning:
            lines.append(warning)
        return "\n".join([*lines, "Output:", _short_paths(output, self.workspace)])

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        wait_error: Exception | None = None
        if self.alive:
            _signal_process_group(self.proc, signal.SIGKILL)
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=SESSION_CLOSE_TIMEOUT)
            except Exception as exc:
                wait_error = exc
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        for task in self._readers:
            task.cancel()
        if self._readers:
            await asyncio.gather(*self._readers, return_exceptions=True)
        if wait_error is not None:
            raise wait_error

    def _spawn_readers(self) -> None:
        assert self.proc.stdout is not None
        self._readers = [
            asyncio.create_task(self._read_output(self.proc.stdout)),
            # Commands may not leave detached work running after the tracked
            # shell exits; cancelled on aclose like the output reader.
            asyncio.create_task(self._reap_descendants_after_exit()),
        ]

    async def _reap_descendants_after_exit(self) -> None:
        await self.proc.wait()
        _signal_process_group(self.proc, signal.SIGKILL)
        # Wake any poll that is waiting. The output reader signals once at EOF,
        # and a poll that woke on that signal before this task finished would
        # find the exit condition still false with nothing left to wake it, so
        # it would wait out its whole deadline for a command already done.
        self.output_event.set()

    async def _read_output(self, stream: asyncio.StreamReader) -> None:
        try:
            while chunk := await stream.read(8192):
                self.output.append(chunk)
                self.output_event.set()
        finally:
            self.output_event.set()


class ExecSessions:
    """Per-run owner of exec sessions.

    Held on ``ToolContext`` so sessions live and die with a single run instead
    of leaking through module-global state.
    """

    def __init__(self) -> None:
        self._next_session_id = 1
        self._sessions: dict[int, ExecSession] = {}

    def live_ids(self) -> tuple[int, ...]:
        """Ids of sessions still running, oldest first."""
        return tuple(
            session_id for session_id, session in sorted(self._sessions.items()) if session.alive
        )

    async def start(self, run_dir: Path, workspace: Path, args: dict[str, Any]) -> ExecSession:
        if live := self.live_ids():
            raise ValueError(still_running(live[0], "starting another command"))
        cwd = _cwd(workspace, args.get("cwd"))
        command = [
            _shell(args.get("shell")),
            "-lc" if _bool(args.get("login"), default=True) else "-c",
            str(args["command"]),
        ]
        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=_env(run_dir, workspace, command[0]),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        session = ExecSession(session_id=self._allocate(), proc=proc, workspace=workspace)
        session._spawn_readers()
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: int) -> ExecSession:
        session = self._sessions.get(session_id)
        if session is not None:
            return session
        if session_id < self._next_session_id:
            raise ValueError(
                f"session {session_id} has already exited; the call that saw it exit "
                "returned its last output"
            )
        raise ValueError(f"unknown session_id: {session_id}")

    async def poll(self, session: ExecSession, args: dict[str, Any], *, yield_ms: int) -> str:
        timeout = _timeout(args)
        text = await session.poll(
            yield_time=timeout if timeout is not None else yield_ms / 1000,
            timeout=timeout,
            max_output_tokens=_token_budget(args.get("max_output_tokens")),
        )
        if not session.alive:
            self._sessions.pop(session.session_id, None)
        return text

    async def aclose(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        # Best-effort teardown: close sessions concurrently and log per-session
        # errors so one stuck or failing session can't block the others or mask the
        # run result when this is awaited from the harness `finally`.
        results = await asyncio.gather(
            *(session.aclose() for session in sessions),
            return_exceptions=True,
        )
        for session, result in zip(sessions, results, strict=True):
            if isinstance(result, BaseException):
                LOGGER.warning(
                    "failed to close exec session %s during run cleanup",
                    session.session_id,
                    exc_info=(type(result), result, result.__traceback__),
                )

    def _allocate(self) -> int:
        session_id = self._next_session_id
        self._next_session_id += 1
        return session_id


def parse_session_id(value: object) -> int:
    if not isinstance(value, (int, float, str)):
        raise ValueError("session_id must be a positive integer")
    try:
        session_id = int(value)
    except ValueError as exc:
        raise ValueError("session_id must be a positive integer") from exc
    if session_id < 1:
        raise ValueError("session_id must be a positive integer")
    return session_id


def _cwd(workspace: Path, raw: object) -> Path:
    if raw is None or str(raw).strip() == "":
        return workspace.resolve()
    path = scoped_path(workspace, str(raw), "run workspace")
    if not path.is_dir():
        raise ValueError("cwd must be a directory inside the run workspace")
    return path


def _env(run_dir: Path, workspace: Path, shell: str) -> dict[str, str]:
    env = child_environment()
    env.setdefault("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    env["SHELL"] = shell
    env["ARTICRAFT_RUN_DIR"] = str(run_dir)
    env["ARTICRAFT_WORKSPACE_DIR"] = str(workspace)
    env["ARTICRAFT_PYTHON"] = sys.executable
    # A model reads this output through a pipe: no colors, no pagers, and no block
    # buffering, which would hold prints back and place them after a traceback.
    env.update(NO_COLOR="1", TERM="dumb", PAGER="cat", GIT_PAGER="cat", PYTHONUNBUFFERED="1")
    return env


def _shell(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return os.environ.get("SHELL") or "/bin/sh"


def _bool(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def yield_ms(args: dict[str, Any], default: int, low: int, high: int) -> int:
    """The requested ``yield_time_ms`` kept within ``low`` and ``high``."""
    try:
        value = int(args.get("yield_time_ms", default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(value, high))


def still_running(session_id: int, action: str) -> str:
    return (
        f"session {session_id} is still running; call write_stdin with session_id={session_id} "
        f'to wait for it, or send chars "\\u0003" to interrupt it, before {action}'
    )


def _timeout(args: dict[str, Any]) -> float | None:
    raw = args.get("timeout")
    return max(0.0, float(raw)) if raw is not None else None


def _token_budget(raw: object) -> int:
    tokens = MAX_OUTPUT_TOKENS
    if isinstance(raw, (int, float, str)):
        with contextlib.suppress(ValueError):
            tokens = int(raw)
    return max(0, min(tokens, MAX_OUTPUT_BYTES // 4))


def _fit(head: bytes, tail: bytes, omitted: int, tokens: int) -> tuple[str, str]:
    """Decode the output and cut its middle down to the token budget.

    Returns the text and a warning line, which is empty when nothing was cut. The
    start shows what the command set out to do and the end shows how it finished.
    """
    start, end = (part.decode("utf-8", errors="replace") for part in (head, tail))
    half = tokens * 2
    if not omitted and len(start) + len(end) <= 2 * half:
        return start + end, ""
    if not omitted:
        start = end = start + end
    start, end = start[:half], end[max(len(end) - half, 0) :]
    original = (len(head) + len(tail) + omitted + 3) // 4
    cut = max(original - (len(start) + len(end)) // 4, 1)
    return (
        f"{start}\n…{cut} tokens truncated…\n{end}",
        f"Warning: truncated output (original token count: {original})",
    )


def _short_paths(text: str, workspace: Path) -> str:
    """Name files as the other tools do: workspace files relative, libraries by package."""
    libraries = (Path(sysconfig.get_paths()["purelib"]), package_dir.parent)
    # Longest first: an unresolved path can be the tail of its resolved form.
    for root in sorted({workspace.resolve(), workspace, *libraries}, key=lambda p: -len(str(p))):
        text = text.replace(f"{root}{os.sep}", "")
    return text


def _exit_code(returncode: int | None) -> int | None:
    """A shell's view of the exit: death by signal N reads as 128 + N."""
    return 128 - returncode if returncode is not None and returncode < 0 else returncode


def _signal_process_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    """Send ``sig`` to the process group, falling back to the direct child.

    ``start_new_session=True`` makes each session its own group leader, so the
    group id equals the child pid. ``killpg`` is unavailable on some platforms
    (``AttributeError``); either signal may race process exit (``ProcessLookupError``).
    """
    pid = proc.pid
    if pid is None:
        return
    try:
        os.killpg(pid, sig)
    except (AttributeError, ProcessLookupError):
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(sig)
