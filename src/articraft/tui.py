"""Rich rendering for agent runs.

The renderer turns run events into a streaming transcript. The same code draws
a live run (events arrive from the harness callback while a pinned spinner
animates above) and a replayed run (conversation rows read back from disk). All
rich usage lives here so the agent core stays UI-free.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.spinner import Spinner
from rich.text import Text

from articraft.agent import events
from articraft.agent.provider import context_window_tokens_for
from articraft.agent.record import Record, read_conversation

EventHandler = Callable[[events.Event], None]
LiveRun = Callable[[EventHandler], Coroutine[Any, Any, dict[str, Any]]]
PRIMARY_STYLE = "white"
SIGNAL_STYLE = "grey70"
TOKEN_BAR_WIDTH = 24


def print_settings_error(
    *,
    missing: list[str] | None = None,
    detail: str | None = None,
    console: Console | None = None,
) -> None:
    """Print a setup error for missing or invalid settings."""
    console = console or Console(stderr=True)
    if missing:
        names = ", ".join(escape(name) for name in missing)
        body = Text.from_markup(
            f"[bold]Missing required environment variable:[/bold] [yellow]{names}[/yellow]\n\n"
            "Copy [cyan].env.example[/cyan] → [cyan].env[/cyan] and set your key,\n"
            "or export it in the shell before running."
        )
        title = "setup needed"
    else:
        body = Text(detail or "invalid settings", style="red")
        title = "invalid settings"
    console.print(
        Panel(
            body,
            title=f"[bold red]{title}[/bold red]",
            border_style="red",
            expand=False,
            padding=(1, 2),
        )
    )


def run_live(generate: LiveRun) -> dict[str, Any]:
    console = Console()
    renderer = RunRenderer(console)
    try:
        with Live(
            Text("starting…", style=PRIMARY_STYLE),
            console=console,
            auto_refresh=True,
            refresh_per_second=12,
            transient=True,
            vertical_overflow="visible",
        ) as live:
            renderer.attach(live)
            result = asyncio.run(generate(renderer.handle))
    except (KeyboardInterrupt, asyncio.CancelledError):
        console.print(Text("✗ interrupted", style="dim"))
        raise

    if renderer.finished is not None:
        console.print(renderer.final_summary(renderer.finished))
    return result


def replay_run(run_dir: Path, *, delay: float = 0.0, console: Console | None = None) -> None:
    console = console or Console()
    renderer = RunRenderer(console)
    console.print(Rule(run_dir.name, style=PRIMARY_STYLE))
    for row in read_conversation(run_dir / "conversation.jsonl"):
        renderer.render_row(row)
        if delay > 0 and console.is_terminal:
            time.sleep(delay)

    record = Record.load(run_dir / "record.json")
    console.print(
        renderer.final_summary(
            events.RunFinished(
                status=record.status,
                run=str(run_dir),
                result=record.result,
                error=record.error,
                turns=renderer.turn,
                cost=record.cost,
                token_usage=record.token_usage,
            )
        )
    )


class _StatusLine:
    """A live status line. Re-rendered by ``Live`` each tick so the spinner
    animates and the elapsed clock keeps ticking during a blocking model call."""

    def __init__(self, renderer: RunRenderer) -> None:
        self._renderer = renderer
        self._spinner = Spinner("dots", style=PRIMARY_STYLE)

    def __rich__(self) -> Spinner:
        self._spinner.update(text=self._renderer.status_text())
        return self._spinner


class RunRenderer:
    def __init__(self, console: Console, *, max_output_lines: int = 6) -> None:
        self.console = console
        self.max_output_lines = max_output_lines
        self._live: Live | None = None
        self._status = _StatusLine(self)
        self._names: dict[str, str] = {}
        self._turn = 0
        self._activity = "starting"
        self._context_window_tokens = 0
        self._started: float | None = None
        self._finished: events.RunFinished | None = None

    # ------------------------------------------------------------------ live --
    def attach(self, live: Live) -> None:
        self._live = live
        live.update(self._status)

    @property
    def finished(self) -> events.RunFinished | None:
        return self._finished

    @property
    def turn(self) -> int:
        return self._turn

    def status_text(self) -> Text:
        return Text(
            f"turn {self._turn} · {self._activity} · {self._elapsed():.0f}s",
            style=PRIMARY_STYLE,
        )

    def handle(self, event: events.Event) -> None:
        match event:
            case events.RunStarted(
                run_id=run_id,
                model=model,
                reasoning_effort=reasoning_effort,
                context_window_tokens=context_window_tokens,
            ):
                self._started = time.monotonic()
                self._activity = "thinking"
                self._context_window_tokens = context_window_tokens or (
                    context_window_tokens_for(model) or 0
                )
                title_parts = [run_id]
                if model:
                    title_parts.append(model)
                if reasoning_effort:
                    title_parts.append(f"reasoning {reasoning_effort}")
                title = " · ".join(title_parts)
                self._print(Rule(title, style=PRIMARY_STYLE))
                if model and not self._context_window_tokens:
                    self._print(
                        Text(
                            f"  ⚠ unrecognized model slug {model!r}; context window and pricing "
                            "are unavailable locally. The provider API will validate it.",
                            style="yellow",
                        )
                    )
            case events.TurnStarted(turn=turn):
                self._turn = turn
                self._activity = "thinking"
            case events.AssistantMessage(text=text, tool_calls=tool_calls, token_usage=usage):
                self._print_assistant(text, tool_calls, usage, print_calls=False)
            case events.ToolStarted(call_id=call_id, name=name, arguments=arguments):
                self._names[call_id] = name
                self._activity = name
                self._print_tool_call(name, arguments)
            case events.ToolFinished(call_id=call_id, name=name):
                self._names.setdefault(call_id, name)
                self._print_tool_result(
                    name,
                    event.output,
                    is_error=event.is_error,
                    duration=event.duration,
                    compile_result=event.compile_result,
                )
            case events.ContextCompacted(tokens_before=tokens):
                self._activity = "thinking"
                self._print(
                    Text(
                        f"  context compacted at {_format_tokens(tokens)}",
                        style="dim",
                    )
                )
            case events.RunFinished():
                self._finished = event

    def final_summary(self, event: events.RunFinished) -> Text:
        ok = event.status == "success"
        parts = [f"{'✓' if ok else '✗'} {event.status or 'unknown'}"]
        if event.run:
            parts.append(event.run)
        if event.turns:
            parts.append(f"{event.turns} turns")
        if event.duration is not None:
            parts.append(f"{event.duration:.1f}s")
        if event.cost:
            parts.append(f"cost {_format_cost(event.cost)}")
        if event.token_usage.get("total_tokens"):
            parts.append(f"tokens {_format_tokens(event.token_usage['total_tokens'])}")
        line = Text(" · ".join(parts), style="bold green" if ok else "bold red")
        if not ok and event.error:
            line.append("\n  " + _clip(event.error, 200), style="red")
        return line

    # ---------------------------------------------------------------- replay --
    def render_row(self, row: dict[str, Any]) -> None:
        match row.get("role"), row.get("type"):
            case "system", _:
                self._print(Text("· system prompt loaded", style="dim"))
            case "user", _:
                content = str(row.get("content") or "")
                images = row.get("images")
                if isinstance(images, list) and images and isinstance(images[0], dict):
                    image = images[0]
                    content += (
                        f"\n[image: {image.get('path', '')}, "
                        f"{image.get('width', '')}x{image.get('height', '')}]"
                    )
                self._print_user(content)
            case "assistant", _:
                self._turn += 1
                tool_calls = list(row.get("tool_calls") or [])
                usage = dict(row.get("token_usage") or {})
                self._print_assistant(
                    str(row.get("content") or ""), tool_calls, usage, print_calls=True
                )
            case "compiler", _:
                self._print_compile(str(row.get("status") or ""), str(row.get("error") or ""))
            case _, "function_call_output":
                call_id = str(row.get("call_id") or "")
                name = self._names.get(call_id, "tool")
                self._print_tool_result(
                    name, _output_text(row.get("output")), is_error=bool(row.get("is_error"))
                )

    # --------------------------------------------------------------- helpers --
    def _print(self, renderable: Any) -> None:
        console = self._live.console if self._live is not None else self.console
        console.print(renderable)

    def _print_user(self, content: str) -> None:
        text = Text("▸ ", style="bold magenta")
        text.append(_clip(content, 200), style="magenta")
        self._print(text)

    def _print_assistant(
        self,
        text: str,
        tool_calls: list[dict[str, Any]],
        token_usage: dict[str, int] | None = None,
        *,
        print_calls: bool,
    ) -> None:
        body = text.strip()
        if not body and not tool_calls:
            return
        self._print(Text(f"turn {self._turn}", style="dim"))
        if body:
            line = Text()
            line.append("● ", style="bold green")
            line.append(body, style="white")
            self._print(line)
        if print_calls:
            for call in tool_calls:
                self._names[str(call.get("id") or "")] = str(call.get("name") or "")
                self._print_tool_call(str(call.get("name") or ""), str(call.get("arguments") or ""))
        token_line = _token_usage_line(
            token_usage or {},
            context_window_tokens=self._context_window_tokens,
        )
        if token_line is not None:
            self._print(token_line)

    def _print_tool_call(self, name: str, arguments: str) -> None:
        line = Text("  → ", style=PRIMARY_STYLE)
        summary = _args_summary(name, arguments)
        line.append(f"{name}({summary})" if summary else f"{name}()", style=PRIMARY_STYLE)
        self._print(line)

    def _print_tool_result(
        self,
        name: str,
        output: str,
        *,
        is_error: bool = False,
        duration: float | None = None,
        compile_result: dict[str, Any] | None = None,
    ) -> None:
        """Show one tool result from the text the model read."""
        if is_error:
            error = output.removeprefix("Error: ")
            if name == "compile":
                self._print_compile("error", error)
            else:
                self._print(_indented(f"✗ {name} error: {_clip(error, 200)}", "red"))
            return
        match name:
            case "compile":
                result = compile_result or {}
                status = "success" if "status=success" in output else "error"
                self._print_compile(
                    str(result.get("status") or status),
                    str(result.get("error") or ""),
                    traceback_text=str(result.get("traceback") or ""),
                    stderr=str(result.get("stderr") or ""),
                    duration=duration,
                )
                self._print_compile_signals(output)
            case "exec_command" | "write_stdin":
                header, _, body = output.partition("\nOutput:\n")
                summary, style = _exec_summary(header)
                self._print(_indented(summary, style))
                self._print_output(body)
            case "read" | "grep":
                self._print(_indented(f"✓ {name} ({len(output.splitlines())} lines)", "green"))
            case _:
                self._print(_indented(f"✓ {_clip(output, 120)}", "green"))

    def _print_compile(
        self,
        status: str,
        error: str,
        *,
        traceback_text: str = "",
        stderr: str = "",
        duration: float | None = None,
    ) -> None:
        if status == "success":
            suffix = f" ({duration:.1f}s)" if duration is not None else ""
            self._print(_indented(f"✓ compile ok{suffix}", "green"))
            return

        self._print(_indented("✗ compile error", "bold red"))
        detail = traceback_text.strip() or error.strip()
        if detail:
            self._print(_indented_block(detail, "red", depth=6))
        stderr = stderr.strip()
        if stderr and stderr not in detail:
            self._print(_indented("stderr", "bold red", depth=6))
            self._print(_indented_block(stderr, "red", depth=8))

    def _print_compile_signals(self, signals_text: str) -> None:
        lines = _compile_signal_lines(signals_text)
        if not lines:
            return
        self._print(_indented("compile signals", SIGNAL_STYLE, depth=6))
        for line in lines:
            self._print(_indented(line, SIGNAL_STYLE, depth=8))

    def _print_output(self, output: Any) -> None:
        text = str(output or "")
        if not text.strip():
            return
        lines = text.splitlines()
        clipped = lines[: self.max_output_lines]
        for line in clipped:
            self._print(_indented(_clip(line, 120), "dim", depth=6))
        if len(lines) > len(clipped):
            self._print(_indented("… (truncated)", "dim", depth=6))

    def _elapsed(self) -> float:
        return 0.0 if self._started is None else time.monotonic() - self._started


def _indented(text: str, style: str, *, depth: int = 4) -> Text:
    return Text(" " * depth + text, style=style)


def _indented_block(text: str, style: str, *, depth: int) -> Text:
    block = Text()
    for index, line in enumerate(text.strip("\n").splitlines()):
        if index:
            block.append("\n")
        block.append(" " * depth + line, style=style)
    return block


def _compile_signal_lines(signals_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in str(signals_text or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("<") and stripped.endswith(">"):
            continue
        lines.append(raw_line)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _token_usage_line(usage: dict[str, int], *, context_window_tokens: int = 0) -> Text | None:
    total = int(usage.get("total_tokens") or 0)
    if total <= 0:
        return None

    line = Text("    tokens ", style="dim")
    line.append(_format_tokens(total), style=SIGNAL_STYLE)
    if context_window_tokens <= 0:
        return line

    percent = min(100.0, total / context_window_tokens * 100)
    filled = round(TOKEN_BAR_WIDTH * min(total, context_window_tokens) / context_window_tokens)
    filled = max(0, min(TOKEN_BAR_WIDTH, filled))
    line.append(f" / {_format_tokens(context_window_tokens)} ", style="dim")
    line.append(f"({percent:.1f}%)", style=SIGNAL_STYLE)
    line.append("  ")
    line.append("█" * filled, style="green")
    line.append("░" * (TOKEN_BAR_WIDTH - filled), style="dim")
    return line


def _args_summary(name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return ""
    if not isinstance(args, dict):
        return ""
    if name in ("write", "edit", "read", "view_image", "generate_image"):
        return str(args.get("path", ""))
    if name == "exec_command":
        return _clip(str(args.get("command", "")), 60)
    if name == "write_stdin":
        return f"session {args.get('session_id', '')}"
    if name == "compile":
        return ""
    return _clip(", ".join(f"{key}={value}" for key, value in args.items()), 60)


def _output_text(output: Any) -> str:
    """The text of a logged tool result."""
    if isinstance(output, list):
        return "\n".join(str(item.get("text") or "") for item in output if isinstance(item, dict))
    return str(output or "")


def _exec_summary(header: str) -> tuple[str, str]:
    """One line and a style for an exec result, read from the lines above its output."""
    if running := re.search(r"running with session ID (\d+)", header):
        return f"▷ exec running (session {running[1]})", "yellow"
    if "killed after" in header:
        return "✗ exec timed out", "red"
    code = re.search(r"exited with code (-?\d+)", header)
    wall = re.search(r"Wall time: ([\d.]+)", header)
    suffix = f" ({float(wall[1]):.1f}s)" if wall else ""
    return f"✓ exec rc={code[1] if code else '?'}{suffix}", "green" if code and code[
        1
    ] == "0" else "red"


def _format_cost(cost: float) -> str:
    return f"${cost:.6f}".rstrip("0").rstrip(".")


def _format_tokens(tokens: int) -> str:
    if tokens < 1_000:
        return str(tokens)
    if tokens < 1_000_000:
        return f"{tokens / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return f"{tokens / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
