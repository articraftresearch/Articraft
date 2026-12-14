from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
from collections.abc import Callable, Coroutine, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import articraft.agent.tools as tools
from articraft import package_dir
from articraft.agent import events
from articraft.agent.compaction import SUMMARY_MAX_OUTPUT_TOKENS, prepare_compaction
from articraft.agent.images import PreparedImage, prepare_image
from articraft.agent.protocols import ContextSummarizer, ImageGenerator, Model, Workspace
from articraft.agent.record import Record, append_conversation
from articraft.agent.tools import ToolContext
from articraft.agent.tools._exec import still_running
from articraft.settings import DEFAULT_MAX_TURNS

PROMPT_SLUG_MAX_LENGTH = 48
MAX_CONSECUTIVE_EMPTY_RESPONSES = 3
LOGGER = logging.getLogger(__name__)


class AgentConfig(BaseModel):
    max_turns: int = DEFAULT_MAX_TURNS
    output_path: Path | None = None


class Agent:
    def __init__(
        self,
        model: Model,
        workspace: Workspace,
        *,
        on_event: Callable[[events.Event], None] | None = None,
        image_generator: ImageGenerator | None = None,
        **kwargs: Any,
    ):
        self.config = AgentConfig(**kwargs)
        self.image_generator = image_generator
        self.model = model
        self.workspace = workspace
        self.messages: list[dict[str, Any]] = []
        self._on_event = on_event
        self._enabled_tool_names = set(tools.TOOLS)

    def _emit(self, event: events.Event) -> None:
        if self._on_event is not None:
            try:
                self._on_event(copy.deepcopy(event))
            except Exception:
                LOGGER.exception("generation event handler failed")

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        image_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run one generation and release the model exactly once."""
        data: dict[str, Any] | None = None
        try:
            data = await self._run(prompt, run_id=run_id, image_path=image_path)
            return data
        finally:
            # The agent owns the model for the whole run, including setup
            # failures. Teardown noise must not replace the generation outcome.
            if await _finish_cleanup(self.model.close(), label="model"):
                if data is not None:
                    run_dir = data.get("run")
                    if isinstance(run_dir, str):
                        _save_run_error(Path(run_dir) / "record.json", "generation cancelled")
                raise asyncio.CancelledError

    async def _run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        image_path: Path | None = None,
    ) -> dict[str, Any]:
        supports_images = bool(getattr(self.model, "supports_images", True))
        if image_path is not None and not supports_images:
            raise ValueError("The selected model does not support reference images.")
        image = prepare_image(image_path) if image_path is not None else None
        if self.image_generator is not None and not supports_images:
            raise ValueError("--image-gen requires a coding model that can inspect images")
        tool_schemas = tools.schemas(
            include_images=supports_images, image_gen=self.image_generator is not None
        )
        self._enabled_tool_names = {str(schema["name"]) for schema in tool_schemas}
        run_id, run_dir = _create_run(self.workspace, prompt, run_id)
        context = ToolContext(
            self.workspace, run_dir, run_dir / "workspace", image_generator=self.image_generator
        )
        record_path = run_dir / "record.json"
        try:
            return await self._run_created(
                prompt,
                image,
                run_id,
                run_dir,
                context,
                supports_images=supports_images,
                tool_schemas=tool_schemas,
            )
        except asyncio.CancelledError:
            _save_run_error(record_path, "generation cancelled")
            raise
        except Exception as exc:
            _save_run_error(record_path, f"generation failed: {type(exc).__name__}: {exc}")
            raise
        finally:
            if await _finish_cleanup(context.exec_sessions.aclose(), label="exec sessions"):
                _save_run_error(record_path, "generation cancelled")
                raise asyncio.CancelledError

    async def _run_created(
        self,
        prompt: str,
        image: PreparedImage | None,
        run_id: str,
        run_dir: Path,
        context: ToolContext,
        *,
        supports_images: bool,
        tool_schemas: list[dict[str, Any]],
    ) -> dict[str, Any]:
        conversation_path = run_dir / "conversation.jsonl"
        record_path = run_dir / "record.json"
        record = Record.load(record_path)
        record.status = "running"
        record.error = ""
        record.result = ""
        record.save(record_path)

        task = _read_prompt("task.md", include_images=supports_images).replace(
            "{{ prompt }}", prompt
        )
        task_message: dict[str, Any] = {"role": "user", "content": task}
        recorded_task = task_message
        if image is not None:
            saved_path = _save_input_image(run_dir, image)
            reference_path = _save_workspace_reference(context.workspace, image)
            task += (
                "\n\n<reference_image>\n"
                f"The prepared reference image is available at `{reference_path}` in the run "
                "workspace. Use normalized image coordinates with u right and v down when "
                "recording visual landmarks.\n"
                "</reference_image>"
            )
            task_message = {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": task},
                    image.content_item(),
                ],
            }
            recorded_task = {
                "role": "user",
                "content": task,
                "images": [image.metadata(saved_path)],
            }

        system = _read_prompt("system.md", include_images=supports_images)
        if self.image_generator is not None:
            system += f"\nImage generation model: {self.image_generator.model}\n"
            system += _read_prompt("image_gen.md")
        self.messages = [
            {
                "role": "system",
                "content": system,
            },
            {
                "role": "user",
                "content": _read_sdk_quickstart(
                    include_images=supports_images, image_gen=self.image_generator is not None
                ),
            },
            task_message,
        ]
        for message in [*self.messages[:-1], recorded_task]:
            append_conversation(conversation_path, message)

        model_config = getattr(self.model, "config", None)
        model_name = getattr(
            model_config,
            "selected_model",
            getattr(model_config, "openai_model", ""),
        )
        reasoning_effort = getattr(
            model_config,
            "selected_reasoning_effort",
            getattr(model_config, "reasoning_effort", ""),
        )
        context_window_tokens = int(getattr(self.model, "context_window_tokens", 0) or 0)
        self._emit(
            events.RunStarted(
                run_id,
                model_name,
                prompt,
                reasoning_effort,
                context_window_tokens,
            )
        )

        started = time.perf_counter()
        final_text = ""
        cost = 0.0
        token_usage: dict[str, int] = {}
        turn = 0
        hit_max_turns = False
        termination_error = ""
        consecutive_empty_responses = 0
        for turn in range(1, self.config.max_turns + 1):
            self._emit(events.TurnStarted(turn))
            summarizer = self.model if isinstance(self.model, ContextSummarizer) else None
            plan = (
                prepare_compaction(self.messages, context_window_tokens)
                if summarizer is not None
                else None
            )
            if plan is not None and summarizer is not None:
                try:
                    summary_response = await summarizer.summarize_context(
                        plan.summary_messages,
                        max_output_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
                    )
                    summary = str(summary_response.get("text") or "").strip()
                    if not summary:
                        raise ValueError("summary response did not contain text")
                except Exception as exc:
                    termination_error = f"context compaction failed: {type(exc).__name__}: {exc}"
                    break

                cost += _cost(summary_response)
                summary_usage = _token_usage(summary_response)
                token_usage = _add_token_usage(token_usage, summary_usage)
                _save_cost(run_dir, cost, token_usage)
                self.messages = plan.apply(self.messages, summary)
                append_conversation(
                    conversation_path,
                    plan.record(summary, summary_usage),
                )
                self._emit(events.ContextCompacted(plan.tokens_before))
            try:
                response = await self.model.query(self.messages, tools=tool_schemas)
            except Exception as exc:
                termination_error = f"model query failed: {type(exc).__name__}: {exc}"
                break
            cost += _cost(response)
            response_usage = _token_usage(response)
            token_usage = _add_token_usage(token_usage, response_usage)
            _save_cost(run_dir, cost, token_usage)
            text = str(response.get("text") or "")
            tool_calls = list(response.get("tool_calls") or [])
            assistant = {
                "role": "assistant",
                "content": text,
                "tool_calls": tool_calls,
                "token_usage": response_usage,
            }
            provider_content = response.get("provider_content")
            if isinstance(provider_content, list):
                assistant["provider_content"] = provider_content
            self.messages.append(assistant)
            append_conversation(conversation_path, assistant)
            self._emit(events.AssistantMessage(turn, text, tool_calls, response_usage))

            if not tool_calls:
                if text.strip():
                    consecutive_empty_responses = 0
                else:
                    consecutive_empty_responses += 1

                workspace_is_compiled = _latest_workspace_is_compiled(context)
                if text.strip() and workspace_is_compiled:
                    final_text = text
                    break

                if consecutive_empty_responses >= MAX_CONSECUTIVE_EMPTY_RESPONSES:
                    termination_error = (
                        "agent returned three consecutive responses with no visible text or "
                        "tool calls"
                    )
                    break
                if consecutive_empty_responses == 2:
                    _append_reminder(
                        self.messages,
                        conversation_path,
                        _empty_response_reminder(
                            context,
                            workspace_is_compiled=workspace_is_compiled,
                        ),
                    )
                elif workspace_is_compiled:
                    _append_reminder(
                        self.messages,
                        conversation_path,
                        _final_response_required_reminder(),
                    )
                else:
                    _append_reminder(
                        self.messages,
                        conversation_path,
                        _compile_required_reminder(context),
                    )
                continue

            consecutive_empty_responses = 0
            await self._run_tool_calls(context, tool_calls, conversation_path)
            if context.image_cost:
                cost += context.image_cost
                _save_cost(run_dir, cost, token_usage)
                context.image_cost = 0.0
        else:
            hit_max_turns = True

        workspace_is_compiled = _latest_workspace_is_compiled(context)
        record = Record.load(record_path)
        if termination_error:
            record.status = "error"
            record.error = termination_error
            record.result = ""
        elif hit_max_turns:
            record.status = "error"
            record.error = "agent hit max turns limit"
            record.result = ""
        elif final_text and workspace_is_compiled:
            try:
                result_path = _result_path(run_dir, context.successful_compile_result)
            except ValueError as exc:
                record.status = "error"
                record.error = str(exc)
                record.result = ""
            else:
                if result_path and run_dir.joinpath(result_path).is_file():
                    record.status = "success"
                    record.error = ""
                    record.result = result_path
                else:
                    record.status = "error"
                    record.error = "fresh compile did not produce a USDZ result"
                    record.result = ""
        else:
            record.status = "error"
            record.error = "agent stopped without a visible final response after a fresh compile"
            record.result = ""
        record.save(record_path)

        data = record.to_dict()
        data["message"] = final_text
        data["run"] = str(run_dir)
        compile_result = (
            context.successful_compile_result if workspace_is_compiled else context.compile_result
        )
        compile_report = compile_result.get("compile_report") if compile_result else None
        if isinstance(compile_report, dict):
            data["compile_report"] = compile_report
        if self.config.output_path:
            record.save(self.config.output_path)
        self._emit(
            events.RunFinished(
                status=str(data.get("status") or ""),
                run=str(run_dir),
                result=str(data.get("result") or ""),
                error=str(data.get("error") or ""),
                turns=turn,
                duration=round(time.perf_counter() - started, 4),
                cost=float(data.get("cost") or 0.0),
                token_usage=dict(data.get("token_usage") or {}),
            )
        )
        return data

    async def _run_tool_calls(
        self,
        context: ToolContext,
        tool_calls: list[dict[str, Any]],
        conversation_path: Path,
    ) -> None:
        batch: list[dict[str, Any]] = []
        for call in tool_calls:
            if _supports_parallel(call):
                batch.append(call)
                continue

            await self._run_tool_batch(context, batch, conversation_path)
            batch = []
            await self._run_tool_batch(context, [call], conversation_path)

        await self._run_tool_batch(context, batch, conversation_path)

    async def _run_tool_batch(
        self,
        context: ToolContext,
        tool_calls: list[dict[str, Any]],
        conversation_path: Path,
    ) -> None:
        if not tool_calls:
            return

        started = []
        for call in tool_calls:
            self._emit(
                events.ToolStarted(
                    str(call["id"]), str(call["name"]), str(call.get("arguments") or "{}")
                )
            )
            started.append(time.perf_counter())

        completed = await asyncio.gather(*(self._run_tool(context, call) for call in tool_calls))
        for call, (item, text, is_error), tool_started in zip(
            tool_calls,
            completed,
            started,
            strict=True,
        ):
            self.messages.append(item)
            # The log keeps the text the model read and leaves image payloads out.
            append_conversation(
                conversation_path,
                tools.result_item(str(call["id"]), text, is_error=is_error),
            )
            self._emit(
                events.ToolFinished(
                    str(call["id"]),
                    str(call["name"]),
                    text,
                    is_error,
                    round(time.perf_counter() - tool_started, 4),
                    None if is_error else _compile_details(context, str(call["name"]), text),
                )
            )

    async def _run_tool(
        self,
        context: ToolContext,
        call: dict[str, Any],
    ) -> tuple[dict[str, Any], str, bool]:
        """Run one tool call. Returns its conversation item, its text, and whether it failed."""
        name = str(call["name"])
        call_id = str(call["id"])
        try:
            if name not in self._enabled_tool_names:
                raise ValueError(f"tool is not available for this model: {name}")
            live_sessions = context.exec_sessions.live_ids()
            if live_sessions and name != "write_stdin":
                raise ValueError(still_running(live_sessions[0], f"calling {name}"))
            result = await tools.get(name).run(context, _arguments(call))
        except Exception as exc:
            text = f"Error: {exc}"
            return tools.result_item(call_id, text, is_error=True), text, True
        if isinstance(result, tools.ToolResult):
            item = tools.result_item(call_id, result.text, content_items=result.content_items)
            return item, result.text, False
        return tools.result_item(call_id, result), result, False


def _compile_details(context: ToolContext, name: str, text: str) -> dict[str, Any] | None:
    """Give the TUI full compile details without adding them to model context."""
    if name != "compile":
        return None
    for result in (context.successful_compile_result, context.compile_result):
        report = result.get("compile_report") if result else None
        if isinstance(report, dict) and report.get("signals_text") == text:
            return dict(result or {})
    return None


async def _finish_cleanup(
    cleanup: Coroutine[Any, Any, Any],
    *,
    label: str,
) -> bool:
    """Run teardown to completion and report cancellation after it finishes."""
    task = asyncio.create_task(cleanup)
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
            return cancelled
        except asyncio.CancelledError:
            cancelled = True
            if task.cancelled():
                return True
        except Exception:
            LOGGER.exception("failed to close %s during run cleanup", label)
            return cancelled


def _save_run_error(path: Path, error: str) -> None:
    """Best-effort terminalization without masking the original failure."""
    try:
        record = Record.load(path)
        record.status = "error"
        record.error = error
        record.result = ""
        record.save(path)
    except Exception:
        LOGGER.exception("failed to save terminal run status at %s", path)


def _create_run(
    workspace: Workspace,
    prompt: str,
    run_id: str | None,
) -> tuple[str, Path]:
    """Create an explicit run exactly, or atomically suffix an automatic id."""
    if run_id is not None:
        return run_id, workspace.create_run(run_id)

    base = _run_id_for_prompt(prompt)
    attempt = 1
    while True:
        candidate = base if attempt == 1 else f"{base}-{attempt}"
        try:
            return candidate, workspace.create_run(candidate)
        except FileExistsError:
            attempt += 1


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = call.get("arguments") or "{}"
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("tool arguments must be a JSON object")
    return payload


def _supports_parallel(call: dict[str, Any]) -> bool:
    try:
        name = str(call["name"])
        if name in {"write", "edit", "exec_command", "write_stdin", "compile"}:
            return False
        return tools.get(name).supports_parallel
    except (KeyError, ValueError):
        return False


def _latest_workspace_is_compiled(context: ToolContext) -> bool:
    if context.exec_sessions.live_ids():
        return False
    return context.refresh_compile_freshness()


def _has_successful_compile(context: ToolContext) -> bool:
    return context.successful_compile_result is not None


def _compile_required_reminder(context: ToolContext) -> str:
    if live_sessions := context.exec_sessions.live_ids():
        return (
            "<compile_required>\n"
            f"exec_command session {live_sessions[0]} is still running.\n"
            "Use `write_stdin` until it exits, then run `compile` before concluding.\n"
            "</compile_required>"
        )
    reason = (
        "The workspace has changed since the last successful compile."
        if _has_successful_compile(context)
        else "No successful compile has completed yet."
    )
    return f"<compile_required>\n{reason}\nRun `compile` before concluding.\n</compile_required>"


def _final_response_required_reminder() -> str:
    return (
        "<final_response_required>\n"
        "The latest workspace has already compiled successfully.\n"
        "Return a visible final response, or call a tool if further work is needed.\n"
        "</final_response_required>"
    )


def _empty_response_reminder(
    context: ToolContext,
    *,
    workspace_is_compiled: bool,
) -> str:
    if workspace_is_compiled:
        tag = "final_response_required"
        state = "The latest workspace has already compiled successfully."
        action = "Return a visible final response now, or call a tool if further work is needed."
    elif live_sessions := context.exec_sessions.live_ids():
        tag = "compile_required"
        state = f"exec_command session {live_sessions[0]} is still running."
        action = "Use `write_stdin` until it exits, then run `compile` before concluding."
    else:
        tag = "compile_required"
        state = (
            "The workspace has changed since the last successful compile."
            if _has_successful_compile(context)
            else "No successful compile has completed yet."
        )
        action = "Complete the workspace changes and run `compile` before concluding."
    return (
        f"<{tag}>\n"
        "Your previous response produced no visible text and no tool calls.\n"
        "Do not continue with reasoning-only output.\n"
        f"{action}\n"
        f"{state}\n"
        f"</{tag}>"
    )


def _append_reminder(messages: list[dict[str, Any]], path: Path, content: str) -> None:
    reminder = {"role": "user", "content": content}
    messages.append(reminder)
    append_conversation(path, reminder)


def _result_path(run_dir: Path, compile_result: Mapping[str, Any] | None) -> str:
    raw = compile_result.get("usdz") if compile_result else None
    if not raw:
        return ""
    path = Path(str(raw))
    path = path if path.is_absolute() else run_dir / path
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("compiled USDZ path must stay inside the run directory") from exc


def _save_cost(run_dir: Path, cost: float, token_usage: dict[str, int]) -> None:
    record = Record.load(run_dir / "record.json")
    record.cost = round(cost, 8)
    record.token_usage = dict(token_usage)
    record.save(run_dir / "record.json")


def _cost(response: dict[str, Any]) -> float:
    try:
        return float(response.get("cost") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _token_usage(response: dict[str, Any]) -> dict[str, int]:
    usage = response.get("token_usage")
    if not isinstance(usage, dict):
        return {}
    return {str(key): int(value) for key, value in usage.items()}


def _add_token_usage(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    keys = left.keys() | right.keys()
    return {key: left.get(key, 0) + right.get(key, 0) for key in keys}


def _read_prompt(name: str, *, include_images: bool = True) -> str:
    prompt = (package_dir / "prompts" / name).read_text(encoding="utf-8")
    if include_images:
        return prompt.replace("<image_prompt>\n", "").replace("</image_prompt>\n", "")
    return re.sub(r"<image_prompt>\n.*?</image_prompt>\n?", "", prompt, flags=re.DOTALL)


def _save_input_image(run_dir: Path, image: PreparedImage) -> str:
    relative = Path("input") / f"reference{image.suffix}"
    path = run_dir / relative
    path.parent.mkdir()
    path.write_bytes(image.data)
    return relative.as_posix()


def _save_workspace_reference(workspace: Path, image: PreparedImage) -> str:
    relative = Path("reference").with_suffix(image.suffix)
    workspace.joinpath(relative).write_bytes(image.data)
    return relative.as_posix()


def _read_sdk_quickstart(*, include_images: bool = True, image_gen: bool = False) -> str:
    quickstart = (package_dir / "sdk" / "docs" / "common" / "00_quickstart.md").read_text(
        encoding="utf-8"
    )
    if not image_gen:
        quickstart = quickstart.replace(
            "- Read `docs/sdk/common/39_textures.md` for artwork and UV maps.\n", ""
        )
    if not include_images:
        quickstart = quickstart.replace(
            "- Visual views and report artifacts: `docs/sdk/common/45_visual_evidence.md`.\n",
            "",
        )
    return (
        "<sdk_quickstart>\n"
        "This SDK quickstart is preloaded for the run. Use it as the first "
        "reference. Before writing code, inspect the current script and survey "
        "the relevant SDK pages across plausible build123d and mesh approaches. "
        "Use parallel reads and image views when comparing independent references. Do not stop "
        "at the first workable API.\n\n"
        f"{quickstart.rstrip()}\n"
        "</sdk_quickstart>"
    )


def _run_id_for_prompt(prompt: str, *, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}-{_prompt_slug(prompt)}"


def _prompt_slug(prompt: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")
    slug = slug[:PROMPT_SLUG_MAX_LENGTH].strip("-")
    return slug or "prompt"
