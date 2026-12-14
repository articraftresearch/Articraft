"""Conversions shared by the model adapters."""

from __future__ import annotations

from typing import Any


def format_exception(exc: BaseException) -> str:
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message or repr(exc)}"


def response_value(source: Any, name: str, default: Any = None) -> Any:
    """Read a field from a JSON object or a provider SDK response."""
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def token_count(usage: Any, name: str) -> int:
    value = response_value(usage, name)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def system_instructions(messages: list[dict[str, Any]], provider: str) -> str:
    instructions: list[str] = []
    for message in messages:
        if "type" in message or message.get("role") != "system":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            raise TypeError(f"{provider}Model messages must use string content")
        instructions.append(content)
    return "\n\n".join(instructions)


def assistant_blocks(message: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    content = message.get("provider_content")
    if not isinstance(content, list):
        raise TypeError(f"{provider} assistant messages require provider_content")
    return [dict(block) for block in content if isinstance(block, dict)]
