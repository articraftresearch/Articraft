from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from anthropic.types.beta import BetaFallbackBlock

from articraft.agent.provider.anthropic import (
    AnthropicModel,
    _response_cost,
    _response_token_usage,
    anthropic_api_key_value,
    context_window_tokens_for,
)
from articraft.errors import ModelError
from articraft.settings import DEFAULT_ANTHROPIC_MODEL, Settings, get_settings


def run(awaitable):
    return asyncio.get_event_loop().run_until_complete(awaitable)


class FakeMessages:
    def __init__(self, responses: list[Any]):
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: list[Any]):
        self.messages = FakeMessages(responses)
        self.beta = SimpleNamespace(messages=self.messages)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def text_response(
    text: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> Any:
    return SimpleNamespace(
        content=[{"type": "text", "text": text}],
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        ),
    )


def compaction_response(
    text: str | None,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> Any:
    return SimpleNamespace(
        content=[
            {
                "type": "compaction",
                "content": text,
                "encrypted_content": None,
            }
        ],
        stop_reason="compaction",
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )


def tool_use_response(name: str, tool_input: dict[str, Any], *, call_id: str) -> Any:
    return SimpleNamespace(
        content=[
            {
                "type": "thinking",
                "thinking": "",
                "signature": "signed-thinking",
            },
            {
                "type": "tool_use",
                "id": call_id,
                "name": name,
                "input": tool_input,
            },
        ],
    )


def anthropic_model(
    responses: list[Any],
    **kwargs: Any,
) -> tuple[AnthropicModel, FakeClient]:
    kwargs.setdefault("provider", "anthropic")
    kwargs.setdefault("anthropic_api_key", "anthropic-test")
    kwargs.setdefault("anthropic_model", DEFAULT_ANTHROPIC_MODEL)
    client = FakeClient(responses)
    return AnthropicModel(Settings(**kwargs), client=client), client


def add_tool_results(
    messages: list[dict[str, Any]],
    response: dict[str, Any],
    *results: tuple[str, Any],
) -> None:
    messages.append(
        {
            "role": "assistant",
            "content": response["text"],
            "tool_calls": response["tool_calls"],
            "provider_content": response["provider_content"],
        }
    )
    messages.extend(
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": output,
        }
        for call_id, output in results
    )


@pytest.mark.parametrize(
    ("model_name", "expected_cost"),
    [
        ("claude-fable-5-2", 0.00981),
        ("claude-opus-5-5", 0.00491),
        ("claude-sonnet-5-5", 0.002455),
        ("claude-haiku-5-5", 0.000123),
    ],
)
def test_anthropic_model_sends_messages_tools_and_returns_text_and_cost(
    model_name: str, expected_cost: float
) -> None:
    model, client = anthropic_model(
        [
            text_response(
                "result",
                input_tokens=1_000,
                output_tokens=20,
                cache_creation_input_tokens=100,
                cache_read_input_tokens=50,
            )
        ],
        anthropic_model=model_name,
    )
    tool = {
        "type": "function",
        "name": "write",
        "description": "write a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        "strict": False,
    }

    result = run(
        model.query(
            [
                {"role": "system", "content": "write clean code"},
                {"role": "user", "content": "build a hinge"},
            ],
            tools=[tool],
        )
    )

    assert result["text"] == "result"
    assert result["tool_calls"] == []
    assert result["provider_content"] == [{"type": "text", "text": "result"}]
    assert result["cost"] == expected_cost
    assert result["token_usage"] == {
        "input_tokens": 1_000,
        "output_tokens": 20,
        "cache_creation_input_tokens": 100,
        "cache_creation_5m_input_tokens": 100,
        "cache_creation_1h_input_tokens": 0,
        "cache_read_input_tokens": 50,
        "cached_input_tokens": 50,
        "total_tokens": 1_170,
    }
    request = client.messages.requests[0]
    assert request["model"] == model_name
    assert request["max_tokens"] == 128_000
    assert request["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert request["output_config"] == {"effort": "high"}
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["fallbacks"] == "default"
    assert request["system"] == "write clean code"
    assert request["messages"] == [{"role": "user", "content": "build a hinge"}]
    assert request["tools"] == [
        {
            "name": "write",
            "description": "write a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            "strict": False,
        }
    ]


def test_anthropic_model_records_real_sdk_blocks_without_null_fields() -> None:
    model, _client = anthropic_model(
        [SimpleNamespace(content=[anthropic.types.TextBlock(text="done", type="text")])]
    )

    result = run(model.query([{"role": "user", "content": "build"}]))

    assert result["provider_content"] == [{"type": "text", "text": "done"}]


@pytest.mark.parametrize("model_name", ["claude-fable-5-2", "claude-opus-5-5"])
def test_anthropic_model_preserves_all_thinking_across_tool_rounds(model_name: str) -> None:
    first_content = [
        {
            "type": "thinking",
            "thinking": "",
            "signature": "first-signature",
        },
        {"type": "text", "text": "I will inspect the file."},
        {
            "type": "tool_use",
            "id": "call_read",
            "name": "read",
            "input": {"path": "main.py"},
        },
    ]
    second_content = [
        {
            "type": "redacted_thinking",
            "data": "redacted-thinking-data",
        },
        {
            "type": "thinking",
            "thinking": "",
            "signature": "second-signature",
        },
        {
            "type": "tool_use",
            "id": "call_compile",
            "name": "compile",
            "input": {},
        },
    ]
    model, client = anthropic_model(
        [
            SimpleNamespace(content=first_content),
            SimpleNamespace(content=second_content),
            text_response("done"),
        ],
        anthropic_model=model_name,
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": "build"}]

    first = run(model.query(messages, tools=[]))
    assert first["tool_calls"] == [
        {"id": "call_read", "name": "read", "arguments": '{"path": "main.py"}'}
    ]
    assert first["provider_content"] == first_content
    add_tool_results(messages, first, ("call_read", '{"result": "file contents"}'))
    second = run(model.query(messages, tools=[]))
    add_tool_results(messages, second, ("call_compile", '{"result": {"status": "success"}}'))

    run(model.query(messages, tools=[]))

    third_messages = client.messages.requests[2]["messages"]
    assert third_messages == [
        {"role": "user", "content": "build"},
        {"role": "assistant", "content": first_content},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_read",
                    "content": '{"result": "file contents"}',
                }
            ],
        },
        {"role": "assistant", "content": second_content},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_compile",
                    "content": '{"result": {"status": "success"}}',
                }
            ],
        },
    ]


def test_anthropic_summary_request() -> None:
    model, client = anthropic_model(
        [compaction_response("checkpoint", input_tokens=100, output_tokens=20)]
    )

    result = run(
        model.summarize_context(
            [
                {"role": "system", "content": "summarize"},
                {"role": "user", "content": "old work"},
            ],
            max_output_tokens=8_192,
        )
    )

    assert result["text"] == "checkpoint"
    request = client.messages.requests[0]
    assert request["max_tokens"] == 8_192
    assert request["system"] == "summarize"
    assert request["betas"] == ["compact-2026-01-12"]
    assert request["context_management"] == {
        "edits": [
            {
                "type": "compact_20260112",
                "trigger": {"type": "input_tokens", "value": 50_000},
                "pause_after_compaction": True,
                "instructions": "summarize",
            }
        ]
    }
    assert "tools" not in request
    assert "cache_control" not in request


def test_anthropic_compaction_becomes_plain_replayable_checkpoint() -> None:
    model, client = anthropic_model(
        [
            compaction_response("checkpoint", input_tokens=100, output_tokens=20),
            text_response("done"),
        ]
    )

    summary = run(
        model.summarize_context(
            [
                {"role": "system", "content": "summarize"},
                {"role": "user", "content": "old work"},
            ],
            max_output_tokens=8_192,
        )
    )
    run(
        model.query(
            [
                {"role": "system", "content": "build cleanly"},
                {"role": "user", "content": summary["text"]},
            ]
        )
    )

    replay = client.messages.requests[1]
    assert replay["messages"] == [{"role": "user", "content": "checkpoint"}]
    assert replay["betas"] == ["server-side-fallback-2026-07-01"]
    assert "context_management" not in replay


def test_anthropic_summary_falls_back_to_text_below_native_trigger() -> None:
    model, _client = anthropic_model([text_response("checkpoint")])

    result = run(
        model.summarize_context(
            [{"role": "user", "content": "short old work"}],
            max_output_tokens=8_192,
        )
    )

    assert result["text"] == "checkpoint"


def test_anthropic_summary_rejects_empty_native_compaction() -> None:
    model, _client = anthropic_model([compaction_response(None)])

    with pytest.raises(ModelError, match="did not contain a checkpoint"):
        run(
            model.summarize_context(
                [{"role": "user", "content": "old work"}],
                max_output_tokens=8_192,
            )
        )


def test_anthropic_model_groups_consecutive_tool_results() -> None:
    tool_calls = [
        {
            "type": "tool_use",
            "id": "call_write",
            "name": "write",
            "input": {"path": "main.py"},
        },
        {
            "type": "tool_use",
            "id": "call_compile",
            "name": "compile",
            "input": {},
        },
    ]
    model, client = anthropic_model([SimpleNamespace(content=tool_calls), text_response("done")])
    messages: list[dict[str, Any]] = [{"role": "user", "content": "build"}]

    first = run(model.query(messages, tools=[]))
    add_tool_results(
        messages,
        first,
        ("call_write", '{"ok": true}'),
        ("call_compile", '{"status": "success"}'),
    )
    run(model.query(messages, tools=[]))

    assert client.messages.requests[1]["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_write",
                "content": '{"ok": true}',
            },
            {
                "type": "tool_result",
                "tool_use_id": "call_compile",
                "content": '{"status": "success"}',
            },
        ],
    }


def test_anthropic_model_sends_initial_reference_image() -> None:
    model, client = anthropic_model([text_response("done")])

    run(
        model.query(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "reconstruct this"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,aW1hZ2U=",
                            "detail": "original",
                        },
                    ],
                },
            ],
            tools=[],
        )
    )

    assert client.messages.requests[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "reconstruct this"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "aW1hZ2U=",
                    },
                },
            ],
        }
    ]


def test_anthropic_model_sends_typed_image_tool_output() -> None:
    model, client = anthropic_model(
        [
            tool_use_response("view_image", {"path": "image.png"}, call_id="call_image"),
            text_response("done"),
        ]
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": "inspect"}]
    first = run(model.query(messages, tools=[]))
    add_tool_results(
        messages,
        first,
        (
            "call_image",
            [
                {"type": "input_text", "text": '{"result": {"path": "image.png"}}'},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aW1hZ2U=",
                    "detail": "high",
                },
            ],
        ),
    )
    run(model.query(messages, tools=[]))

    assert client.messages.requests[1]["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_image",
                "content": [
                    {"type": "text", "text": '{"result": {"path": "image.png"}}'},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "aW1hZ2U=",
                        },
                    },
                ],
            }
        ],
    }


def test_anthropic_model_marks_tool_errors() -> None:
    model, client = anthropic_model(
        [
            tool_use_response("write", {"path": "main.py"}, call_id="call_write"),
            text_response("done"),
        ]
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": "build"}]
    first = run(model.query(messages, tools=[]))
    add_tool_results(messages, first, ("call_write", "Error: write failed"))
    messages[-1]["is_error"] = True
    run(model.query(messages, tools=[]))

    assert client.messages.requests[1]["messages"][-1]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "call_write",
        "content": "Error: write failed",
        "is_error": True,
    }


@pytest.mark.parametrize(
    ("model_name", "expected_cost"),
    [("claude-fable-5-2", 0.010605), ("claude-opus-5-5", 0.005305)],
)
def test_anthropic_model_prices_mixed_cache_durations(
    model_name: str, expected_cost: float
) -> None:
    usage = {
        "input_tokens": 1_000,
        "output_tokens": 20,
        "cache_creation_input_tokens": 150,
        "cache_creation_5m_input_tokens": 100,
        "cache_creation_1h_input_tokens": 50,
        "cache_read_input_tokens": 25,
    }

    assert _response_cost(model_name, usage) == expected_cost


def test_anthropic_model_reads_cache_duration_breakdown() -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=1_000,
            output_tokens=20,
            cache_creation_input_tokens=150,
            cache_creation=SimpleNamespace(
                ephemeral_5m_input_tokens=100,
                ephemeral_1h_input_tokens=50,
            ),
            cache_read_input_tokens=25,
        )
    )

    assert _response_token_usage(response) == {
        "input_tokens": 1_000,
        "output_tokens": 20,
        "cache_creation_input_tokens": 150,
        "cache_creation_5m_input_tokens": 100,
        "cache_creation_1h_input_tokens": 50,
        "cache_read_input_tokens": 25,
        "cached_input_tokens": 25,
        "total_tokens": 1_195,
    }


def test_anthropic_model_aggregates_native_compaction_iterations() -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=30,
            output_tokens=5,
            cache_creation_input_tokens=7,
            cache_read_input_tokens=3,
            iterations=[
                SimpleNamespace(
                    type="compaction",
                    input_tokens=100,
                    output_tokens=20,
                    cache_creation_input_tokens=99,
                    cache_creation=SimpleNamespace(
                        ephemeral_5m_input_tokens=4,
                        ephemeral_1h_input_tokens=6,
                    ),
                    cache_read_input_tokens=5,
                ),
                SimpleNamespace(
                    type="message",
                    input_tokens=30,
                    output_tokens=5,
                    cache_creation_input_tokens=7,
                    cache_read_input_tokens=3,
                ),
            ],
        )
    )

    assert _response_token_usage(response) == {
        "input_tokens": 130,
        "output_tokens": 25,
        "cache_creation_input_tokens": 17,
        "cache_creation_5m_input_tokens": 11,
        "cache_creation_1h_input_tokens": 6,
        "cache_read_input_tokens": 8,
        "cached_input_tokens": 8,
        "total_tokens": 180,
    }


def test_anthropic_haiku_changes_rate_card_past_100k_prompt_tokens() -> None:
    usage = {"input_tokens": 90_000, "cache_read_input_tokens": 10_000, "output_tokens": 1_000}

    assert _response_cost("claude-haiku-5-5", usage) == 0.0096
    # Cache reads count toward the prompt length, and the whole request moves to the higher card.
    assert _response_cost("claude-haiku-5-5", {**usage, "input_tokens": 90_001}) == 0.0480005
    assert _response_cost("claude-sonnet-5-5", {**usage, "input_tokens": 90_001}) == 0.191002


def test_anthropic_refusal_names_the_category() -> None:
    refusal = SimpleNamespace(
        content=[],
        stop_reason="refusal",
        stop_details=SimpleNamespace(category="cyber", explanation="Blocked by policy."),
    )
    model, _client = anthropic_model([refusal, SimpleNamespace(content=[], stop_reason="refusal")])

    with pytest.raises(ModelError, match=r"declined the request \(category: cyber\): Blocked"):
        run(model.query([{"role": "user", "content": "build"}]))
    with pytest.raises(ModelError, match=r"declined the request \(category: unspecified\)$"):
        run(model.query([{"role": "user", "content": "build"}]))


def test_anthropic_replays_a_fallback_block_under_its_wire_names() -> None:
    fallback = BetaFallbackBlock.model_validate(
        {
            "type": "fallback",
            "from": {"model": "claude-fable-5-2"},
            "to": {"model": "claude-opus-5"},
            "trigger": {"type": "refusal", "category": "bio"},
        }
    )
    model, _client = anthropic_model(
        [SimpleNamespace(content=[fallback, {"type": "text", "text": "done"}])]
    )

    result = run(model.query([{"role": "user", "content": "build"}]))

    assert result["provider_content"][0] == {
        "type": "fallback",
        "from": {"model": "claude-fable-5-2"},
        "to": {"model": "claude-opus-5"},
        "trigger": {"type": "refusal", "category": "bio"},
    }


def test_anthropic_drops_thinking_from_turns_kept_across_a_checkpoint() -> None:
    thinking = {"type": "thinking", "thinking": "", "signature": "bound-to-the-old-transcript"}
    call = {"type": "tool_use", "id": "call_read", "name": "read", "input": {"path": "main.py"}}
    model, client = anthropic_model([text_response("done")])

    run(
        model.query(
            [
                {"role": "user", "content": "checkpoint"},
                {"role": "assistant", "provider_content": [thinking], "before_checkpoint": True},
                {"role": "user", "content": "continue"},
                {
                    "role": "assistant",
                    "provider_content": [thinking, call],
                    "before_checkpoint": True,
                },
                {"type": "function_call_output", "call_id": "call_read", "output": "contents"},
                {
                    "role": "assistant",
                    "provider_content": [thinking, {"type": "text", "text": "ok"}],
                },
                {"role": "user", "content": "go on"},
            ]
        )
    )

    # The thinking-only turn has nothing left to send. Thinking made after the checkpoint stays.
    assert client.messages.requests[0]["messages"] == [
        {"role": "user", "content": "checkpoint"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": [call]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_read", "content": "contents"}],
        },
        {"role": "assistant", "content": [thinking, {"type": "text", "text": "ok"}]},
        {"role": "user", "content": "go on"},
    ]


def test_anthropic_model_passes_unrecognized_model_to_provider() -> None:
    model, client = anthropic_model(
        [text_response("done")],
        anthropic_model="claude-future-preview",
    )

    result = run(model.query([{"role": "user", "content": "build"}]))

    assert client.messages.requests[0]["model"] == "claude-future-preview"
    assert model.context_window_tokens == 0
    assert result["cost"] == 0.0


def test_anthropic_model_exposes_conservative_context_window() -> None:
    model, _client = anthropic_model([text_response("done")])

    assert model.context_window_tokens == 272_000
    assert context_window_tokens_for("claude-fable-5-2") == 272_000
    assert context_window_tokens_for("claude-opus-5-5") == 272_000
    assert context_window_tokens_for("claude-sonnet-5-5") == 272_000
    assert context_window_tokens_for("claude-haiku-5-5") == 272_000
    assert context_window_tokens_for("claude-sonnet-5") is None
    assert context_window_tokens_for("claude-haiku-4-5") is None


def test_anthropic_model_configures_sdk_retries_and_timeout(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    client = SimpleNamespace()

    def create_client(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return client

    monkeypatch.setattr(anthropic, "AsyncAnthropic", create_client)
    model = AnthropicModel(
        Settings(
            provider="anthropic",
            anthropic_api_key="anthropic-test",
            anthropic_max_attempts=4,
        )
    )

    assert model._client_or_create() is client
    assert captured == {
        "api_key": "anthropic-test",
        "max_retries": 3,
        "timeout": 3600.0,
    }


def test_anthropic_model_wraps_provider_errors() -> None:
    class AuthError(Exception):
        status_code = 401

    model, client = anthropic_model([AuthError("bad key")])

    with pytest.raises(ModelError, match=r"Anthropic request failed: AuthError.*bad key"):
        run(model.query([{"role": "user", "content": "build"}]))

    assert len(client.messages.requests) == 1


def test_anthropic_model_loads_dotenv_key(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    get_settings.cache_clear()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    tmp_path.joinpath(".env").write_text(
        "\n".join(
            [
                "ARTICRAFT_PROVIDER=anthropic",
                "ANTHROPIC_API_KEY=anthropic-test",
                "ARTICRAFT_ANTHROPIC_MODEL=claude-opus-5-5",
            ]
        )
    )

    settings = get_settings()

    assert settings.provider == "anthropic"
    assert settings.anthropic_model == "claude-opus-5-5"
    assert anthropic_api_key_value(settings) == "anthropic-test"
