from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from harness import GOOD_MAIN_PY, run

from articraft.agent import Agent
from articraft.agent.provider import create_model
from articraft.agent.provider.openrouter import OpenRouterModel
from articraft.agent.record import read_conversation
from articraft.agent.workspace import LocalWorkspace
from articraft.errors import ModelError
from articraft.settings import DEFAULT_OPENROUTER_MODEL, Settings, get_settings


def response(
    *,
    text: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    reasoning: str | None = None,
    reasoning_details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": "gen-test",
        "model": "vendor/arbitrary-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": tool_calls or [],
                    **({"reasoning": reasoning} if reasoning is not None else {}),
                    **(
                        {"reasoning_details": reasoning_details}
                        if reasoning_details is not None
                        else {}
                    ),
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        **({"usage": usage} if usage is not None else {}),
    }


def function_call(name: str, arguments: dict[str, Any], *, call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def model_with_responses(
    responses: list[dict[str, Any] | httpx.Response | BaseException],
    **settings: Any,
) -> tuple[OpenRouterModel, httpx.AsyncClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    settings.setdefault("provider", "openrouter")
    settings.setdefault("openrouter_api_key", "or-test")
    settings.setdefault("openrouter_model", "vendor/arbitrary-model")
    return OpenRouterModel(Settings(**settings), client=client), client, requests


def request_json(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


def test_openrouter_model_sends_messages_tools_and_returns_usage_and_cost() -> None:
    usage = {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
        "prompt_tokens_details": {"cached_tokens": 20},
        "cost": 0.0042,
    }
    model, client, requests = model_with_responses(
        [response(text="done", usage=usage)],
        openrouter_http_referer="https://articraft.example",
        openrouter_app_title="articraft",
        openrouter_request_timeout_seconds=45,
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

    assert result["text"] == "done"
    assert result["tool_calls"] == []
    assert result["cost"] == 0.0042
    assert result["token_usage"] == {
        "input_tokens": 120,
        "cached_input_tokens": 20,
        "output_tokens": 30,
        "total_tokens": 150,
    }
    assert result["response"]["id"] == "gen-test"
    request = requests[0]
    assert request.url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer or-test"
    assert request.headers["HTTP-Referer"] == "https://articraft.example"
    assert request.headers["X-OpenRouter-Title"] == "articraft"
    assert request.extensions["timeout"] == {
        "connect": 45,
        "read": 45,
        "write": 45,
        "pool": 45,
    }
    assert request_json(request) == {
        "model": "vendor/arbitrary-model",
        "messages": [
            {"role": "system", "content": "write clean code"},
            {"role": "user", "content": "build a hinge"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "description": "write a file",
                    "parameters": tool["parameters"],
                    "strict": False,
                },
            }
        ],
    }
    run(model.close())
    assert client.is_closed
    run(model.close())


def test_openrouter_model_converts_multiple_tool_calls_and_results() -> None:
    reasoning_details = [
        {
            "type": "reasoning.text",
            "text": "I should write the file first.",
            "id": "reasoning-1",
            "format": "unknown",
            "index": 0,
        }
    ]
    first_calls = [
        function_call("write", {"path": "main.py"}, call_id="call_write"),
        function_call("compile", {}, call_id="call_compile"),
    ]
    model, _, requests = model_with_responses(
        [
            response(
                tool_calls=first_calls,
                reasoning="I should write the file first.",
                reasoning_details=reasoning_details,
            ),
            response(text="done"),
        ]
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": "build"}]

    first = run(model.query(messages, tools=[]))
    assert first["tool_calls"] == [
        {"id": "call_write", "name": "write", "arguments": '{"path": "main.py"}'},
        {"id": "call_compile", "name": "compile", "arguments": "{}"},
    ]
    assert first["provider_content"] == [
        {
            "type": "openrouter_reasoning",
            "reasoning": "I should write the file first.",
            "reasoning_details": reasoning_details,
        }
    ]

    messages.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": first["tool_calls"],
                "provider_content": first["provider_content"],
            },
            {
                "type": "function_call_output",
                "call_id": "call_write",
                "output": '{"result": {"path": "main.py"}}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_compile",
                "output": [{"type": "input_text", "text": '{"status": "success"}'}],
            },
        ]
    )
    second = run(model.query(messages, tools=[]))

    assert second["text"] == "done"
    assert request_json(requests[1])["messages"] == [
        {"role": "user", "content": "build"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": first_calls,
            "reasoning": "I should write the file first.",
            "reasoning_details": reasoning_details,
        },
        {
            "role": "tool",
            "tool_call_id": "call_write",
            "content": '{"result": {"path": "main.py"}}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_compile",
            "content": '{"status": "success"}',
        },
    ]


def test_openrouter_model_runs_full_generate_compile_loop(tmp_path: Path) -> None:
    model, client, requests = model_with_responses(
        [
            response(
                tool_calls=[
                    function_call(
                        "write",
                        {"path": "main.py", "content": GOOD_MAIN_PY},
                        call_id="call_write",
                    )
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
            ),
            response(
                tool_calls=[function_call("compile", {}, call_id="call_compile")],
                usage={"prompt_tokens": 200, "completion_tokens": 10, "cost": 0.002},
            ),
            response(
                text="done",
                usage={"prompt_tokens": 300, "completion_tokens": 5, "cost": 0.003},
            ),
        ]
    )
    agent = Agent(model, LocalWorkspace(output_dir=tmp_path), max_turns=3)

    result = run(agent.run("a box", run_id="openrouter-box"))

    assert result["status"] == "success"
    assert result["cost"] == 0.006
    assert result["token_usage"] == {
        "input_tokens": 600,
        "cached_input_tokens": 0,
        "output_tokens": 35,
        "total_tokens": 635,
    }
    assert len(requests) == 3
    assert request_json(requests[1])["messages"][-1]["role"] == "tool"
    assert request_json(requests[2])["messages"][-1]["role"] == "tool"
    assert client.is_closed


@pytest.mark.parametrize(
    ("configured_limit", "requested_limit", "expected_limit"),
    [(None, 8_192, 8_192), (5_120, 8_192, 5_120), (5_120, 1_024, 1_024)],
)
def test_openrouter_model_summarizes_context_without_tools(
    monkeypatch: pytest.MonkeyPatch,
    configured_limit: int | None,
    requested_limit: int,
    expected_limit: int,
) -> None:
    setting = "ARTICRAFT_OPENROUTER_SUMMARY_MAX_OUTPUT_TOKENS"
    if configured_limit is None:
        monkeypatch.delenv(setting, raising=False)
    else:
        monkeypatch.setenv(setting, str(configured_limit))
    model, _client, requests = model_with_responses(
        [
            response(
                text="checkpoint",
                usage={"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.004},
            )
        ]
    )

    result = run(
        model.summarize_context(
            [
                {"role": "system", "content": "summarize"},
                {"role": "user", "content": "<task>a box</task>"},
            ],
            max_output_tokens=requested_limit,
        )
    )

    body = request_json(requests[0])
    assert body["max_tokens"] == expected_limit
    assert "tools" not in body
    assert body["messages"][0] == {"role": "system", "content": "summarize"}
    assert result == {
        "text": "checkpoint",
        "token_usage": {
            "input_tokens": 900,
            "cached_input_tokens": 0,
            "output_tokens": 40,
            "total_tokens": 940,
        },
        "cost": 0.004,
    }
    run(model.close())


@pytest.mark.parametrize(
    "reasoning",
    [
        {"reasoning": "The lid needs a hinge first."},
        {"reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}]},
    ],
)
def test_openrouter_model_returns_reasoning_only_response(reasoning: dict[str, Any]) -> None:
    model, _client, _requests = model_with_responses([response(text="", **reasoning)])

    result = run(model.query([{"role": "user", "content": "hello"}]))

    assert result["text"] == ""
    assert result["tool_calls"] == []
    assert result["provider_content"] == [{"type": "openrouter_reasoning", **reasoning}]
    run(model.close())


def test_openrouter_model_reasoning_only_turn_does_not_end_the_run(tmp_path: Path) -> None:
    model, client, requests = model_with_responses(
        [
            response(text="", reasoning="The lid needs a hinge first."),
            response(
                tool_calls=[
                    function_call(
                        "write",
                        {"path": "main.py", "content": GOOD_MAIN_PY},
                        call_id="call_write",
                    )
                ]
            ),
            response(tool_calls=[function_call("compile", {}, call_id="call_compile")]),
            response(text="done"),
        ]
    )
    agent = Agent(model, LocalWorkspace(output_dir=tmp_path), max_turns=4)

    result = run(agent.run("a box", run_id="openrouter-reasoning-only"))

    assert result["status"] == "success"
    assert len(requests) == 4
    replayed = [m for m in request_json(requests[1])["messages"] if m["role"] == "assistant"]
    assert replayed[-1] == {
        "role": "assistant",
        "content": None,
        "reasoning": "The lid needs a hinge first.",
    }
    assert client.is_closed


def test_openrouter_model_rejects_response_without_text_reasoning_or_tool_calls() -> None:
    model, _client, _requests = model_with_responses([response(text=None)])

    with pytest.raises(ModelError, match="did not contain text, reasoning, or tool calls"):
        run(model.query([{"role": "user", "content": "hello"}]))
    run(model.close())


def test_openrouter_model_rejects_summary_without_text() -> None:
    model, _client, _requests = model_with_responses([response(text=None)])

    with pytest.raises(ModelError, match="summary response did not contain text"):
        run(
            model.summarize_context(
                [{"role": "user", "content": "summarize"}],
                max_output_tokens=100,
            )
        )
    run(model.close())


def test_openrouter_model_compacts_when_run_exceeds_configured_window(tmp_path: Path) -> None:
    old_text = "old work " * 2_000
    recent_text = "recent work " * 8_000
    model, client, requests = model_with_responses(
        [
            response(
                text=old_text,
                tool_calls=[
                    function_call(
                        "write",
                        {"path": "main.py", "content": GOOD_MAIN_PY},
                        call_id="call_write",
                    )
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
            ),
            response(
                text=recent_text,
                tool_calls=[function_call("compile", {}, call_id="call_compile")],
                usage={"prompt_tokens": 23_000, "completion_tokens": 1_000, "cost": 0.002},
            ),
            response(
                text="checkpoint",
                usage={"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.004},
            ),
            response(
                text="done",
                usage={"prompt_tokens": 300, "completion_tokens": 5, "cost": 0.003},
            ),
        ],
        openrouter_context_window_tokens=40_000,
    )
    agent = Agent(model, LocalWorkspace(output_dir=tmp_path), max_turns=3)

    result = run(agent.run("a box", run_id="openrouter-compact"))

    assert result["status"] == "success"
    assert result["message"] == "done"
    assert result["cost"] == 0.01
    assert result["token_usage"]["total_tokens"] == 25_365
    assert len(requests) == 4

    summary = request_json(requests[2])
    assert "tools" not in summary
    assert summary["max_tokens"] == 8_192

    final = request_json(requests[3])["messages"]
    checkpoint = next(
        message for message in final if "<compaction-checkpoint>" in str(message.get("content"))
    )
    assert checkpoint["role"] == "user"
    assert final[-2]["role"] == "assistant"
    assert final[-2]["tool_calls"][0]["id"] == "call_compile"
    assert final[-1]["role"] == "tool"
    assert final[-1]["tool_call_id"] == "call_compile"

    conversation = read_conversation(tmp_path / "openrouter-compact" / "conversation.jsonl")
    compaction = next(row for row in conversation if row.get("type") == "compaction")
    assert compaction["summary"] == "checkpoint"
    assert any(
        row.get("role") == "assistant" and row.get("content") == old_text for row in conversation
    )
    assert client.is_closed


def test_openrouter_model_never_compacts_without_configured_window(tmp_path: Path) -> None:
    old_text = "old work " * 2_000
    recent_text = "recent work " * 8_000
    model, _client, requests = model_with_responses(
        [
            response(
                text=old_text,
                tool_calls=[
                    function_call(
                        "write",
                        {"path": "main.py", "content": GOOD_MAIN_PY},
                        call_id="call_write",
                    )
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
            ),
            response(
                text=recent_text,
                tool_calls=[function_call("compile", {}, call_id="call_compile")],
                usage={"prompt_tokens": 23_000, "completion_tokens": 1_000, "cost": 0.002},
            ),
            response(
                text="done",
                usage={"prompt_tokens": 300, "completion_tokens": 5, "cost": 0.003},
            ),
        ]
    )
    agent = Agent(model, LocalWorkspace(output_dir=tmp_path), max_turns=3)

    result = run(agent.run("a box", run_id="openrouter-no-window"))

    assert result["status"] == "success"
    assert model.context_window_tokens == 0
    assert len(requests) == 3
    assert all("max_tokens" not in request_json(request) for request in requests)

    conversation = read_conversation(tmp_path / "openrouter-no-window" / "conversation.jsonl")
    assert not any(row.get("type") == "compaction" for row in conversation)


def test_openrouter_model_reports_compaction_failure_and_keeps_history(tmp_path: Path) -> None:
    old_text = "old work " * 2_000
    recent_text = "recent work " * 8_000
    model, _client, requests = model_with_responses(
        [
            response(
                text=old_text,
                tool_calls=[
                    function_call(
                        "write",
                        {"path": "main.py", "content": GOOD_MAIN_PY},
                        call_id="call_write",
                    )
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
            ),
            response(
                text=recent_text,
                tool_calls=[function_call("compile", {}, call_id="call_compile")],
                usage={"prompt_tokens": 23_000, "completion_tokens": 1_000, "cost": 0.002},
            ),
            httpx.Response(400, json={"error": {"message": "no free capacity", "code": 400}}),
        ],
        openrouter_context_window_tokens=40_000,
    )
    agent = Agent(model, LocalWorkspace(output_dir=tmp_path), max_turns=3)

    result = run(agent.run("a box", run_id="openrouter-compact-fail"))

    assert result["status"] == "error"
    assert result["error"].startswith("context compaction failed")
    assert "no free capacity" in result["error"]
    assert len(requests) == 3

    conversation = read_conversation(tmp_path / "openrouter-compact-fail" / "conversation.jsonl")
    assert not any(row.get("type") == "compaction" for row in conversation)
    assert any(
        row.get("role") == "assistant" and row.get("content") == old_text for row in conversation
    )


def test_openrouter_model_reads_context_window_from_settings() -> None:
    model, _client, _requests = model_with_responses([], openrouter_context_window_tokens=131_072)

    assert model.context_window_tokens == 131_072
    run(model.close())


def test_openrouter_model_accepts_unknown_model_and_has_unknown_context() -> None:
    model, _, _ = model_with_responses([response(text="done")])

    assert model.config.openrouter_model == "vendor/arbitrary-model"
    assert model.context_window_tokens == 0
    result = run(model.query([{"role": "user", "content": "build"}]))
    assert result["token_usage"] == {}
    assert result["cost"] == 0.0


def test_openrouter_model_uses_default_model() -> None:
    model = OpenRouterModel(
        Settings(
            provider="openrouter",
            openrouter_api_key="or-test",
        )
    )

    assert model.config.openrouter_model == DEFAULT_OPENROUTER_MODEL
    run(model.close())


def test_model_factory_selects_openrouter() -> None:
    model = create_model(
        Settings(
            provider="openrouter",
            openrouter_api_key="or-test",
            openrouter_model="vendor/arbitrary-model",
        )
    )

    assert isinstance(model, OpenRouterModel)
    run(model.close())


def test_openrouter_settings_load_from_dotenv(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    get_settings.cache_clear()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ARTICRAFT_OPENROUTER_MODEL", raising=False)
    tmp_path.joinpath(".env").write_text(
        "\n".join(
            [
                "ARTICRAFT_PROVIDER=openrouter",
                "OPENROUTER_API_KEY=or-test",
                "ARTICRAFT_OPENROUTER_MODEL=vendor/new-model",
                "OPENROUTER_HTTP_REFERER=https://articraft.example",
                "OPENROUTER_APP_TITLE=articraft",
            ]
        )
    )

    settings = get_settings()

    assert settings.provider == "openrouter"
    assert settings.selected_model == "vendor/new-model"
    assert settings.openrouter_api_key == "or-test"
    assert settings.openrouter_http_referer == "https://articraft.example"
    assert settings.openrouter_app_title == "articraft"
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"openrouter_api_key": "", "openrouter_model": "vendor/model"},
            "OPENROUTER_API_KEY",
        ),
        (
            {"openrouter_api_key": "or-test", "openrouter_model": ""},
            "ARTICRAFT_OPENROUTER_MODEL",
        ),
    ],
)
def test_openrouter_model_requires_credentials_and_model(
    settings: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(ModelError, match=message):
        OpenRouterModel(Settings.model_validate({"provider": "openrouter", **settings}))


def test_openrouter_model_rejects_image_content_without_request() -> None:
    model, _, requests = model_with_responses([response(text="unused")])

    with pytest.raises(ModelError, match="not images"):
        run(
            model.query(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "reconstruct"},
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64,aW1hZ2U=",
                            },
                        ],
                    }
                ]
            )
        )

    assert requests == []


def test_openrouter_model_does_not_retry_permanent_provider_error() -> None:
    error = httpx.Response(
        401,
        json={"error": {"code": 401, "message": "invalid API key"}},
    )
    model, _, requests = model_with_responses([error])

    with pytest.raises(ModelError, match=r"HTTP 401.*invalid API key"):
        run(model.query([{"role": "user", "content": "build"}]))

    assert len(requests) == 1


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(200, text="invalid"), "not valid JSON"),
        (httpx.Response(200, json={"choices": [None]}), "invalid choice"),
        (httpx.Response(200, json={"error": {"code": 403, "message": "denied"}}), "denied"),
        (httpx.Response(400, text="bad model"), "HTTP 400.*bad model"),
    ],
)
def test_openrouter_reports_invalid_summary_responses_without_retrying(
    reply: httpx.Response, message: str
) -> None:
    model, client, requests = model_with_responses([reply])
    with pytest.raises(ModelError, match=message):
        run(
            model.summarize_context(
                [{"role": "user", "content": "summarize"}], max_output_tokens=100
            )
        )
    assert len(requests) == 1
    run(model.close())
    assert client.is_closed


def test_openrouter_model_retries_rate_limit_and_honors_retry_after(monkeypatch) -> None:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("articraft.agent.provider.openrouter.asyncio.sleep", sleep)
    rate_limit = httpx.Response(
        429,
        headers={"Retry-After": "2"},
        json={"error": {"code": 429, "message": "rate limited"}},
    )
    model, _, requests = model_with_responses([rate_limit, response(text="done")])

    result = run(model.query([{"role": "user", "content": "build"}]))

    assert result["text"] == "done"
    assert len(requests) == 2
    assert delays == [2.0]


def test_openrouter_model_wraps_transport_error_after_retry(monkeypatch) -> None:
    async def sleep(_delay: float) -> None:
        pass

    monkeypatch.setattr("articraft.agent.provider.openrouter.asyncio.sleep", sleep)
    request = httpx.Request("POST", "https://openrouter.ai")
    model, _, requests = model_with_responses(
        [
            httpx.ConnectError("offline", request=request),
            httpx.ConnectError("offline", request=request),
        ],
        openrouter_max_attempts=2,
    )

    with pytest.raises(ModelError, match=r"ConnectError.*offline"):
        run(model.query([{"role": "user", "content": "build"}]))

    assert len(requests) == 2


def test_openrouter_model_reports_embedded_provider_error() -> None:
    payload = {
        "choices": [
            {
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "error",
                "error": {
                    "code": 502,
                    "message": "upstream disconnected",
                },
            }
        ]
    }
    model, _, _ = model_with_responses([payload], openrouter_max_attempts=1)

    with pytest.raises(ModelError, match=r"provider code 502.*upstream disconnected"):
        run(model.query([{"role": "user", "content": "build"}]))


def test_openrouter_model_retries_embedded_provider_error(monkeypatch) -> None:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("articraft.agent.provider.openrouter.asyncio.sleep", sleep)
    payload = {
        "choices": [
            {
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "error",
                "error": {
                    "code": 504,
                    "message": "upstream idle timeout exceeded",
                },
            }
        ]
    }
    model, _, requests = model_with_responses([payload, response(text="done")])

    result = run(model.query([{"role": "user", "content": "build"}]))

    assert result["text"] == "done"
    assert len(requests) == 2
    assert delays == [0.5]
