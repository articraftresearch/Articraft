from __future__ import annotations

import json
from typing import Any, cast

import pytest
from harness import run

from articraft.agent import ContextSummarizer
from articraft.agent.provider.openai import OpenAIModel, context_window_tokens_for
from articraft.errors import ModelError
from articraft.settings import DEFAULT_MAX_TURNS, DEFAULT_OPENAI_MODEL, Settings, get_settings


def response_event(
    text: str,
    *,
    model: str = DEFAULT_OPENAI_MODEL,
    response_id: str = "resp_1",
    status: str = "completed",
    incomplete_details: dict[str, object] | None = None,
    output: list[dict[str, object]] | None = None,
    usage: dict[str, object] | None = None,
) -> dict[str, object]:
    response = {
        "type": f"response.{status}",
        "response": {
            "id": response_id,
            "status": status,
            "model": model,
            "incomplete_details": incomplete_details,
            "output": output
            if output is not None
            else [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        },
    }
    if usage is not None:
        response["response"]["usage"] = usage
    return response


class FakeWebSocket:
    def __init__(self, events: list[dict[str, object]]):
        self.closed = False
        self.sent: list[dict[str, object]] = []
        self.events = [json.dumps(event) for event in events]

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def recv(self) -> str:
        return self.events.pop(0)

    async def close(self) -> None:
        self.closed = True


def patch_websocket(monkeypatch: pytest.MonkeyPatch, socket: FakeWebSocket) -> None:
    async def connect(
        url: str,
        *,
        additional_headers: dict[str, str],
        open_timeout: float,
        max_size: object,
    ):
        assert url == "wss://api.openai.com/v1/responses"
        assert additional_headers == {"Authorization": "Bearer sk-test"}
        assert open_timeout == 20.0
        assert max_size is None
        return socket

    monkeypatch.setattr("articraft.agent.provider.openai.websockets.connect", connect)


def openai_model(**kwargs: Any) -> OpenAIModel:
    kwargs.setdefault("openai_model", DEFAULT_OPENAI_MODEL)
    kwargs.setdefault("reasoning_effort", "high")
    return OpenAIModel(Settings(openai_api_key="sk-test", **kwargs))


def test_openai_model_uses_websocket(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket([response_event("result")])
    patch_websocket(monkeypatch, socket)

    result = run(
        openai_model().query(
            [
                {"role": "system", "content": "write clean code"},
                {"role": "user", "content": "build a hinge"},
            ]
        )
    )

    assert result["text"] == "result"
    assert socket.sent == [
        {
            "type": "response.create",
            "model": "gpt-6.3-astra",
            "input": [{"role": "user", "content": "build a hinge"}],
            "reasoning": {"effort": "high"},
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "max_output_tokens": 128_000,
            "instructions": "write clean code",
        }
    ]


def test_openai_model_sends_initial_reference_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket([response_event("result")])
    patch_websocket(monkeypatch, socket)
    content = [
        {"type": "input_text", "text": "reconstruct this"},
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,YWJj",
            "detail": "original",
        },
    ]

    run(openai_model().query([{"role": "user", "content": content}]))

    assert socket.sent[0]["input"] == [{"role": "user", "content": content}]


def test_openai_model_sends_tools_and_returns_function_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "write",
                        "arguments": '{"path": "main.py", "content": "x"}',
                    }
                ],
            )
        ]
    )
    patch_websocket(monkeypatch, socket)
    tool = {
        "type": "function",
        "name": "write",
        "description": "write",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }

    result = run(openai_model().query([{"role": "user", "content": "build"}], tools=[tool]))

    assert result["text"] == ""
    assert result["tool_calls"] == [
        {
            "id": "call_1",
            "name": "write",
            "arguments": '{"path": "main.py", "content": "x"}',
        }
    ]
    assert socket.sent[0]["tools"] == [tool]
    assert socket.sent[0]["parallel_tool_calls"] is True


def test_openai_model_returns_estimated_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "result",
                usage={
                    "input_tokens": 1_000,
                    "input_tokens_details": {"cached_tokens": 100},
                    "output_tokens": 20,
                },
            )
        ]
    )
    patch_websocket(monkeypatch, socket)

    result = run(openai_model().query([{"role": "user", "content": "build"}]))

    assert result["cost"] == 0.00804
    assert result["token_usage"] == {
        "input_tokens": 1_000,
        "cached_input_tokens": 100,
        "cache_write_tokens": 0,
        "output_tokens": 20,
        "total_tokens": 1_020,
    }


@pytest.mark.parametrize(
    ("model_name", "expected_cost"),
    [
        ("gpt-6.3-astra", 0.00844),
        ("gpt-6.2-sol", 0.00211),
        ("gpt-6.1-terra", 0.001055),
        ("gpt-6-luna", 0.000106),
    ],
)
def test_openai_model_returns_estimated_cost_with_cache_writes(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expected_cost: float,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "result",
                model=model_name,
                usage={
                    "input_tokens": 1_000,
                    "input_tokens_details": {
                        "cached_tokens": 100,
                        "cache_write_tokens": 200,
                    },
                    "output_tokens": 20,
                },
            )
        ]
    )
    patch_websocket(monkeypatch, socket)

    result = run(
        openai_model(openai_model=model_name).query([{"role": "user", "content": "build"}])
    )

    assert result["cost"] == expected_cost
    assert socket.sent[0]["model"] == model_name
    assert result["token_usage"] == {
        "input_tokens": 1_000,
        "cached_input_tokens": 100,
        "cache_write_tokens": 200,
        "output_tokens": 20,
        "total_tokens": 1_020,
    }


def test_openai_model_exposes_context_window() -> None:
    model = openai_model()
    assert model.config.openai_model == "gpt-6.3-astra"
    assert isinstance(model, ContextSummarizer)
    assert DEFAULT_MAX_TURNS == 100
    assert model.context_window_tokens == 272_000
    assert context_window_tokens_for("gpt-6.3-astra") == 272_000
    assert context_window_tokens_for("gpt-6.2-sol") == 272_000
    assert context_window_tokens_for("gpt-6.1-terra") == 272_000
    assert context_window_tokens_for("gpt-6-luna") == 272_000
    assert context_window_tokens_for("gpt-6-astra") is None
    assert context_window_tokens_for("gpt-6.2-sol-unknown-snapshot") is None
    assert context_window_tokens_for("gpt-test") is None


def test_openai_summary_resets_incremental_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event("first", response_id="resp_1"),
            response_event(
                "checkpoint",
                response_id="resp_summary",
                usage={"input_tokens": 100, "output_tokens": 20},
            ),
            response_event("done", response_id="resp_2"),
        ]
    )
    patch_websocket(monkeypatch, socket)
    model = openai_model()

    run(model.query([{"role": "user", "content": "build"}]))
    summary = run(
        model.summarize_context(
            [
                {"role": "system", "content": "summarize the work"},
                {"role": "user", "content": "old work"},
            ],
            max_output_tokens=8_192,
        )
    )
    run(
        model.query(
            [
                {"role": "system", "content": "agent instructions"},
                {"role": "user", "content": "checkpoint"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "compile",
                            "arguments": "{}",
                        }
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": '{"status": "success"}',
                },
                {"role": "user", "content": "continue"},
            ]
        )
    )

    assert summary == {
        "text": "checkpoint",
        "token_usage": {
            "input_tokens": 100,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 20,
            "total_tokens": 120,
        },
        "cost": 0.0016,
    }
    assert socket.sent[1]["input"] == [{"role": "user", "content": "old work"}]
    assert socket.sent[1]["instructions"] == "summarize the work"
    assert socket.sent[1]["max_output_tokens"] == 8_192
    assert "previous_response_id" not in socket.sent[1]
    assert socket.sent[2]["input"] == [
        {"role": "user", "content": "checkpoint"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "compile",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"status": "success"}',
        },
        {"role": "user", "content": "continue"},
    ]
    assert socket.sent[2]["instructions"] == "agent instructions"
    assert "previous_response_id" not in socket.sent[2]


def test_openai_model_sends_function_call_outputs_with_previous_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "",
                response_id="resp_1",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "compile",
                        "arguments": "{}",
                    }
                ],
            ),
            response_event("done", response_id="resp_2"),
        ]
    )
    patch_websocket(monkeypatch, socket)
    model = openai_model()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "build"}]

    run(model.query(messages, tools=[]))
    messages.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": []},
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "Error: write failed",
                "is_error": True,
            },
        ]
    )
    run(model.query(messages, tools=[]))

    assert socket.sent[1]["previous_response_id"] == "resp_1"
    # The error mark is ours. This API has no field for it and reads the text.
    assert socket.sent[1]["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "Error: write failed"}
    ]


def test_openai_model_sends_typed_image_tool_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "",
                response_id="resp_1",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "call_image",
                        "name": "view_image",
                        "arguments": '{"path": "image.png"}',
                    }
                ],
            ),
            response_event("done", response_id="resp_2"),
        ]
    )
    patch_websocket(monkeypatch, socket)
    model = openai_model()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "inspect"}]

    run(model.query(messages, tools=[]))
    image_output = {
        "type": "function_call_output",
        "call_id": "call_image",
        "output": [
            {"type": "input_text", "text": '{"result": {"path": "image.png"}}'},
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,aW1hZ2U=",
                "detail": "original",
            },
        ],
    }
    messages.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": []},
            image_output,
        ]
    )
    run(model.query(messages, tools=[]))

    assert socket.sent[1]["previous_response_id"] == "resp_1"
    assert cast(list[dict[str, Any]], socket.sent[1]["input"]) == [image_output]


def test_openai_model_uses_incremental_websocket_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "first",
                response_id="resp_1",
                output=[
                    {"type": "reasoning", "encrypted_content": "encrypted"},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "first"}],
                    },
                ],
            ),
            response_event("second", response_id="resp_2"),
        ]
    )
    patch_websocket(monkeypatch, socket)
    model = openai_model()

    run(model.query([{"role": "system", "content": "system"}, {"role": "user", "content": "one"}]))
    run(
        model.query(
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "first"},
                {"role": "user", "content": "two"},
            ]
        )
    )

    assert socket.sent[1]["previous_response_id"] == "resp_1"
    assert socket.sent[1]["input"] == [{"role": "user", "content": "two"}]
    assert model._input_items[1] == {"type": "reasoning", "encrypted_content": "encrypted"}


def test_openai_model_round_trips_response_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket([response_event("result")])
    patch_websocket(monkeypatch, socket)

    run(
        openai_model().query(
            [
                {"role": "system", "content": "system contract"},
                {"role": "assistant", "content": "I will inspect the compile error."},
                {"id": "rs_123", "type": "reasoning", "summary": []},
                {"role": "user", "content": "continue"},
            ],
        )
    )

    assert socket.sent[0]["input"] == [
        {"role": "assistant", "content": "I will inspect the compile error."},
        {"id": "rs_123", "type": "reasoning", "summary": []},
        {"role": "user", "content": "continue"},
    ]


def test_openai_model_loads_dotenv(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    get_settings.cache_clear()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ARTICRAFT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("ARTICRAFT_MODEL", raising=False)
    monkeypatch.delenv("ARTICRAFT_REASONING_EFFORT", raising=False)
    tmp_path.joinpath(".env").write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=sk-test",
                "ARTICRAFT_OUTPUT_DIR=custom-runs",
                "ARTICRAFT_MODEL=gpt-test",
                "ARTICRAFT_REASONING_EFFORT=low",
            ]
        )
    )
    socket = FakeWebSocket([response_event("result")])
    patch_websocket(monkeypatch, socket)

    model = OpenAIModel()
    run(model.query([{"role": "user", "content": "hello"}]))

    assert model.config.output_dir.as_posix() == "custom-runs"
    assert socket.sent[0]["model"] == "gpt-test"
    assert socket.sent[0]["reasoning"] == {"effort": "low"}
    assert socket.sent[0]["max_output_tokens"] == 128_000
    assert socket.sent[0]["include"] == ["reasoning.encrypted_content"]
    assert socket.sent[0]["store"] is False


def test_openai_model_raises_on_incomplete_response(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "",
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
                output=[],
            )
        ]
    )
    patch_websocket(monkeypatch, socket)

    with pytest.raises(ModelError, match=r"max_output_tokens.*no visible output"):
        run(openai_model().query([{"role": "user", "content": "hello"}]))


def test_openai_model_raises_on_partial_incomplete_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "partial",
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            )
        ]
    )
    patch_websocket(monkeypatch, socket)

    with pytest.raises(ModelError, match="partial output returned"):
        run(openai_model().query([{"role": "user", "content": "hello"}]))


def test_openai_model_raises_on_websocket_error(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket(
        [
            {
                "type": "error",
                "status": 400,
                "error": {
                    "code": "previous_response_not_found",
                    "message": "missing response",
                },
            }
        ]
    )
    patch_websocket(monkeypatch, socket)

    with pytest.raises(ModelError, match="previous_response_not_found"):
        run(openai_model().query([{"role": "user", "content": "hello"}]))


def test_openai_model_retries_transient_errors_on_a_new_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = FakeWebSocket(
        [
            {
                "type": "error",
                "status": 503,
                "error": {"code": "server_error", "message": "try again"},
            }
        ]
    )
    second = FakeWebSocket([response_event("result")])
    sockets = iter([first, second])
    sleeps: list[float] = []

    async def connect(*args: Any, **kwargs: Any) -> FakeWebSocket:
        return next(sockets)

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("articraft.agent.provider.openai.websockets.connect", connect)
    monkeypatch.setattr("articraft.agent.provider.openai.asyncio.sleep", sleep)
    monkeypatch.setattr("articraft.agent.provider.openai.random.random", lambda: 0.5)

    result = run(openai_model().query([{"role": "user", "content": "hello"}]))

    assert result["text"] == "result"
    assert first.closed is True
    assert sleeps == [0.25]
    assert first.sent == second.sent


def test_openai_model_does_not_retry_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket(
        [
            {
                "type": "error",
                "status": 401,
                "error": {"code": "invalid_api_key", "message": "bad key"},
            }
        ]
    )
    patch_websocket(monkeypatch, socket)

    with pytest.raises(ModelError, match="invalid_api_key"):
        run(openai_model().query([{"role": "user", "content": "hello"}]))

    assert len(socket.sent) == 1


def test_openai_model_resends_full_context_when_previous_response_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = FakeWebSocket(
        [
            response_event("first", response_id="resp_1"),
            {
                "type": "error",
                "status": 400,
                "error": {
                    "code": "previous_response_not_found",
                    "message": "missing response",
                },
            },
        ]
    )
    second = FakeWebSocket([response_event("second", response_id="resp_2")])
    sockets = iter([first, second])

    async def connect(*args: Any, **kwargs: Any) -> FakeWebSocket:
        return next(sockets)

    monkeypatch.setattr("articraft.agent.provider.openai.websockets.connect", connect)
    model = openai_model()
    messages = [
        {"role": "system", "content": "Answer both questions"},
        {"role": "user", "content": "first question"},
    ]

    run(model.query(messages))
    messages.extend(
        [
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "second question"},
        ]
    )
    tools = [{"type": "function", "name": "read"}]
    result = run(model.query(messages, tools=tools))

    assert result["text"] == "second"
    assert first.closed is True
    assert first.sent[1]["previous_response_id"] == "resp_1"
    assert first.sent[1]["input"] == [{"role": "user", "content": "second question"}]
    assert "previous_response_id" not in second.sent[0]
    assert second.sent[0]["instructions"] == "Answer both questions"
    assert second.sent[0]["tools"] == tools
    assert second.sent[0]["input"] == [
        {"role": "user", "content": "first question"},
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "first"}],
        },
        {"role": "user", "content": "second question"},
    ]


def test_openai_model_raises_without_text(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket([response_event("", output=[])])
    patch_websocket(monkeypatch, socket)

    with pytest.raises(ModelError, match="output_text"):
        run(openai_model().query([{"role": "user", "content": "hello"}]))


def test_openai_model_returns_completed_reasoning_only_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = FakeWebSocket(
        [
            response_event(
                "",
                output=[{"type": "reasoning", "encrypted_content": "encrypted"}],
            )
        ]
    )
    patch_websocket(monkeypatch, socket)

    result = run(openai_model().query([{"role": "user", "content": "hello"}]))

    assert result["text"] == ""
    assert "reasoning" not in result
    assert result["tool_calls"] == []


def test_close_closes_the_websocket_and_is_idempotent(monkeypatch) -> None:
    socket = FakeWebSocket([response_event("result")])
    patch_websocket(monkeypatch, socket)
    model = openai_model()

    run(model.query([{"role": "user", "content": "hi"}]))
    run(model.close())

    assert socket.closed is True
    run(model.close())  # idempotent: nothing left to close
