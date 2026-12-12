from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from harness import ScriptedModel, WarmEnvironment, calls, run, text, tool_call
from PIL import Image

from articraft import api
from articraft.agent.provider.openai_images import OpenAIImages
from articraft.agent.tools import ToolContext, get, schemas
from articraft.agent.workspace.local import LocalWorkspace
from articraft.errors import ModelError
from articraft.settings import Settings

REQUEST = {
    "path": "images/flower.png",
    "prompt": "One white flower",
    "size": "1024x1024",
    "quality": "medium",
    "background": "transparent",
}


def test_image_tool_is_opt_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert "generate_image" not in {x["name"] for x in schemas()}
    model = ScriptedModel([calls(tool_call("generate_image", REQUEST)), text("done")])
    monkeypatch.setattr(api, "create_model", lambda settings: model)
    settings = Settings(openai_api_key="test", output_dir=tmp_path, max_turns=2)
    run(api._run_generation(settings, "a box"))
    assert not model.queries[0].contains("generate_image")
    assert not model.queries[0].contains("39_textures.md")
    assert "not available" in model.queries[1].tool_outputs()[0]
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        api._resolved_settings(Settings(provider="gemini", openai_api_key=""), image_gen=True)


def test_images_survive_edits_preview_and_local_compile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    png = io.BytesIO()
    Image.new("RGBA", (16, 16), (255, 30, 0, 192)).save(png, "PNG")
    posted: list[httpx.Request] = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        await request.aread()
        posted.append(request)
        return httpx.Response(
            200,
            json={
                "data": [{"b64_json": base64.b64encode(png.getvalue()).decode()}],
                "usage": {
                    "input_tokens_details": {"text_tokens": 10, "image_tokens": 100},
                    "output_tokens": 200,
                },
            },
        )

    main = """from articraft.sdk import BoxGeometry, RigidBodyAssembly, TestContext, planar_uv
def build_object_model():
    model = RigidBodyAssembly("paint")
    body = model.rigid_body("base")
    body.add(BoxGeometry((1,1,1)), name="wall", color=(0,0,1))
    body.texture("wall", "images/red.png", uv=planar_uv(
        center=(0,0,0.5), front=(0,0,1), up=(0,1,0), size=(1,1), depth=0.01))
    return model

object_model = build_object_model()
def run_tests():
    return TestContext(object_model).report()
"""
    edit = REQUEST | {
        "path": "images/red.png",
        "references": [REQUEST["path"]],
        "prompt": "Make it red",
    }
    model = ScriptedModel(
        [
            calls(tool_call("generate_image", REQUEST), cost=0.1),
            calls(tool_call("generate_image", edit)),
            calls(tool_call("view_image", {"path": edit["path"]})),
            calls(tool_call("write", {"path": "main.py", "content": main})),
            calls(tool_call("compile")),
            text("done"),
        ]
    )
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(api, "create_model", lambda settings: model)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(openai_api_key="test"))
    monkeypatch.setattr(api, "LocalWorkspace", WarmEnvironment)
    result = run(
        api.generate_async(
            "paint", image_gen=True, image_model="gpt-image-2.5-sunburst", output_dir=tmp_path
        )
    )
    assert result.succeeded, result.error
    assert result.cost == pytest.approx(0.1 + 2 * 0.00685)
    assert model.queries[0].contains("generate_image", "39_textures.md")
    assert "generate_image" in {x["name"] for x in model.queries[0].tools}
    assert [r.url.path for r in posted] == ["/v1/images/generations", "/v1/images/edits"]
    assert json.loads(posted[0].content)["model"] == "gpt-image-2.5-sunburst"
    assert png.getvalue() in posted[1].content
    assert model.queries[1].tool_outputs()[0].startswith("Saved images/flower.png (16x16 PNG")
    assert isinstance(model.queries[1].messages[-1]["output"], str)
    assert "input_image" in str(model.queries[3].messages[-1]["output"])
    assert "data:image" not in (result.run_dir / "conversation.jsonl").read_text()


@pytest.mark.parametrize(
    "args",
    [
        {"path": "../outside.png"},
        {"path": "logo.jpg"},
        {"references": ["../private.png"]},
        {"path": "existing.png"},
    ],
)
def test_bad_paths_do_not_spend(tmp_path: Path, args: dict[str, Any]) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    root = env.create_run("test")
    generator = OpenAIImages(Settings(openai_api_key="test"))
    context = ToolContext(env, root, root / "workspace", image_generator=generator)
    context.workspace.joinpath("existing.png").write_bytes(b"old")
    with pytest.raises(ValueError, match=r"inside|png|exists"):
        run(get("generate_image").run(context, REQUEST | args))
    assert context.workspace.joinpath("existing.png").read_bytes() == b"old"


def test_provider_failure_never_retries_or_reveals_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    root = env.create_run("test")
    generator = OpenAIImages(Settings(openai_api_key="sk-private"))
    context = ToolContext(env, root, root / "workspace", image_generator=generator)
    requests = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(502, text="gateway failure with sk-private")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(ModelError, match="502") as exc:
        run(get("generate_image").run(context, REQUEST))
    assert "sk-private" not in str(exc.value)
    assert len(requests) == 1
    assert not (context.workspace / REQUEST["path"]).exists()
