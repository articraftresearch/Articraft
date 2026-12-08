from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import shlex
import sys
import time

import pytest
from harness import fake_compile_payload
from PIL import Image

from articraft.agent.images import LIMITS, prepare_image
from articraft.agent.tools import ToolContext, get, schemas
from articraft.agent.tools._core import workspace_digest
from articraft.agent.tools._exec import ExecSessions
from articraft.agent.workspace.local import LocalWorkspace
from articraft.compiler.feedback import build_compile_report_from_payload


def run(awaitable):
    return asyncio.get_event_loop().run_until_complete(awaitable)


def context(tmp_path) -> ToolContext:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("tools")
    return ToolContext(env, run_dir, run_dir / "workspace")


def test_tool_schemas_include_prompting_guidance() -> None:
    by_name = {tool["name"]: tool for tool in schemas()}
    exec_props = by_name["exec_command"]["parameters"]["properties"]
    stdin_props = by_name["write_stdin"]["parameters"]["properties"]
    edit_props = by_name["edit"]["parameters"]["properties"]

    assert "session ID for ongoing interaction" in by_name["exec_command"]["description"]
    assert "$ARTICRAFT_PYTHON" in by_name["exec_command"]["description"]
    assert "does not render, copy, or attach images" in by_name["compile"]["description"]
    assert exec_props["command"]["description"] == "Shell command to execute."
    assert (
        exec_props["max_output_tokens"]["description"]
        == "Output token budget. Defaults to 10000 tokens; larger requests may be capped by policy."
    )
    assert (
        stdin_props["chars"]["description"]
        == "Bytes to write to stdin. Defaults to empty, which polls without writing."
    )
    assert "old_text" not in edit_props
    assert edit_props["edits"]["minItems"] == 1
    assert (
        "appear exactly once"
        in edit_props["edits"]["items"]["properties"]["old_text"]["description"]
    )
    assert get("read").supports_parallel is True
    assert get("view_image").supports_parallel is True
    assert get("exec_command").supports_parallel is False


def test_tool_schemas_can_exclude_images() -> None:
    assert "view_image" in {tool["name"] for tool in schemas()}
    assert "view_image" not in {tool["name"] for tool in schemas(include_images=False)}


def test_read_rejects_path_escape(tmp_path) -> None:
    ctx = context(tmp_path)

    with pytest.raises(ValueError, match="inside"):
        run(get("read").run(ctx, {"path": "../outside.txt"}))


def test_read_text_with_offset_and_limit(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("notes.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    result = run(get("read").run(ctx, {"path": "notes.txt", "offset": 2, "limit": 1}))
    rest = run(get("read").run(ctx, {"path": "notes.txt", "offset": 3}))

    # The text comes back as written, so it can be copied straight into an edit.
    assert result == "two\n\n[Showing lines 2-2 of 3. Use offset=3 to continue.]"
    assert rest == "three"
    with pytest.raises(ValueError, match=r"past the end of notes.txt \(3 lines\)"):
        run(get("read").run(ctx, {"path": "notes.txt", "offset": 9}))


def test_read_lists_a_directory_and_names_what_a_missing_path_could_be(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("qa").mkdir()
    ctx.workspace.joinpath(".hidden").write_text("", encoding="utf-8")

    listing = run(get("read").run(ctx, {"path": "."}))
    examples = run(get("read").run(ctx, {"path": "docs/sdk/examples"}))

    assert listing == "docs/\nqa/\nmain.py"
    assert "hollow_shell.py" in examples.splitlines()

    with pytest.raises(ValueError) as close:
        run(get("read").run(ctx, {"path": "docs/sdk/common/30_assembly"}))
    with pytest.raises(ValueError) as far:
        run(get("read").run(ctx, {"path": "notes/plan.txt"}))

    assert str(close.value) == (
        "docs/sdk/common/30_assembly does not exist. Did you mean docs/sdk/common/30_assembly.md?"
    )
    assert str(far.value) == (
        "notes/plan.txt does not exist. The workspace contains: docs/, qa/, main.py"
    )
    # The host layout stays out of what the model reads.
    assert str(tmp_path) not in str(close.value) + str(far.value)


def test_grep_searches_the_workspace_and_sdk_docs(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("notes.txt").write_text("alpha\nbeta loft(\ngamma\n", encoding="utf-8")

    everywhere = run(get("grep").run(ctx, {"pattern": r"^alpha$|^# Section lofts"}))
    literal = run(get("grep").run(ctx, {"pattern": "loft(", "path": "notes.txt", "context": 1}))
    nothing = run(get("grep").run(ctx, {"pattern": "BETA", "path": "notes.txt"}))
    folded = run(
        get("grep").run(ctx, {"pattern": "BETA", "path": "notes.txt", "ignore_case": True})
    )

    assert everywhere == (
        "notes.txt:1: alpha\ndocs/sdk/mesh/30_section_lofts.md:1: # Section lofts"
    )
    assert literal == (
        "notes.txt-1- alpha\nnotes.txt:2: beta loft(\nnotes.txt-3- gamma\n\n"
        "[The pattern is not a valid regular expression, so it was matched as text.]"
    )
    assert nothing == "[No matches. Try a shorter pattern or ignore_case.]"
    assert folded == "notes.txt:2: beta loft("
    with pytest.raises(ValueError, match="inside"):
        run(get("grep").run(ctx, {"pattern": "x", "path": "../outside"}))
    with pytest.raises(ValueError, match=r"^missing does not exist$"):
        run(get("grep").run(ctx, {"pattern": "x", "path": "missing"}))


def test_grep_caps_matches_and_shows_this_sdk_before_vendored_docs(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(get("grep").run(ctx, {"pattern": "the"}))

    matches, _, note = result.partition("\n\n[")
    lines = matches.splitlines()
    assert len(lines) == 60
    assert not any(line.startswith("docs/sdk/build123d/") for line in lines)
    assert note.startswith("Showing the first 60 of ")
    assert "docs/sdk/build123d/" in note


def test_workspace_tools_handle_default_relative_run_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    env = LocalWorkspace()
    run_dir = env.create_run("relative")
    ctx = ToolContext(env, run_dir, run_dir / "workspace")

    write_result = run(get("write").run(ctx, {"path": "main.py", "content": "old\n"}))
    read_result = run(get("read").run(ctx, {"path": "main.py"}))
    edit_result = run(
        get("edit").run(
            ctx,
            {"path": "main.py", "edits": [{"old_text": "old", "new_text": "new"}]},
        )
    )

    assert write_result == "Wrote main.py (4 bytes)."
    assert read_result == "old"
    assert edit_result == "Edited main.py (1 replacement)."


def test_read_can_open_symlinked_sdk_docs(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(
        get("read").run(
            ctx,
            {"path": "docs/sdk/common/20_core_types.md", "offset": 1, "limit": 1},
        )
    )

    assert result.startswith("# Shared units and types\n\n[Showing lines 1-1 of ")


def test_build123d_docs_support_code_and_images(tmp_path) -> None:
    ctx = context(tmp_path)

    page = run(
        get("read").run(
            ctx,
            {"path": "docs/sdk/build123d/tttt.md"},
        )
    )
    snippet = run(
        get("read").run(
            ctx,
            {
                "path": "docs/sdk/build123d/assets/ttt/ttt-23-t-24-curved_support.py",
                "offset": 1,
                "limit": 1,
            },
        )
    )
    assert "ttt-23-t-24-curved_support.py" in page
    assert "[Showing lines 1-1 of " in snippet

    image = run(
        get("view_image").run(
            ctx,
            {"path": "docs/sdk/build123d/assets/AngleIron.png"},
        )
    )
    assert image.text.startswith("docs/sdk/build123d/assets/AngleIron.png (")
    assert image.content_items[0]["type"] == "input_image"


def test_read_rejects_images_and_view_image_returns_typed_content(tmp_path) -> None:
    ctx = context(tmp_path)
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    ctx.workspace.joinpath("image.png").write_bytes(image_bytes)

    with pytest.raises(ValueError, match="use view_image"):
        run(get("read").run(ctx, {"path": "image.png"}))

    result = run(get("view_image").run(ctx, {"path": "image.png"}))

    assert result.text == "image.png (1x1 px, original detail)"
    image_url = result.content_items[0]["image_url"]
    assert image_url.startswith("data:image/png;base64,")
    assert base64.b64decode(image_url.split(",", 1)[1]) == image_bytes


def test_view_image_uses_packaged_webp_companion_for_svg(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(
        get("view_image").run(
            ctx,
            {"path": "docs/sdk/build123d/assets/align.svg"},
        )
    )

    assert result.text.startswith("docs/sdk/build123d/assets/align.svg (")
    assert result.text.endswith(", shown from docs/sdk/build123d/assets/align.svg.webp)")
    assert result.content_items[0]["image_url"].startswith("data:image/webp;base64,")


def test_view_image_never_enlarges_or_exceeds_the_patch_limit(tmp_path) -> None:
    ctx = context(tmp_path)
    source_size = (1_249, 1_985)
    image = Image.new("RGB", source_size, color="white")
    image.save(ctx.workspace / "near-limit.png")

    result = run(get("view_image").run(ctx, {"path": "near-limit.png"}))

    output_size = shown_size(result.text)
    assert output_size[0] <= source_size[0]
    assert output_size[1] <= source_size[1]
    assert (
        math.ceil(output_size[0] / 32) * math.ceil(output_size[1] / 32)
        <= LIMITS["original"].max_patches
    )
    high = run(
        get("view_image").run(
            ctx,
            {"path": "near-limit.png", "detail": "high"},
        )
    )
    high_size = shown_size(high.text)
    assert math.ceil(high_size[0] / 32) * math.ceil(high_size[1] / 32) <= LIMITS["high"].max_patches


def shown_size(text: str) -> tuple[int, int]:
    """The pixel size a view_image result reports."""
    match = re.search(r"\((\d+)x(\d+) px", text)
    assert match is not None
    return int(match[1]), int(match[2])


def test_prepare_image_rotates_converts_and_bounds_images(tmp_path) -> None:
    jpeg_path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20), color="white").save(jpeg_path, exif=exif)
    rotated = prepare_image(jpeg_path)
    assert (rotated.width, rotated.height) == (20, 40)

    gif_path = tmp_path / "still.gif"
    Image.new("RGB", (20, 10), color="white").save(gif_path)
    converted = prepare_image(gif_path)
    assert converted.mime_type == "image/png"

    large_path = tmp_path / "large.png"
    Image.new("RGB", (6_100, 100), color="white").save(large_path)
    bounded = prepare_image(large_path)
    assert bounded.width == 6_000
    assert bounded.height < 100


def test_prepare_image_rejects_animated_and_oversized_files(monkeypatch, tmp_path) -> None:
    animated_path = tmp_path / "animated.gif"
    frames = [Image.new("RGB", (2, 2), color=color) for color in ("white", "black")]
    frames[0].save(animated_path, save_all=True, append_images=frames[1:])
    with pytest.raises(ValueError, match="animated GIF"):
        prepare_image(animated_path)

    image_path = tmp_path / "image.png"
    Image.new("RGB", (1, 1), color="white").save(image_path)
    monkeypatch.setattr("articraft.agent.images.MAX_IMAGE_BYTES", 1)
    with pytest.raises(ValueError, match="image exceeds"):
        prepare_image(image_path)


def test_edit_replaces_unique_text(tmp_path) -> None:
    ctx = context(tmp_path)
    path = ctx.workspace / "main.py"
    path.write_text("old\n", encoding="utf-8")

    result = run(
        get("edit").run(
            ctx,
            {"path": "main.py", "edits": [{"old_text": "old", "new_text": "new"}]},
        )
    )

    assert result == "Edited main.py (1 replacement)."
    assert path.read_text(encoding="utf-8") == "new\n"


def test_edit_fails_when_text_is_not_unique(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("main.py").write_text("x\nx\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"matched 2 times \(L1, L2\)"):
        run(
            get("edit").run(
                ctx,
                {"path": "main.py", "edits": [{"old_text": "x", "new_text": "y"}]},
            )
        )


def test_edit_points_at_the_closest_line_when_text_is_not_found(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("main.py").write_text("a = 1\n    width = 0.25\n", encoding="utf-8")

    with pytest.raises(ValueError) as near:
        run(
            get("edit").run(
                ctx,
                {"path": "main.py", "edits": [{"old_text": "width = 0.250", "new_text": "y"}]},
            )
        )
    with pytest.raises(ValueError) as nowhere:
        run(
            get("edit").run(
                ctx,
                {"path": "main.py", "edits": [{"old_text": "zzzzzzzz", "new_text": "y"}]},
            )
        )

    assert str(near.value) == (
        "edits[0].old_text matched 0 times; the closest line is L2: '    width = 0.25'. "
        "Copy the text exactly, including indentation"
    )
    assert str(nowhere.value) == (
        "edits[0].old_text matched 0 times; read the file again and copy the text exactly"
    )


def test_edit_applies_disjoint_replacements_atomically(tmp_path) -> None:
    ctx = context(tmp_path)
    path = ctx.workspace / "main.py"
    path.write_text("alpha\nmiddle\nomega\n", encoding="utf-8")

    result = run(
        get("edit").run(
            ctx,
            {
                "path": "main.py",
                "edits": [
                    {"old_text": "alpha", "new_text": "first"},
                    {"old_text": "omega", "new_text": "last"},
                ],
            },
        )
    )

    assert result == "Edited main.py (2 replacements)."
    assert path.read_text(encoding="utf-8") == "first\nmiddle\nlast\n"


def test_edit_does_not_write_when_one_replacement_fails(tmp_path) -> None:
    ctx = context(tmp_path)
    path = ctx.workspace / "main.py"
    original = "alpha\nomega\n"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match=r"edits\[1\].*matched 0 times"):
        run(
            get("edit").run(
                ctx,
                {
                    "path": "main.py",
                    "edits": [
                        {"old_text": "alpha", "new_text": "first"},
                        {"old_text": "missing", "new_text": "last"},
                    ],
                },
            )
        )

    assert path.read_text(encoding="utf-8") == original


def test_edit_rejects_overlapping_and_noop_replacements(tmp_path) -> None:
    ctx = context(tmp_path)
    path = ctx.workspace / "main.py"
    path.write_text("alpha beta\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overlap"):
        run(
            get("edit").run(
                ctx,
                {
                    "path": "main.py",
                    "edits": [
                        {"old_text": "alpha beta", "new_text": "whole"},
                        {"old_text": "beta", "new_text": "tail"},
                    ],
                },
            )
        )
    with pytest.raises(ValueError, match="would not change"):
        run(
            get("edit").run(
                ctx,
                {
                    "path": "main.py",
                    "edits": [{"old_text": "alpha", "new_text": "alpha"}],
                },
            )
        )

    assert path.read_text(encoding="utf-8") == "alpha beta\n"


def test_edit_accepts_the_legacy_single_replacement_shape(tmp_path) -> None:
    ctx = context(tmp_path)
    path = ctx.workspace / "main.py"
    path.write_text("old\n", encoding="utf-8")

    result = run(get("edit").run(ctx, {"path": "main.py", "old_text": "old", "new_text": "new"}))

    assert result == "Edited main.py (1 replacement)."
    assert path.read_text(encoding="utf-8") == "new\n"


def test_edit_rejects_symlinked_sdk_docs(tmp_path) -> None:
    ctx = context(tmp_path)

    with pytest.raises(ValueError, match="inside"):
        run(
            get("edit").run(
                ctx,
                {
                    "path": "docs/sdk/common/20_core_types.md",
                    "edits": [{"old_text": "Core Types", "new_text": "Core Values"}],
                },
            )
        )


def test_write_creates_parent_dirs(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(get("write").run(ctx, {"path": "parts/main.py", "content": "x"}))

    assert result == "Wrote parts/main.py (1 bytes)."
    assert ctx.workspace.joinpath("parts", "main.py").read_text(encoding="utf-8") == "x"


def test_write_rejects_symlinked_sdk_docs(tmp_path) -> None:
    ctx = context(tmp_path)

    with pytest.raises(ValueError, match="inside"):
        run(get("write").run(ctx, {"path": "docs/sdk/common/new.md", "content": "x"}))


def test_create_run_links_sdk_docs(tmp_path) -> None:
    ctx = context(tmp_path)

    link = ctx.workspace / "docs" / "sdk"
    assert link.is_symlink()
    assert link.joinpath("common", "00_quickstart.md").is_file()


def test_workspace_digest_ignores_docs_caches_and_temp_files(tmp_path) -> None:
    ctx = context(tmp_path)
    baseline = workspace_digest(ctx.workspace)

    for directory in (
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".git",
    ):
        path = ctx.workspace / directory
        path.mkdir()
        path.joinpath("generated.txt").write_text("ignored", encoding="utf-8")
    for name in (
        "helper.pyc",
        "main.py~",
        ".main.py.swp",
        ".#main.py",
        "#main.py#",
        ".~lock.main.py#",
        ".DS_Store",
    ):
        ctx.workspace.joinpath(name).write_text("ignored", encoding="utf-8")
    docs = ctx.workspace / "docs"
    docs.joinpath("sdk").unlink()
    docs.rmdir()
    external_docs = tmp_path / "external-docs"
    external_docs.mkdir()
    external_docs.joinpath("changed.txt").write_text("external", encoding="utf-8")
    docs.symlink_to(external_docs, target_is_directory=True)

    assert workspace_digest(ctx.workspace) == baseline

    ctx.workspace.joinpath("build").mkdir()
    ctx.workspace.joinpath("build", "generated.py").write_text("authored", encoding="utf-8")
    assert workspace_digest(ctx.workspace) != baseline


def test_workspace_digest_hashes_non_doc_symlink_targets(tmp_path) -> None:
    ctx = context(tmp_path)
    target = tmp_path / "shared.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    ctx.workspace.joinpath("shared.py").symlink_to(target)
    baseline = workspace_digest(ctx.workspace)

    target.write_text("VALUE = 2\n", encoding="utf-8")

    assert workspace_digest(ctx.workspace) != baseline


def test_workspace_digest_is_independent_of_workspace_location(tmp_path) -> None:
    left = context(tmp_path / "left")
    right = context(tmp_path / "right")
    left.workspace.joinpath("helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    right.workspace.joinpath("helper.py").write_text("VALUE = 1\n", encoding="utf-8")

    assert workspace_digest(left.workspace) == workspace_digest(right.workspace)


def test_exec_command_reports_output_and_return_code(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(get("exec_command").run(ctx, {"command": "printf hi; exit 3"}))

    wall_time, state, label, output = result.split("\n")
    assert re.fullmatch(r"Wall time: \d+\.\d{4} seconds", wall_time)
    assert (state, label, output) == ("Process exited with code 3", "Output:", "hi")
    assert ctx.exec_sessions.live_ids() == ()
    assert not ctx.run_dir.joinpath(".tmp").exists()


def test_exec_command_reads_as_a_terminal_would(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("boom.py").write_text("print('before')\nraise SystemExit(1/0)\n")

    result = run(get("exec_command").run(ctx, {"command": '"$ARTICRAFT_PYTHON" boom.py'}))

    # One stream in the order it was written, unbuffered, with workspace files named
    # the way the other tools take them.
    output = exec_output(result)
    assert output.startswith("before\nTraceback (most recent call last):\n")
    assert '  File "boom.py", line 2, in <module>' in output
    assert str(tmp_path) not in output
    assert "Process exited with code 1" in result


def test_exec_command_does_not_receive_api_credentials(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("EXAMPLE_API_KEY", "example-secret")
    monkeypatch.setenv("VISIBLE_SETTING", "visible")
    ctx = context(tmp_path)
    command = (
        f"{shlex.quote(sys.executable)} -c "
        "'import json, os; print(json.dumps({key: os.environ.get(key) for key in "
        '["OPENAI_API_KEY", "EXAMPLE_API_KEY", "VISIBLE_SETTING", '
        '"ARTICRAFT_PYTHON"]}))\''
    )

    result = run(get("exec_command").run(ctx, {"command": command}))

    assert json.loads(exec_output(result)) == {
        "OPENAI_API_KEY": None,
        "EXAMPLE_API_KEY": None,
        "VISIBLE_SETTING": "visible",
        "ARTICRAFT_PYTHON": sys.executable,
    }


def test_exec_command_renders_public_sdk_previews_before_compile(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("main.py").write_text(
        """from articraft.sdk import (
    JointAxis,
    JointDOF,
    JointFrame,
    RigidBodyAssembly,
    BoxGeometry,
    TestContext,
    TestReport,
)

object_model = RigidBodyAssembly("slider")
base = object_model.rigid_body("base")
base.add(BoxGeometry((0.5, 0.5, 0.5)), name="base")
slider = object_model.rigid_body("slider")
slider.add(BoxGeometry((0.2, 0.2, 0.2)), name="block")
object_model.joint(
    "slide",
    base.at(),
    slider.at(),
    dofs=(JointDOF(JointAxis.TRANS_X, limits=(0.0, 1.0)),),
)

def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
        encoding="utf-8",
    )
    ctx.workspace.joinpath("previews.py").write_text(
        """from main import object_model
from articraft.sdk import (
    MeridionalSectionView,
    ModelView,
    MotionStripView,
    SectionView,
    render_view,
)

render_view(
    object_model,
    ModelView.three_quarter(
        width=240,
        height=180,
        selected_parts=("slider",),
    ),
    "qa/previews/selected.png",
)
render_view(
    object_model,
    SectionView(width=240, height=180, plane_normal=(0.0, 1.0, 0.0)),
    "qa/previews/section.png",
)
render_view(
    object_model,
    MeridionalSectionView(width=240, height=180),
    "qa/previews/meridional.png",
)
render_view(
    object_model,
    MotionStripView(
        "slide",
        positions=(0.0, 0.5, 1.0),
        view=ModelView.side(width=160, height=140),
    ),
    "qa/previews/motion.png",
)
""",
        encoding="utf-8",
    )

    result = run(
        get("exec_command").run(
            ctx,
            {"command": '"$ARTICRAFT_PYTHON" previews.py'},
        )
    )

    assert "Process exited with code 0" in result, result
    assert ctx.compile_result is None
    for name in ("selected.png", "section.png", "meridional.png", "motion.png"):
        image_path = ctx.workspace / "qa" / "previews" / name
        assert image_path.is_file()
        with Image.open(image_path) as image:
            assert image.width > 0
            assert image.height > 0


def test_preview_output_invalidates_compile_freshness(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.successful_compile_result = fake_compile_payload()
    ctx.successful_compile_digest = workspace_digest(ctx.workspace)
    assert ctx.refresh_compile_freshness()

    result = run(
        get("exec_command").run(
            ctx,
            {"command": "mkdir -p qa/previews && printf preview > qa/previews/detail.txt"},
        )
    )

    assert "Process exited with code 0" in result
    assert not ctx.refresh_compile_freshness()


def test_exec_command_reports_timeout(tmp_path) -> None:
    ctx = context(tmp_path)
    command = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(2)'"

    result = run(get("exec_command").run(ctx, {"command": command, "timeout": 0.1}))

    assert "Process killed after the 0.1 second timeout" in result
    assert ctx.exec_sessions.live_ids() == ()


def test_exec_command_rejects_cwd_outside_run_dir(tmp_path) -> None:
    ctx = context(tmp_path)

    with pytest.raises(ValueError, match="run workspace"):
        run(get("exec_command").run(ctx, {"command": "pwd", "cwd": str(tmp_path)}))


def test_exec_command_returns_session_and_write_stdin_polls(tmp_path) -> None:
    ctx = context(tmp_path)
    command = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(.4); print(\"late\")'"

    async def exercise() -> tuple[str, str]:
        first = await get("exec_command").run(ctx, {"command": command, "yield_time_ms": 50})
        # An empty poll waits for the command, not for the short yield it was given:
        # one poll finishes a running script instead of a turn per yield.
        second = await get("write_stdin").run(ctx, {"session_id": 1, "yield_time_ms": 10})
        return str(first), str(second)

    first, second = run(exercise())

    assert "Process running with session ID 1\nOutput:\n" in first
    assert second.endswith("Process exited with code 0\nOutput:\nlate\n")
    assert wall_seconds(second) < 3.0


def test_exec_command_rejects_a_second_live_session(tmp_path) -> None:
    ctx = context(tmp_path)
    command = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(60)'"

    async def exercise() -> None:
        await get("exec_command").run(ctx, {"command": command, "yield_time_ms": 10})
        # The refusal says how to move on: wait for the session or interrupt it.
        with pytest.raises(ValueError, match=r"session 1 is still running.*\\u0003"):
            await get("exec_command").run(ctx, {"command": "printf second"})
        interrupted = await get("write_stdin").run(
            ctx,
            {"session_id": 1, "chars": "\x03", "yield_time_ms": 5000},
        )
        # A command stopped by a signal exits the way a shell reports it: 128 + SIGINT.
        assert "Process exited with code 130" in str(interrupted) or "code 1" in str(interrupted)
        with pytest.raises(ValueError, match="session 1 has already exited"):
            await get("write_stdin").run(ctx, {"session_id": 1})
        with pytest.raises(ValueError, match="unknown session_id: 9"):
            await get("write_stdin").run(ctx, {"session_id": 9})

    run(exercise())


def test_write_stdin_sends_input(tmp_path) -> None:
    ctx = context(tmp_path)
    command = f"{shlex.quote(sys.executable)} -c 'import sys; print(sys.stdin.readline().strip().upper())'"

    async def exercise() -> str:
        await get("exec_command").run(ctx, {"command": command, "yield_time_ms": 50})
        second = await get("write_stdin").run(
            ctx,
            {"session_id": 1, "chars": "hello\n", "yield_time_ms": 5000},
        )
        return str(second)

    second = run(exercise())

    assert second.endswith("Process exited with code 0\nOutput:\nHELLO\n")


def test_write_stdin_ends_input_like_a_terminal(tmp_path) -> None:
    ctx = context(tmp_path)

    async def exercise() -> tuple[str, str]:
        await get("exec_command").run(ctx, {"command": "cat; echo done", "yield_time_ms": 50})
        # A write waits a moment for the reply, not for the command to end.
        echoed = await get("write_stdin").run(
            ctx, {"session_id": 1, "chars": "hi\n", "yield_time_ms": 1500}
        )
        ended = await get("write_stdin").run(
            ctx, {"session_id": 1, "chars": "\x04", "yield_time_ms": 5000}
        )
        return str(echoed), str(ended)

    echoed, ended = run(exercise())

    assert echoed.endswith("Process running with session ID 1\nOutput:\nhi\n")
    assert wall_seconds(echoed) < 3.0
    assert ended.endswith("Process exited with code 0\nOutput:\ndone\n")


def test_exec_command_truncates_output_middle(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(
        get("exec_command").run(
            ctx,
            {"command": "printf 0123456789abcdefghij", "max_output_tokens": 3},
        )
    )

    # The start and the end survive, and the cut says how much went missing.
    assert result.endswith(
        "Warning: truncated output (original token count: 5)\n"
        "Output:\n012345\n…2 tokens truncated…\nefghij"
    )


def test_exec_sessions_aclose_logs_cleanup_errors(caplog) -> None:
    class BrokenSession:
        session_id = 7

        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    sessions = ExecSessions()
    sessions._sessions[7] = BrokenSession()  # type: ignore[assignment]
    caplog.set_level(logging.WARNING, logger="articraft.agent.tools._exec")

    run(sessions.aclose())

    assert sessions._sessions == {}
    assert "failed to close exec session 7 during run cleanup" in caplog.text


def exec_output(result: object) -> str:
    """What the command printed, without the lines that describe the process."""
    return str(result).partition("\nOutput:\n")[2]


def wall_seconds(result: str) -> float:
    match = re.match(r"Wall time: ([\d.]+) seconds", result)
    assert match is not None
    return float(match[1])


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_exec_reaps_detached_descendants_after_exit(tmp_path) -> None:
    """A command's detached children die with the tracked shell."""
    ctx = context(tmp_path)

    result = run(
        get("exec_command").run(
            ctx,
            {
                "command": "nohup sleep 60 >/dev/null 2>&1 & echo $!",
                "login": False,
                "yield_time_ms": 2000,
            },
        )
    )

    pid = int(exec_output(result).strip())
    deadline = time.monotonic() + 5
    while _process_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _process_exists(pid)


def test_exec_command_zero_output_budget_returns_only_a_truncation_marker(tmp_path) -> None:
    ctx = context(tmp_path)

    result = run(
        get("exec_command").run(
            ctx,
            {"command": "printf hello", "max_output_tokens": 0},
        )
    )

    assert exec_output(result) == "\n…2 tokens truncated…\n"


def test_compile_tool_compiles_workspace(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.workspace.joinpath("main.py").write_text(
        """
from build123d import *

from articraft.sdk import RigidBodyAssembly, TestContext, TestReport


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("box")
    base = model.rigid_body("base")
    base.add(Box(1, 1, 1), name="body")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
        encoding="utf-8",
    )

    result = run(get("compile").run(ctx, {}))

    # The agent reads one signals block and nothing else: no envelope, no images.
    assert result.startswith("<compile_signals>\n<summary>\nstatus=success ")
    assert result.endswith("</compile_signals>")
    assert "data:image" not in result
    assert ctx.compile_result is not None
    assert ctx.compile_result["compile_report"]["status"] == "success"
    assert ctx.refresh_compile_freshness()


def test_cached_compile_success_resets_failure_streak(tmp_path) -> None:
    ctx = context(tmp_path)
    ctx.successful_compile_result = fake_compile_payload(
        compile_report=build_compile_report_from_payload(
            {"status": "success", "test_report": None}
        ),
    )
    ctx.successful_compile_digest = workspace_digest(ctx.workspace)
    ctx.last_compile_failure_signature = "previous-failure"
    ctx.consecutive_compile_failures = 2

    result = run(get("compile").run(ctx, {}))

    assert "status=success" in result
    assert ctx.last_compile_failure_signature is None
    assert ctx.consecutive_compile_failures == 0
