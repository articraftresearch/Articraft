from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_agent_tools_and_workspace_do_not_load_the_cad_compiler(tmp_path: Path) -> None:
    code = """
import sys
from pathlib import Path
from articraft.agent.tools import schemas
from articraft.agent.workspace.local import LocalWorkspace

names = {schema["name"] for schema in schemas()}
assert {"read", "write", "edit", "compile"} <= names
workspace = LocalWorkspace(output_dir=Path(sys.argv[1]))
run = workspace.create_run("import-test")
assert (run / "workspace" / "main.py").is_file()
heavy = {"articraft.compiler.feedback", "articraft.sdk", "build123d", "OCP"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_compile_results_still_reach_the_agent_as_feedback(tmp_path: Path) -> None:
    from articraft.agent.tools import ToolContext
    from articraft.agent.tools.compile import _internal_result, _signals
    from articraft.agent.workspace.local import LocalWorkspace, _finalize_result
    from articraft.compiler.result import CompileResult

    workspace = LocalWorkspace(output_dir=tmp_path)
    run = workspace.create_run("feedback-test")
    context = ToolContext(workspace, run, run / "workspace")
    payload = _finalize_result(CompileResult(status="error", error="test failure"), 1)
    feedback = _signals(_internal_result(context, payload))
    assert feedback.startswith("<compile_signals>")
    assert "test failure" in feedback
    assert context.consecutive_compile_failures == 1


def test_formatting_worker_results_keeps_cad_out_of_the_parent() -> None:
    code = """
import sys
from articraft.agent.workspace.local import _finalize_payload
from articraft.compiler.feedback import render_compile_report

for raw in [
    {"status": "success", "test_report": {"checks_run": 1}},
    {"status": "error", "error": "worker timeout"},
    {"status": "error", "test_report": {"failures": [{"name": "example", "kind": "contact"}]}},
]:
    payload = _finalize_payload(raw, stderr="", returncode=0)
    text = render_compile_report(payload["compile_report"])["signals_text"]
    if raw.get("test_report", {}).get("failures"):
        assert "exact_contact_gap" in text, text

heavy = {"articraft.sdk.testing", "build123d", "OCP", "fcl", "trimesh"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_mesh_device_compiles_and_exports_before_loading_cad(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "result").mkdir()
    (workspace / "main.py").write_text("""
from articraft.sdk import RigidBodyAssembly, RoundedBoxGeometry, TestContext

object_model = RigidBodyAssembly("sample")
body = object_model.rigid_body("case")
body.add(RoundedBoxGeometry((0.1, 0.2, 0.3), 0.01), name="block")
body.at((0, 0, 0))

def run_tests():
    ctx = TestContext(object_model)
    ctx.expect_bounds(minimum=(-0.05, -0.1, -0.15), maximum=(0.05, 0.1, 0.15), tolerance=1e-4)
    return ctx.report()
""")
    code = """
import sys
from pathlib import Path
from articraft.compiler.worker import compile_run

result = compile_run(Path(sys.argv[1]))
assert result["status"] == "success", result.get("error")
assert not {"build123d", "OCP"}.intersection(sys.modules)

from typing import get_type_hints
from articraft.sdk.bodies import Geometry, RigidBody
from articraft.sdk.frames import FrameSource
from build123d import Box
assert get_type_hints(RigidBody.add)["shape"] == Geometry
assert get_type_hints(RigidBody.at)["source"] == FrameSource
shape = Box(1, 1, 1)
assert isinstance(shape, Geometry) and isinstance(shape, FrameSource)
body = RigidBody("test")
body.add(shape, name="part")
body.at(shape)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
