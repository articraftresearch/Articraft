from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

import articraft.agent.workspace.local as local_module
from articraft.agent.record import Record, read_conversation
from articraft.agent.workspace.local import (
    DEFAULT_MAIN_PY,
    LocalWorkspace,
    _run_isolated_process,
)
from articraft.compiler.worker import _merge_test_reports, _serialize_test_report
from articraft.sdk import TestFailure, TestReport


def write_main(run_dir, code: str) -> None:
    run_dir.joinpath("workspace", "main.py").write_text(code, encoding="utf-8")


def _assert_process_exited(pid: int) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if not _process_exists(pid):
            return
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    pytest.fail(f"process {pid} was still running after compile timeout")


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_create_run_seeds_an_editable_scaffold_and_docs(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("seeded")

    assert run_dir.joinpath("workspace", "main.py").read_text() == DEFAULT_MAIN_PY
    assert run_dir.joinpath("workspace", "docs", "sdk").is_symlink()
    assert Record.load(run_dir / "record.json") == Record(run_id="seeded")


def test_compile_path_exports_usdz_but_only_updates_attempt_data(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("box")

    result = env.compile_path(run_dir)

    assert result["status"] == "success"
    assert result["usdz"] == str(run_dir / "result" / "usdz" / "0000.usdz")
    assert result["compile_report"]["status"] == "success"
    assert result["compile_report"]["counts"]["failures"] == 0
    assert "<compile_signals>" in result["compile_report"]["signals_text"]
    assert result["model_summary"] == (
        "object: 1 rigid body, 0 joints, 0.2 x 0.2 x 0.1 m overall (x y z)\n"
        "rigid bodies (world bounds in m):\n"
        "  base  x -0.1..0.1  y -0.1..0.1  z -0.05..0.05  shapes: body"
    )
    assert (
        f"<model>\n{result['model_summary']}\n</model>"
        in (result["compile_report"]["signals_text"])
    )
    assert result["compile_stats"]["total_seconds"] > 0.0
    assert result["compile_stats"]["model"] == {
        "parts": 1,
        "shapes": 1,
        "articulations": 0,
    }
    assert not {"run", "run_id", "workspace", "entrypoint", "result"} & result.keys()
    assert "loading main.py and building the model" in result["compile_stats"]["phases"]
    assert not run_dir.joinpath("result", ".compile-progress.json").exists()
    manifest = json.loads(run_dir.joinpath("result", "model.json").read_text())
    assert manifest["name"] == "object"
    assert "qa_report" not in result
    assert not run_dir.joinpath("workspace", "qa").exists()
    assert not run_dir.joinpath("result", "qa").exists()
    assert not list(run_dir.joinpath("result").rglob("*.png"))

    assert Record.load(run_dir / "record.json") == Record(
        run_id="box",
        status="created",
        attempts=1,
    )
    assert read_conversation(run_dir / "conversation.jsonl") == []


def test_failed_checks_save_a_usdz_without_publishing_it(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("failure")
    write_main(
        run_dir,
        """from build123d import Box
from articraft.sdk import RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("failure")
base = object_model.rigid_body("base")
base.add(Box(1, 1, 1), name="body")

def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.fail("prompt feature", "missing")
    return ctx.report()
""",
    )

    first = env.compile_path(run_dir)
    second = env.compile_path(run_dir)

    assert first["status"] == second["status"] == "error"
    assert first["usdz"] == str(run_dir / "result" / "usdz" / "0000.usdz")
    assert second["usdz"] == str(run_dir / "result" / "usdz" / "0001.usdz")
    assert Path(first["usdz"]).is_file()
    assert Path(second["usdz"]).is_file()
    assert run_dir.joinpath("result", "model.json").is_file()
    assert not run_dir.joinpath("result", "qa").exists()
    assert first["test_report"]["passed"] is False
    record = Record.load(run_dir / "record.json")
    assert record.status == "created"
    assert record.attempts == 2
    assert record.result == ""


def test_a_fatal_attempt_does_not_consume_the_next_usdz_number(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("versions")
    first = env.compile_path(run_dir)
    write_main(run_dir, "raise RuntimeError('bad edit')\n")
    failed = env.compile_path(run_dir)
    write_main(run_dir, DEFAULT_MAIN_PY)
    second = env.compile_path(run_dir)

    assert first["usdz"].endswith("0000.usdz")
    assert failed["status"] == "error"
    assert not failed.get("usdz")
    assert second["usdz"].endswith("0001.usdz")


def test_compile_path_supports_workspace_modules(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("modules")
    parts = run_dir / "workspace" / "parts"
    parts.mkdir()
    parts.joinpath("body.py").write_text(
        """from build123d import Box
from articraft.sdk import RigidBodyAssembly

def build():
    model = RigidBodyAssembly("module")
    base = model.rigid_body("base")
    base.add(Box(0.2, 0.2, 0.2), name="body")
    return model
""",
        encoding="utf-8",
    )
    write_main(
        run_dir,
        """from articraft.sdk import TestContext, TestReport
from parts.body import build

object_model = build()

def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
    )

    assert env.compile_path(run_dir)["status"] == "success"


def test_compile_worker_runs_from_run_dir_without_api_credentials(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("EXAMPLE_API_KEY", "example-secret")
    monkeypatch.setenv("VISIBLE_SETTING", "visible")
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("worker-boundary")
    write_main(
        run_dir,
        """import json
import os
from pathlib import Path
from build123d import Box
from articraft.sdk import RigidBodyAssembly, TestContext, TestReport

Path("worker-boundary.json").write_text(json.dumps({
    "cwd": str(Path.cwd()),
    "openai": os.environ.get("OPENAI_API_KEY"),
    "example": os.environ.get("EXAMPLE_API_KEY"),
    "visible": os.environ.get("VISIBLE_SETTING"),
}), encoding="utf-8")
object_model = RigidBodyAssembly("boundary")
object_model.rigid_body("body").add(Box(0.1, 0.1, 0.1), name="shell")

def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
    )

    result = env.compile_path(run_dir)
    assert result["status"] == "success", result
    child = json.loads(
        run_dir.joinpath("workspace", "worker-boundary.json").read_text(encoding="utf-8")
    )

    assert child == {
        "cwd": str(run_dir.joinpath("workspace").resolve()),
        "openai": None,
        "example": None,
        "visible": "visible",
    }


def test_local_environment_starts_worker_from_run_dir(monkeypatch, tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("worker-cwd")
    captured: dict[str, Path] = {}

    def run_worker(args, *, cwd, timeout_seconds, physics_enabled=None):
        captured["cwd"] = cwd
        return local_module._ProcessResult(
            stdout=json.dumps({"status": "success"}),
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(local_module, "_run_isolated_process", run_worker)

    assert env._run_worker(run_dir)["status"] == "success"
    assert captured["cwd"] == run_dir.resolve()


def test_create_run_requires_a_new_simple_run_id(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    env.create_run("one")
    with pytest.raises(FileExistsError):
        env.create_run("one")
    with pytest.raises(ValueError):
        env.create_run("../escape")


def test_compile_path_reports_missing_required_entrypoint_values(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)

    missing_main = env.create_run("missing_main")
    missing_main.joinpath("workspace", "main.py").unlink()
    assert env.compile_path(missing_main)["error"] == "workspace/main.py is required"

    missing_model = env.create_run("missing_model")
    write_main(missing_model, "value = 1\n")
    assert "object_model" in env.compile_path(missing_model)["error"]

    missing_tests = env.create_run("missing_tests")
    write_main(
        missing_tests,
        """from build123d import Box
from articraft.sdk import RigidBodyAssembly
object_model = RigidBodyAssembly("box")
base = object_model.rigid_body("base")
base.add(Box(1, 1, 1), name="body")
""",
    )
    assert "run_tests" in env.compile_path(missing_tests)["error"]

    bad_report = env.create_run("bad_report")
    write_main(
        bad_report,
        """from build123d import Box
from articraft.sdk import RigidBodyAssembly
object_model = RigidBodyAssembly("box")
base = object_model.rigid_body("base")
base.add(Box(1, 1, 1), name="body")
def run_tests():
    return None
""",
    )
    assert "must return TestReport" in env.compile_path(bad_report)["error"]


def test_baseline_overlap_is_a_nonblocking_compiler_diagnostic(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("overlap")
    write_main(
        run_dir,
        """from build123d import Box
from articraft.sdk import JointAxis, JointDOF, JointFrame, RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("overlap")
base = object_model.rigid_body("base"); base.add(Box(1, 1, 1), name="body")
child = object_model.rigid_body("child"); child.add(Box(1, 1, 1), name="body")
object_model.joint(
    "mount",
    base.at(),
    child.at(),
    dofs=(),
)

def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
    )

    result = env.compile_path(run_dir)

    assert result["status"] == "success"
    diagnostic = next(
        finding for finding in result["test_report"]["diagnostics"] if finding["kind"] == "overlap"
    )
    assert diagnostic["name"] == "fail_if_parts_overlap_in_current_pose()"
    signal = next(
        signal
        for signal in result["compile_report"]["signal_bundle"]["signals"]
        if signal["kind"] == "real_overlap"
    )
    assert signal["severity"] == "warning"
    assert signal["source"] == "compiler"
    assert not signal["blocking"]
    assert Path(result["usdz"]).is_file()


def test_compile_reports_custom_visual_artifacts_without_copying_files(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("custom-evidence")
    write_main(
        run_dir,
        """import json
from pathlib import Path
from build123d import Box
from articraft.sdk import RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("evidence")
object_model.rigid_body("body").add(Box(1, 1, 1), name="box")

def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    Path("qa").mkdir(exist_ok=True)
    Path("qa/measurements.json").write_text(
        json.dumps({"width": 1.0}), encoding="utf-8"
    )
    ctx.attach_artifact("qa/measurements.json", name="measurements")
    ctx.attach_artifact("qa/custom_view.png", name="custom view")
    return ctx.report()
""",
    )
    qa_dir = run_dir / "workspace" / "qa"
    qa_dir.mkdir()
    Image.new("RGB", (8, 8), color="white").save(qa_dir / "custom_view.png")
    Image.new("RGB", (8, 8), color="white").save(qa_dir / "working_preview.png")

    result = env.compile_path(run_dir)

    assert result["status"] == "success", result
    assert {item["name"] for item in result["test_report"]["artifacts"]} == {
        "measurements",
        "custom view",
    }
    assert "workspace_path=qa/custom_view.png" in result["compile_report"]["signals_text"]
    assert run_dir.joinpath("workspace", "qa", "working_preview.png").is_file()
    assert not run_dir.joinpath("result", "qa").exists()
    assert not run_dir.joinpath("result", "artifacts").exists()
    assert not list(run_dir.joinpath("result").rglob("*.png"))


def test_disconnected_geometry_is_a_compiler_warning(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("disconnected")
    write_main(
        run_dir,
        """from build123d import Box, Pos
from articraft.sdk import RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("disconnected")
base = object_model.rigid_body("base")
base.add(Pos(X=-1) * Box(0.5, 0.5, 0.5), name="left")
base.add(Pos(X=1) * Box(0.5, 0.5, 0.5), name="right")

def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
    )

    result = env.compile_path(run_dir)

    assert result["status"] == "success"
    assert any("Disconnected geometry" in warning for warning in result["test_report"]["warnings"])
    assert result["compile_report"]["counts"]["warnings"] >= 1


def test_compile_honors_an_exact_shape_overlap_allowance(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("allowance")
    write_main(
        run_dir,
        """from build123d import Box
from articraft.sdk import JointAxis, JointDOF, JointFrame, RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("allowance")
shaft = object_model.rigid_body("shaft"); shaft.add(Box(1, 1, 1), name="steel")
hub = object_model.rigid_body("hub"); hub.add(Box(1, 1, 1), name="liner")
object_model.joint(
    "mount",
    shaft.at(),
    hub.at(),
    dofs=(),
)

def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap(
        "shaft", "hub", shape_a="steel", shape_b="liner", reason="captured shaft"
    )
    return ctx.report()
""",
    )

    result = env.compile_path(run_dir)

    assert result["status"] == "success"
    assert result["test_report"]["allowed_overlaps"][0]["shape_a"] == "liner"
    assert result["test_report"]["allowed_overlaps"][0]["shape_b"] == "steel"


def test_compile_blocks_unhealthy_mesh_and_honors_exact_issue_allowance(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path)
    blocked_run = env.create_run("unhealthy-mesh")
    source = """from articraft.sdk import (
    JointAxis,
    JointDOF,
    JointFrame,
    RigidBodyAssembly,
    BoxGeometry,
    MeshGeometry,
    MeshHealthIssue,
    TestContext,
    TestReport,
)

object_model = RigidBodyAssembly("unhealthy_mesh")
base = object_model.rigid_body("base")
box = BoxGeometry((1, 1, 1))
base.add(MeshGeometry(box.vertices, box.faces[:-1]), name="open-sheet")

def run_tests() -> TestReport:
    return TestContext(object_model).report()
"""
    write_main(blocked_run, source)

    blocked = env.compile_path(blocked_run)

    assert blocked["status"] == "error"
    failure = blocked["test_report"]["failures"][0]
    assert failure["kind"] == "mesh_health"
    assert failure["source"] == "compiler"
    assert "boundary_edges" in failure["details"]
    assert blocked["compile_report"]["signal_bundle"]["signals"][0]["kind"] == "mesh_health"

    allowed_run = env.create_run("allowed-unhealthy-mesh")
    write_main(
        allowed_run,
        source.replace(
            "return TestContext(object_model).report()",
            """ctx = TestContext(object_model)
    ctx.allow_mesh_issues(
        "base",
        shape="open-sheet",
        issues=(MeshHealthIssue.BOUNDARY_EDGES,),
        reason="This exact named shape is an intentional open sheet.",
    )
    return ctx.report()""",
        ),
    )

    allowed = env.compile_path(allowed_run)

    assert allowed["status"] == "success"
    assert allowed["test_report"]["allowed_mesh_issues"][0]["issues"] == ["boundary_edges"]
    assert "Mesh health allowance declared" in allowed["compile_report"]["signals_text"]


def test_compile_path_reports_timeout(tmp_path) -> None:
    env = LocalWorkspace(output_dir=tmp_path, timeout_seconds=0.2)
    run_dir = env.create_run("slow")
    write_main(run_dir, "import time\ntime.sleep(60)\n")

    result = env.compile_path(run_dir)

    assert result["status"] == "error"
    assert "timed out after 0.2s" in result["error"].lower()
    assert result["compile_stats"]["current_phase"] in result["error"]
    assert "ARTICRAFT_COMPILE_TIMEOUT_SECONDS" in result["error"]
    assert result["compile_report"]["status"] == "failure"
    signal = result["compile_report"]["signal_bundle"]["signals"][0]
    assert signal["kind"] == "compile_timeout"
    assert signal["code"] == "COMPILE_TIMEOUT"
    assert not run_dir.joinpath("result", ".compile-progress.json").exists()


@pytest.mark.parametrize(
    ("worker_exits", "ignore_term"), [(False, False), (True, False), (True, True)]
)
def test_isolated_process_timeout_cleans_descendants(
    tmp_path: Path, worker_exits: bool, ignore_term: bool
) -> None:
    worker_pid_file = tmp_path / "worker.pid"
    child_pid_file = tmp_path / "child.pid"
    signal_setup = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_term else ""
    child_code = (
        "from pathlib import Path; import os, signal, time; "
        f"{signal_setup}"
        f"Path({str(child_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        # A broken cleanup still returns so this regression cannot hang the suite.
        "time.sleep(5)"
    )
    worker_code = f"""
import os
import subprocess
import sys
import time
from pathlib import Path

child_pid_file = Path({str(child_pid_file)!r})
subprocess.Popen([sys.executable, "-c", {child_code!r}])
for _ in range(100):
    if child_pid_file.exists():
        break
    time.sleep(0.01)
Path({str(worker_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
{"" if worker_exits else "time.sleep(60)"}
"""
    started = time.monotonic()
    result = _run_isolated_process(
        [sys.executable, "-c", worker_code], cwd=tmp_path, timeout_seconds=1
    )

    assert result.timed_out is True
    assert time.monotonic() - started < 4
    _assert_process_exited(int(worker_pid_file.read_text()))
    _assert_process_exited(int(child_pid_file.read_text()))


def test_merge_test_reports_deduplicates_compiler_owned_checks() -> None:
    authored = TestReport(
        passed=False,
        checks_run=2,
        checks=("custom", "check_model_valid"),
        failures=(TestFailure("check_model_valid", "authored duplicate"),),
        warnings=("one",),
        allowances=("allow", "allow"),
    )
    baseline = TestReport(
        passed=False,
        checks_run=1,
        checks=("check_model_valid",),
        failures=(TestFailure("check_model_valid", "compiler result"),),
        warnings=("one", "two"),
    )

    merged = _merge_test_reports(authored, baseline)

    assert merged.checks == ("custom", "check_model_valid")
    assert merged.failures == (TestFailure("check_model_valid", "compiler result"),)
    assert merged.warnings == ("one", "two")
    assert merged.allowances == ("allow",)


def test_merge_test_reports_keeps_authored_failure_when_baseline_check_passes() -> None:
    authored = TestReport(
        passed=False,
        checks_run=1,
        checks=("check_model_valid",),
        failures=(TestFailure("check_model_valid", "authored constraint"),),
    )
    baseline = TestReport(
        passed=True,
        checks_run=1,
        checks=("check_model_valid",),
        failures=(),
    )

    merged = _merge_test_reports(authored, baseline)

    assert merged.failures == (TestFailure("check_model_valid", "authored constraint"),)
    assert not merged.passed


def test_merge_test_reports_keeps_distinct_same_named_authored_failures() -> None:
    authored = TestReport(
        passed=False,
        checks_run=2,
        checks=("prompt_geometry",),
        failures=(
            TestFailure("prompt_geometry", "missing handle"),
            TestFailure("prompt_geometry", "missing controls"),
        ),
    )
    baseline = TestReport(True, 0, (), ())

    merged = _merge_test_reports(authored, baseline)

    assert merged.failures == authored.failures


def test_serialize_test_report_assigns_failure_provenance_at_worker_boundary() -> None:
    report = TestReport(
        passed=False,
        checks_run=2,
        checks=("authored", "baseline"),
        failures=(
            TestFailure("authored", "authored result"),
            TestFailure("baseline", "compiler result"),
        ),
    )

    serialized = _serialize_test_report(report, compiler_failure_names={"baseline"})

    assert serialized is not None
    assert [failure["source"] for failure in serialized["failures"]] == [
        "tests",
        "compiler",
    ]


def test_physics_export_reuses_only_the_current_post_test_mass(tmp_path, monkeypatch) -> None:
    from articraft.compiler.worker import compile_run
    from articraft.sdk import export, testing
    from articraft.sdk.mass import resolve_mass

    weights = []

    def measured(*args, **kwargs):
        resolved = resolve_mass(*args, **kwargs)
        weights.append(resolved.mass)
        return resolved

    monkeypatch.setattr(testing, "resolve_mass", measured)
    monkeypatch.setattr(export, "resolve_mass", measured)
    run = LocalWorkspace(output_dir=tmp_path).create_run("weigh")
    for mass in (2.0, 4.0):
        write_main(
            run,
            f"""from articraft.sdk import BoxGeometry, MassProperties, RigidBodyAssembly, TestContext
object_model = RigidBodyAssembly("weights")
body = object_model.rigid_body("body", mass_properties=MassProperties(mass=1.0))
body.add(BoxGeometry((0.2, 0.1, 0.05)), name="box")

def run_tests():
    ctx = TestContext(object_model)
    ctx.fail_if_parts_have_no_mass()
    body.mass_properties = MassProperties(mass={mass})
    return ctx.report()
""",
        )
        assert compile_run(run, physics_enabled=True)["status"] == "success"
        manifest = json.loads((run / "result/model.json").read_text())
        assert manifest["rigid_bodies"][0]["mass"]["kilograms"] == mass

    assert weights == [1.0, 2.0, 1.0, 4.0]


def test_one_cad_tessellation_after_authored_tests_per_compile(tmp_path) -> None:
    from unittest.mock import patch

    from articraft.compiler.worker import compile_run
    from articraft.sdk._mesh import core

    run_dir = LocalWorkspace(output_dir=tmp_path).create_run("plate")
    write_main(
        run_dir,
        """from build123d import Box, Location
from articraft.sdk import Material, RigidBodyAssembly, TestContext

object_model = RigidBodyAssembly("plate")
base = object_model.rigid_body("base")
base.add(Box(1, 1, 1), name="cube", material=Material.ALUMINUM)

def run_tests():
    ctx = TestContext(object_model)
    ctx.describe()
    base.shape("cube").move(Location((3, 0, 0)))
    return ctx.report()
""",
    )
    with patch.object(core, "_tessellate", wraps=core._tessellate) as convert:
        for attempt in (1, 2):
            result = compile_run(run_dir, physics_enabled=True)
            assert result["status"] == "success", result["error"]
            manifest = json.loads(Path(result["manifest"]).read_bytes())
            assert manifest["rigid_bodies"][0]["mass"]["center_of_mass"] == [3, 0, 0]
            # Authored code gets its own conversion before the shared compiler pass.
            assert convert.call_count == 2 * attempt
