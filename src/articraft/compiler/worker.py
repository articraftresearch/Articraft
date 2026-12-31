from __future__ import annotations

import contextlib
import io
import json
import os
import runpy
import sys
import time
import traceback
from collections.abc import Hashable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from articraft.compiler.feedback import with_compile_report
from articraft.compiler.result import CompilePayload, CompileResult
from articraft.sdk import (
    FailureKind,
    RigidBodyAssembly,
    TestContext,
    TestMetric,
    TestReport,
)
from articraft.sdk.export import _export_assembly, _SourceGeometry, export_assembly

T = TypeVar("T", bound=Hashable)
_COMPILE_PROGRESS_FILE = ".compile-progress.json"


class _CompileTracker:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.perf_counter()
        self.current_phase = "starting the compile worker"
        self.phase_started = self.started
        self.phases: dict[str, float] = {}
        self.model: dict[str, int] = {}
        self._write()

    @contextlib.contextmanager
    def phase(self, name: str):
        self.current_phase = name
        self.phase_started = time.perf_counter()
        self._write()
        try:
            yield
        finally:
            self.phases[name] = round(time.perf_counter() - self.phase_started, 4)
            self._write()

    def set_model(self, obj: RigidBodyAssembly) -> None:
        self.model = {
            "parts": len(obj.rigid_bodies),
            "shapes": sum(1 for body in obj.rigid_bodies for _shape in body._iter_shapes()),
            "articulations": len(obj.joints),
        }
        self._write()

    def finish(self) -> dict[str, Any]:
        self.current_phase = "finishing the compile"
        self.phase_started = time.perf_counter()
        self._write()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        now = time.perf_counter()
        return {
            "total_seconds": round(now - self.started, 4),
            "current_phase": self.current_phase,
            "current_phase_seconds": round(now - self.phase_started, 4),
            "phases": dict(self.phases),
            "model": dict(self.model),
        }

    def remove(self) -> None:
        self.path.unlink(missing_ok=True)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.snapshot()), encoding="utf-8")


def compile_run(
    run_dir: Path, *, include_report: bool = True, physics_enabled: bool = False
) -> CompilePayload:
    workspace = run_dir / "workspace"
    result_dir = run_dir / "result"
    tracker = _CompileTracker(result_dir / _COMPILE_PROGRESS_FILE)
    result = _compile_workspace(
        workspace, result_dir, tracker=tracker, physics_enabled=physics_enabled
    )
    result.compile_stats = tracker.finish()
    tracker.remove()
    payload = result.to_payload()
    return with_compile_report(payload) if include_report else payload


@dataclass(frozen=True, slots=True)
class TextureRunResult:
    succeeded: bool
    requested_shapes: int = 0
    textured_shapes: int = 0
    errors: tuple[str, ...] = ()
    error: str | None = None
    usdz: Path | None = None

    @property
    def applied(self) -> bool:
        return self.textured_shapes > 0


def texture_run(run_dir: Path) -> TextureRunResult:
    """Re-export a compiled run's result with texture maps.

    It rebuilds the final model, then re-exports a single textured USDZ in place
    of the parametric attempt outputs. Any failure leaves the parametric result
    untouched and is returned as data so it is never fatal to a run.
    """

    # Resolve before chdir: relative paths would otherwise break once the cwd
    # moves into the workspace below.
    run_dir = Path(run_dir).resolve()
    workspace = run_dir / "workspace"
    result_dir = run_dir / "result"
    if not (workspace / "main.py").is_file():
        return TextureRunResult(succeeded=False, error="workspace/main.py is required")

    previous_cwd = Path.cwd()
    sys.path.insert(0, str(workspace))
    manifest = result_dir / "model.json"
    previous_manifest = manifest.read_bytes() if manifest.is_file() else None
    try:
        os.chdir(workspace)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            globals_dict = runpy.run_path(str(workspace / "main.py"), run_name="__main__")
            object_model = globals_dict.get("object_model")
            if not isinstance(object_model, RigidBodyAssembly):
                return TextureRunResult(
                    succeeded=False,
                    error="main.py must define object_model as a RigidBodyAssembly",
                )
            export_result = export_assembly(object_model, result_dir, textured=True)

            report = export_result.textures
            if report.textured_shapes == 0:
                if previous_manifest is None:
                    manifest.unlink(missing_ok=True)
                else:
                    manifest_temp = manifest.with_name(f".{manifest.name}.texture-restore")
                    manifest_temp.write_bytes(previous_manifest)
                    manifest_temp.replace(manifest)
                export_result.usdz.unlink(missing_ok=True)
            else:
                for stale in (result_dir / "usdz").glob("*.usdz"):
                    if stale != export_result.usdz:
                        stale.unlink()
        return TextureRunResult(
            succeeded=True,
            requested_shapes=report.requested_shapes,
            textured_shapes=report.textured_shapes,
            errors=report.errors,
            usdz=export_result.usdz if report.textured_shapes > 0 else None,
        )
    except Exception as exc:
        return TextureRunResult(succeeded=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        os.chdir(previous_cwd)
        with contextlib.suppress(ValueError):
            sys.path.remove(str(workspace))


def _compile_workspace(
    workspace: Path,
    export_dir: Path,
    *,
    tracker: _CompileTracker,
    physics_enabled: bool = False,
) -> CompileResult:
    export_dir.mkdir(parents=True, exist_ok=True)

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    result = CompileResult()

    previous_cwd = Path.cwd()
    sys.path.insert(0, str(workspace))
    try:
        os.chdir(workspace)
        with (
            contextlib.redirect_stdout(captured_stdout),
            contextlib.redirect_stderr(captured_stderr),
        ):
            with tracker.phase("loading main.py and building the model"):
                globals_dict = runpy.run_path(str(workspace / "main.py"), run_name="__main__")
            object_model = globals_dict.get("object_model")
            if not isinstance(object_model, RigidBodyAssembly):
                raise TypeError("main.py must define object_model as a RigidBodyAssembly")
            tracker.set_model(object_model)
            with tracker.phase("running authored tests"):
                authored_report = _run_required_tests(globals_dict)
            # Authored tests can change the model. Share only what the baseline measured.
            source = _SourceGeometry()
            baseline_report, result.model_summary = _run_baseline_tests(
                object_model,
                authored_report,
                tracker=tracker,
                physics_enabled=physics_enabled,
                source=source,
            )
            test_report = _merge_test_reports(authored_report, baseline_report)
            result.test_report = _serialize_test_report(
                test_report,
                compiler_failure_names={failure.name for failure in baseline_report.failures},
            )
            with tracker.phase("exporting and validating the USDZ file"):
                export_result = _export_assembly(object_model, export_dir, source)
            result.manifest = str(export_result.manifest)
            result.usdz = str(export_result.usdz)
            audit = export_result.audit
            audit_metrics = (
                TestMetric("export body count", float(audit.rigid_body_count), unit="count"),
                TestMetric("export shape count", float(audit.shape_count), unit="count"),
                TestMetric(
                    "export articulation count",
                    float(audit.joint_count),
                    unit="count",
                ),
                TestMetric("export triangle count", float(audit.triangle_count), unit="triangles"),
                TestMetric(
                    "export meshes with normals",
                    float(audit.meshes_with_normals),
                    unit="meshes",
                ),
            )
            test_report = replace(
                test_report,
                metrics=(*test_report.metrics, *audit_metrics),
            )
            result.test_report = _serialize_test_report(
                test_report,
                compiler_failure_names={failure.name for failure in baseline_report.failures},
            )
            _raise_for_failed_test_report(test_report)

        result.status = "success"
    except BaseException as exc:
        test_report = exc.test_report if isinstance(exc, TestReportError) else None
        serialized_test_report = result.test_report
        if serialized_test_report is None and isinstance(test_report, TestReport):
            serialized_test_report = _serialize_test_report(test_report)
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.traceback = traceback.format_exc()
        result.test_report = serialized_test_report
    finally:
        os.chdir(previous_cwd)
        if sys.path and sys.path[0] == str(workspace):
            sys.path.pop(0)

    result.stdout = captured_stdout.getvalue()
    result.stderr = captured_stderr.getvalue()
    return result


def _run_required_tests(globals_dict: dict[str, Any]) -> TestReport:
    run_tests = globals_dict.get("run_tests")
    if not callable(run_tests):
        raise ValueError(
            "Missing required `run_tests()` in main.py. "
            "Add a top-level `def run_tests() -> TestReport:` and return `ctx.report()`."
        )

    report = run_tests()
    if not isinstance(report, TestReport):
        raise ValueError(f"run_tests() must return TestReport (got {type(report).__name__})")
    return report


def _run_baseline_tests(
    obj: RigidBodyAssembly,
    authored_report: TestReport,
    *,
    tracker: _CompileTracker,
    physics_enabled: bool = False,
    source: _SourceGeometry | None = None,
) -> tuple[TestReport, str]:
    """Run the compiler's own checks; also describe the model once it is valid."""
    if source is None:
        source = _SourceGeometry()
    ctx = TestContext(obj, mesh_tolerance=source.tolerance)
    for part_name in authored_report.allowed_isolated_parts:
        ctx.allow_isolated_part(
            part_name,
            reason="carried over from authored run_tests() allowance",
        )
    for overlap in authored_report.allowed_overlaps:
        ctx.allow_overlap(
            overlap.part_a,
            overlap.part_b,
            reason=overlap.reason,
            shape_a=overlap.shape_a,
            shape_b=overlap.shape_b,
        )
    for allowance in authored_report.allowed_mesh_issues:
        ctx.allow_mesh_issues(
            allowance.part,
            shape=allowance.shape,
            issues=allowance.issues,
            reason=allowance.reason,
        )

    with tracker.phase("checking the model structure"):
        ctx.check_model_valid()
    preliminary = ctx.report()
    if not preliminary.passed:
        return _without_allowance_notes(preliminary), ""

    with tracker.phase("measuring the model"):
        model_summary = ctx.describe()
        source.measured = ctx._baseline_meshes()
    with tracker.phase("checking mesh health"):
        ctx.fail_if_mesh_unhealthy()
    if physics_enabled:
        with tracker.phase("checking part mass properties"):
            ctx._check_masses(source.masses)
    with tracker.phase("checking for isolated parts"):
        ctx.fail_if_isolated_parts()
    with tracker.phase("checking for disconnected geometry"):
        ctx.warn_if_part_contains_disconnected_geometry_islands()
    with tracker.phase("checking the model scale"):
        ctx.warn_if_absurd_dimensions()
    with tracker.phase("checking for part overlaps"):
        ctx.fail_if_parts_overlap_in_current_pose()
    with tracker.phase("checking articulation motion"):
        ctx.fail_if_articulation_separates_child()
    report = _without_allowance_notes(ctx.report())
    # Most baseline checks report as diagnostics so a run still produces a model.
    # Missing mass is different: with the physics lane on, a part without mass has
    # nothing to export, so it blocks the compile.
    blocking_kinds = {
        FailureKind.MODEL_VALIDITY,
        FailureKind.MESH_HEALTH,
        FailureKind.MISSING_MASS,
    }
    blocking = tuple(failure for failure in report.failures if failure.kind in blocking_kinds)
    diagnostics = tuple(
        failure for failure in report.failures if failure.kind not in blocking_kinds
    )
    return (
        replace(report, passed=not blocking, failures=blocking, diagnostics=diagnostics),
        model_summary,
    )


def _without_allowance_notes(report: TestReport) -> TestReport:
    """Strip baseline-only allowance bookkeeping before reports are merged."""
    return replace(
        report,
        allowances=(),
        allowed_isolated_parts=(),
        allowed_overlaps=(),
        allowed_mesh_issues=(),
    )


def _merge_test_reports(authored_report: TestReport, baseline_report: TestReport) -> TestReport:
    checks = _ordered_unique([*authored_report.checks, *baseline_report.checks])
    baseline_failure_names = {failure.name for failure in baseline_report.failures}
    failures = _ordered_unique(
        [
            *(
                failure
                for failure in authored_report.failures
                if failure.name not in baseline_failure_names
            ),
            *baseline_report.failures,
        ]
    )
    warnings = _ordered_unique([*authored_report.warnings, *baseline_report.warnings])
    allowances = _ordered_unique(authored_report.allowances)

    return TestReport(
        passed=not failures,
        checks_run=len(checks),
        checks=checks,
        failures=failures,
        warnings=warnings,
        allowances=allowances,
        allowed_isolated_parts=authored_report.allowed_isolated_parts,
        allowed_overlaps=authored_report.allowed_overlaps,
        allowed_mesh_issues=authored_report.allowed_mesh_issues,
        metrics=(*authored_report.metrics, *baseline_report.metrics),
        artifacts=(*authored_report.artifacts, *baseline_report.artifacts),
        diagnostics=_ordered_unique([*authored_report.diagnostics, *baseline_report.diagnostics]),
    )


def _ordered_unique(items: Iterable[T]) -> tuple[T, ...]:
    return tuple(dict.fromkeys(items))


class TestReportError(ValueError):
    """Raised when SDK checks fail; carries the failed report for the payload."""

    def __init__(self, report: TestReport) -> None:
        self.test_report = report
        lines = ["SDK tests failed:"]
        lines.extend(f"- {failure.name}: {failure.details}" for failure in report.failures[:10])
        if len(report.failures) > 10:
            lines.append(f"... ({len(report.failures) - 10} more)")
        super().__init__("\n".join(lines))


def _raise_for_failed_test_report(report: TestReport) -> None:
    if not report.passed:
        raise TestReportError(report)


def _serialize_test_report(
    report: TestReport | None,
    *,
    compiler_failure_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    if report is None:
        return None
    serialized = asdict(report)
    for failure, serialized_failure in zip(
        report.failures,
        serialized["failures"],
        strict=True,
    ):
        serialized_failure["source"] = (
            "compiler" if failure.name in compiler_failure_names else "tests"
        )
    return serialized


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    raw = "--raw" in args
    physics = "--physics" in args
    args = [arg for arg in args if arg not in {"--raw", "--physics"}]
    if len(args) != 1:
        payload = CompileResult(
            error="Usage: python -m articraft.compiler.worker <run_dir>"
        ).to_payload()
        if not raw:
            payload = with_compile_report(payload)
        print(json.dumps(payload))
        return 2

    payload = compile_run(Path(args[0]).resolve(), include_report=not raw, physics_enabled=physics)
    print(json.dumps(payload))
    return 0 if payload["status"] == "success" else 1


if __name__ == "__main__":
    # Native CAD diagnostics bypass Python's stdout capture. Reserve the pipe for JSON.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as reply, contextlib.redirect_stdout(reply):
        os.dup2(2, 1)
        raise SystemExit(main())
