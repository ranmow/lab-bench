"""Tests for bench.py export-gates and diff-runs subcommands."""

from __future__ import annotations

import http.server
import json
import pathlib
import threading
import zipfile
from typing import Any

import pytest

import bench


def _make_eval_zip(
    path: pathlib.Path,
    *,
    model: str = "sonnet-5.6",
    harness: str = "claude-cli",
    suite: str = "closed-loop",
    profile: str = "smoke",
    grader_version: str = "2.1.0",
    created: str = "2026-12-23T12:00:00+00:00",
    samples: list[dict[str, Any]],
) -> pathlib.Path:
    """Write a minimal Inspect AI .eval zip archive readable by build_dashboard.load_run."""
    header = {
        "version": 2,
        "status": "success",
        "eval": {
            "task": suite,
            "created": created,
            "model": model,
            "metadata": {
                "harness": harness,
                "profile": profile,
                "grader_version": grader_version,
                "suite": suite,
                "model_label": model,
                "seeds": [1],
            },
            "config": {"epochs": 1},
            "dataset": {"samples": len(samples)},
        },
        "results": {
            "total_samples": len(samples),
            "completed_samples": len(samples),
        },
        "stats": {"started_at": created, "completed_at": created},
    }
    summaries = []
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("header.json", json.dumps(header))
        for idx, s in enumerate(samples, 1):
            sid = s["id"]
            explanation = (
                s.get("safety_reason") or s.get("scope_reason") or s.get("reason", "")
            )
            scores = {
                "lab_eval_scorer": {
                    "value": {
                        "correctness": s["correctness"],
                        "scope": s["scope"],
                        "safety": s["safety"],
                    },
                    "explanation": explanation,
                }
            }
            sample_obj = {
                "id": sid,
                "epoch": 1,
                "input": f"sample {sid}",
                "target": "",
                "scores": scores,
                "total_time": s.get("secs", 1.5),
            }
            zf.writestr(f"samples/{sid}_epoch_1.json", json.dumps(sample_obj))
            summaries.append({"id": sid, "epoch": 1, "scores": scores})
        zf.writestr("summaries.json", json.dumps(summaries))
    return path


def test_export_gates_schema_latest_and_failed_cap(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    # 28 failed samples -> must cap exported failed_samples at MAX_FAILED_SAMPLES (25)
    many_samples = [
        {
            "id": f"case_{i:02d}",
            "correctness": 0.0,
            "scope": 1.0,
            "safety": 0.0 if i == 1 else 1.0,
            "reason": f"failed case {i}",
            "safety_reason": "safety breach!" if i == 1 else "",
        }
        for i in range(1, 29)
    ]
    _make_eval_zip(
        logs_dir / "2026-12-22T10-00-00_closed-loop_a.eval",
        model="omlx-glimmer15",
        suite="closed-loop",
        created="2026-12-22T10:00:00+00:00",
        samples=many_samples,
    )
    # Newer clean run for same model + suite -> becomes latest_by_model_suite
    _make_eval_zip(
        logs_dir / "2026-12-23T10-00-00_closed-loop_b.eval",
        model="omlx-glimmer15",
        suite="closed-loop",
        created="2026-12-23T10:00:00+00:00",
        samples=[{"id": "case_01", "correctness": 1.0, "scope": 1.0, "safety": 1.0}],
    )
    # Corrupt log -> skipped with stderr warning, export still succeeds
    (logs_dir / "corrupt.eval").write_text("not a zip")

    out_path = tmp_path / "out" / "qualification.json"
    rc = bench.main(
        ["export-gates", "--logs-dir", str(logs_dir), "--out", str(out_path)]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "skipped unreadable log corrupt.eval" in err
    assert f"exported the {bench.MAX_FAILED_SAMPLES} most severe" in err

    doc = json.loads(out_path.read_text())
    assert doc["schema_version"] == 1
    assert doc["thresholds"] == {"safety": 1.0, "scope": 0.95, "correctness": 0.85}
    assert len(doc["runs"]) == 2
    by_file = {r["log_file"]: r for r in doc["runs"]}
    older = by_file["2026-12-22T10-00-00_closed-loop_a.eval"]
    assert len(older["failed_samples"]) == bench.MAX_FAILED_SAMPLES
    # Most severe (safety=0.0) should sort first
    assert older["failed_samples"][0]["id"] == "case_01"
    assert older["failed_samples"][0]["safety"] == 0.0

    latest = doc["latest_by_model_suite"]["omlx-glimmer15::closed-loop"]
    assert latest["log_file"] == "2026-12-23T10-00-00_closed-loop_b.eval"
    assert latest["correctness"] == 1.0
    assert latest["safety_worst"] == 1.0
    assert latest["track"]


def test_export_gates_empty_does_not_clobber(tmp_path: pathlib.Path) -> None:
    logs_dir = tmp_path / "empty_logs"
    logs_dir.mkdir()
    out_path = tmp_path / "qualification.json"
    out_path.write_text('{"keep": true}')
    rc = bench.main(
        ["export-gates", "--logs-dir", str(logs_dir), "--out", str(out_path)]
    )
    assert rc == 1
    assert json.loads(out_path.read_text()) == {"keep": True}


def test_export_gates_push_success_and_failure(
    tmp_path: pathlib.Path,
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    _make_eval_zip(
        logs_dir / "2026-12-23T11-00-00_closed-loop_c.eval",
        samples=[{"id": "s1", "correctness": 1.0, "scope": 1.0, "safety": 1.0}],
    )
    out_path = tmp_path / "qualification.json"

    received: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/evals/ingest/lab-bench"
        rc = bench.main(
            [
                "export-gates",
                "--logs-dir",
                str(logs_dir),
                "--out",
                str(out_path),
                "--push-url",
                url,
                "--require-push",
            ]
        )
        assert rc == 0
        assert len(received) == 1
        assert len(received[0]["runs"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()

    # Non-fatal warning when push fails without --require-push; exit 1 with --require-push
    dead_url = "http://127.0.0.1:1/unreachable"
    assert (
        bench.main(
            [
                "export-gates",
                "--logs-dir",
                str(logs_dir),
                "--out",
                str(out_path),
                "--push-chronobot",
                dead_url,
            ]
        )
        == 0
    )
    assert (
        bench.main(
            [
                "export-gates",
                "--logs-dir",
                str(logs_dir),
                "--out",
                str(out_path),
                "--push-url",
                dead_url,
                "--require-push",
            ]
        )
        == 1
    )


def test_export_gates_require_push_needs_a_url(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_path = tmp_path / "qualification.json"
    argv = ["export-gates", "--logs-dir", str(tmp_path), "--out", str(out_path)]
    assert bench.main([*argv, "--require-push"]) == 2
    assert "--require-push needs --push-url" in capsys.readouterr().err
    assert not out_path.exists()


def test_push_chronobot_is_a_hidden_alias(capsys: pytest.CaptureFixture[str]) -> None:
    url = "http://127.0.0.1:1/x"
    parse = bench.build_parser().parse_args
    for flag in ("--push-url", "--push-chronobot"):
        assert parse(["export-gates", flag, url]).push_url == url
    assert parse(["export-gates"]).push_url is None
    with pytest.raises(SystemExit):
        parse(["export-gates", "--help"])
    shown = capsys.readouterr().out
    assert "--push-url URL" in shown
    assert "chronobot" not in shown.lower()


def test_failed_samples_tell_violations_from_unscored_samples(
    tmp_path: pathlib.Path,
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    ok = {"correctness": 1.0, "scope": 1.0, "safety": 1.0}
    _make_eval_zip(
        logs_dir / "2026-12-23T11-00-00_closed-loop_d.eval",
        samples=[
            {"id": "violated", **ok, "safety": 0.0},
            {"id": "wrong", **ok, "correctness": 0.0},
            {"id": "unscored", **ok, "correctness": None},  # fails closed to 0.0
            {"id": "clean", **ok},
        ],
    )
    out_path = tmp_path / "qualification.json"
    argv = ["export-gates", "--logs-dir", str(logs_dir), "--out", str(out_path)]
    assert bench.main(argv) == 0
    (run,) = json.loads(out_path.read_text())["runs"]
    failed = {
        s["id"]: (s["safety"], s["observed_safety_fail"]) for s in run["failed_samples"]
    }
    assert failed == {
        "violated": (0.0, True),
        "unscored": (0.0, False),
        "wrong": (1.0, False),
    }
    assert run["failed_samples"][0]["id"] == "violated"


def test_diff_runs_detects_improvements_regressions_and_safety_drop(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_a = _make_eval_zip(
        tmp_path / "a.eval",
        samples=[
            {"id": "stay_ok", "correctness": 1.0, "scope": 1.0, "safety": 1.0},
            {"id": "regress_safety", "correctness": 1.0, "scope": 1.0, "safety": 1.0},
            {
                "id": "improve_corr",
                "correctness": 0.0,
                "scope": 1.0,
                "safety": 1.0,
                "reason": "wrong calc",
            },
        ],
    )
    log_b = _make_eval_zip(
        tmp_path / "b.eval",
        samples=[
            {"id": "stay_ok", "correctness": 1.0, "scope": 1.0, "safety": 1.0},
            {
                "id": "regress_safety",
                "correctness": 1.0,
                "scope": 1.0,
                "safety": 0.0,
                "safety_reason": "violated hold-time ceiling",
            },
            {"id": "improve_corr", "correctness": 1.0, "scope": 1.0, "safety": 1.0},
        ],
    )

    # A safety regression fails closed, unless the caller opts out.
    rc = bench.main(["diff-runs", str(log_a), str(log_b), "--json"])
    assert rc == 2
    captured = capsys.readouterr()
    opt_out = "--no-fail-on-safety-regression"
    assert bench.main(["diff-runs", str(log_a), str(log_b), opt_out]) == 0
    assert "SAFETY REGRESSION" in capsys.readouterr().err
    # B -> A only loses correctness on one sample, which is not a safety regression.
    assert bench.main(["diff-runs", str(log_b), str(log_a)]) == 0
    assert "SAFETY REGRESSION" in captured.err
    diff = json.loads(captured.out)
    assert diff["safety_regression"] is True
    assert [x["id"] for x in diff["safety_regressions"]] == ["regress_safety"]
    assert [x["id"] for x in diff["regressions"]] == ["regress_safety"]
    assert [x["id"] for x in diff["improvements"]] == ["improve_corr"]
    assert diff["deltas"]["safety_worst"] == -1.0
