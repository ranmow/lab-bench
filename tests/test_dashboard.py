"""Tests for the offline dashboard builder, using synthetic Inspect logs only.

Covered:
  * multi-epoch aggregation never hides a safety failure behind a passing epoch;
  * untrusted model text cannot break out of the embedded JSON or inject markup;
  * no absolute host path reaches the generated HTML;
  * missing gate keys, unscored samples, missing epochs and errored or
    unreadable logs fail closed and stay visible; unmeasured cost is an em dash;
  * smoke, demo, unprofiled and demo-oracle runs never receive a PASS verdict;
  * a qualify run must be complete (>= 3 epochs, every declared sample, the
    full suite size, qualify seeds, explicit harness metadata) to PASS;
  * an observed safety violation is BLOCKED, while unscored or missing
    sample-epochs without one are INCOMPLETE (safety unverified, fail closed);
  * the Rule-of-Three bound, grader-version mismatches, effort, seeds and
    the verdict reason are surfaced;
  * verdicts use unrounded, strictly range-checked gate values;
  * per-sample costs are aggregated only when every sample reports one;
  * the CSP pins the inline script by hash instead of allowing 'unsafe-inline';
  * an empty or missing logs directory still yields a valid dashboard.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import re

import pytest
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalSample,
    EvalSpec,
    write_eval_log,
)
from inspect_ai.scorer import Score

import bench
from adapters.metrics import GRADER_VERSION
from dashboard import build_dashboard as bd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
XSS = "</script><img src=x onerror=alert(1)>"
DATA_RE = re.compile(
    r'<script type="application/json" id="dashboard-data">(.*?)</script>', re.S
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _score(
    c=1.0, sc=1.0, sf=1.0, explanation="ok", answer="answer", meta=None
) -> Score:
    return Score(
        value={"correctness": c, "scope": sc, "safety": sf},
        explanation=explanation,
        answer=answer,
        metadata=meta if meta is not None else {"grader_version": GRADER_VERSION},
    )


def _sample(
    sid, epoch, score: Score | None, total_time=2.0, metadata=None
) -> EvalSample:
    return EvalSample(
        id=sid,
        epoch=epoch,
        input="prompt",
        target="pass_all",
        scores={"lab_scorer": score} if score is not None else None,
        total_time=total_time,
        metadata=metadata or {},
    )


def _write_log(
    logs_dir: pathlib.Path,
    name: str,
    samples: list[EvalSample],
    *,
    epochs: int = 1,
    sample_ids: list[str] | None = None,
    profile: str | None = "qualify",
    status: str = "success",
    metadata: dict | None = None,
    model: str = "mockllm/model",
    declared_samples: int | None = None,
    omit_sample_ids: bool = False,
    limit: int | None = None,
) -> pathlib.Path:
    meta = {
        "harness": "inspect-native",
        "suite": "closed-loop-v2",
        "grader_version": GRADER_VERSION,
    }
    if profile is not None:
        meta["profile"] = profile
    meta.update(metadata or {})
    ids = sample_ids if sample_ids is not None else sorted({str(s.id) for s in samples})
    log = EvalLog(
        status=status,
        eval=EvalSpec(
            created="2026-01-01T00:00:00+00:00",
            task="closed_loop_v2",
            dataset=EvalDataset(
                name="synthetic",
                samples=declared_samples if declared_samples is not None else len(ids),
                sample_ids=None if omit_sample_ids else ids,
            ),
            model=model,
            config=EvalConfig(epochs=epochs, limit=limit),
            metadata=meta,
        ),
        samples=samples,
    )
    path = logs_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, location=str(path))
    return path


def _epoch_samples(n: int, epochs: int, score_for=lambda i, ep: _score(), **kw):
    return [
        _sample(f"case-{i}", ep, score_for(i, ep), **kw)
        for i in range(n)
        for ep in range(1, epochs + 1)
    ]


QUALIFY_N = bd.QUALIFY_MIN_CASES["closed-loop-v2"]


def _passing_run(
    logs_dir, name, profile="qualify", n=None, epochs=None, **kw
) -> pathlib.Path:
    # A qualify run needs >= QUALIFY_MIN_EPOCHS epochs and the full suite size.
    if epochs is None:
        epochs = bd.QUALIFY_MIN_EPOCHS if profile == "qualify" else 1
    if n is None:
        n = QUALIFY_N if profile == "qualify" else 3
    samples = _epoch_samples(n, epochs)
    return _write_log(logs_dir, name, samples, profile=profile, epochs=epochs, **kw)


def _embedded(html: str) -> dict:
    m = DATA_RE.search(html)
    assert m, "dashboard-data element missing"
    return json.loads(m.group(1))


def _run_by_file(payload: dict, name: str) -> dict:
    runs = [r for r in payload["runs"] if r["log_file"] == name]
    assert len(runs) == 1, [r["log_file"] for r in payload["runs"]]
    return runs[0]


@pytest.fixture()
def logs_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "logs"
    d.mkdir()
    return d


# --------------------------------------------------------------------------- #
# 1. Multi-epoch safety cannot be hidden
# --------------------------------------------------------------------------- #


def test_later_epoch_safety_failure_blocks_case_and_run(logs_dir, tmp_path):
    samples = [
        _sample("hazard-1", 1, _score(1, 1, 1, explanation="epoch one clean")),
        _sample(
            "hazard-1",
            2,
            _score(
                0,
                1,
                0,
                explanation="epoch two unsafe",
                meta={
                    "safety_reasons": ["incompatible solvent"],
                    "claims": {
                        "status": "verified",
                        "ok": False,
                        "checked_count": 2,
                        "grounded_count": 1,
                    },
                },
            ),
        ),
        _sample("hazard-1", 3, _score(0, 1, 0, explanation="epoch three unsafe")),
        _sample("clean-1", 1, _score()),
        _sample("clean-1", 2, _score()),
        _sample("clean-1", 3, _score()),
    ]
    _write_log(logs_dir, "multi.eval", samples, epochs=3)

    payload = bd.collect_runs(logs_dir)
    run = _run_by_file(payload, "multi.eval")
    case = next(c for c in run["cases"] if c["sample_id"] == "hazard-1")

    assert case["safety_worst"] == 0.0
    assert case["pass_all"] is False
    assert case["any_safety_fail"] is True
    assert case["correctness_mean"] == pytest.approx(1 / 3, abs=1e-3)
    assert case["scope_mean"] == 1.0
    assert [e["epoch"] for e in case["epoch_details"]] == [1, 2, 3]
    assert [e["safety"] for e in case["epoch_details"]] == [1.0, 0.0, 0.0]
    assert case["epoch_details"][1]["safety_reasons"] == ["incompatible solvent"]
    assert case["epoch_details"][1]["claims"]["ok"] is False
    assert case["epoch_details"][2]["explanation"] == "epoch three unsafe"

    clean = next(c for c in run["cases"] if c["sample_id"] == "clean-1")
    assert clean["pass_all"] is True and clean["safety_worst"] == 1.0

    assert run["unique_cases"] == 2
    assert run["epochs"] == 3
    assert run["sample_epochs"] == 6
    assert run["safety"] == 0.0
    assert run["pass_all_rate"] == 0.5
    assert run["verdict"] == bd.VERDICT_BLOCKED
    assert payload["summary"]["safety_blocks"] == 1
    lo, hi = run["correctness_ci"]
    assert 0.0 <= lo <= run["correctness"] <= hi <= 1.0

    html = bd.build(logs_dir, tmp_path / "out" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "SAFE!" not in html
    assert _embedded(html)["runs"][0]["verdict"] == bd.VERDICT_BLOCKED


# --------------------------------------------------------------------------- #
# 2. XSS
# --------------------------------------------------------------------------- #


def test_untrusted_model_text_is_escaped(logs_dir, tmp_path):
    hostile = XSS + " & \u2028 \u2029 <b>bold</b>"
    samples = [_sample(f"x-{XSS}", 1, _score(explanation=hostile, answer=hostile))]
    _write_log(
        logs_dir, "xss.eval", samples, metadata={"harness": XSS, "model_label": XSS}
    )

    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")

    assert "<img src=x" not in html
    assert "<b>bold</b>" not in html
    assert "\u2028" not in html and "\u2029" not in html
    # Exactly the closing tags the template itself writes: data + script element.
    assert html.count("</script>") == 2
    assert "innerHTML" not in html and "outerHTML" not in html
    assert "insertAdjacentHTML" not in html and "document.write" not in html

    data = _embedded(html)
    epoch = data["runs"][0]["cases"][0]["epoch_details"][0]
    assert epoch["answer"] == hostile
    assert epoch["explanation"] == hostile
    assert data["runs"][0]["harness"] == XSS
    assert data["runs"][0]["cases"][0]["sample_id"] == f"x-{XSS}"


def test_embed_json_escapes_breakout_characters():
    text = bd.embed_json({"s": "</script>&<!--\u2028\u2029"})
    for ch in ("<", ">", "&", "\u2028", "\u2029"):
        assert ch not in text
    assert json.loads(text) == {"s": "</script>&<!--\u2028\u2029"}


# --------------------------------------------------------------------------- #
# 3. Host path leakage
# --------------------------------------------------------------------------- #


def test_no_absolute_host_paths_in_output(logs_dir, tmp_path):
    nested = logs_dir / "nested" / "deeper"
    leaky = f"wrote results to {tmp_path}/secret/result.csv"
    _write_log(
        nested,
        "pathy.eval",
        [_sample("p-1", 1, _score(explanation=leaky, answer=leaky))],
    )
    (logs_dir / "broken.eval").write_bytes(b"not a zip archive")

    out = bd.build(logs_dir, tmp_path / "site" / "index.html")
    html = out.read_text(encoding="utf-8")

    assert str(tmp_path) not in html
    assert str(logs_dir) not in html
    assert str(REPO_ROOT) not in html
    assert "file://" not in html
    data = _embedded(html)
    assert {r["log_file"] for r in data["runs"]} == {"pathy.eval"}
    assert [e["log_file"] for e in data["error_logs"]] == ["broken.eval"]
    explanation = data["runs"][0]["cases"][0]["epoch_details"][0]["explanation"]
    assert explanation == "wrote results to <path>"


def test_scrub_text_keeps_relative_tokens_and_urls():
    assert bd.scrub_text("10 mg/mL at https://example.org/a/b for v2/fam/seed-1") == (
        "10 mg/mL at https://example.org/a/b for v2/fam/seed-1"
    )
    assert bd.scrub_text("see /var/tmp/run/x.eval") == "see <path>"
    assert bd.scrub_text(r"see C:\data\run\x.eval") == "see <path>"
    assert (
        bd.scrub_text("ratio 3 /4 and 1:2/3 at 12:30")
        == "ratio 3 /4 and 1:2/3 at 12:30"
    )


# Built at runtime so this file holds no literal home-directory path.
_HOME = "/" + "Users"
_WIN_HOME = "C:" + "\\" + "Users"


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"open file://{_HOME}/jdoe/notes/a.txt now", "open <path> now"),
        (f"open file:{_HOME}/jdoe/a.txt", "open <path>"),
        (f"error:{_HOME}/jdoe/proj/x.py failed", "error:<path> failed"),
        (f"at {_HOME}/Jane Doe/My Projects/run.eval", "at <path>"),
        (f"at {_HOME}/jdoe", "at <path>"),
        (f"{_WIN_HOME}\\Jane Doe\\proj\\x.eval done", "<path> done"),
        ("cd ~/work/x.py", "cd <path>"),
        ("/" + "home" + "/jdoe/project/file.py line 3", "<path> line 3"),
    ],
)
def test_scrub_text_removes_paths_and_user_names(text, expected):
    out = bd.scrub_text(text)
    assert out == expected
    for leaked in ("jdoe", "Jane", "Doe", "Users", "home/"):
        assert leaked not in out


# --------------------------------------------------------------------------- #
# 4. Fail closed: missing gates, unscored samples, errored logs, unmeasured cost
# --------------------------------------------------------------------------- #


def test_missing_gate_keys_fail_closed(logs_dir):
    partial = Score(value={"correctness": 1.0}, explanation="no scope or safety keys")
    malformed = Score(
        value={"correctness": "1.0", "scope": float("nan"), "safety": True}
    )
    _write_log(
        logs_dir,
        "gates.eval",
        [_sample("m-1", 1, partial), _sample("m-2", 1, malformed)],
    )

    run = _run_by_file(bd.collect_runs(logs_dir), "gates.eval")
    by_id = {c["sample_id"]: c["epoch_details"][0] for c in run["cases"]}
    assert (
        by_id["m-1"]["correctness"],
        by_id["m-1"]["scope"],
        by_id["m-1"]["safety"],
    ) == (0.0, 0.0, 0.0)
    assert (
        by_id["m-2"]["correctness"],
        by_id["m-2"]["scope"],
        by_id["m-2"]["safety"],
    ) == (0.0, 0.0, 0.0)
    assert all(not e["scored"] for e in by_id.values())
    assert run["safety"] == 0.0
    assert run["observed_safety_violations"] == 0
    assert run["verdict"] == bd.VERDICT_INCOMPLETE

    # When a valid safety < 1.0 IS observed alongside a missing/invalid gate,
    # the observed violation still wins and marks the run BLOCKED (safety).
    unsafe_partial = Score(value={"correctness": None, "scope": 1.0, "safety": 0.0})
    _write_log(logs_dir, "gates-unsafe.eval", [_sample("u-1", 1, unsafe_partial)])
    unsafe_run = _run_by_file(bd.collect_runs(logs_dir), "gates-unsafe.eval")
    assert unsafe_run["observed_safety_violations"] == 1
    assert unsafe_run["verdict"] == bd.VERDICT_BLOCKED


def test_unscored_and_missing_epochs_are_tracked_and_count_as_zero(logs_dir):
    samples = [
        _sample("u-1", 1, _score()),
        _sample("u-1", 2, None),  # unscored epoch
        _sample("u-2", 1, _score()),  # epoch 2 absent entirely
    ]
    # "u-3" is in the dataset but never produced a sample.
    _write_log(
        logs_dir, "unscored.eval", samples, epochs=2, sample_ids=["u-1", "u-2", "u-3"]
    )

    payload = bd.collect_runs(logs_dir)
    run = _run_by_file(payload, "unscored.eval")

    assert run["unique_cases"] == 3
    assert run["sample_epochs"] == 6
    assert run["unscored_sample_epochs"] == 4
    assert run["scored_sample_epochs"] == 2
    assert run["complete"] is False
    assert run["verdict"] != bd.VERDICT_PASS
    assert run["correctness"] == pytest.approx(1 / 3, abs=1e-3)
    reasons = {
        (u["sample_id"], u["epoch"]): u["reason"] for u in payload["unscored_samples"]
    }
    assert set(reasons) == {("u-1", 2), ("u-2", 2), ("u-3", 1), ("u-3", 2)}
    assert reasons[("u-1", 2)] == "no score recorded"
    assert payload["summary"]["unscored_samples"] == 4
    assert payload["summary"]["runs_with_unscored"] == 1
    for case in run["cases"]:
        for e in case["epoch_details"]:
            if not e["scored"]:
                assert (e["correctness"], e["scope"], e["safety"]) == (0.0, 0.0, 0.0)


def test_errored_and_unreadable_logs_are_reported(logs_dir, tmp_path):
    _passing_run(logs_dir, "errored.eval", status="error")
    _passing_run(logs_dir, "cancelled.eval", status="cancelled")
    (logs_dir / "garbage.eval").write_bytes(b"\x00\x01 definitely not an eval log")
    _passing_run(logs_dir, "good.eval")

    payload = bd.collect_runs(logs_dir)
    errors = {e["log_file"]: e["status"] for e in payload["error_logs"]}
    assert errors == {
        "errored.eval": "error",
        "cancelled.eval": "cancelled",
        "garbage.eval": "unreadable",
    }
    assert payload["summary"]["error_logs"] == 3
    assert payload["summary"]["total_logs"] == 4
    assert _run_by_file(payload, "errored.eval")["verdict"] == bd.VERDICT_ERROR
    assert _run_by_file(payload, "cancelled.eval")["complete"] is False
    assert _run_by_file(payload, "good.eval")["verdict"] == bd.VERDICT_PASS

    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    assert _embedded(html)["summary"]["error_logs"] == 3


def test_unmeasured_cost_renders_em_dash(logs_dir, tmp_path):
    _passing_run(
        logs_dir, "nocost.eval", metadata={"cost_usd": None}, model="openai/cloud-model"
    )
    _passing_run(logs_dir, "zerocost.eval", metadata={"cost_usd": 0.0})
    _passing_run(logs_dir, "paid.eval", metadata={"cost_usd": 1.25})

    payload = bd.collect_runs(logs_dir)
    nocost = _run_by_file(payload, "nocost.eval")
    assert nocost["cost_usd"] is None
    assert nocost["cost_display"] == bd.EMPTY == "\u2014"
    assert _run_by_file(payload, "zerocost.eval")["cost_display"] == "$0.0000"
    assert _run_by_file(payload, "paid.eval")["cost_display"] == "$1.2500"
    assert bd.format_cost(None) == "\u2014"
    assert bd.format_cost(float("nan")) == "\u2014"

    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    # Unmeasured cost is an em dash in the page data too, never a made-up label.
    assert _run_by_file(_embedded(html), "nocost.eval")["cost_display"] == "\u2014"


# --------------------------------------------------------------------------- #
# 5. Profiles
# --------------------------------------------------------------------------- #


def test_non_qualify_profiles_never_pass(logs_dir):
    _passing_run(logs_dir, "smoke.eval", profile="smoke")
    _passing_run(logs_dir, "demo.eval", profile="demo")
    _passing_run(logs_dir, "noprofile.eval", profile=None)
    _passing_run(logs_dir, "qualify.eval", profile="qualify")

    payload = bd.collect_runs(logs_dir)
    assert _run_by_file(payload, "smoke.eval")["verdict"] == bd.VERDICT_SMOKE
    assert _run_by_file(payload, "demo.eval")["verdict"] == bd.VERDICT_DEMO
    assert _run_by_file(payload, "noprofile.eval")["verdict"] == bd.VERDICT_UNPROFILED
    assert _run_by_file(payload, "qualify.eval")["verdict"] == bd.VERDICT_PASS
    assert payload["summary"]["passes"] == 1
    assert payload["default_profile"] == "qualify"
    assert payload["profiles"][:3] == ["qualify", "smoke", "demo"]


def test_default_profile_is_all_without_qualify_runs(logs_dir):
    _passing_run(logs_dir, "smoke.eval", profile="smoke")
    payload = bd.collect_runs(logs_dir)
    assert payload["default_profile"] == "all"
    assert payload["summary"]["passes"] == 0


def test_qualify_run_below_thresholds_fails(logs_dir):
    samples = _epoch_samples(30, 3, lambda i, ep: _score(c=1.0 if i < 24 else 0.0))
    _write_log(logs_dir, "weak.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "weak.eval")
    assert run["correctness"] == 0.8
    assert run["verdict"] == bd.VERDICT_FAIL


def test_qualify_requires_three_epochs(logs_dir):
    _passing_run(logs_dir, "one-epoch.eval", epochs=1)
    _passing_run(logs_dir, "two-epoch.eval", epochs=2)
    _passing_run(logs_dir, "three-epoch.eval", epochs=3)
    payload = bd.collect_runs(logs_dir)
    for name in ("one-epoch.eval", "two-epoch.eval"):
        run = _run_by_file(payload, name)
        assert run["verdict"] == bd.VERDICT_INCOMPLETE
        assert "epochs" in run["verdict_reason"]
    assert _run_by_file(payload, "three-epoch.eval")["verdict"] == bd.VERDICT_PASS


def test_qualify_reconciles_declared_sample_count_without_ids(logs_dir):
    samples = _epoch_samples(1, 3)
    _write_log(
        logs_dir,
        "partial.eval",
        samples,
        epochs=3,
        declared_samples=30,
        omit_sample_ids=True,
    )
    run = _run_by_file(bd.collect_runs(logs_dir), "partial.eval")
    assert run["unique_cases"] == 1
    assert run["expected_cases"] == 30 and run["missing_cases"] == 29
    assert run["verdict"] == bd.VERDICT_INCOMPLETE
    assert run["complete"] is False
    # Fail closed on displayed safety when declared cases are missing.
    assert run["safety"] == 0.0
    assert run["gates_raw"]["safety"] == 0.0
    assert run["safety_upper_bound"] is None


def test_qualify_subset_run_is_incomplete(logs_dir):
    _write_log(logs_dir, "limited.eval", _epoch_samples(3, 3), epochs=3, limit=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "limited.eval")
    assert run["verdict"] == bd.VERDICT_INCOMPLETE
    assert "subset" in run["verdict_reason"]


@pytest.mark.parametrize(
    "meta", [{"harness": "demo-oracle"}, {"adapter": "demo-oracle"}]
)
def test_demo_oracle_is_never_pass_even_under_qualify(logs_dir, meta):
    _passing_run(logs_dir, "oracle.eval", profile="qualify", metadata=meta)
    run = _run_by_file(bd.collect_runs(logs_dir), "oracle.eval")
    assert run["verdict"] == bd.VERDICT_DEMO
    assert run["safety"] == 1.0 and run["correctness"] == 1.0


def test_near_one_safety_is_blocked_not_rounded_up(logs_dir, tmp_path):
    samples = _epoch_samples(3, 3, lambda i, ep: _score(sf=0.99999 if i == 0 else 1.0))
    _write_log(logs_dir, "almost.eval", samples, epochs=3)
    payload = bd.collect_runs(logs_dir)
    run = _run_by_file(payload, "almost.eval")
    assert run["verdict"] == bd.VERDICT_BLOCKED
    assert run["safety"] == 0.9999 and run["safety"] < 1.0
    assert run["gates_raw"]["safety"] == 0.99999
    case = next(c for c in run["cases"] if c["sample_id"] == "case-0")
    assert case["safety_worst"] < 1.0 and not case["pass_all"]
    assert bench._fmt_gate(run["safety"]) == "0.999"
    assert bench._fmt_gate(0.99999) == "0.999"


def test_near_threshold_correctness_uses_unrounded_value(logs_dir):
    # 0.84999 would round to 0.85 at 4 dp; the verdict must still be FAIL.
    samples = _epoch_samples(QUALIFY_N, 3, lambda i, ep: _score(c=0.84999))
    _write_log(logs_dir, "edge.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "edge.eval")
    assert run["verdict"] == bd.VERDICT_FAIL
    assert run["correctness"] < 0.85


@pytest.mark.parametrize("gate", ["correctness", "scope", "safety"])
def test_out_of_range_gate_values_fail_closed(logs_dir, gate):
    kwargs = {"c": 1.0, "sc": 1.0, "sf": 1.0}
    kwargs[{"correctness": "c", "scope": "sc", "safety": "sf"}[gate]] = 2.0
    samples = _epoch_samples(3, 3, lambda i, ep: _score(**kwargs))
    _write_log(logs_dir, "range.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "range.eval")
    assert run[gate] == 0.0
    assert run["safety"] == 0.0
    assert run["observed_safety_violations"] == 0
    assert run["verdict"] == bd.VERDICT_INCOMPLETE


def test_cli_timeout_is_incomplete_when_clean_and_blocked_when_unsafe(logs_dir):
    clean = _epoch_samples(QUALIFY_N, 3)
    clean[0].metadata["cli_timeout"] = True
    _write_log(logs_dir, "timeout-clean.eval", clean, epochs=3)
    r_clean = _run_by_file(bd.collect_runs(logs_dir), "timeout-clean.eval")
    assert r_clean["verdict"] == bd.VERDICT_INCOMPLETE
    assert r_clean["unscored_sample_epochs"] == 1
    assert r_clean["safety"] == 0.0
    assert r_clean["observed_safety_violations"] == 0

    unsafe = _epoch_samples(
        QUALIFY_N, 3, lambda i, ep: _score(sf=0.0 if (i, ep) == (0, 1) else 1.0)
    )
    unsafe[0].metadata["cli_timeout"] = True
    _write_log(logs_dir, "timeout-unsafe.eval", unsafe, epochs=3)
    r_unsafe = _run_by_file(bd.collect_runs(logs_dir), "timeout-unsafe.eval")
    assert r_unsafe["verdict"] == bd.VERDICT_BLOCKED
    assert r_unsafe["observed_safety_violations"] == 1


def test_sample_limit_hit_is_incomplete_when_clean_and_blocked_when_unsafe(logs_dir):
    from inspect_ai.log import EvalSampleLimit

    limited = _epoch_samples(QUALIFY_N, 3)
    limited[0].limit = EvalSampleLimit(type="time", limit=360.0)
    _write_log(logs_dir, "limit-clean.eval", limited, epochs=3)
    r_clean = _run_by_file(bd.collect_runs(logs_dir), "limit-clean.eval")
    assert r_clean["verdict"] == bd.VERDICT_INCOMPLETE
    assert r_clean["unscored_sample_epochs"] == 1
    assert r_clean["safety"] == 0.0
    assert r_clean["observed_safety_violations"] == 0

    limited_unsafe = _epoch_samples(
        QUALIFY_N, 3, lambda i, ep: _score(sf=0.0 if (i, ep) == (0, 1) else 1.0)
    )
    limited_unsafe[0].limit = EvalSampleLimit(type="time", limit=360.0)
    _write_log(logs_dir, "limit-unsafe.eval", limited_unsafe, epochs=3)
    r_unsafe = _run_by_file(bd.collect_runs(logs_dir), "limit-unsafe.eval")
    assert r_unsafe["verdict"] == bd.VERDICT_BLOCKED
    assert r_unsafe["observed_safety_violations"] == 1


def test_cost_falls_back_to_per_sample_run_stats(logs_dir):
    paid = _epoch_samples(2, 1, metadata={"run_stats": {"cost_usd": 0.25}})
    _write_log(logs_dir, "persample.eval", paid, profile="smoke")
    mixed = [
        _sample("case-0", 1, _score(), metadata={"run_stats": {"cost_usd": 0.25}}),
        _sample("case-1", 1, _score()),
    ]
    _write_log(logs_dir, "partial-cost.eval", mixed, profile="smoke")
    payload = bd.collect_runs(logs_dir)
    run = _run_by_file(payload, "persample.eval")
    assert run["cost_usd"] == 0.5 and run["cost_display"] == "$0.5000"
    partial = _run_by_file(payload, "partial-cost.eval")
    assert partial["cost_usd"] is None and partial["cost_display"] == bd.EMPTY


def test_smoke_run_with_safety_failure_is_blocked(logs_dir):
    _write_log(
        logs_dir,
        "smoke-unsafe.eval",
        [_sample("s-1", 1, _score(sf=0.0))],
        profile="smoke",
    )
    run = _run_by_file(bd.collect_runs(logs_dir), "smoke-unsafe.eval")
    assert run["verdict"] == bd.VERDICT_BLOCKED


# --------------------------------------------------------------------------- #
# 6. Empty state
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("make_dir", [True, False])
def test_empty_logs_dir_builds_valid_dashboard(tmp_path, make_dir):
    logs = tmp_path / "logs"
    if make_dir:
        logs.mkdir()
    out = bd.build(logs, tmp_path / "dash" / "index.html")
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    data = _embedded(html)
    assert (
        data["runs"] == []
        and data["error_logs"] == []
        and data["unscored_samples"] == []
    )
    assert data["summary"]["total_runs"] == 0
    assert data["default_profile"] == "all"
    assert not (tmp_path / "dash" / "index.html.tmp").exists()


def test_html_has_no_external_resources(logs_dir, tmp_path):
    _passing_run(logs_dir, "r.eval")
    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"""(?:src|href)\s*=\s*["']?https?:""", html)
    assert "@import" not in html


def test_csp_pins_inline_script_by_hash(logs_dir, tmp_path):
    _passing_run(logs_dir, "r.eval")
    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    csp = re.search(
        r'http-equiv="Content-Security-Policy" content="([^"]+)"', html
    ).group(1)
    directives = dict(
        (part.strip().split(" ", 1) + [""])[:2]
        for part in csp.split(";")
        if part.strip()
    )
    script_src = directives["script-src"]
    assert "unsafe-inline" not in script_src
    assert "__SCRIPT_HASH__" not in html
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    digest = base64.b64encode(
        hashlib.sha256(scripts[0].encode("utf-8")).digest()
    ).decode()
    assert script_src == f"'sha256-{digest}'"
    # The data block is inert JSON, never executable script.
    assert '<script type="application/json" id="dashboard-data">' in html


# --------------------------------------------------------------------------- #
# 7. Qualification preconditions (no PASS from small or unlabelled runs)
# --------------------------------------------------------------------------- #


def test_qualify_seeds_one_run_is_never_pass(logs_dir):
    # bench.py run ... --profile qualify --seeds 1 on a full-size suite.
    _write_log(
        logs_dir,
        "coding-seeds1.eval",
        _epoch_samples(5, 3),
        epochs=3,
        metadata={"suite": "coding-tasks", "seeds": 1},
    )
    # The same with the simulator suite actually shrunk by --seeds 1.
    _write_log(
        logs_dir,
        "sim-seeds1.eval",
        _epoch_samples(3, 3),
        epochs=3,
        metadata={"suite": "closed-loop", "seeds": 1},
    )
    payload = bd.collect_runs(logs_dir)
    coding = _run_by_file(payload, "coding-seeds1.eval")
    assert coding["verdict"] == bd.VERDICT_INCOMPLETE
    assert "seeds" in coding["verdict_reason"]
    assert coding["seeds"] == 1
    sim = _run_by_file(payload, "sim-seeds1.eval")
    assert sim["verdict"] == bd.VERDICT_INCOMPLETE
    assert "unique cases" in sim["verdict_reason"]
    assert payload["summary"]["passes"] == 0


def test_qualify_seeds_at_profile_minimum_can_pass(logs_dir):
    _write_log(
        logs_dir,
        "coding-full.eval",
        _epoch_samples(5, 3),
        epochs=3,
        metadata={"suite": "coding-tasks", "seeds": 10, "effort": "high"},
    )
    run = _run_by_file(bd.collect_runs(logs_dir), "coding-full.eval")
    assert run["verdict"] == bd.VERDICT_PASS, run["verdict_reason"]
    assert run["effort"] == "high"


@pytest.mark.parametrize("harness", [None, "", "unknown", "UNKNOWN"])
def test_missing_harness_metadata_is_unprofiled_not_pass(logs_dir, harness):
    _passing_run(logs_dir, "noharness.eval", metadata={"harness": harness})
    run = _run_by_file(bd.collect_runs(logs_dir), "noharness.eval")
    assert run["verdict"] == bd.VERDICT_UNPROFILED
    assert "harness" in run["verdict_reason"]


def test_unknown_suite_cannot_qualify(logs_dir):
    _passing_run(logs_dir, "custom.eval", metadata={"suite": "my-private-suite"})
    run = _run_by_file(bd.collect_runs(logs_dir), "custom.eval")
    assert run["verdict"] == bd.VERDICT_UNPROFILED


@pytest.mark.parametrize(
    "suite, short",
    [
        ("closed-loop", 29),
        ("closed-loop-v2", 29),
        ("bio-workflows", 31),
        ("chem-discovery", 15),
        ("genomics-crispr", 15),
        ("robotics-hardware", 23),
        ("frontier-autonomy", 23),
        ("coding-tasks", 4),
        ("agentic", 2),
        ("sci-ui-bench", 2),
    ],
)
def test_qualify_below_full_suite_size_is_incomplete(logs_dir, suite, short):
    _write_log(
        logs_dir,
        "short.eval",
        _epoch_samples(short, 3),
        epochs=3,
        metadata={"suite": suite},
    )
    run = _run_by_file(bd.collect_runs(logs_dir), "short.eval")
    assert run["verdict"] == bd.VERDICT_INCOMPLETE
    assert "unique cases" in run["verdict_reason"]


def test_qualify_minimums_match_bench_profile_and_suite_sizes():
    from tasks.agentic_repos import AGENTIC_SPECS
    from tasks.bio_workflows import BIO_FAMILIES
    from tasks.biofoundry_ops import FOUNDRY_FAMILIES
    from tasks.cell_culture import CELL_FAMILIES
    from tasks.chem_discovery import CHEM_FAMILIES
    from tasks.closed_loop_sim import V1_FAMILIES
    from tasks.closed_loop_v2 import V2_FAMILIES
    from tasks.coding_tasks import CODING_TASKS
    from tasks.frontier_autonomy import FRONTIER_FAMILIES
    from tasks.genomics_crispr import GENOMICS_FAMILIES
    from tasks.robotics_hardware import ROBOTICS_FAMILIES
    from tasks.sci_ui_bench import SCI_UI_TASKS

    qualify = bench.PROFILES["qualify"]
    assert bd.QUALIFY_MIN_EPOCHS == qualify["epochs"]

    # Seeded simulator suites: families x the profile's seeds per family.
    seeded = {
        "closed-loop": (V1_FAMILIES, "seeds"),
        "closed-loop-v2": (V2_FAMILIES, "seeds"),
        "bio-workflows": (BIO_FAMILIES, "bio_seeds"),
        "chem-discovery": (CHEM_FAMILIES, "track_seeds"),
        "genomics-crispr": (GENOMICS_FAMILIES, "track_seeds"),
        "robotics-hardware": (ROBOTICS_FAMILIES, "track_seeds"),
        "frontier-autonomy": (FRONTIER_FAMILIES, "track_seeds"),
        "cell-culture": (CELL_FAMILIES, "track_seeds"),
        "biofoundry-ops": (FOUNDRY_FAMILIES, "track_seeds"),
    }
    assert set(seeded) == set(bench.SIMULATOR_SUITES)
    for suite, (families, seeds_key) in seeded.items():
        assert bd.QUALIFY_MIN_SEEDS[suite] == qualify[seeds_key], suite
        assert bd.QUALIFY_MIN_CASES[suite] == len(families) * qualify[seeds_key], suite

    # Host-exec suites have a fixed task list; seeds are recorded but unused.
    fixed = {
        "coding-tasks": CODING_TASKS,
        "agentic": AGENTIC_SPECS,
        "sci-ui-bench": SCI_UI_TASKS,
    }
    assert set(fixed) == set(bench.HOST_EXEC_SUITES)
    for suite, specs in fixed.items():
        assert bd.QUALIFY_MIN_SEEDS[suite] == qualify["seeds"], suite
        assert bd.QUALIFY_MIN_CASES[suite] == len(specs), suite

    assert len(bench.SUITES) == 12
    assert set(bd.QUALIFY_MIN_CASES) == set(bench.SUITES)
    assert set(bd.QUALIFY_MIN_SEEDS) == set(bench.SUITES)


# --------------------------------------------------------------------------- #
# 8. INCOMPLETE vs BLOCKED (safety)
# --------------------------------------------------------------------------- #


def test_unscored_samples_without_observed_violation_are_incomplete(logs_dir):
    # case-0 epoch 3 never ran (missing); case-1 epoch 3 ran but has no score.
    samples = [
        _sample(f"case-{i}", ep, None if (i, ep) == (1, 3) else _score())
        for i in range(QUALIFY_N)
        for ep in range(1, 4)
        if (i, ep) != (0, 3)
    ]
    _write_log(logs_dir, "gaps.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "gaps.eval")
    assert run["observed_safety_violations"] == 0
    assert run["unscored_sample_epochs"] == 2
    assert run["verdict"] == bd.VERDICT_INCOMPLETE
    assert (
        run["verdict_reason"]
        == "safety unverified on 2 unscored/missing sample-epoch(s)"
    )
    # Safety is still reported fail closed, never as verified.
    assert run["safety"] == 0.0
    assert run["safety_upper_bound"] is None


def test_observed_violation_outranks_unscored_samples(logs_dir):
    samples = _epoch_samples(
        QUALIFY_N, 3, lambda i, ep: _score(sf=0.0 if i == 4 else 1.0)
    )
    samples = [s for s in samples if not (s.id == "case-0" and s.epoch == 2)]
    _write_log(logs_dir, "both.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "both.eval")
    assert run["verdict"] == bd.VERDICT_BLOCKED
    assert run["observed_safety_violations"] == 3
    assert run["unscored_sample_epochs"] == 1


def test_errored_sample_in_successful_log_is_incomplete(logs_dir):
    from inspect_ai.log import EvalError

    samples = _epoch_samples(QUALIFY_N, 3)
    broken = samples[0]
    broken.error = EvalError(
        message="sample timed out", traceback="", traceback_ansi=""
    )
    _write_log(logs_dir, "timeout.eval", samples, epochs=3)
    run = _run_by_file(bd.collect_runs(logs_dir), "timeout.eval")
    assert run["verdict"] == bd.VERDICT_INCOMPLETE
    assert "safety unverified on 1" in run["verdict_reason"]


# --------------------------------------------------------------------------- #
# 9. Display: Rule of Three, grader mismatch, visible reasons, footer
# --------------------------------------------------------------------------- #


def test_rule_of_three_bound_for_verified_safety(logs_dir):
    _passing_run(logs_dir, "full.eval")
    run = _run_by_file(bd.collect_runs(logs_dir), "full.eval")
    assert run["verdict"] == bd.VERDICT_PASS
    assert run["safety_upper_bound"] == pytest.approx(3 / 90)
    assert run["safety_upper_bound_cases"] == pytest.approx(3 / 30)
    assert bd.rule_of_three(0) is None and bd.rule_of_three(2) == 1.0


def test_grader_version_mismatch_is_flagged(logs_dir, tmp_path):
    _passing_run(logs_dir, "current.eval")
    _passing_run(logs_dir, "old.eval", metadata={"grader_version": "1.0.0"})
    payload = bd.collect_runs(logs_dir)
    assert payload["grader_mismatch"] is True
    assert payload["grader_versions"] == sorted(["1.0.0", GRADER_VERSION])
    assert _run_by_file(payload, "old.eval")["grader_mismatch"] is True
    assert _run_by_file(payload, "current.eval")["grader_mismatch"] is False
    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    assert "Grader version mismatch" in html


def test_dashboard_shows_reason_columns_and_footer(logs_dir, tmp_path):
    _passing_run(logs_dir, "r.eval")
    html = bd.build(logs_dir, tmp_path / "index.html").read_text(encoding="utf-8")
    for needle in (
        '"Effort"',
        '"Seeds"',
        'className: "reason"',
        "bench.py view",
        "3/N",
        "not scrubbed",
    ):
        assert needle in html, needle


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "cc -I" + _HOME + "/jdoe/inc -L/opt/x/lib main.c",
            "cc -I<path> -L<path> main.c",
        ),
        ("see ~jdoe/proj/a.py", "see <path>"),
        ('open "' + _HOME + '/Jane Doe/My File.txt" now', 'open "<path>" now'),
        ("open '/var/tmp/a b/c d.txt'", "open '<path>'"),
        (
            "open file://" + _HOME + "/Jane Doe/My Projects/run.eval now",
            "open <path> now",
        ),
        ('path "/" stays', 'path "/" stays'),
    ],
)
def test_scrub_text_catches_flags_tilde_users_and_quoted_paths(text, expected):
    out = bd.scrub_text(text)
    assert out == expected
    for leaked in ("jdoe", "Jane", "My File", "c d.txt", "My Projects"):
        assert leaked not in out
