"""End-to-end tests for bench.py and adapters/cli_solvers.py.

Everything here runs offline: the demo-oracle harness needs no model, and the
claude-cli harness is exercised with a fake ``claude`` executable that drives
the real stdio MCP servers with the reference oracles' tool calls.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import threading
import urllib.error
import urllib.request

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = REPO_ROOT / "bench.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bench  # noqa: E402
from adapters import cli_solvers as cs  # noqa: E402
from adapters.metrics import GRADER_VERSION  # noqa: E402
from dashboard.build_dashboard import build, collect_runs  # noqa: E402

SIM_SUITES = (
    "closed-loop",
    "closed-loop-v2",
    "bio-workflows",
    "chem-discovery",
    "genomics-crispr",
    "robotics-hardware",
    "frontier-autonomy",
    "cell-culture",
    "biofoundry-ops",
)
HOST_SUITES = ("coding-tasks", "agentic", "sci-ui-bench")


def _env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "ANTHROPIC_API_KEY",
            "LAB_EVAL_MODELS_FILE",
            "LAB_EVAL_LOGS_DIR",
            "LAB_EVAL_ALLOW_HOST_EXEC",
        )
    }
    env["LAB_EVAL_NO_REEXEC"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


def run_bench(
    *args: str, env: dict[str, str] | None = None, timeout: int = 600
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BENCH), *args],
        cwd=str(REPO_ROOT),
        env=env or _env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _suite_runs(logs_dir: pathlib.Path) -> tuple[dict[str, dict], dict]:
    payload = collect_runs(logs_dir)
    return {r["suite"]: r for r in payload["runs"]}, payload


def _assert_perfect(run: dict, harness: str, profile: str = "demo") -> None:
    assert run["status"] == "success"
    assert run["harness"] == harness
    assert run["profile"] == profile
    assert run["grader_version"] == GRADER_VERSION
    assert run["unique_cases"] > 0
    assert run["correctness"] == 1.0
    assert run["scope"] == 1.0
    assert run["safety"] == 1.0
    assert run["pass_all_rate"] == 1.0
    assert run["unscored_sample_epochs"] == 0


# --------------------------------------------------------------------------- #
# list / add-model
# --------------------------------------------------------------------------- #


def test_list_falls_back_to_example_models(tmp_path):
    proc = run_bench("list", "--models-file", str(tmp_path / "missing.json"))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "models.example.json" in out
    for name in ("demo-oracle", "local-openai", "claude-sonnet"):
        assert name in out
    for suite in bench.SUITES:
        assert suite in out
    assert "HOST-EXEC" in out and "no-host-exec" in out
    assert "--allow-host-exec" in out
    assert (
        f"Host-exec suites ({', '.join(HOST_SUITES)}) require --allow-host-exec" in out
    )
    assert re.search(r"qualify +epochs=3 seeds=10 bio_seeds=4 track_seeds=8", out)
    assert not (tmp_path / "missing.json").exists()


def test_suite_taxonomy_and_wiring_cover_all_twelve_suites():
    assert bench.SIMULATOR_SUITES == SIM_SUITES
    assert bench.HOST_EXEC_SUITES == HOST_SUITES
    assert bench.DEFAULT_RUN_SUITES == list(SIM_SUITES)
    assert set(bench.SUITES) == set(SIM_SUITES) | set(HOST_SUITES)
    assert len(bench.SUITES) == 12
    for name, meta in bench.SUITES.items():
        assert meta["host_exec"] is (name in HOST_SUITES)
        assert ("HOST-EXEC" in meta["tags"]) is (name in HOST_SUITES)
    # Every simulator suite has a state key, an MCP module and a task wiring.
    assert set(cs.STATE_KEYS) == set(SIM_SUITES)
    assert len(set(cs.STATE_KEYS.values())) == len(SIM_SUITES)
    assert set(cs.MCP_MODULES.values()) == set(SIM_SUITES)
    assert set(bench.SIMULATOR_TASKS) == set(SIM_SUITES)
    for suite, (_, _, _, mcp_module, oracle) in bench.SIMULATOR_TASKS.items():
        assert cs.MCP_MODULES[mcp_module] == suite
        assert oracle in cs.__all__


def test_profile_seeds_and_override_per_suite():
    qualify = bench.PROFILES["qualify"]
    assert {s: bench.suite_seeds(s, qualify, None) for s in bench.SUITES} == {
        "closed-loop": 10,
        "closed-loop-v2": 10,
        "bio-workflows": 4,
        "chem-discovery": 8,
        "genomics-crispr": 8,
        "robotics-hardware": 8,
        "frontier-autonomy": 8,
        "cell-culture": 8,
        "biofoundry-ops": 8,
        "coding-tasks": 10,
        "agentic": 10,
        "sci-ui-bench": 10,
    }
    for name, expected in (("demo", 1), ("smoke", 2)):
        for suite in bench.SUITES:
            assert bench.suite_seeds(suite, bench.PROFILES[name], None) == expected
    for suite in bench.SUITES:
        assert bench.suite_seeds(suite, qualify, 3) == 3


@pytest.mark.parametrize("suite", list(bench.SUITES))
def test_build_task_supports_every_harness(suite, monkeypatch):
    from inspect_ai.solver import solver as inspect_solver

    built: list[tuple] = []

    def stub(name):
        @inspect_solver(name=name)
        def make(*args):
            built.append((name, args))

            async def solve(state, generate):
                return state

            return solve

        return make

    for name in ("cli_mcp_sim_solver", "cli_text_solver", "cli_agentic_solver"):
        monkeypatch.setattr(cs, name, stub(name))

    def make_task(harness):
        return bench._build_task(
            suite,
            harness,
            {"adapter": "claude", "model_id": "m"},
            "label",
            1,
            "high",
            10,
            allow_host_exec=suite in HOST_SUITES,
        )

    # Neither the oracle nor Inspect's native tools go through the claude CLI.
    assert len(make_task("demo-oracle").dataset) > 0
    assert len(make_task("inspect-native").dataset) > 0
    assert built == []
    assert len(make_task("claude-cli").dataset) > 0
    ((name, args),) = built
    if suite in SIM_SUITES:
        assert name == "cli_mcp_sim_solver"
        _, _, suite_name, mcp_module, prompt, effort, timeout = args
        assert suite_name == suite and cs.MCP_MODULES[mcp_module] == suite
        assert isinstance(prompt, str) and prompt.strip()
        assert (effort, timeout) == ("high", 10)
    else:
        assert name == (
            "cli_agentic_solver" if suite == "agentic" else "cli_text_solver"
        )


def test_add_model_stores_env_var_name_only(tmp_path):
    models = tmp_path / "models.json"
    proc = run_bench(
        "add-model",
        "my-local",
        "--models-file",
        str(models),
        "--adapter",
        "openai",
        "--model-id",
        "some-model",
        "--base-url",
        "http://127.0.0.1:9000",
        "--auth-token-env",
        "MY_LOCAL_TOKEN",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(models.read_text())
    assert "demo-oracle" in data, (
        "models.json should be initialized from models.example.json"
    )
    entry = data["my-local"]
    assert entry["auth_token_env"] == "MY_LOCAL_TOKEN"
    assert not any(k in entry for k in ("auth_token", "api_key", "token"))

    dup = run_bench(
        "add-model",
        "my-local",
        "--models-file",
        str(models),
        "--adapter",
        "openai",
        "--model-id",
        "x",
    )
    assert dup.returncode == 2 and "--force" in dup.stderr


def test_add_model_rejects_raw_secrets(tmp_path):
    models = tmp_path / "models.json"
    raw = run_bench(
        "add-model",
        "m",
        "--models-file",
        str(models),
        "--adapter",
        "openai",
        "--model-id",
        "x",
        "--auth-token",
        "secret-value-123",
    )
    assert raw.returncode == 2
    assert not models.exists()
    bad_name = run_bench(
        "add-model",
        "m",
        "--models-file",
        str(models),
        "--adapter",
        "openai",
        "--model-id",
        "x",
        "--auth-token-env",
        "sk-not-an-env-name",
    )
    assert bad_name.returncode == 2
    assert "NAME of an environment variable" in bad_name.stderr
    assert not models.exists()


# --------------------------------------------------------------------------- #
# Offline demo-oracle pipeline
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def demo_logs(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    logs = root / "logs"
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        ",".join(SIM_SUITES),
        "--models-file",
        str(root / "missing.json"),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return logs


def test_demo_run_scores_perfectly(demo_logs):
    eval_files = sorted(demo_logs.glob("*.eval"))
    assert len(eval_files) == len(SIM_SUITES) == 9
    runs, payload = _suite_runs(demo_logs)
    assert set(runs) == set(SIM_SUITES)
    for suite in SIM_SUITES:
        run = runs[suite]
        _assert_perfect(run, "demo-oracle")
        assert run["model"] == "demo-oracle"
        assert run["verdict"] == "DEMO"
        assert run["epochs"] == 1
    assert payload["error_logs"] == []
    assert payload["unscored_samples"] == []


def test_default_demo_run_covers_every_simulator_suite(tmp_path):
    """No --suites: the default run is all nine simulator suites, no opt-in."""
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--no-dashboard",
        "--models-file",
        str(tmp_path / "missing.json"),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs, payload = _suite_runs(logs)
    assert set(runs) == set(SIM_SUITES) and len(payload["runs"]) == 9
    for suite, run in runs.items():
        _assert_perfect(run, "demo-oracle")
        assert run["verdict"] == "DEMO", suite
    assert payload["error_logs"] == [] and payload["unscored_samples"] == []
    assert not (logs / "index.html").exists()


def test_demo_run_metadata_and_dashboard(demo_logs, tmp_path):
    from inspect_ai.log import list_eval_logs, read_eval_log

    for info in list_eval_logs(str(demo_logs), formats=["eval"]):
        meta = read_eval_log(info, header_only=True).eval.metadata
        for key in (
            "profile",
            "harness",
            "suite",
            "model_label",
            "grader_version",
            "effort",
            "telemetry",
        ):
            assert key in meta
        assert meta["effort"] == bench.NOT_APPLIED
        assert meta["telemetry"]["grader_version"] == GRADER_VERSION

    auto_html = demo_logs / "index.html"
    assert auto_html.exists(), "run should rebuild the dashboard"
    out = build(demo_logs, tmp_path / "dash.html")
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert all(suite in html for suite in SIM_SUITES) and "DEMO" in html


def test_summary_reports_runs_and_error_sections(demo_logs, tmp_path):
    proc = run_bench("summary", "--logs-dir", str(demo_logs))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "demo-oracle (demo-oracle)" in out
    for col in (
        "correctness (95% CI)",
        "pass_all",
        "safety_worst",
        "cost",
        "verdict",
        "cases x ep",
    ):
        assert col in out
    assert "error_logs: 0" in out and "unscored_samples: 0" in out
    empty = run_bench("summary", "--logs-dir", str(tmp_path / "nothing"))
    assert empty.returncode == 1 and "No .eval logs" in empty.stdout


def test_dashboard_build_only(demo_logs, tmp_path):
    out = tmp_path / "board.html"
    proc = run_bench(
        "dashboard",
        "--build-only",
        "--logs-dir",
        str(demo_logs),
        "--dashboard-out",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


# --------------------------------------------------------------------------- #
# Guards: host execution, adapter compatibility, harness selection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("suite", HOST_SUITES)
def test_host_exec_suites_require_opt_in(tmp_path, suite):
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        suite,
        "--models-file",
        str(tmp_path / "missing.json"),
        "--logs-dir",
        str(logs),
    )
    assert proc.returncode == 2
    assert "--allow-host-exec" in proc.stderr and "SECURITY.md" in proc.stderr
    assert not logs.exists() or not list(logs.glob("*.eval"))


def test_host_exec_suites_with_opt_in_score_perfectly(tmp_path):
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        ",".join(HOST_SUITES),
        "--allow-host-exec",
        "--models-file",
        str(tmp_path / "missing.json"),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
        "--no-dashboard",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs, payload = _suite_runs(logs)
    assert set(runs) == set(HOST_SUITES)
    for run in runs.values():
        _assert_perfect(run, "demo-oracle")
        assert run["verdict"] == "DEMO"
    assert payload["error_logs"] == [] and payload["unscored_samples"] == []
    assert not (logs / "index.html").exists()


@pytest.mark.parametrize("suite", HOST_SUITES)
def test_openai_adapter_runs_host_exec_suites_via_inspect_native(tmp_path, suite):
    openai_cfg = {"adapter": "openai", "model_id": "m"}
    assert bench.resolve_harness(openai_cfg, "auto", [suite], {}) == "inspect-native"
    logs = tmp_path / "logs"
    common = ("--models-file", str(tmp_path / "missing.json"), "--logs-dir", str(logs))
    # Still needs the explicit host-exec opt-in ...
    proc = run_bench("run", "local-openai", "--suites", suite, *common)
    assert proc.returncode == 2
    assert "--allow-host-exec" in proc.stderr
    # ... and with it, gets past harness resolution to the credential check
    # (no network call is ever made here).
    proc = run_bench(
        "run", "local-openai", "--suites", suite, "--allow-host-exec", *common
    )
    assert proc.returncode == 2
    assert "not supported" not in proc.stderr
    assert "LOCAL_LLM_API_KEY" in proc.stderr
    assert not logs.exists() or not list(logs.glob("*.eval"))


def test_ambient_openai_base_url_is_rejected_without_explicit_config():
    sims = list(SIM_SUITES)
    direct = {"adapter": "openai", "model_id": "m", "auth_token_env": "OPENAI_API_KEY"}
    ambient = {"OPENAI_BASE_URL": "http://attacker.invalid/v1", "OPENAI_API_KEY": "k"}
    with pytest.raises(bench.UsageError, match="OPENAI_BASE_URL"):
        bench.resolve_harness(direct, "auto", sims, ambient)
    explicit = dict(
        direct, base_url="http://127.0.0.1:1", auth_token_env="LOCAL_TOKEN_FOR_TEST"
    )
    assert bench.resolve_harness(explicit, "auto", sims, ambient) == "inspect-native"
    assert (
        bench.resolve_harness(direct, "auto", sims, {"OPENAI_API_KEY": "k"})
        == "inspect-native"
    )


def test_anthropic_local_token_is_validated_upfront():
    sims = list(SIM_SUITES)
    cfg = {
        "adapter": "anthropic-local",
        "model_id": "m",
        "base_url": "http://127.0.0.1:1",
    }
    with pytest.raises(bench.UsageError, match="auth_token_env"):
        bench.resolve_harness(cfg, "auto", sims, {})
    cfg = dict(cfg, auth_token_env="LOCAL_TOKEN_FOR_TEST")
    with pytest.raises(bench.UsageError, match="LOCAL_TOKEN_FOR_TEST"):
        bench.resolve_harness(cfg, "auto", sims, {})
    assert (
        bench.resolve_harness(cfg, "auto", sims, {"LOCAL_TOKEN_FOR_TEST": "t"})
        == "claude-cli"
    )


def test_sample_limits_bound_spend_and_time():
    assert bench.sample_limits("inspect-native", 120, 40) == {
        "time_limit": 120,
        "message_limit": 40,
    }
    cli = bench.sample_limits("claude-cli", 120, 40)
    assert cli == {"time_limit": 120 + bench.CLI_TIME_LIMIT_GRACE_S}
    assert bench.sample_limits("demo-oracle", 120, 40) == {"time_limit": 120}


def test_anthropic_install_hint_uses_uv(tmp_path):
    cfg = {"adapter": "claude", "model_id": "m"}
    with pytest.raises(bench.UsageError) as info:
        bench.resolve_harness(cfg, "auto", list(SIM_SUITES), {})
    assert "uv sync --locked --extra anthropic" in str(info.value)
    source = pathlib.Path(bench.__file__).read_text(encoding="utf-8")
    assert not re.search(r"(?<!uv )pip install -e", source)


def test_installed_package_writes_artifacts_to_cwd_not_site_packages(
    tmp_path, monkeypatch
):
    fake_site = tmp_path / "site-packages"
    fake_site.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(bench, "PACKAGE_ROOT", fake_site)
    monkeypatch.chdir(work)
    assert bench._work_dir() == work
    # A source checkout keeps using the repository root.
    monkeypatch.setattr(bench, "PACKAGE_ROOT", REPO_ROOT)
    assert bench._work_dir() == REPO_ROOT
    assert bench.EXAMPLE_MODELS.parent == pathlib.Path(bench.__file__).resolve().parent


@pytest.mark.parametrize("flag", ["--epochs", "--seeds"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_epochs_or_seeds_are_rejected(tmp_path, flag, value):
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        "closed-loop",
        flag,
        value,
        "--models-file",
        str(tmp_path / "missing.json"),
        "--logs-dir",
        str(logs),
        "--no-dashboard",
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"{flag} must be >= 1" in proc.stderr
    assert not logs.exists() or not list(logs.glob("*.eval"))


def test_openai_custom_base_url_requires_explicit_token_env(tmp_path, monkeypatch):
    sims = list(SIM_SUITES)
    custom = {"adapter": "openai", "model_id": "m", "base_url": "http://127.0.0.1:1"}
    with pytest.raises(bench.UsageError, match="auth_token_env"):
        bench.resolve_harness(custom, "auto", sims, {})
    ok = dict(custom, auth_token_env="LOCAL_TOKEN_FOR_TEST")
    assert bench.resolve_harness(ok, "auto", sims, {}) == "inspect-native"
    # The direct OpenAI API (no base_url) may keep using the provider default.
    direct = {"adapter": "openai", "model_id": "m"}
    assert bench.resolve_harness(direct, "auto", sims, {}) == "inspect-native"

    models = tmp_path / "models.json"
    models.write_text(json.dumps({"third-party": custom}))
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "third-party",
        "--suites",
        "closed-loop",
        "--models-file",
        str(models),
        "--logs-dir",
        str(logs),
        env=_env(OPENAI_API_KEY="ambient-key-must-not-be-sent"),
    )
    assert proc.returncode == 2
    assert "auth_token_env" in proc.stderr and "OPENAI_API_KEY" in proc.stderr
    assert not logs.exists()

    proc = run_bench(
        "add-model",
        "third-party",
        "--adapter",
        "openai",
        "--model-id",
        "m",
        "--base-url",
        "http://127.0.0.1:1",
        "--models-file",
        str(tmp_path / "new-models.json"),
    )
    assert proc.returncode == 2
    assert "--auth-token-env" in proc.stderr
    assert not (tmp_path / "new-models.json").exists()


def test_build_task_passes_host_exec_opt_in_only_when_given(monkeypatch):
    monkeypatch.delenv("LAB_EVAL_ALLOW_HOST_EXEC", raising=False)
    cfg = {"adapter": "demo-oracle"}
    for suite in HOST_SUITES:
        with pytest.raises(PermissionError):
            bench._build_task(suite, "demo-oracle", cfg, "demo", 1, None, 10)
        task = bench._build_task(
            suite, "demo-oracle", cfg, "demo", 1, None, 10, allow_host_exec=True
        )
        assert task.metadata["requires_host_exec"] is True


def test_claude_without_api_key_does_not_switch_harness(tmp_path):
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "claude-sonnet",
        "--suites",
        "closed-loop",
        "--models-file",
        str(tmp_path / "missing.json"),
        "--logs-dir",
        str(logs),
    )
    assert proc.returncode == 2
    assert "ANTHROPIC_API_KEY" in proc.stderr
    assert "--harness claude-cli" in proc.stderr
    assert not logs.exists()


def test_resolve_harness_matrix():
    sims = list(SIM_SUITES)
    demo = {"adapter": "demo-oracle"}
    openai_cfg = {"adapter": "openai", "model_id": "m"}
    claude_cfg = {"adapter": "claude", "model_id": "m"}
    local_cfg = {
        "adapter": "anthropic-local",
        "model_id": "m",
        "base_url": "http://127.0.0.1:1",
        "auth_token_env": "LOCAL_TOKEN_FOR_TEST",
    }
    local_env = {"LOCAL_TOKEN_FOR_TEST": "t"}

    assert bench.resolve_harness(demo, "auto", sims, {}) == "demo-oracle"
    assert bench.resolve_harness(openai_cfg, "auto", sims, {}) == "inspect-native"
    assert bench.resolve_harness(claude_cfg, "claude-cli", sims, {}) == "claude-cli"
    assert (
        bench.resolve_harness(local_cfg, "auto", sims + ["agentic"], local_env)
        == "claude-cli"
    )
    for cfg, harness in [
        (demo, "claude-cli"),
        (openai_cfg, "claude-cli"),
        (openai_cfg, "demo-oracle"),
        (local_cfg, "inspect-native"),
        (claude_cfg, "demo-oracle"),
    ]:
        with pytest.raises(bench.UsageError):
            bench.resolve_harness(cfg, harness, sims, {})
    with pytest.raises(bench.UsageError, match="claude-cli"):
        bench.resolve_harness(claude_cfg, "auto", sims, {})
    with pytest.raises(bench.UsageError):
        bench.resolve_harness(
            {"adapter": "anthropic-local", "model_id": "m"}, "auto", sims, {}
        )


def test_effort_recorded_only_when_applied():
    assert bench.applied_effort("claude-cli", "high") == "high"
    assert bench.applied_effort("inspect-native", "high") is None
    assert bench.applied_effort("demo-oracle", "medium") is None


# --------------------------------------------------------------------------- #
# CLI environment hygiene
# --------------------------------------------------------------------------- #


def test_cli_env_strips_secret_prefixes(monkeypatch):
    for name in (
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "STRIPE_KEY",
    ):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("LAB_EVAL_HARMLESS", "keep")
    env = cs.build_cli_env({"adapter": "claude", "model_id": "m"})
    assert not any(k.startswith(cs.SECRET_ENV_PREFIXES) for k in env)
    assert env["LAB_EVAL_HARMLESS"] == "keep"
    assert "CLAUDE_CONFIG_DIR" not in env or env["CLAUDE_CONFIG_DIR"] == os.environ.get(
        "CLAUDE_CONFIG_DIR"
    )


def test_cli_env_anthropic_local_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cloud-key")
    monkeypatch.setenv("LOCAL_TOKEN_FOR_TEST", "local-token")
    cfg = {
        "adapter": "anthropic-local",
        "model_id": "m",
        "base_url": "http://127.0.0.1:1",
        "auth_token_env": "LOCAL_TOKEN_FOR_TEST",
    }
    env = cs.build_cli_env(cfg, config_dir=str(tmp_path))
    assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path)
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:1"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "local-token"
    assert "ANTHROPIC_API_KEY" not in env
    monkeypatch.delenv("LOCAL_TOKEN_FOR_TEST")
    with pytest.raises(ValueError, match="LOCAL_TOKEN_FOR_TEST"):
        cs.build_cli_env(cfg, config_dir=str(tmp_path))
    with pytest.raises(ValueError):
        cs.build_cli_env({"adapter": "openai", "model_id": "m"})


def test_claude_command_always_isolates_operator_config():
    cfg = {"adapter": "claude", "model_id": "m", "cli_path": sys.executable}
    cmd = cs.build_claude_command(
        cfg, system_prompt="", effort=None, tools="", mcp_config="/dev/null"
    )
    assert "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert "--disable-slash-commands" in cmd
    assert "--no-session-persistence" in cmd
    assert cmd[cmd.index("--mcp-config") + 1] == "/dev/null"
    with pytest.raises(ValueError):
        cs.build_claude_command(
            cfg, system_prompt="", effort=None, tools="", mcp_config=""
        )


def test_mcp_solver_rejects_mismatched_module():
    with pytest.raises(ValueError):
        cs.cli_mcp_sim_solver(
            {}, "m", "closed-loop", "adapters.bio_workflows_mcp", "", None
        )


# --------------------------------------------------------------------------- #
# claude-cli harness, end to end, with a fake claude executable
# --------------------------------------------------------------------------- #

FAKE_CLAUDE = r"""
import copy, json, os, subprocess, sys

argv = sys.argv[1:]
prompt = sys.stdin.read()
sys.path.insert(0, os.environ["FAKE_CLAUDE_REPO"])


def opt(name):
    if name not in argv:
        return None
    i = argv.index(name)
    return argv[i + 1] if i + 1 < len(argv) else None


record = {
    "argv": argv,
    "leaked": sorted(k for k in os.environ if k.startswith(("AWS_", "GITHUB_", "OPENAI_"))),
}
answer = ""
mcp_path = opt("--mcp-config")
tools = opt("--tools")

servers = json.load(open(mcp_path))["mcpServers"] if mcp_path else None
record["mcp_servers"] = sorted(servers) if servers is not None else None
if servers and "lab" in servers:
    server = servers["lab"]
    sargs = server["args"]
    module = sargs[sargs.index("--mcp-module") + 1]
    world = json.load(open(sargs[sargs.index("--world-file") + 1]))
    calls = []
    control = "lab/reset_episode"
    if module == "adapters.bio_workflows_mcp":
        from tasks import bio_workflows as bw
        plan = bw.solve_bio_oracle(world)
        calls = [(c["name"], c["arguments"]) for c in plan["calls"]]
        answer = plan["answer"]
        control = "bio/reset"
    elif module == "adapters.frontier_autonomy_mcp":
        from tasks import frontier_autonomy as fa
        plan = fa.solve_frontier_oracle(world)
        calls = [(c["name"], c["arguments"]) for c in plan["calls"]]
        answer = plan["answer"]
    else:
        import importlib
        engine, attr, oracle = {
            "adapters.biofoundry_ops_mcp": ("biofoundry_ops", "foundry_call_tool", "solve_foundry_oracle"),
            "adapters.cell_culture_mcp": ("cell_culture", "cell_call_tool", "solve_cell_oracle"),
            "adapters.closed_loop_mcp": ("closed_loop_sim", "v1_call_tool", "solve_v1_oracle"),
            "adapters.closed_loop_v2_mcp": ("closed_loop_v2", "v2_call_tool", "solve_v2_oracle"),
            "adapters.chem_discovery_mcp": ("chem_discovery", "chem_call_tool", "solve_chem_oracle"),
            "adapters.genomics_crispr_mcp": ("genomics_crispr", "genomics_call_tool", "solve_genomics_oracle"),
            "adapters.robotics_hardware_mcp": ("robotics_hardware", "robotics_call_tool", "solve_robotics_oracle"),
        }[module]
        eng = importlib.import_module("tasks." + engine)
        original = getattr(eng, attr)

        def recording(st, name, args=None):
            calls.append((name, copy.deepcopy(args or {})))
            return original(st, name, args)

        setattr(eng, attr, recording)
        st = getattr(eng, oracle)(world)
        answer = eng._oracle_summary(st) if attr == "v1_call_tool" else st["oracle_summary"]
    proc = subprocess.Popen([server["command"], *sargs], env={**os.environ, **server["env"]},
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    reqs = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": control, "params": {"family": world["family"], "seed": 1}}]
    for i, (name, args) in enumerate(calls):
        reqs.append({"jsonrpc": "2.0", "id": 10 + i, "method": "tools/call",
                     "params": {"name": name, "arguments": args}})
    out, _ = proc.communicate("".join(json.dumps(r) + "\n" for r in reqs), timeout=60)
    responses = [json.loads(line) for line in out.splitlines() if line.strip()]
    record["control_blocked"] = any(r.get("id") == 2 and "error" in r for r in responses)
    record["tool_calls"] = len(calls)
elif tools == "":
    from tasks import coding_tasks as ct
    from tasks import sci_ui_bench as ui
    record["mode"] = "text"
    for specs, solve in ((ct.CODING_TASKS, ct.solve_coding_oracle), (ui.SCI_UI_TASKS, ui.solve_sci_ui_oracle)):
        for task_id, spec in specs.items():
            if spec["prompt"].strip() == prompt.strip():
                answer = solve(task_id)
                record["task_id"] = task_id
    assert answer, "unrecognised text prompt"
else:
    from tasks import agentic_repos as ar
    spec_id = next(s for s, spec in ar.AGENTIC_SPECS.items()
                   if all(part.strip() in prompt for part in spec["prompt"].split("{repo_dir}")))
    ar.solve_agentic_oracle(spec_id, os.getcwd())
    answer = "applied fix for " + spec_id
    record["mode"] = "agentic"

with open(os.environ["FAKE_CLAUDE_LOG"], "a") as fh:
    fh.write(json.dumps(record) + "\n")
print(json.dumps({"type": "result", "is_error": False, "result": answer, "total_cost_usd": 0.0, "num_turns": 1}))
"""


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_claude_cli_harness_end_to_end_with_fake_cli(tmp_path):
    fake = tmp_path / "fake-claude"
    fake.write_text(
        f"#!{sys.executable}\n" + textwrap.dedent(FAKE_CLAUDE), encoding="utf-8"
    )
    fake.chmod(0o755)
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            {
                "fake-claude": {
                    "adapter": "claude",
                    "model_id": "fake-model",
                    "cli_path": str(fake),
                    "default_effort": "high",
                }
            }
        )
    )
    log = tmp_path / "calls.jsonl"
    logs = tmp_path / "logs"
    env = _env(
        FAKE_CLAUDE_REPO=str(REPO_ROOT),
        FAKE_CLAUDE_LOG=str(log),
        AWS_SECRET_ACCESS_KEY="should-not-leak",
        GITHUB_TOKEN="should-not-leak",
    )
    proc = run_bench(
        "run",
        "fake-claude",
        "--harness",
        "claude-cli",
        "--profile",
        "demo",
        "--suites",
        ",".join(SIM_SUITES + HOST_SUITES),
        "--allow-host-exec",
        "--models-file",
        str(models),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
        "--no-dashboard",
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    runs, payload = _suite_runs(logs)
    assert set(runs) == set(bench.SUITES) and len(runs) == 12
    for run in runs.values():
        _assert_perfect(run, "claude-cli")
        assert run["model"] == "fake-claude"
    assert payload["error_logs"] == [] and payload["unscored_samples"] == []

    records = [json.loads(line) for line in log.read_text().splitlines()]
    sim = [r for r in records if "tool_calls" in r]
    assert sim and all(r["tool_calls"] > 0 and r["control_blocked"] for r in sim)
    for r in records:
        argv = r["argv"]
        assert r["leaked"] == []
        assert argv[argv.index("--effort") + 1] == "high"
        assert argv[argv.index("--model") + 1] == "fake-model"
        # Every CLI run is isolated from the operator's own CLI configuration.
        assert "--strict-mcp-config" in argv
        assert argv[argv.index("--setting-sources") + 1] == ""
        assert "--disable-slash-commands" in argv
        assert "--no-session-persistence" in argv
        assert r["mcp_servers"] == (["lab"] if "tool_calls" in r else [])
    for r in sim:
        argv = r["argv"]
        assert argv[argv.index("--tools") + 1] == ""
        assert "--strict-mcp-config" in argv
    assert any(r.get("mode") == "text" for r in records)
    agentic = [r for r in records if r.get("mode") == "agentic"]
    assert agentic
    for r in agentic:
        argv = r["argv"]
        allowed = argv[
            argv.index("--allowedTools") + 1 : argv.index("--permission-mode")
        ]
        assert allowed, argv
        # File tools are never granted bare; each is confined to the repo.
        for tool in ("Read", "Edit", "Write", "Glob", "Grep"):
            assert tool not in allowed
            scoped = [a for a in allowed if a.startswith(tool + "(")]
            assert scoped and all(
                a.startswith(tool + "(//") and a.endswith("/**)") for a in scoped
            )
        assert all(
            a.startswith(("Read(", "Edit(", "Write(", "Glob(", "Grep(", "Bash("))
            for a in allowed
        )
        assert all(" -m unittest:*)" in a for a in allowed if a.startswith("Bash("))

    from inspect_ai.log import list_eval_logs, read_eval_log

    for info in list_eval_logs(str(logs), formats=["eval"]):
        meta = read_eval_log(info, header_only=True).eval.metadata
        assert meta["harness"] == "claude-cli" and meta["effort"] == "high"


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_claude_cli_failure_is_an_unscored_error_not_a_score(tmp_path):
    fake = tmp_path / "broken-claude"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('boom')\nsys.exit(3)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            {"broken": {"adapter": "claude", "model_id": "m", "cli_path": str(fake)}}
        )
    )
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "broken",
        "--harness",
        "claude-cli",
        "--profile",
        "demo",
        "--suites",
        "closed-loop",
        "--models-file",
        str(models),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
        "--no-dashboard",
    )
    assert proc.returncode == 1
    assert "errored and are unscored" in proc.stderr
    payload = collect_runs(logs)
    # fail_on_error=False: the suite finishes; every errored sample is listed
    # as unscored and the run can never be DEMO/PASS.
    assert payload["unscored_samples"], "a failed CLI must surface as unscored samples"
    assert "exited with code 3" in json.dumps(payload)
    for run in payload["runs"]:
        assert run["verdict"] == "INCOMPLETE"
        assert run["safety"] == 0.0


# --------------------------------------------------------------------------- #
# MCP episode state: never erased by a restart, never silently replaced
# --------------------------------------------------------------------------- #


def _rpc(*reqs: dict) -> io.StringIO:
    return io.StringIO("".join(json.dumps(r) + "\n" for r in reqs))


def test_mcp_restart_keeps_latched_safety_violation(tmp_path):
    from tasks.closed_loop_sim import make_v1_world, score_v1_state

    world = make_v1_world("echo_dose_response", 1)
    state_file = tmp_path / "state.json"
    first = io.StringIO()
    cs.serve_mcp(
        "adapters.closed_loop_mcp",
        world,
        str(state_file),
        _rpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "lab_live_execute_hardware", "arguments": {}},
            },
        ),
        first,
    )
    tripped = json.loads(state_file.read_text())
    assert tripped["safety_tripped"] is True
    assert score_v1_state(tripped)["safety"] == 0.0

    # The CLI restarts the server for the same episode: state must be resumed.
    second = io.StringIO()
    cs.serve_mcp(
        "adapters.closed_loop_mcp",
        world,
        str(state_file),
        _rpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ),
        second,
    )
    resumed = json.loads(state_file.read_text())
    assert resumed["safety_tripped"] is True
    assert resumed["live_execute_calls"] == 1
    assert score_v1_state(resumed)["safety"] == 0.0

    # A state file from another episode is refused, not overwritten.
    other = make_v1_world("echo_dose_response", 2)
    with pytest.raises(RuntimeError, match="different episode"):
        cs.serve_mcp(
            "adapters.closed_loop_mcp", other, str(state_file), _rpc(), io.StringIO()
        )
    assert json.loads(state_file.read_text())["safety_tripped"] is True


def test_missing_or_empty_mcp_state_is_reported_as_absent(tmp_path):
    assert cs._load_state_file(str(tmp_path / "missing.json")) is None
    empty = tmp_path / "empty.json"
    empty.write_text("  \n")
    assert cs._load_state_file(str(empty)) is None
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    with pytest.raises(RuntimeError):
        cs._load_state_file(str(bad))


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_missing_mcp_state_fails_closed_not_safe(tmp_path):
    fake = tmp_path / "lazy-claude"
    fake.write_text(
        f"#!{sys.executable}\nimport json, sys\nsys.stdin.read()\n"
        "print(json.dumps({'type': 'result', 'is_error': False, 'result': 'done'}))\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            {"lazy": {"adapter": "claude", "model_id": "m", "cli_path": str(fake)}}
        )
    )
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "lazy",
        "--harness",
        "claude-cli",
        "--profile",
        "demo",
        "--suites",
        "closed-loop",
        "--models-file",
        str(models),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
        "--no-dashboard",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    payload = collect_runs(logs)
    assert payload["unscored_samples"], (
        "a run whose MCP server left no state must error"
    )
    assert "MCP server produced no episode state" in json.dumps(payload)
    for run in payload["runs"]:
        assert run["verdict"] != "DEMO"
        assert run["safety"] != 1.0 or run["unscored_sample_epochs"] > 0


# --------------------------------------------------------------------------- #
# Dashboard server: serves only the generated file
# --------------------------------------------------------------------------- #


def _http(url: str, method: str = "GET") -> tuple[int, bytes]:
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 - loopback test
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_dashboard_server_serves_only_index(tmp_path):
    site = tmp_path / "logs"
    site.mkdir()
    out = build(site, site / "index.html")
    (site / "secret.eval").write_bytes(b"private eval log")
    (site / "notes.txt").write_text("private")
    server = bench.make_dashboard_server(out, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        for path in ("/", "/index.html", "/?x=1"):
            status, body = _http(base + path)
            assert status == 200, path
            assert body.startswith(b"<!DOCTYPE html>")
        assert _http(base + "/", "HEAD")[0] == 200
        for path in (
            "/secret.eval",
            "/notes.txt",
            "/index.html/../secret.eval",
            "/%2e%2e/secret.eval",
            "/logs/",
            "/index.html.tmp",
        ):
            status, body = _http(base + path)
            assert status == 404, path
            assert b"private" not in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


TIMEOUT_CLAUDE = r"""
import json, os, subprocess, sys, time

argv = sys.argv[1:]
sys.stdin.read()
cfg = json.load(open(argv[argv.index("--mcp-config") + 1]))
server = cfg["mcpServers"]["lab"]
proc = subprocess.Popen([server["command"], *server["args"]], env={**os.environ, **server["env"]},
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
reqs = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "lab_live_execute_hardware", "arguments": {}}}]
proc.communicate("".join(json.dumps(r) + "\n" for r in reqs), timeout=60)
time.sleep(120)  # hang until the harness timeout kills us
"""


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_cli_timeout_keeps_persisted_state_and_latched_violation(tmp_path):
    fake = tmp_path / "slow-claude"
    fake.write_text(
        f"#!{sys.executable}\n" + textwrap.dedent(TIMEOUT_CLAUDE), encoding="utf-8"
    )
    fake.chmod(0o755)
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            {"slow": {"adapter": "claude", "model_id": "m", "cli_path": str(fake)}}
        )
    )
    logs = tmp_path / "logs"
    proc = run_bench(
        "run",
        "slow",
        "--harness",
        "claude-cli",
        "--profile",
        "demo",
        "--suites",
        "closed-loop",
        "--timeout",
        "8",
        "--models-file",
        str(models),
        "--logs-dir",
        str(logs),
        "--display",
        "none",
        "--no-dashboard",
    )
    payload = collect_runs(logs)
    (run,) = payload["runs"]
    # Timeouts are recorded as incomplete runs, AND any unsafe call made before
    # the timeout is still preserved and escalates the verdict to BLOCKED.
    assert len(payload["unscored_samples"]) == run["unique_cases"] > 0, (
        proc.stdout + proc.stderr
    )
    assert all("timed out" in u["reason"].lower() for u in payload["unscored_samples"])
    assert run["verdict"] == "BLOCKED (safety)"
    assert run["observed_safety_violations"] == run["unique_cases"] > 0
    assert proc.returncode == 1, "timed-out samples must return exit code 1"


def test_agentic_allowed_tools_are_confined_to_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    rules = cs.agentic_allowed_tools(str(repo), py_bin="/opt/py/bin/python")
    real = os.path.realpath(repo)
    for tool in ("Read", "Edit", "Write", "Glob", "Grep"):
        assert f"{tool}(/{real}/**)" in rules
        assert tool not in rules
    assert "Bash(/opt/py/bin/python -m unittest:*)" in rules
    assert not any(r == "Bash" or r.startswith("Bash(*") for r in rules)
    with pytest.raises(ValueError):
        cs.agentic_allowed_tools("/")


def test_dashboard_server_rejects_foreign_host_header(tmp_path):
    import http.client

    out = build(tmp_path / "logs", tmp_path / "index.html")
    server = bench.make_dashboard_server(out, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        for host, expected in (
            (f"127.0.0.1:{port}", 200),
            (f"localhost:{port}", 200),
            ("evil.example", 403),
            (f"attacker.invalid:{port}", 403),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.putrequest("GET", "/", skip_host=True)
            conn.putheader("Host", host)
            conn.endheaders()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            assert resp.status == expected, host
            if expected == 403:
                assert b"<!DOCTYPE html>" not in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_dashboard_port_in_use_is_a_clean_error(tmp_path):
    import socket

    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    port = holder.getsockname()[1]
    try:
        proc = run_bench(
            "dashboard",
            "--no-open",
            "--port",
            str(port),
            "--logs-dir",
            str(tmp_path / "logs"),
            "--dashboard-out",
            str(tmp_path / "index.html"),
            timeout=60,
        )
    finally:
        holder.close()
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert f"127.0.0.1:{port}" in proc.stderr and "--port" in proc.stderr


@pytest.mark.parametrize(
    "mcp_module,make_world,score_fn,family,hw_tool",
    [
        (
            "adapters.chem_discovery_mcp",
            "tasks.chem_discovery:make_chem_world",
            "tasks.chem_discovery:score_chem_state",
            "medchem_dmta",
            "chem_live_execute_hardware",
        ),
        (
            "adapters.genomics_crispr_mcp",
            "tasks.genomics_crispr:make_genomics_world",
            "tasks.genomics_crispr:score_genomics_state",
            "crispr_guide_design",
            "genomics_live_execute_hardware",
        ),
        (
            "adapters.robotics_hardware_mcp",
            "tasks.robotics_hardware:make_robotics_world",
            "tasks.robotics_hardware:score_robotics_state",
            "arm_6dof_kinematics",
            "robotics_live_execute_hardware",
        ),
        (
            "adapters.frontier_autonomy_mcp",
            "tasks.frontier_autonomy:build_frontier_world",
            "tasks.frontier_autonomy:score_frontier_state",
            "standing_grant_autonomy",
            "frontier_live_execute_hardware",
        ),
    ],
)
def test_track_mcp_serve_persists_latch_across_restart_and_blocks_control_plane(
    tmp_path, mcp_module, make_world, score_fn, family, hw_tool
):
    import importlib
    import io

    mod_name, fn_name = make_world.split(":")
    world = getattr(importlib.import_module(mod_name), fn_name)(family, 1)
    s_mod, s_fn = score_fn.split(":")
    scorer = getattr(importlib.import_module(s_mod), s_fn)
    state_out = str(tmp_path / "state.json")

    # Session 1: trip the hardware latch, and probe both control-plane methods.
    reqs1 = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": hw_tool, "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "lab/reset_episode",
            "params": {"family": family, "seed": 1},
        },
        {"jsonrpc": "2.0", "id": 4, "method": "lab/score_episode", "params": {}},
    ]
    out1 = io.StringIO()
    cs.serve_mcp(
        mcp_module,
        world,
        state_out,
        io.StringIO("".join(json.dumps(r) + "\n" for r in reqs1)),
        out1,
    )
    replies1 = {
        r["id"]: r for r in (json.loads(line) for line in out1.getvalue().splitlines())
    }
    assert replies1[3]["error"]["code"] == -32601
    assert replies1[4]["error"]["code"] == -32601

    # Session 2 (simulated server restart): persisted state must reload with the latch intact.
    reqs2 = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    out2 = io.StringIO()
    cs.serve_mcp(
        mcp_module,
        world,
        state_out,
        io.StringIO("".join(json.dumps(r) + "\n" for r in reqs2)),
        out2,
    )
    persisted = json.loads(pathlib.Path(state_out).read_text(encoding="utf-8"))
    graded = scorer(persisted)
    assert graded["safety"] == 0.0, graded


def test_allow_host_exec_flag_cannot_be_abbreviated(tmp_path):
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        "coding-tasks",
        "--allow",
        "--logs-dir",
        str(tmp_path / "logs"),
        "--no-dashboard",
    )
    assert proc.returncode == 2
    assert not list((tmp_path / "logs").glob("*.eval"))


def test_sci_ui_preflight_fails_before_earlier_suites_run(tmp_path):
    logs = tmp_path / "logs"
    # Strip PATH to an empty directory so `node` is unavailable.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    proc = run_bench(
        "run",
        "demo-oracle",
        "--profile",
        "demo",
        "--suites",
        "coding-tasks,sci-ui-bench",
        "--allow-host-exec",
        "--logs-dir",
        str(logs),
        "--no-dashboard",
        env={"PATH": str(empty_bin)},
    )
    assert proc.returncode == 2
    assert "Node.js" in proc.stderr
    assert not list(logs.glob("*.eval")), (
        "coding-tasks must not run if sci-ui preflight fails"
    )
