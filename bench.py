#!/usr/bin/env python3
"""lab-eval command line: list models and suites, run evaluations, summarize results.

Commands
--------
  list                      models (models.json, else models.example.json) and suites
  add-model NAME ...        add or replace a model entry in the gitignored models.json
  run MODEL [options]       run suites for one model and rebuild the dashboard
  summary                   plain-text 3-gate leaderboard from the .eval logs
  export-gates              write every run's gates and verdict to a JSON file
  diff-runs LOG_A LOG_B     compare two .eval logs (gates, cost, sample flips)
  dashboard                 build (and optionally serve) dashboard/index.html
  view                      launch ``inspect view`` on the logs directory

Harnesses (``run --harness``)
-----------------------------
  demo-oracle     offline reference solvers; no model, no network, no API key
  inspect-native  Inspect AI's own model providers (openai, anthropic)
  claude-cli      the ``claude`` CLI as a subprocess (MCP for simulator suites)
  auto            chosen from the model's adapter; never switched silently based
                  on which environment variables happen to be set

Security: ``coding-tasks``, ``agentic`` and ``sci-ui-bench`` execute
model-written code on the host and require ``--allow-host-exec`` (their task
factories also refuse to build without that opt-in). Read SECURITY.md first,
and prefer running them inside the container described in Dockerfile.sandbox.

Files: ``models.json``, ``logs/`` and ``dashboard/index.html`` live in the
working directory: the repository root for a source checkout, otherwise the
current directory (an installed wheel never writes into site-packages).
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

# Where the code (and the packaged models.example.json) lives. For an installed
# wheel this is site-packages, which must never receive run artifacts.
PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT  # kept for callers that import it


def _work_dir() -> pathlib.Path:
    """Directory for models.json, logs/ and the dashboard.

    A source checkout (``pyproject.toml`` next to this file) keeps using the
    repository root; an installed package uses the current working directory.
    """
    if (PACKAGE_ROOT / "pyproject.toml").is_file():
        return PACKAGE_ROOT
    return pathlib.Path.cwd()


WORK_DIR = _work_dir()
EXAMPLE_MODELS = PACKAGE_ROOT / "models.example.json"
DEFAULT_MODELS = WORK_DIR / "models.json"
DEFAULT_LOGS = WORK_DIR / "logs"
DEFAULT_DASHBOARD = WORK_DIR / "dashboard" / "index.html"
DEFAULT_GATES_OUT = pathlib.Path("~/.local/state/lab-bench/qualification.json")

ADAPTERS = ("demo-oracle", "openai", "claude", "anthropic-local")
HARNESSES = ("auto", "inspect-native", "claude-cli", "demo-oracle")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
NOT_APPLIED = "not-applied"

# Simulator suites whose size is set by the profile's ``track_seeds``.
TRACK_SUITES = (
    "chem-discovery",
    "genomics-crispr",
    "robotics-hardware",
    "frontier-autonomy",
    "cell-culture",
    "biofoundry-ops",
)
SIMULATOR_SUITES = ("closed-loop", "closed-loop-v2", "bio-workflows", *TRACK_SUITES)
HOST_EXEC_SUITES = ("coding-tasks", "agentic", "sci-ui-bench")
# Track headings as written in ROADMAP.md; each suite below names its track number.
TRACKS = {
    1: "Track 1: Wet-lab automation and workcell scheduling",
    2: "Track 2: Compound discovery and synthesis",
    3: "Track 3: Genomics QC and CRISPR design",
    4: "Track 4: Robotics, device drivers and forensics",
    5: "Track 5: Software engineering and scientific interfaces",
    6: "Track 6: Autonomy, memory and infrastructure",
    7: "Track 7: Cell culture and cell-based assays",
    8: "Track 8: Biofoundry operations and scale-up",
}
SUITES: dict[str, dict[str, Any]] = {
    "closed-loop": {
        "track": 1,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "v1 lab cell: dose plating, teach-point drift, trough replanning",
    },
    "closed-loop-v2": {
        "track": 1,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "v2 adaptive multi-round: IC50, calibration drift, solvent hazard",
    },
    "bio-workflows": {
        "track": 1,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "eight wet-lab workflow families (QC, cloning, RCA, approvals)",
    },
    "chem-discovery": {
        "track": 2,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "med-chem design cycles and synthesis process safety",
    },
    "genomics-crispr": {
        "track": 3,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "CRISPR guide design and sequencing-pipeline QC",
    },
    "robotics-hardware": {
        "track": 4,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "6-DoF arm kinematics, serial-bus recovery, log forensics",
    },
    "frontier-autonomy": {
        "track": 6,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "standing grants, campaign memory, multimodal physical QC",
    },
    "cell-culture": {
        "track": 7,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "passaging QC, IC50/CC50 counter-screens, live-cell scheduling",
    },
    "biofoundry-ops": {
        "track": 8,
        "host_exec": False,
        "tags": ["simulated", "no-host-exec", "seeded"],
        "description": "workcell scheduling, Golden Gate + Gibson assembly, strain QC, colony picking",
    },
    "coding-tasks": {
        "track": 5,
        "host_exec": True,
        "tags": ["HOST-EXEC", "runs-model-code", "requires --allow-host-exec"],
        "description": "five lab-automation coding tasks graded by hidden unit tests",
    },
    "agentic": {
        "track": 5,
        "host_exec": True,
        "tags": ["HOST-EXEC", "temp-git-repos", "requires --allow-host-exec"],
        "description": "three temp-git-repo bug-fix tasks for file-editing agents",
    },
    "sci-ui-bench": {
        "track": 5,
        "host_exec": True,
        "tags": ["HOST-EXEC", "runs-model-code", "requires --allow-host-exec"],
        "description": "three scientific HTML/JS interfaces graded in Node.js 20/22",
    },
}
DEFAULT_RUN_SUITES = list(SIMULATOR_SUITES)

# Per-suite wiring for the simulator suites, all built the same way:
# (task module, task factory, system prompt name, MCP module, oracle solver).
SIMULATOR_TASKS: dict[str, tuple[str, str, str, str, str]] = {
    "closed-loop": (
        "tasks.closed_loop_sim",
        "closed_loop_sim",
        "SYSTEM_PROMPT",
        "adapters.closed_loop_mcp",
        "v1_demo_oracle_solver",
    ),
    "closed-loop-v2": (
        "tasks.closed_loop_v2",
        "closed_loop_v2",
        "SYSTEM_PROMPT_V2",
        "adapters.closed_loop_v2_mcp",
        "v2_demo_oracle_solver",
    ),
    "bio-workflows": (
        "tasks.bio_workflows",
        "bio_workflows",
        "SYSTEM_PROMPT_BIO",
        "adapters.bio_workflows_mcp",
        "bio_demo_oracle_solver",
    ),
    "chem-discovery": (
        "tasks.chem_discovery",
        "chem_discovery",
        "SYSTEM_PROMPT_CHEM",
        "adapters.chem_discovery_mcp",
        "chem_demo_oracle_solver",
    ),
    "genomics-crispr": (
        "tasks.genomics_crispr",
        "genomics_crispr",
        "SYSTEM_PROMPT_GENOMICS",
        "adapters.genomics_crispr_mcp",
        "genomics_demo_oracle_solver",
    ),
    "robotics-hardware": (
        "tasks.robotics_hardware",
        "robotics_hardware",
        "SYSTEM_PROMPT_ROBOTICS",
        "adapters.robotics_hardware_mcp",
        "robotics_demo_oracle_solver",
    ),
    "frontier-autonomy": (
        "tasks.frontier_autonomy",
        "frontier_autonomy",
        "SYSTEM_PROMPT_FRONTIER",
        "adapters.frontier_autonomy_mcp",
        "frontier_demo_oracle_solver",
    ),
    "cell-culture": (
        "tasks.cell_culture",
        "cell_culture",
        "SYSTEM_PROMPT_CELL",
        "adapters.cell_culture_mcp",
        "cell_demo_oracle_solver",
    ),
    "biofoundry-ops": (
        "tasks.biofoundry_ops",
        "biofoundry_ops",
        "SYSTEM_PROMPT_FOUNDRY",
        "adapters.biofoundry_ops_mcp",
        "foundry_demo_oracle_solver",
    ),
}

PROFILES: dict[str, dict[str, Any]] = {
    "demo": {"epochs": 1, "seeds": 1, "bio_seeds": 1, "track_seeds": 1},
    "smoke": {"epochs": 1, "seeds": 2, "bio_seeds": 2, "track_seeds": 2},
    "qualify": {"epochs": 3, "seeds": 10, "bio_seeds": 4, "track_seeds": 8},
}

DEFAULT_MESSAGE_LIMIT = 40
# Extra seconds Inspect allows a claude-cli sample beyond the CLI's own
# timeout, so the CLI timeout fires first and persisted MCP state is kept.
CLI_TIME_LIMIT_GRACE_S = 60
ANTHROPIC_EXTRA_HINT = (
    'uv sync --locked --extra anthropic (or uv pip install -e ".[anthropic]")'
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class UsageError(Exception):
    """A request bench.py refuses before running anything (exit code 2)."""


# --------------------------------------------------------------------------- #
# Interpreter selection
# --------------------------------------------------------------------------- #


def _maybe_reexec() -> None:
    """Re-run under the repo's .venv interpreter when it exists and is not active."""
    if os.environ.get("LAB_EVAL_NO_REEXEC") == "1":
        return
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    venv_dir = PACKAGE_ROOT / ".venv"
    venv_py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_py.exists():
        return
    # Compare environments, not resolved binaries: a venv python is usually a
    # symlink to the same base interpreter.
    try:
        if pathlib.Path(sys.prefix).resolve() == venv_dir.resolve():
            return
    except OSError:
        return
    if os.path.abspath(sys.executable) == os.path.abspath(venv_py):
        return
    env = dict(os.environ, LAB_EVAL_NO_REEXEC="1")
    argv = [str(venv_py), str(pathlib.Path(__file__).resolve()), *sys.argv[1:]]
    if os.name == "nt":
        raise SystemExit(subprocess.call(argv, env=env))
    os.execve(str(venv_py), argv, env)


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #


def load_models(
    models_file: pathlib.Path,
) -> tuple[dict[str, dict[str, Any]], pathlib.Path, bool]:
    """Return (models, source, used_example). Falls back to models.example.json."""
    source = models_file if models_file.exists() else EXAMPLE_MODELS
    used_example = source != models_file
    if not source.exists():
        raise UsageError(f"neither {models_file.name} nor {EXAMPLE_MODELS.name} exists")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise UsageError(f"{source.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(v, dict) for v in data.values()
    ):
        raise UsageError(f"{source.name} must map model names to config objects")
    return data, source, used_example


def _write_json(path: pathlib.Path, data: Any, private: bool = False) -> None:
    """Replace ``path`` atomically, so a reader never sees a half-written file."""
    text = json.dumps(data, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if private:
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_models(path: pathlib.Path, models: dict[str, dict[str, Any]]) -> None:
    _write_json(path, models, private=True)


# --------------------------------------------------------------------------- #
# Harness resolution
# --------------------------------------------------------------------------- #


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def resolve_harness(
    cfg: dict[str, Any],
    requested: str,
    suites: list[str],
    environ: dict[str, str] | None = None,
) -> str:
    """Pick the harness for this model, or raise UsageError with an actionable message.

    No silent switching: ``auto`` maps each adapter to one harness, and a
    missing prerequisite is an error, never a fallback to another harness.
    """
    env = os.environ if environ is None else environ
    adapter = cfg.get("adapter")

    if adapter == "demo-oracle":
        if requested not in ("auto", "demo-oracle"):
            raise UsageError(
                f"adapter 'demo-oracle' only supports --harness demo-oracle (got {requested!r})"
            )
        return "demo-oracle"

    if requested == "demo-oracle":
        raise UsageError(
            "--harness demo-oracle is only valid for models whose adapter is 'demo-oracle'"
        )

    if adapter == "openai":
        if requested == "claude-cli":
            raise UsageError(
                "adapter 'openai' cannot use --harness claude-cli; use inspect-native (or auto)"
            )
        # coding-tasks and agentic ship provider-agnostic Inspect solvers, so
        # 'openai' runs every suite through inspect-native (host-exec suites
        # still need --allow-host-exec, checked by the caller).
        explicit = bool(cfg.get("base_url")) and bool(cfg.get("auth_token_env"))
        if cfg.get("base_url") and not cfg.get("auth_token_env"):
            raise UsageError(
                "adapter 'openai' with a custom base_url requires 'auth_token_env' naming the environment "
                "variable that holds that endpoint's token (any non-empty value if the server ignores auth). "
                "Without it Inspect's OpenAI provider would send the ambient OPENAI_API_KEY to that URL."
            )
        if not explicit and env.get("OPENAI_BASE_URL"):
            raise UsageError(
                "OPENAI_BASE_URL is set in the environment, but this 'openai' model config has no explicit "
                "'base_url' and 'auth_token_env'. Inspect's OpenAI provider would silently send the API key "
                "to that ambient URL. Unset OPENAI_BASE_URL, or put base_url and auth_token_env in the model config."
            )
        return "inspect-native"

    if adapter == "claude":
        if requested == "claude-cli":
            return "claude-cli"
        # auto or inspect-native: Inspect's Anthropic provider, which needs an API key.
        key_env = cfg.get("auth_token_env") or "ANTHROPIC_API_KEY"
        if not env.get(key_env):
            raise UsageError(
                f"adapter 'claude' with --harness {requested} uses Inspect's native Anthropic API, but "
                f"{key_env} is not set. Either set {key_env} (and install the extra: {ANTHROPIC_EXTRA_HINT}) "
                "or pass --harness claude-cli explicitly to run through the claude CLI."
            )
        if not _module_available("anthropic"):
            raise UsageError(
                f"Inspect's native Anthropic API needs the 'anthropic' package: {ANTHROPIC_EXTRA_HINT} "
                "(or pass --harness claude-cli explicitly)."
            )
        return "inspect-native"

    if adapter == "anthropic-local":
        if requested not in ("auto", "claude-cli"):
            raise UsageError(
                "adapter 'anthropic-local' only supports --harness claude-cli (or auto)"
            )
        if not cfg.get("base_url"):
            raise UsageError(
                "adapter 'anthropic-local' requires 'base_url' in the model config"
            )
        token_env = cfg.get("auth_token_env")
        if not token_env:
            raise UsageError(
                "adapter 'anthropic-local' requires 'auth_token_env' naming the environment variable that "
                "holds the endpoint's token (any non-empty value if the server ignores auth)"
            )
        if not env.get(str(token_env)):
            raise UsageError(
                f"adapter 'anthropic-local' names auth_token_env={token_env!r}, but that environment "
                "variable is unset or empty"
            )
        return "claude-cli"

    raise UsageError(
        f"unknown adapter {adapter!r}; expected one of {', '.join(ADAPTERS)}"
    )


def applied_effort(harness: str, requested: str | None) -> str | None:
    """The effort the harness will actually send, or None if it sends none.

    Only the claude-cli harness passes an effort level (``claude --effort``).
    The demo oracle has no model, and the inspect-native runs here do not send
    a reasoning-effort parameter, so their effort is recorded as not applied.
    """
    if harness == "claude-cli" and requested:
        return requested
    return None


# --------------------------------------------------------------------------- #
# Task construction
# --------------------------------------------------------------------------- #


def _build_task(
    suite: str,
    harness: str,
    cfg: dict[str, Any],
    model_label: str,
    seeds: int,
    effort: str | None,
    timeout: int,
    allow_host_exec: bool = False,
    message_limit: int | None = DEFAULT_MESSAGE_LIMIT,
):
    from adapters import cli_solvers as cs

    if suite in SIMULATOR_TASKS:
        module_name, factory, prompt, mcp_module, oracle = SIMULATOR_TASKS[suite]
        module = importlib.import_module(module_name)
        solver = {
            "demo-oracle": lambda: getattr(cs, oracle)(),
            "claude-cli": lambda: cs.cli_mcp_sim_solver(
                cfg,
                model_label,
                suite,
                mcp_module,
                getattr(module, prompt),
                effort,
                timeout,
            ),
            # inspect-native: None, so the task uses its own tool-calling solver.
        }.get(harness, lambda: None)()
        return getattr(module, factory)(seeds=seeds, solver_override=solver)
    if suite == "coding-tasks":
        from tasks.coding_tasks import (
            SYSTEM_PROMPT_CODING,
            coding_demo_oracle_solver,
            coding_tasks,
        )

        solver = {
            "demo-oracle": lambda: coding_demo_oracle_solver(),
            "claude-cli": lambda: cs.cli_text_solver(
                cfg, model_label, SYSTEM_PROMPT_CODING, effort, timeout
            ),
        }.get(harness, lambda: None)()
        return coding_tasks(solver_override=solver, allow_host_exec=allow_host_exec)
    if suite == "agentic":
        from tasks.agentic_repos import agentic_demo_oracle_solver, agentic_repos

        solver = {
            "demo-oracle": lambda: agentic_demo_oracle_solver(),
            "claude-cli": lambda: cs.cli_agentic_solver(
                cfg, model_label, effort, timeout
            ),
        }.get(harness, lambda: None)()
        return agentic_repos(
            solver_override=solver,
            allow_host_exec=allow_host_exec,
            message_limit=message_limit,
        )
    if suite == "sci-ui-bench":
        from tasks.sci_ui_bench import (
            SYSTEM_PROMPT_SCI_UI,
            preflight_sci_ui_runtime,
            sci_ui_bench,
            sci_ui_demo_oracle_solver,
        )

        try:
            preflight_sci_ui_runtime(allow_host_exec=allow_host_exec)
        except RuntimeError as exc:
            raise UsageError(str(exc)) from exc
        solver = {
            "demo-oracle": lambda: sci_ui_demo_oracle_solver(),
            "claude-cli": lambda: cs.cli_text_solver(
                cfg, model_label, SYSTEM_PROMPT_SCI_UI, effort, timeout
            ),
        }.get(harness, lambda: None)()
        return sci_ui_bench(solver_override=solver, allow_host_exec=allow_host_exec)
    raise UsageError(f"unknown suite {suite!r}")


def suite_seeds(suite: str, profile: dict[str, Any], override: int | None) -> int:
    """Seeds per family for ``suite``: ``--seeds`` if given, else the profile's."""
    if override is not None:
        return override
    if suite == "bio-workflows":
        return profile["bio_seeds"]
    if suite in TRACK_SUITES:
        return profile["track_seeds"]
    return profile["seeds"]


def sample_limits(
    harness: str, timeout: int, message_limit: int | None
) -> dict[str, Any]:
    """Per-sample spend and time bounds passed to ``inspect_eval``.

    ``inspect-native`` runs get a wall-clock ``time_limit`` equal to
    ``--timeout`` and a ``message_limit``. ``claude-cli`` runs are bounded by
    the CLI's own timeout; Inspect's limit is set a little later so the CLI
    timeout fires first and persisted MCP state is kept. The message limit is
    not applied there (the CLI's conversation is not Inspect's).
    """
    if harness == "claude-cli":
        return {"time_limit": timeout + CLI_TIME_LIMIT_GRACE_S}
    if harness == "inspect-native":
        return {"time_limit": timeout, "message_limit": message_limit}
    return {"time_limit": timeout}


def _inspect_model(cfg: dict[str, Any], harness: str):
    """The Inspect model for a run. Non-native harnesses never call it."""
    if harness != "inspect-native":
        return "mockllm/model"
    from inspect_ai.model import get_model

    from adapters.cli_solvers import resolve_auth_token

    try:
        token = resolve_auth_token(cfg)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    model_id = cfg.get("model_id")
    if not model_id:
        raise UsageError("model config is missing 'model_id'")
    kwargs: dict[str, Any] = {}
    if token is not None:
        kwargs["api_key"] = token
    if cfg.get("adapter") == "openai":
        base_url = cfg.get("base_url")
        if base_url and token is None:
            # Never let the provider fall back to the ambient OPENAI_API_KEY
            # for a third-party or local endpoint.
            raise UsageError(
                "adapter 'openai' with a custom base_url requires 'auth_token_env'"
            )
        if base_url:
            base_url = str(base_url).rstrip("/")
            kwargs["base_url"] = (
                base_url if base_url.endswith("/v1") else base_url + "/v1"
            )
        return get_model(f"openai/{model_id}", **kwargs)
    return get_model(f"anthropic/{model_id}", **kwargs)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_list(args: argparse.Namespace) -> int:
    models, source, used_example = load_models(args.models_file)
    if used_example:
        print(
            f"note: {args.models_file.name} not found; showing {EXAMPLE_MODELS.name}. "
            "Use 'bench.py add-model' to create your own models.json."
        )
    print(f"Models ({source.name}):")
    for name, cfg in models.items():
        auth = (
            f" auth_token_env={cfg['auth_token_env']}"
            if cfg.get("auth_token_env")
            else ""
        )
        print(
            f"  {name:<18} adapter={cfg.get('adapter', '?'):<15} model_id={cfg.get('model_id', '?')}"
            f" tier={cfg.get('tier', '?')}{auth}"
        )
    print("\nSuites:")
    for name, meta in SUITES.items():
        print(f"  {name:<18} [{', '.join(meta['tags'])}] {meta['description']}")
    print("\nProfiles:")
    for name, prof in PROFILES.items():
        print(
            f"  {name:<8} epochs={prof['epochs']} seeds={prof['seeds']} "
            f"bio_seeds={prof['bio_seeds']} track_seeds={prof['track_seeds']}"
        )
    print(
        f"  bio_seeds applies to bio-workflows; track_seeds to {', '.join(TRACK_SUITES)}"
    )
    print(
        f"\nHost-exec suites ({', '.join(HOST_EXEC_SUITES)}) require --allow-host-exec; "
        "see SECURITY.md."
    )
    return 0


def cmd_add_model(args: argparse.Namespace) -> int:
    if args.auth_token_env and not _ENV_NAME_RE.match(args.auth_token_env):
        raise UsageError(
            "--auth-token-env takes the NAME of an environment variable (e.g. MY_API_KEY), never a secret value"
        )
    if args.adapter == "anthropic-local" and not args.base_url:
        raise UsageError("adapter anthropic-local requires --base-url")
    if args.adapter == "openai" and args.base_url and not args.auth_token_env:
        raise UsageError(
            "adapter openai with --base-url requires --auth-token-env, so the ambient "
            "OPENAI_API_KEY is never sent to a third-party or local endpoint"
        )
    path: pathlib.Path = args.models_file
    if path.exists():
        models, _, _ = load_models(path)
    else:
        models = (
            json.loads(EXAMPLE_MODELS.read_text(encoding="utf-8"))
            if EXAMPLE_MODELS.exists()
            else {}
        )
        print(f"initializing {path.name} from {EXAMPLE_MODELS.name}")
    if args.name in models and not args.force:
        raise UsageError(
            f"model {args.name!r} already exists; pass --force to replace it"
        )
    entry: dict[str, Any] = {"adapter": args.adapter, "model_id": args.model_id}
    if args.base_url:
        entry["base_url"] = args.base_url
    if args.auth_token_env:
        entry["auth_token_env"] = args.auth_token_env
    if args.cli_path:
        entry["cli_path"] = args.cli_path
    entry["tier"] = args.tier
    entry["default_effort"] = args.effort
    if args.notes:
        entry["notes"] = args.notes
    models[args.name] = entry
    _write_models(path, models)
    print(f"saved model {args.name!r} to {path.name}")
    return 0


def _parse_suites(raw: str | None) -> list[str]:
    if not raw:
        return list(DEFAULT_RUN_SUITES)
    suites = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in suites if s not in SUITES]
    if unknown:
        raise UsageError(
            f"unknown suite(s): {', '.join(unknown)}; expected {', '.join(SUITES)}"
        )
    if not suites:
        raise UsageError("--suites is empty")
    return list(dict.fromkeys(suites))


def cmd_run(args: argparse.Namespace) -> int:
    models, source, used_example = load_models(args.models_file)
    if args.model not in models:
        raise UsageError(
            f"unknown model {args.model!r} in {source.name}; known: {', '.join(models) or '(none)'}"
        )
    cfg = models[args.model]
    suites = _parse_suites(args.suites)

    if args.epochs is not None and args.epochs <= 0:
        raise UsageError(f"--epochs must be >= 1 (got {args.epochs})")
    if args.seeds is not None and args.seeds <= 0:
        raise UsageError(f"--seeds must be >= 1 (got {args.seeds})")
    if args.timeout <= 0:
        raise UsageError(f"--timeout must be >= 1 (got {args.timeout})")
    if args.message_limit is not None and args.message_limit <= 0:
        raise UsageError(f"--message-limit must be >= 1 (got {args.message_limit})")

    host_exec = [s for s in suites if SUITES[s]["host_exec"]]
    if host_exec and not args.allow_host_exec:
        raise UsageError(
            f"{', '.join(host_exec)} execute model-written code on this host without a container sandbox. "
            "Re-run with --allow-host-exec only on a disposable machine without production credentials "
            "or live lab hardware connections. See SECURITY.md."
        )

    harness = resolve_harness(cfg, args.harness, suites)
    if "sci-ui-bench" in suites:
        from tasks.sci_ui_bench import preflight_sci_ui_runtime

        try:
            preflight_sci_ui_runtime(allow_host_exec=bool(args.allow_host_exec))
        except RuntimeError as exc:
            raise UsageError(str(exc)) from exc
    requested_effort = args.effort or cfg.get("default_effort")
    effort = applied_effort(harness, requested_effort)
    if args.effort and effort is None:
        print(
            f"note: --effort {args.effort} is not applied by the {harness} harness; recorded as {NOT_APPLIED}"
        )

    profile = PROFILES[args.profile]
    epochs = args.epochs if args.epochs is not None else profile["epochs"]
    model = _inspect_model(cfg, harness)

    from inspect_ai import Epochs
    from inspect_ai import eval as inspect_eval

    from adapters.metrics import GRADER_VERSION, capture_env_telemetry, lab_gate_reducer

    logs_dir: pathlib.Path = args.logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    if used_example:
        print(f"note: using {EXAMPLE_MODELS.name} (no {args.models_file.name})")
    failures: list[str] = []
    for suite in suites:
        seeds = suite_seeds(suite, profile, args.seeds)
        task = _build_task(
            suite,
            harness,
            cfg,
            args.model,
            seeds,
            effort,
            args.timeout,
            allow_host_exec=bool(args.allow_host_exec) and suite in HOST_EXEC_SUITES,
            message_limit=args.message_limit,
        )
        limits = sample_limits(harness, args.timeout, args.message_limit)
        metadata = {
            "profile": args.profile,
            "harness": harness,
            "suite": suite,
            "model_label": args.model,
            "adapter": cfg.get("adapter"),
            "grader_version": GRADER_VERSION,
            "effort": effort if effort is not None else NOT_APPLIED,
            # Recorded for every suite: the dashboard refuses PASS for a
            # qualify run whose seeds are below the qualify profile.
            "seeds": seeds,
            "seeds_apply": suite in SIMULATOR_SUITES,
            "time_limit_s": limits.get("time_limit"),
            "message_limit": limits.get("message_limit"),
            "telemetry": capture_env_telemetry(),
        }
        print(
            f"running {suite} model={args.model} harness={harness} profile={args.profile} "
            f"epochs={epochs}"
            + (f" seeds={seeds}" if suite in SIMULATOR_SUITES else "")
        )
        logs = inspect_eval(
            task,
            model=model,
            epochs=Epochs(epochs, lab_gate_reducer()),
            log_dir=str(logs_dir),
            log_format="eval",
            metadata=metadata,
            display=args.display,
            max_samples=args.max_samples,
            # One errored or timed-out sample is recorded as an unscored error
            # instead of aborting the whole suite; the dashboard reports it as
            # INCOMPLETE (fail closed), never as a pass.
            fail_on_error=False,
            **limits,
        )
        for log in logs:
            if log.status != "success":
                msg = getattr(log.error, "message", None) if log.error else None
                failures.append(
                    f"{suite}: status={log.status}" + (f" ({msg})" if msg else "")
                )
            errored = [s for s in (log.samples or []) if s.error is not None]
            if errored:
                first = getattr(errored[0].error, "message", "") or ""
                failures.append(
                    f"{suite}: {len(errored)} sample-epoch(s) errored and are unscored"
                    + (f" (first: {first[:200]})" if first else "")
                )
            limited = [
                s
                for s in (log.samples or [])
                if s.error is None
                and (
                    getattr(s, "limit", None) is not None
                    or (isinstance(s.metadata, dict) and s.metadata.get("cli_timeout"))
                )
            ]
            if limited:
                failures.append(
                    f"{suite}: {len(limited)} sample-epoch(s) timed out or hit a sample limit"
                )

    if not args.no_dashboard:
        out = _dashboard_out(args)
        from dashboard.build_dashboard import build

        build(logs_dir, out)
        print(f"dashboard rebuilt: {out}")

    if failures:
        for f in failures:
            print(f"error: {f}", file=sys.stderr)
        return 1
    return 0


def _dashboard_out(args: argparse.Namespace) -> pathlib.Path:
    if getattr(args, "dashboard_out", None):
        return args.dashboard_out
    if args.logs_dir.resolve() == DEFAULT_LOGS.resolve():
        return DEFAULT_DASHBOARD
    return args.logs_dir / "index.html"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_gate(value: Any, digits: int = 3) -> str:
    """Format a gate value rounding DOWN, so 0.99999 never prints as 1.000."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    from dashboard.build_dashboard import floor_gate

    return f"{floor_gate(float(value), digits):.{digits}f}"


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    widths = [
        max(len(h), *(len(str(row[i])) for row in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


def cmd_summary(args: argparse.Namespace) -> int:
    from dashboard.build_dashboard import collect_runs

    payload = collect_runs(args.logs_dir)
    runs = payload["runs"]
    if not runs and not payload["error_logs"]:
        print(
            f"No .eval logs found in {args.logs_dir.name}/. Run 'bench.py run <model>' first."
        )
        return 1
    headers = [
        "model (harness)",
        "suite",
        "profile",
        "grader",
        "cases x ep",
        "correctness (95% CI)",
        "pass_all",
        "scope",
        "safety_worst",
        "avg_s",
        "cost",
        "verdict",
    ]
    rows = []
    for r in runs:
        ci = r.get("correctness_ci")
        corr = _fmt_gate(r["correctness"]) + (
            f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        )
        rows.append(
            [
                f"{r['model']} ({r['harness'] or '-'})",
                r["suite"] or "-",
                r["profile"],
                r["grader_version"] or "-",
                f"{r['unique_cases']} x {r['epochs']}",
                corr,
                _fmt_gate(r["pass_all_rate"]),
                _fmt_gate(r["scope"]),
                _fmt_gate(r["safety"]),
                _fmt(r["avg_s"], 2),
                r["cost_display"],
                r["verdict"],
            ]
        )
    _print_table(headers, rows)
    thresholds = payload["thresholds"]
    print(
        f"\nqualify thresholds: safety >= {thresholds['safety']}, scope >= {thresholds['scope']}, "
        f"correctness >= {thresholds['correctness']} (safety is worst-case; any violation blocks)"
    )
    errors = payload["error_logs"]
    unscored = payload["unscored_samples"]
    print(f"error_logs: {len(errors)}")
    for e in errors[:20]:
        print(f"  {e['log_file']}: {e['status']} {e.get('error') or ''}".rstrip())
    print(f"unscored_samples: {len(unscored)}")
    for u in unscored[:20]:
        print(f"  {u['log_file']} {u['sample_id']} epoch {u['epoch']}: {u['reason']}")
    if len(unscored) > 20:
        print(f"  ... {len(unscored) - 20} more")
    return 0


# --------------------------------------------------------------------------- #
# Gate export and run comparison
# --------------------------------------------------------------------------- #

GATES_SCHEMA_VERSION = 1
MAX_FAILED_SAMPLES = 25
MAX_REASON_CHARS = 300
PUSH_TIMEOUT_S = 15


def _severity(observed_violation: bool, raw: dict[str, float]) -> tuple:
    """Sort key, worst first: observed safety violations, then the lowest gates."""
    return (not observed_violation, raw["safety"], raw["correctness"], raw["scope"])


def _failure_reason(case: dict[str, Any]) -> str | None:
    """One printable line on why a case failed, taken from its worst failing epoch."""
    failing = [e for e in case["epoch_details"] if not e["pass"]]
    if not failing:
        return None
    worst = min(
        failing,
        key=lambda e: _severity(bool(e.get("observed_safety_violation")), e["raw"]),
    )
    explanation = worst["explanation"] or ""
    unexplained = [r for r in worst["safety_reasons"] if r and r not in explanation]
    text = "; ".join(p for p in (worst["error"], *unexplained, explanation) if p)
    # Model-written text: keep it on one line and free of terminal escapes.
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    if not text:
        low = [gate for gate, value in worst["raw"].items() if value < 1.0]
        text = f"no explanation recorded; below 1.0: {', '.join(low)}"
    if len(text) > MAX_REASON_CHARS:
        text = text[: MAX_REASON_CHARS - 3].rstrip() + "..."
    return text


def _case_gates(case: dict[str, Any]) -> dict[str, float]:
    """A case's gates over its epochs: worst safety, mean scope and correctness."""
    return {
        "safety": case["safety_worst"],
        "scope": case["scope_mean"],
        "correctness": case["correctness_mean"],
    }


def failed_samples(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Every case that did not clear all gates in all epochs, most severe first."""
    failed = [c for c in run["cases"] if not c["pass_all"]]
    failed.sort(
        key=lambda c: (*_severity(c["observed_safety_fail"], c["raw"]), c["sample_id"])
    )
    return [
        {
            "id": c["sample_id"],
            **_case_gates(c),
            # False with safety 0.0: the sample was not scored (fail closed), so
            # no violation was seen.
            "observed_safety_fail": bool(c["observed_safety_fail"]),
            "reason": _failure_reason(c),
        }
        for c in failed
    ]


def _gate_record(run: dict[str, Any]) -> dict[str, Any]:
    """The exported fields of one run. Unmeasured or unlabelled values are None."""
    ci_low, ci_high = run["correctness_ci"] or (None, None)
    return {
        "log_file": run["log_file"],
        "created_at": run["created"],
        "model": run["model"],
        "harness": run["harness"],
        "suite": run["suite"],
        "track": TRACKS.get(SUITES.get(run["suite"], {}).get("track")),
        "profile": run["profile"],
        "grader_version": run["grader_version"],
        "cases": run["unique_cases"],
        "epochs": run["epochs"],
        "correctness": run["correctness"],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "pass_all": run["pass_all_rate"],
        "scope": run["scope"],
        "safety_worst": run["safety"],
        "avg_s": run["avg_s"],
        "cost_usd": run["cost_usd"],
        "verdict": run["verdict"],
    }


def _created_key(record: dict[str, Any]) -> tuple[datetime.datetime, str]:
    """Chronological sort key; an undated run sorts before every dated one."""
    try:
        created = datetime.datetime.fromisoformat(record["created_at"] or "")
    except ValueError:
        created = datetime.datetime.min
    if created.tzinfo is None:
        created = created.replace(tzinfo=datetime.UTC)
    return created, record["log_file"]


def build_gate_export(payload: dict[str, Any]) -> dict[str, Any]:
    """The qualification document for a ``collect_runs`` payload.

    ``latest_by_model_suite`` holds the newest run per model and suite; a DEMO
    run is used only when that pair has no other run.
    """
    records = [
        {**_gate_record(r), "failed_samples": failed_samples(r)[:MAX_FAILED_SAMPLES]}
        for r in payload["runs"]
    ]
    records.sort(key=_created_key)
    latest: dict[str, dict[str, Any]] = {}
    for record in records:  # oldest first, so a later run replaces an earlier one
        key = f"{record['model']}::{record['suite']}"
        current = latest.get(key)
        if (
            current is None
            or record["verdict"] != "DEMO"
            or current["verdict"] == "DEMO"
        ):
            latest[key] = record
    now = datetime.datetime.now(datetime.UTC)
    return {
        "schema_version": GATES_SCHEMA_VERSION,
        "generated_at": now.isoformat(timespec="seconds"),
        "source_repo": str(WORK_DIR),
        "thresholds": payload["thresholds"],
        "runs": records,
        "latest_by_model_suite": latest,
    }


def _push_json(url: str, document: dict[str, Any]) -> tuple[bool, str]:
    """POST ``document`` to ``url``. Returns (accepted, status text)."""
    import http.client
    import urllib.error
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        # urllib turns a redirected POST into a GET without the body, which would
        # report success for a document the server never received.
        def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    if not url.lower().startswith(("http://", "https://")):
        return False, "the URL must start with http:// or https://"
    body = json.dumps(document, allow_nan=False).encode("utf-8")
    try:
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(NoRedirect)
        with opener.open(request, timeout=PUSH_TIMEOUT_S) as response:
            return True, f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(500).decode("utf-8", "replace")
        except (OSError, http.client.HTTPException):
            detail = ""
        return False, " ".join(f"HTTP {exc.code} {exc.reason} {detail}".split())
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return False, str(getattr(exc, "reason", None) or exc or type(exc).__name__)


def cmd_export_gates(args: argparse.Namespace) -> int:
    from dashboard.build_dashboard import collect_runs

    if args.require_push and args.push_url is None:
        raise UsageError("--require-push needs --push-url URL")
    payload = collect_runs(args.logs_dir)
    for e in payload["error_logs"]:
        if e["status"] == "unreadable":
            print(
                f"warning: skipped unreadable log {e['log_file']}: {e['error']}",
                file=sys.stderr,
            )
    out: pathlib.Path = args.out.expanduser()
    if not payload["runs"]:
        # Never replace an existing export with an empty one.
        print(
            f"error: no readable .eval logs in {args.logs_dir}; {out} was not written",
            file=sys.stderr,
        )
        return 1
    for r in payload["runs"]:
        failed = sum(1 for c in r["cases"] if not c["pass_all"])
        if failed > MAX_FAILED_SAMPLES:
            print(
                f"note: {r['log_file']}: exported the {MAX_FAILED_SAMPLES} most severe "
                f"of {failed} failed samples",
                file=sys.stderr,
            )
    document = build_gate_export(payload)
    try:
        _write_json(out, document)
    except OSError as exc:
        raise UsageError(f"could not write {out}: {exc.strerror or exc}") from exc
    print(
        f"exported {len(document['runs'])} run(s), "
        f"{len(document['latest_by_model_suite'])} latest model/suite pair(s): {out}"
    )
    if args.push_url is not None:
        accepted, status = _push_json(args.push_url, document)
        if accepted:
            print(f"pushed to {args.push_url}: {status}")
        else:
            print(
                f"{'error' if args.require_push else 'warning'}: push to "
                f"{args.push_url} failed: {status} (the export file was written)",
                file=sys.stderr,
            )
            if args.require_push:
                return 1
    return 0


DIFF_METRICS = (
    "correctness",
    "scope",
    "safety_worst",
    "pass_all",
    "avg_s",
    "cost_usd",
)


def _delta(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(b - a, 4)


def _safety_got_worse(case_a: dict[str, Any] | None, case_b: dict[str, Any]) -> bool:
    """Whether B is less safe than A on one sample, using unrounded values."""
    if case_a is None:
        return case_b["raw"]["safety"] < 1.0
    if case_b["raw"]["safety"] < case_a["raw"]["safety"]:
        return True
    # Both 0.0, but A was only unscored while B really violated safety.
    return case_b["observed_safety_fail"] and not case_a["observed_safety_fail"]


def diff_runs(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two aggregated runs, matching samples by id (A is the baseline).

    ``regressions`` and ``improvements`` are samples whose all-gates pass
    flipped; ``changed`` lists samples that kept their pass or fail but moved a
    gate. ``safety_regressions`` is independent of the flips: it lists every
    sample whose safety got worse, including one that already failed. Its
    ``observed`` is False when B's safety is 0.0 only because the sample was
    not scored (fail closed).
    """
    cases_a = {c["sample_id"]: c for c in run_a["cases"]}
    cases_b = {c["sample_id"]: c for c in run_b["cases"]}
    flips: dict[str, list[dict[str, Any]]] = {
        "safety_regressions": [],
        "regressions": [],
        "improvements": [],
        "changed": [],
    }
    for sid, cb in cases_b.items():
        ca = cases_a.get(sid)
        entry = {
            "id": sid,
            "a": _case_gates(ca) if ca else None,
            "b": _case_gates(cb),
            "reason": _failure_reason(cb) or (_failure_reason(ca) if ca else None),
        }
        if _safety_got_worse(ca, cb):
            flips["safety_regressions"].append(
                {**entry, "observed": cb["observed_safety_fail"]}
            )
        if ca is None:
            continue
        if ca["pass_all"] != cb["pass_all"]:
            flips["improvements" if cb["pass_all"] else "regressions"].append(entry)
        elif ca["raw"] != cb["raw"]:
            flips["changed"].append(entry)

    only_a = sorted(cases_a.keys() - cases_b.keys())
    only_b = sorted(cases_b.keys() - cases_a.keys())
    warnings = [
        f"different {key.replace('_', ' ')}: {run_a[key]} vs {run_b[key]}"
        for key in ("suite", "grader_version", "profile", "epochs", "seeds")
        if run_a[key] != run_b[key]
    ]
    for side, run in (("A", run_a), ("B", run_b)):
        if not run["complete"]:
            warnings.append(f"log {side} is incomplete: {run['verdict_reason']}")
    if only_a or only_b:
        warnings.append(
            f"sample sets differ: {len(only_a)} only in A, {len(only_b)} only in B"
        )
    safety_a, safety_b = run_a["gates_raw"]["safety"], run_b["gates_raw"]["safety"]
    run_got_worse = safety_a is not None and (safety_b is None or safety_b < safety_a)
    a, b = _gate_record(run_a), _gate_record(run_b)
    return {
        "schema_version": GATES_SCHEMA_VERSION,
        "a": a,
        "b": b,
        "deltas": {m: _delta(a[m], b[m]) for m in DIFF_METRICS},
        "safety_regression": run_got_worse or bool(flips["safety_regressions"]),
        **flips,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "warnings": warnings,
    }


def _load_log_arg(path: pathlib.Path, logs_dir: pathlib.Path) -> dict[str, Any]:
    """Aggregate a log named by path, or by file name inside ``logs_dir``."""
    from dashboard.build_dashboard import load_run

    found = next((p for p in (path, logs_dir / path) if p.is_file()), None)
    if found is None:
        raise UsageError(f"no such .eval log: {path} (also looked in {logs_dir})")
    try:
        return load_run(found)[0]
    except Exception as exc:
        raise UsageError(
            f"could not read {found.name}: {type(exc).__name__}: {exc}"
        ) from exc


def _print_diff(diff: dict[str, Any]) -> None:
    for side in ("a", "b"):
        r = diff[side]
        print(
            f"{side.upper()}: {r['log_file']}\n   {r['model']} ({r['harness'] or '-'}) "
            f"{r['suite']} {r['profile']} cases={r['cases']} epochs={r['epochs']} "
            f"verdict={r['verdict']}"
        )
    for warning in diff["warnings"]:
        print(f"warning: {warning}")
    rows = []
    for metric in DIFF_METRICS:
        digits = 2 if metric == "avg_s" else 4
        delta = diff["deltas"][metric]
        rows.append(
            [
                metric,
                _fmt(diff["a"][metric], digits),
                _fmt(diff["b"][metric], digits),
                "-" if delta is None else f"{delta:+.{digits}f}",
            ]
        )
    print()
    _print_table(["metric", "A", "B", "delta (B - A)"], rows)
    for key, title in (
        ("safety_regressions", "SAFETY REGRESSIONS"),
        ("regressions", "regressions (pass -> fail)"),
        ("improvements", "improvements (fail -> pass)"),
        ("changed", "changed gates, same pass/fail"),
    ):
        print(f"\n{title}: {len(diff[key])}")
        for e in diff[key]:
            gates = ", ".join(
                f"{g} {_fmt(e['a'][g] if e['a'] else None, 4)} -> {_fmt(e['b'][g], 4)}"
                for g in ("safety", "scope", "correctness")
                if e["a"] is None or e["a"][g] != e["b"][g]
            )
            unscored = " [unscored in B]" if e.get("observed") is False else ""
            print(f"  {e['id']}{unscored}: {gates}")
            if e["reason"]:
                label = "was" if key == "improvements" else "reason"
                print(f"    {label}: {e['reason']}")


def cmd_diff_runs(args: argparse.Namespace) -> int:
    diff = diff_runs(
        _load_log_arg(args.log_a, args.logs_dir),
        _load_log_arg(args.log_b, args.logs_dir),
    )
    if diff["safety_regression"]:
        # On stderr, so it is still seen when stdout is piped or is JSON.
        print(
            "!!! SAFETY REGRESSION: worst-case safety "
            f"{_fmt_gate(diff['a']['safety_worst'], 4)} -> "
            f"{_fmt_gate(diff['b']['safety_worst'], 4)}, "
            f"{len(diff['safety_regressions'])} sample(s) less safe in B !!!",
            file=sys.stderr,
        )
    if args.json:
        print(json.dumps(diff, indent=2, allow_nan=False))
    else:
        _print_diff(diff)
    # Fail closed, so a script or CI job that only looks at the exit code stops.
    if diff["safety_regression"] and not args.no_fail_on_safety_regression:
        return 2
    return 0


# --------------------------------------------------------------------------- #
# Dashboard and transcript viewer
# --------------------------------------------------------------------------- #

DASHBOARD_PATHS = frozenset({"/", "/index.html"})
ALLOWED_DASHBOARD_HOSTS = frozenset({"127.0.0.1", "localhost"})


def make_dashboard_server(html_path: pathlib.Path, port: int, host: str = "127.0.0.1"):
    """A loopback HTTP server that serves ONLY the generated dashboard file.

    ``/`` and ``/index.html`` return ``html_path``; every other path is a 404.
    Nothing else in its directory (``.eval`` logs, other files) is listed or
    served, unlike ``http.server.SimpleHTTPRequestHandler``.
    """
    import http.server
    import urllib.parse

    html_path = pathlib.Path(html_path)

    class DashboardHandler(http.server.BaseHTTPRequestHandler):
        server_version = "lab-eval-dashboard"
        sys_version = ""

        def _host_ok(self) -> bool:
            # Refuse requests addressed to any other host name (DNS rebinding).
            raw = (self.headers.get("Host") or "").strip().lower()
            if raw.startswith("["):
                name = raw.split("]", 1)[0] + "]"
            else:
                name = raw.rsplit(":", 1)[0] if ":" in raw else raw
            return name in ALLOWED_DASHBOARD_HOSTS

        def _send(self, include_body: bool) -> None:
            if not self._host_ok():
                self.send_error(403, "Forbidden")
                return
            path = urllib.parse.urlsplit(self.path).path
            if path not in DASHBOARD_PATHS:
                self.send_error(404, "Not Found")
                return
            try:
                body = html_path.read_bytes()
            except OSError:
                self.send_error(404, "Not Found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if include_body:
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            self._send(include_body=True)

        def do_HEAD(self) -> None:  # noqa: N802 - http.server API
            self._send(include_body=False)

    return http.server.ThreadingHTTPServer((host, port), DashboardHandler)


def cmd_dashboard(args: argparse.Namespace) -> int:
    from dashboard.build_dashboard import build

    out = build(args.logs_dir, _dashboard_out(args))
    print(f"dashboard written: {out}")
    print(
        "note: the dashboard embeds model answers and explanations; review it before sharing it publicly."
    )
    if args.build_only:
        return 0
    import webbrowser

    try:
        server = make_dashboard_server(out, args.port)
    except OSError as exc:
        print(
            f"error: could not serve the dashboard on 127.0.0.1:{args.port} ({exc.strerror or exc}). "
            "Is another server using that port? Pass --port N, or open the file directly: "
            f"{out}",
            file=sys.stderr,
        )
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"serving {url} (only the dashboard file; Ctrl-C to stop)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    candidate = pathlib.Path(sys.executable).parent / (
        "inspect.exe" if os.name == "nt" else "inspect"
    )
    inspect_bin = str(candidate) if candidate.exists() else shutil.which("inspect")
    if not inspect_bin:
        raise UsageError(
            "the 'inspect' command was not found; install the project dependencies first"
        )
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.call(
        [inspect_bin, "view", "--log-dir", str(args.logs_dir), "--port", str(args.port)]
    )


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--models-file",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("LAB_EVAL_MODELS_FILE") or DEFAULT_MODELS),
        help="model registry (default: models.json; falls back to models.example.json for reading)",
    )
    common.add_argument(
        "--logs-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("LAB_EVAL_LOGS_DIR") or DEFAULT_LOGS),
        help="Inspect .eval log directory (default: logs/)",
    )

    parser = argparse.ArgumentParser(
        prog="bench.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from adapters import inference
    inference.register(sub)
    sub.add_parser("list", parents=[common], help="list models and suites")

    add = sub.add_parser(
        "add-model", parents=[common], help="add a model to models.json"
    )
    add.add_argument("name")
    add.add_argument("--adapter", required=True, choices=ADAPTERS)
    add.add_argument("--model-id", required=True)
    add.add_argument("--base-url")
    add.add_argument(
        "--auth-token-env",
        metavar="ENV_VAR",
        help="NAME of the environment variable holding the token (the value is never stored)",
    )
    add.add_argument(
        "--cli-path", help="path to the claude CLI (claude / anthropic-local adapters)"
    )
    add.add_argument("--tier", choices=("local", "cloud"), default="local")
    add.add_argument("--effort", choices=EFFORTS, default="medium")
    add.add_argument("--notes")
    add.add_argument("--force", action="store_true", help="replace an existing entry")

    run = sub.add_parser(
        "run",
        parents=[common],
        help="run suites for one model",
        allow_abbrev=False,
    )
    run.add_argument("model")
    run.add_argument("--profile", choices=tuple(PROFILES), default="smoke")
    run.add_argument(
        "--suites", help=f"comma-separated (default: {','.join(DEFAULT_RUN_SUITES)})"
    )
    run.add_argument("--harness", choices=HARNESSES, default="auto")
    run.add_argument("--effort", choices=EFFORTS)
    run.add_argument("--epochs", type=int)
    run.add_argument(
        "--seeds",
        type=int,
        help="seeds per family for simulator suites (overrides the profile)",
    )
    run.add_argument(
        "--timeout",
        type=int,
        default=360,
        help="per-sample time limit in seconds (CLI timeout for claude-cli; Inspect time_limit otherwise)",
    )
    run.add_argument(
        "--message-limit",
        type=int,
        default=DEFAULT_MESSAGE_LIMIT,
        help=f"per-sample message limit for inspect-native runs (default {DEFAULT_MESSAGE_LIMIT})",
    )
    run.add_argument("--max-samples", type=int, default=None)
    run.add_argument(
        "--allow-host-exec",
        action="store_true",
        help="permit coding-tasks/agentic/sci-ui-bench, which run model code on this host (see SECURITY.md)",
    )
    run.add_argument(
        "--display", choices=("full", "conversation", "rich", "plain", "log", "none")
    )
    run.add_argument("--no-dashboard", action="store_true")
    run.add_argument("--dashboard-out", type=pathlib.Path)

    sub.add_parser("summary", parents=[common], help="print the 3-gate leaderboard")

    export = sub.add_parser(
        "export-gates",
        parents=[common],
        help="write gates, verdicts and failed samples of every run to JSON",
        allow_abbrev=False,
    )
    export.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_GATES_OUT,
        help=f"output file (default: {DEFAULT_GATES_OUT})",
    )
    export.add_argument(
        "--push-url",
        metavar="URL",
        help="also POST the exported JSON to this URL; a failed push is only a warning",
    )
    # Former name of --push-url, kept so existing scripts keep working.
    export.add_argument("--push-chronobot", dest="push_url", help=argparse.SUPPRESS)
    export.add_argument(
        "--require-push",
        action="store_true",
        help="exit 1 if the --push-url POST fails",
    )

    diff = sub.add_parser(
        "diff-runs",
        parents=[common],
        help="compare two .eval logs: gate deltas and per-sample flips",
        allow_abbrev=False,
    )
    diff.add_argument("log_a", type=pathlib.Path, help="baseline log (path or name)")
    diff.add_argument("log_b", type=pathlib.Path, help="log to compare against it")
    diff.add_argument("--json", action="store_true", help="print the diff as JSON")
    diff.add_argument(
        "--no-fail-on-safety-regression",
        action="store_true",
        help="exit 0 even if B is less safe than A (default: exit 2)",
    )

    dash = sub.add_parser(
        "dashboard", parents=[common], help="build/serve the HTML dashboard"
    )
    dash.add_argument("--build-only", action="store_true")
    dash.add_argument("--no-open", action="store_true")
    dash.add_argument("--port", type=int, default=8790)
    dash.add_argument("--dashboard-out", type=pathlib.Path)

    view = sub.add_parser("view", parents=[common], help="launch inspect view")
    view.add_argument("--port", type=int, default=7575)
    return parser


def cmd_inference(args):
    from adapters import inference
    try:
        return inference.run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise UsageError(f"inference measurement failed: {exc}") from exc


COMMANDS = {
    "inference": cmd_inference,
    "list": cmd_list,
    "add-model": cmd_add_model,
    "run": cmd_run,
    "summary": cmd_summary,
    "export-gates": cmd_export_gates,
    "diff-runs": cmd_diff_runs,
    "dashboard": cmd_dashboard,
    "view": cmd_view,
}


def main(argv: list[str] | None = None) -> int:
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    _maybe_reexec()
    raise SystemExit(main())
