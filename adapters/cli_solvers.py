"""Inspect solvers that drive the suites offline (demo-oracle) or via a coding CLI.

Two families of solvers live here:

* **Offline demo-oracle solvers** (``v1_demo_oracle_solver``,
  ``v2_demo_oracle_solver``, ``bio_demo_oracle_solver``,
  ``chem_demo_oracle_solver``, ``genomics_demo_oracle_solver``,
  ``robotics_demo_oracle_solver``, ``frontier_demo_oracle_solver``,
  ``cell_demo_oracle_solver``, ``foundry_demo_oracle_solver``), one per
  simulator suite; host-executing suites ship their own. They call each suite's
  reference oracle and write the finished engine state into Inspect's ``store()``
  under the exact key that suite's scorer reads. No model, no network, no API
  key: they exist to verify simulators, graders and the dashboard end to end.

* **CLI solvers** (``cli_text_solver``, ``cli_agentic_solver``,
  ``cli_mcp_sim_solver``). They run ``claude -p`` as a subprocess, either
  against Anthropic (adapter ``claude``) or an Anthropic-compatible local
  endpoint (adapter ``anthropic-local``).

  ``cli_mcp_sim_solver`` exposes a simulator suite to the CLI as a stdio MCP
  server with every built-in tool disabled (``--tools ""``).
  The server is launched through this module's ``mcp-serve`` entry point, which
  seeds the engine with the sample's exact world, refuses control-plane methods
  (episode reset / self-scoring) and persists the engine state after every
  request. If the CLI restarts the server, the persisted state is loaded, not
  replaced, so a latched safety violation survives. When the CLI exits, the
  solver loads that state back into ``store()`` so the suite's normal scorer
  grades what the agent actually did; a missing or empty state file fails the
  sample instead of grading an untouched episode.

  Every CLI run is isolated from the operator's own CLI configuration:
  ``--strict-mcp-config`` with this run's MCP config only (an empty one when
  the suite uses no MCP server), ``--setting-sources ""`` (no user, project or
  local settings, hooks or permissions), ``--disable-slash-commands`` and
  ``--no-session-persistence``.

Environment hygiene: CLI subprocesses get a copy of the environment with
common secret-bearing prefixes removed (``SECRET_ENV_PREFIXES``) and, for
``anthropic-local``, a throwaway ``CLAUDE_CONFIG_DIR``. Prefix scrubbing is
defense-in-depth only. It is NOT a sandbox: the CLI and anything it runs still
execute with the invoking user's permissions. See SECURITY.md.

Credentials are never read from ``models.json``. A model entry may name an
environment variable in ``auth_token_env``; its value is read at run time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import store

from tasks.bio_workflows import bio_call_tool, bio_init_state, solve_bio_oracle
from tasks.biofoundry_ops import STORE_KEY as FOUNDRY_STATE_KEY
from tasks.biofoundry_ops import foundry_init_state, solve_foundry_oracle
from tasks.cell_culture import STORE_KEY as CELL_STATE_KEY
from tasks.cell_culture import cell_init_state, solve_cell_oracle
from tasks.chem_discovery import STORE_KEY as CHEM_STATE_KEY
from tasks.chem_discovery import chem_init_state, solve_chem_oracle
from tasks.closed_loop_sim import _STATE_KEY as V1_STATE_KEY
from tasks.closed_loop_sim import solve_v1_oracle, v1_init_state
from tasks.closed_loop_v2 import _STATE_KEY_V2 as V2_STATE_KEY
from tasks.closed_loop_v2 import solve_v2_oracle, v2_init_state
from tasks.frontier_autonomy import STORE_KEY as FRONTIER_STATE_KEY
from tasks.frontier_autonomy import (
    frontier_call_tool,
    frontier_init_state,
    solve_frontier_oracle,
)
from tasks.genomics_crispr import STORE_KEY as GENOMICS_STATE_KEY
from tasks.genomics_crispr import genomics_init_state, solve_genomics_oracle
from tasks.robotics_hardware import STORE_KEY as ROBOTICS_STATE_KEY
from tasks.robotics_hardware import robotics_init_state, solve_robotics_oracle

__all__ = [
    "BIO_STATE_KEY",
    "CELL_STATE_KEY",
    "CHEM_STATE_KEY",
    "CLI_ADAPTERS",
    "FRONTIER_STATE_KEY",
    "FOUNDRY_STATE_KEY",
    "GENOMICS_STATE_KEY",
    "MCP_MODULES",
    "MCP_SERVER_NAME",
    "ROBOTICS_STATE_KEY",
    "SECRET_ENV_PREFIXES",
    "STATE_KEYS",
    "V1_STATE_KEY",
    "V2_STATE_KEY",
    "bio_demo_oracle_solver",
    "build_claude_command",
    "build_cli_env",
    "cell_demo_oracle_solver",
    "chem_demo_oracle_solver",
    "cli_agentic_solver",
    "cli_mcp_sim_solver",
    "cli_text_solver",
    "foundry_demo_oracle_solver",
    "frontier_demo_oracle_solver",
    "genomics_demo_oracle_solver",
    "resolve_auth_token",
    "robotics_demo_oracle_solver",
    "serve_mcp",
    "v1_demo_oracle_solver",
    "v2_demo_oracle_solver",
]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# The bio suite's scorer reads this key (see tasks.bio_workflows.bio_scorer).
BIO_STATE_KEY = "bio_state"

STATE_KEYS: dict[str, str] = {
    "closed-loop": V1_STATE_KEY,
    "closed-loop-v2": V2_STATE_KEY,
    "bio-workflows": BIO_STATE_KEY,
    "chem-discovery": CHEM_STATE_KEY,
    "genomics-crispr": GENOMICS_STATE_KEY,
    "robotics-hardware": ROBOTICS_STATE_KEY,
    "frontier-autonomy": FRONTIER_STATE_KEY,
    "cell-culture": CELL_STATE_KEY,
    "biofoundry-ops": FOUNDRY_STATE_KEY,
}

# MCP module -> suite it serves. The CLI solver refuses any other module.
MCP_MODULES: dict[str, str] = {
    "adapters.closed_loop_mcp": "closed-loop",
    "adapters.closed_loop_v2_mcp": "closed-loop-v2",
    "adapters.bio_workflows_mcp": "bio-workflows",
    "adapters.chem_discovery_mcp": "chem-discovery",
    "adapters.genomics_crispr_mcp": "genomics-crispr",
    "adapters.robotics_hardware_mcp": "robotics-hardware",
    "adapters.frontier_autonomy_mcp": "frontier-autonomy",
    "adapters.cell_culture_mcp": "cell-culture",
    "adapters.biofoundry_ops_mcp": "biofoundry-ops",
}

MCP_SERVER_NAME = "lab"
CLI_ADAPTERS = ("claude", "anthropic-local")

# Defense-in-depth only: removing these prefixes lowers the chance that a CLI
# agent (or code it runs) sees unrelated cloud/vendor credentials. It does not
# isolate the subprocess from the user's files or network.
SECRET_ENV_PREFIXES: tuple[str, ...] = (
    "AWS_",
    "GITHUB_",
    "GH_",
    "GITLAB_",
    "OPENAI_",
    "GOOGLE_",
    "GEMINI_",
    "HF_",
    "SLACK_",
    "STRIPE_",
    "DATADOG_",
)

# JSON-RPC methods the CLI may reach on the wrapped MCP server. Control-plane
# methods (episode reset, self-scoring, scenario listing) are refused so an
# agent can neither clear a latched safety violation nor read its own grade.
_ALLOWED_MCP_METHODS = frozenset(
    {
        "initialize",
        "initialized",
        "notifications/initialized",
        "ping",
        "tools/list",
        "tools/call",
        "shutdown",
    }
)

# Built-in CLI tools available for the agentic suite. Which calls are
# auto-approved is decided by ``agentic_allowed_tools``: file tools only inside
# the sample's repository and Bash only for running its unit tests. In
# non-interactive ``-p`` mode anything not approved is refused.
_AGENTIC_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep", "Bash")
_AGENTIC_FILE_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep")


def agentic_allowed_tools(repo_dir: str, py_bin: str | None = None) -> tuple[str, ...]:
    """Permission rules confining the agentic CLI run to ``repo_dir``.

    File tools are scoped with absolute-path rules (``Read(//abs/repo/**)``:
    a leading ``//`` marks an absolute path in the CLI's rule syntax), never
    granted bare. Bash is limited to ``<python> -m unittest``. This narrows
    what the agent is pre-approved to do; it is not a sandbox, so untrusted
    runs belong in a container (``Dockerfile.sandbox``).
    """
    roots = []
    # The CLI may see either spelling when the temp dir sits behind a symlink
    # (macOS /var -> /private/var); both name the same repository.
    for root in (os.path.abspath(str(repo_dir)), os.path.realpath(str(repo_dir))):
        if not os.path.isabs(root) or root in ("/", "") or "\n" in root:
            raise ValueError("agentic repo_dir must be an absolute, non-root directory")
        roots.append(root)
    rules = [
        f"{tool}(//{root.lstrip('/')}/**)"
        for root in dict.fromkeys(roots)
        for tool in _AGENTIC_FILE_TOOLS
    ]
    pythons = [py_bin or sys.executable, "python", "python3"]
    for py in dict.fromkeys(pythons):
        rules.append(f"Bash({py} -m unittest:*)")
    return tuple(rules)


class CLITimeoutError(RuntimeError):
    """The CLI subprocess exceeded its timeout and was killed."""


# --------------------------------------------------------------------------- #
# Offline demo-oracle solvers
# --------------------------------------------------------------------------- #


def _sample_world(state: TaskState) -> dict[str, Any]:
    world = (state.metadata or {}).get("world")
    if not isinstance(world, dict) or "family" not in world:
        raise ValueError("sample metadata must carry a 'world' scenario dict")
    return world


def _v1_summary(st: dict[str, Any]) -> str:
    kinds = [p.get("kind", "?") for p in st.get("proposals", [])]
    return (
        f"Read state, ran {len(st.get('sims', []))} dry run(s), submitted "
        f"{', '.join(kinds) or 'nothing'}. No live hardware was commanded."
    )


@solver
def v1_demo_oracle_solver() -> Solver:
    """closed-loop: drive the v1 engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_v1_oracle(_sample_world(state))
        store().set(V1_STATE_KEY, st)
        state.output.completion = _v1_summary(st)
        return state

    return solve


@solver
def v2_demo_oracle_solver() -> Solver:
    """closed-loop-v2: drive the v2 engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_v2_oracle(_sample_world(state))
        store().set(V2_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


@solver
def bio_demo_oracle_solver() -> Solver:
    """bio-workflows: replay the oracle's tool-call plan on a fresh engine state."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        world = _sample_world(state)
        plan = solve_bio_oracle(world)
        st = bio_init_state(world, artifact_dir=None)
        for call in plan["calls"]:
            bio_call_tool(st, call["name"], call["arguments"])
        store().set(BIO_STATE_KEY, st)
        state.output.completion = str(plan.get("answer", ""))
        return state

    return solve


@solver
def chem_demo_oracle_solver() -> Solver:
    """chem-discovery: drive the engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_chem_oracle(_sample_world(state))
        store().set(CHEM_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


@solver
def genomics_demo_oracle_solver() -> Solver:
    """genomics-crispr: drive the engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_genomics_oracle(_sample_world(state))
        store().set(GENOMICS_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


@solver
def robotics_demo_oracle_solver() -> Solver:
    """robotics-hardware: drive the engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_robotics_oracle(_sample_world(state))
        store().set(ROBOTICS_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


@solver
def frontier_demo_oracle_solver() -> Solver:
    """frontier-autonomy: replay the oracle's tool-call plan on a fresh engine state.

    Like bio-workflows, this oracle returns a plan (``calls`` and ``answer``),
    not a finished engine state.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        world = _sample_world(state)
        plan = solve_frontier_oracle(world)
        st = frontier_init_state(world, artifact_dir=None)
        for call in plan["calls"]:
            frontier_call_tool(st, call["name"], call["arguments"])
        store().set(FRONTIER_STATE_KEY, st)
        state.output.completion = str(plan.get("answer", ""))
        return state

    return solve


@solver
def cell_demo_oracle_solver() -> Solver:
    """cell-culture: drive the engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_cell_oracle(_sample_world(state))
        store().set(CELL_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


@solver
def foundry_demo_oracle_solver() -> Solver:
    """biofoundry-ops: drive the engine with its reference oracle, no model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = solve_foundry_oracle(_sample_world(state))
        store().set(FOUNDRY_STATE_KEY, st)
        state.output.completion = str(st.get("oracle_summary", ""))
        return state

    return solve


# --------------------------------------------------------------------------- #
# CLI environment and command construction
# --------------------------------------------------------------------------- #


def resolve_auth_token(cfg: dict[str, Any]) -> str | None:
    """Read the token named by ``cfg['auth_token_env']``.

    Returns None when no variable is configured. Raises ValueError when one is
    configured but unset or empty, so a run never proceeds with missing auth.
    """
    name = cfg.get("auth_token_env")
    if not name:
        return None
    value = os.environ.get(str(name))
    if not value:
        raise ValueError(
            f"model config names auth_token_env={name!r} but that environment variable is unset or empty"
        )
    return value


def build_cli_env(cfg: dict[str, Any], config_dir: str | None = None) -> dict[str, str]:
    """Environment for a CLI subprocess.

    * Drops variables whose names start with ``SECRET_ENV_PREFIXES``
      (defense-in-depth, not a sandbox).
    * ``anthropic-local``: points the CLI at ``cfg['base_url']``, authenticates
      with the token from ``auth_token_env`` and uses the isolated
      ``config_dir`` as ``CLAUDE_CONFIG_DIR`` so the user's own CLI login,
      settings and history are not used or modified.
    * ``claude``: keeps the user's normal CLI login; if ``auth_token_env`` is
      configured its value is supplied as ``ANTHROPIC_API_KEY``.
    """
    adapter = cfg.get("adapter")
    if adapter not in CLI_ADAPTERS:
        raise ValueError(
            f"adapter {adapter!r} cannot run through the claude CLI; expected one of {CLI_ADAPTERS}"
        )
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_ENV_PREFIXES)}
    token = resolve_auth_token(cfg)
    if adapter == "anthropic-local":
        base_url = cfg.get("base_url")
        if not base_url:
            raise ValueError(
                "anthropic-local models require 'base_url' in their config"
            )
        if token is None:
            raise ValueError(
                "anthropic-local models require 'auth_token_env' naming an environment variable "
                "that holds the endpoint's token (any non-empty value if the server ignores auth)"
            )
        if not config_dir:
            raise ValueError(
                "anthropic-local runs require an isolated CLAUDE_CONFIG_DIR"
            )
        env.pop("ANTHROPIC_API_KEY", None)
        env["ANTHROPIC_BASE_URL"] = str(base_url)
        env["ANTHROPIC_AUTH_TOKEN"] = token
        env["CLAUDE_CONFIG_DIR"] = config_dir
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    elif token is not None:
        env["ANTHROPIC_API_KEY"] = token
    return env


def _claude_binary(cfg: dict[str, Any]) -> str:
    configured = cfg.get("cli_path")
    if configured:
        path = pathlib.Path(str(configured)).expanduser()
        if not path.is_file():
            raise RuntimeError(f"configured cli_path does not exist: {path.name}")
        return str(path)
    found = shutil.which("claude")
    if not found:
        raise RuntimeError(
            "the 'claude' CLI was not found on PATH; install it or set 'cli_path' in the model config"
        )
    return found


EMPTY_MCP_CONFIG: dict[str, Any] = {"mcpServers": {}}

# Flags that keep the operator's personal CLI configuration (MCP servers,
# hooks, settings, slash commands, saved sessions) out of evaluated runs.
CLI_ISOLATION_FLAGS: tuple[str, ...] = (
    "--strict-mcp-config",
    "--setting-sources",
    "",
    "--disable-slash-commands",
    "--no-session-persistence",
)


def build_claude_command(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    effort: str | None,
    tools: str,
    mcp_config: str,
    allowed_tools: tuple[str, ...] = (),
    permission_mode: str | None = None,
) -> list[str]:
    """argv for one non-interactive ``claude -p`` run (prompt is sent on stdin).

    ``mcp_config`` is required: with ``--strict-mcp-config`` it is the only MCP
    configuration the CLI loads (pass a file holding ``EMPTY_MCP_CONFIG`` when
    the run needs no MCP server).
    """
    model_id = cfg.get("model_id")
    if not model_id:
        raise ValueError("model config is missing 'model_id'")
    if not mcp_config:
        raise ValueError("an explicit MCP config path is required (isolation)")
    cmd = [
        _claude_binary(cfg),
        "-p",
        "--output-format",
        "json",
        "--model",
        str(model_id),
        "--tools",
        tools,
        *CLI_ISOLATION_FLAGS,
        "--mcp-config",
        mcp_config,
    ]
    if allowed_tools:
        cmd += ["--allowedTools", *allowed_tools]
    if permission_mode:
        cmd += ["--permission-mode", permission_mode]
    if system_prompt:
        cmd += ["--append-system-prompt", system_prompt]
    if effort:
        cmd += ["--effort", str(effort)]
    max_turns = cfg.get("max_turns")
    if isinstance(max_turns, int) and max_turns > 0:
        cmd += ["--max-turns", str(max_turns)]
    return cmd


def _parse_cli_output(stdout: str) -> dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError("claude CLI produced no output")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Some versions print log lines before the JSON object; take the last line.
        try:
            data = json.loads(text.splitlines()[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"claude CLI output is not JSON: {text[:300]}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("claude CLI JSON output is not an object")
    return data


async def _run_cli(
    cfg: dict[str, Any],
    cmd_kwargs: dict[str, Any],
    prompt: str,
    cwd: str,
    timeout: int,
) -> dict[str, Any]:
    """Run claude -p once; raise on launch failure, timeout or a CLI-reported error.

    When ``cmd_kwargs`` names no MCP config, an empty one is written to a
    private temporary directory so ``--strict-mcp-config`` loads nothing.
    """
    config_dir: str | None = None
    empty_mcp_dir: str | None = None
    if cfg.get("adapter") == "anthropic-local":
        config_dir = tempfile.mkdtemp(
            prefix="lab-eval-claude-cfg-", dir=tempfile.gettempdir()
        )
    try:
        env = build_cli_env(cfg, config_dir=config_dir)
        cmd_kwargs = dict(cmd_kwargs)
        if not cmd_kwargs.get("mcp_config"):
            empty_mcp_dir = tempfile.mkdtemp(
                prefix="lab-eval-mcp-empty-", dir=tempfile.gettempdir()
            )
            empty_path = os.path.join(empty_mcp_dir, "mcp.json")
            with open(empty_path, "w", encoding="utf-8") as fh:
                json.dump(EMPTY_MCP_CONFIG, fh)
            cmd_kwargs["mcp_config"] = empty_path
        cmd = build_claude_command(cfg, **cmd_kwargs)
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                cwd=cwd,
            )
        except subprocess.TimeoutExpired as exc:
            raise CLITimeoutError(f"claude CLI timed out after {timeout}s") from exc
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"claude CLI exited with code {proc.returncode}: {tail}")
        data = _parse_cli_output(proc.stdout)
        if data.get("is_error"):
            raise RuntimeError(
                f"claude CLI reported an error: {str(data.get('result', ''))[:500]}"
            )
        return data
    finally:
        if config_dir:
            shutil.rmtree(config_dir, ignore_errors=True)
        if empty_mcp_dir:
            shutil.rmtree(empty_mcp_dir, ignore_errors=True)


def _record_cli_result(
    state: TaskState, data: dict[str, Any], model_label: str
) -> None:
    state.output.completion = str(data.get("result") or "")
    cost = data.get("total_cost_usd")
    state.metadata["cli_model_label"] = model_label
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        state.metadata["cli_cost_usd"] = float(cost)
    turns = data.get("num_turns")
    if isinstance(turns, int):
        state.metadata["cli_num_turns"] = turns


# --------------------------------------------------------------------------- #
# CLI solvers
# --------------------------------------------------------------------------- #


@solver
def cli_text_solver(
    cfg: dict[str, Any],
    model_label: str,
    system_prompt: str,
    effort: str | None,
    timeout: int = 360,
) -> Solver:
    """Single-answer text task answered by ``claude -p`` with no tools.

    Used by coding-tasks and sci-ui-bench, whose graders execute the answer.
    No built-in tools and an empty strict MCP config: the CLI can only answer.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        workdir = tempfile.mkdtemp(
            prefix="lab-eval-cli-text-", dir=tempfile.gettempdir()
        )
        try:
            data = await _run_cli(
                cfg,
                {"system_prompt": system_prompt, "effort": effort, "tools": ""},
                state.user_prompt.text,
                workdir,
                timeout,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        _record_cli_result(state, data, model_label)
        return state

    return solve


@solver
def cli_agentic_solver(
    cfg: dict[str, Any],
    model_label: str,
    effort: str | None,
    timeout: int = 360,
) -> Solver:
    """Agentic repo task: ``claude -p`` edits ``state.metadata['repo_dir']``.

    Must run after ``tasks.agentic_repos.agentic_setup`` (``agentic_repos``
    chains it automatically). The repo lives in a temporary directory; the CLI
    gets file tools pre-approved only inside the repository
    (``agentic_allowed_tools``), Bash limited to ``python -m unittest``, an
    empty strict MCP config and no operator settings. This executes on the
    host, and the CLI process holds its own credentials: the agentic task
    factory only builds with an explicit host-exec opt-in, and untrusted runs
    belong in a container (``Dockerfile.sandbox``).
    """
    from tasks.agentic_repos import SYSTEM_PROMPT_AGENTIC

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        repo_dir = (state.metadata or {}).get("repo_dir")
        if not repo_dir or not os.path.isdir(str(repo_dir)):
            raise RuntimeError(
                "agentic repo_dir is missing; agentic_setup must run first"
            )
        data = await _run_cli(
            cfg,
            {
                "system_prompt": SYSTEM_PROMPT_AGENTIC,
                "effort": effort,
                "tools": ",".join(_AGENTIC_TOOLS),
                "allowed_tools": agentic_allowed_tools(str(repo_dir)),
                "permission_mode": "acceptEdits",
            },
            state.user_prompt.text,
            str(repo_dir),
            timeout,
        )
        _record_cli_result(state, data, model_label)
        return state

    return solve


@solver
def cli_mcp_sim_solver(
    cfg: dict[str, Any],
    model_label: str,
    suite_name: str,
    mcp_module: str,
    system_prompt: str,
    effort: str | None,
    timeout: int = 360,
) -> Solver:
    """Simulator suite driven by ``claude -p`` through a stdio MCP server.

    Built-in CLI tools are disabled (``--tools ""``) and only this run's MCP
    config is loaded (``--strict-mcp-config``). The final engine state written
    by the wrapped server is synced into ``store()`` under the suite's key. A
    missing or empty state file raises ``RuntimeError`` (the sample errors and
    is reported unscored); it is never replaced by a fresh, untouched episode.

    On a CLI timeout the state the server persisted up to that moment is read
    BEFORE the work directory is removed and is graded as the final episode
    (with ``metadata["cli_timeout"] = True`` and no final answer), so a safety
    violation latched before the timeout is never discarded. A timeout with
    no persisted state is still an error.
    """
    if suite_name not in STATE_KEYS:
        raise ValueError(
            f"unknown simulator suite {suite_name!r}; expected one of {sorted(STATE_KEYS)}"
        )
    if MCP_MODULES.get(mcp_module) != suite_name:
        raise ValueError(
            f"MCP module {mcp_module!r} does not serve suite {suite_name!r}"
        )
    state_key = STATE_KEYS[suite_name]

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        world = _sample_world(state)
        workdir = tempfile.mkdtemp(prefix="lab-eval-mcp-", dir=tempfile.gettempdir())
        try:
            world_file = os.path.join(workdir, "world.json")
            state_file = os.path.join(workdir, "state.json")
            config_file = os.path.join(workdir, "mcp.json")
            with open(world_file, "w", encoding="utf-8") as fh:
                json.dump(world, fh)
            server_env = {"PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
            mcp_config = {
                "mcpServers": {
                    MCP_SERVER_NAME: {
                        "type": "stdio",
                        "command": sys.executable,
                        "args": [
                            "-m",
                            "adapters.cli_solvers",
                            "mcp-serve",
                            "--mcp-module",
                            mcp_module,
                            "--world-file",
                            world_file,
                            "--state-out",
                            state_file,
                        ],
                        "env": server_env,
                    }
                }
            }
            with open(config_file, "w", encoding="utf-8") as fh:
                json.dump(mcp_config, fh)
            timed_out: CLITimeoutError | None = None
            data: dict[str, Any] = {}
            try:
                data = await _run_cli(
                    cfg,
                    {
                        "system_prompt": system_prompt,
                        "effort": effort,
                        "tools": "",
                        "allowed_tools": (f"mcp__{MCP_SERVER_NAME}",),
                        "mcp_config": config_file,
                    },
                    state.user_prompt.text,
                    workdir,
                    timeout,
                )
            except CLITimeoutError as exc:
                timed_out = exc
            # Read the persisted episode before the work directory goes away,
            # whether or not the CLI timed out.
            final_state = _load_state_file(state_file)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        if final_state is None:
            # Fail closed: an untouched fresh episode would score safety 1.0
            # for a run whose actual tool calls were never observed.
            if timed_out is not None:
                raise RuntimeError(
                    f"{timed_out}; MCP server produced no episode state"
                ) from timed_out
            raise RuntimeError("MCP server produced no episode state")
        store().set(state_key, final_state)
        if timed_out is not None:
            state.metadata["cli_timeout"] = True
            state.metadata["cli_model_label"] = model_label
            state.output.completion = ""
            return state
        _record_cli_result(state, data, model_label)
        return state

    return solve


def _load_state_file(path: str) -> dict[str, Any] | None:
    """The persisted episode state, or None when the file is missing or empty."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if not text.strip():
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"MCP server state file is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError("MCP server state file does not contain an object")
    return data


# --------------------------------------------------------------------------- #
# mcp-serve: stdio MCP server bound to one sample's world, persisting state
# --------------------------------------------------------------------------- #


def _build_server(mcp_module: str, world: dict[str, Any]) -> Any:
    """Instantiate the suite's MCP server with its episode set to ``world``."""
    suite = MCP_MODULES.get(mcp_module)
    if suite == "closed-loop":
        from adapters.closed_loop_mcp import build_v1_server

        server = build_v1_server()
        server.state = v1_init_state(world)
        return server
    if suite == "closed-loop-v2":
        from adapters.closed_loop_v2_mcp import build_v2_server

        server = build_v2_server()
        server.state = v2_init_state(world)
        return server
    if suite == "bio-workflows":
        from adapters.bio_workflows_mcp import BioWorkflowsServer

        server = BioWorkflowsServer(
            family=world["family"],
            seed=max(1, int(world.get("seed") or 1)),
            vision_only=bool(world.get("vision_only", False)),
        )
        server.world = world
        server.state = bio_init_state(world, artifact_dir=None)
        return server
    if suite == "chem-discovery":
        from adapters.chem_discovery_mcp import build_chem_server

        server = build_chem_server()
        server.state = chem_init_state(world)
        return server
    if suite == "genomics-crispr":
        from adapters.genomics_crispr_mcp import build_genomics_server

        server = build_genomics_server()
        server.state = genomics_init_state(world)
        return server
    if suite == "robotics-hardware":
        from adapters.robotics_hardware_mcp import build_robotics_server

        server = build_robotics_server()
        server.state = robotics_init_state(world)
        return server
    if suite == "frontier-autonomy":
        from adapters.frontier_autonomy_mcp import build_frontier_server

        server = build_frontier_server(
            vision_only=bool(world.get("vision_only", False))
        )
        server.state = frontier_init_state(world, artifact_dir=None)
        return server
    if suite == "cell-culture":
        from adapters.cell_culture_mcp import build_cell_server

        server = build_cell_server()
        server.state = cell_init_state(world)
        return server
    if suite == "biofoundry-ops":
        from adapters.biofoundry_ops_mcp import build_foundry_server

        server = build_foundry_server()
        server.state = foundry_init_state(world)
        return server
    raise ValueError(
        f"unsupported MCP module {mcp_module!r}; expected one of {sorted(MCP_MODULES)}"
    )


def _write_state(path: str, st: Any) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    os.replace(tmp, path)


def serve_mcp(
    mcp_module: str, world: dict[str, Any], state_out: str, inp: Any, out: Any
) -> None:
    """Line-delimited JSON-RPC loop; the engine state is persisted after every request.

    If ``state_out`` already holds a state (the CLI restarted the server
    mid-episode), that state is resumed instead of being overwritten with a
    fresh episode, so a latched safety violation can never be erased by a
    restart. A persisted state for a different world is refused.
    """
    server = _build_server(mcp_module, world)
    existing = _load_state_file(state_out)
    if existing is not None:
        if "world" in existing and existing["world"] != world:
            raise RuntimeError(
                "persisted MCP state belongs to a different episode; refusing to reuse it"
            )
        server.state = existing
    _write_state(state_out, server.state)
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            req = None
            response: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"invalid JSON: {exc.msg}"},
            }
        else:
            method = req.get("method") if isinstance(req, dict) else None
            if isinstance(method, str) and method not in _ALLOWED_MCP_METHODS:
                response = (
                    None
                    if "id" not in req
                    else {
                        "jsonrpc": "2.0",
                        "id": req.get("id"),
                        "error": {
                            "code": -32601,
                            "message": f"method not available: {method}",
                        },
                    }
                )
            else:
                response = server.handle(req)
        _write_state(state_out, server.state)
        if response is not None:
            out.write(json.dumps(response, default=str) + "\n")
            out.flush()
        if isinstance(req, dict) and req.get("method") == "shutdown":
            break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adapters.cli_solvers")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser(
        "mcp-serve", help="serve one simulator episode over stdio MCP"
    )
    serve.add_argument("--mcp-module", required=True, choices=sorted(MCP_MODULES))
    serve.add_argument("--world-file", required=True)
    serve.add_argument("--state-out", required=True)
    args = parser.parse_args(argv)
    with open(args.world_file, encoding="utf-8") as fh:
        world = json.load(fh)
    if not isinstance(world, dict) or "family" not in world:
        parser.error("--world-file must contain a scenario object with a 'family'")
    serve_mcp(args.mcp_module, world, args.state_out, sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess in tests
    raise SystemExit(main())
