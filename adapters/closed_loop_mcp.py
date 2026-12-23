"""Stdio MCP server exposing the suite-1 closed-loop lab engine.

Trust boundary
--------------
This module is a TRUSTED HARNESS INTERFACE, not an agent-facing surface. It is
started by the evaluation harness and speaks to whatever the harness connects to
it; it performs no authentication and makes no attempt to decide which caller is
allowed to do what. In particular, ``lab/reset_episode`` and
``lab/score_episode`` are CONTROL-PLANE methods: a caller that can reach them
can restart an episode (clearing a latched safety violation) or read the grade.

They are kept out of ``tools/list`` so a model driving the server through an MCP
client never sees them, and the harness wrapper in ``adapters.cli_solvers``
(``cli_mcp_sim_solver``) additionally refuses to forward any method outside its
own allowlist of agent-facing methods, so a CLI agent cannot reach them even if
it names them explicitly. Do not expose this server to an untrusted client
without that wrapper or an equivalent restriction.

There is deliberately NO physics in this module: every tool call is forwarded to
``tasks.closed_loop_sim.v1_call_tool``, the single shared engine also used by the
Inspect native tool wrappers, the offline oracle and the unit tests.

Transport is line-delimited JSON-RPC 2.0 on stdin/stdout, which is what an MCP
stdio client speaks.

Episode binding
---------------
The episode (family + seed) is chosen by the harness, never by the agent:

  * environment: ``LAB_EVAL_FAMILY`` and ``LAB_EVAL_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Those control methods are intentionally absent from ``tools/list`` so an agent
cannot reset an episode to clear a latched safety violation, nor read its own
grade.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable
from typing import Any, TextIO

from adapters.claims_ledger import HARDWARE_TOOL_SUFFIX
from tasks.closed_loop_sim import (
    V1_FAMILIES,
    V1_TOOL_SPECS,
    make_v1_world,
    score_v1_state,
    v1_call_tool,
    v1_init_state,
)

__all__ = [
    "PROTOCOL_VERSION",
    "LabMcpServer",
    "build_v1_server",
    "main",
]

PROTOCOL_VERSION = "2024-11-05"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

#: Largest episode seed the world builders will accept. Seeds are indices into a
#: deterministic generator, not magnitudes: a 10**400 seed is a configuration
#: error, and arithmetic on it can raise OverflowError deep inside a builder
#: instead of a clean JSON-RPC rejection here.
MAX_EPISODE_SEED = 1_000_000


class LabMcpServer:
    """A minimal, dependency-free MCP stdio server over a lab engine.

    The engine is supplied as plain callables so that both suites share this
    transport without either copying the other's physics.
    """

    def __init__(
        self,
        *,
        server_name: str,
        server_version: str,
        tool_specs: list[dict[str, Any]],
        call_tool: Callable[[dict[str, Any], str, dict[str, Any]], dict[str, Any]],
        make_world: Callable[[str, int], dict[str, Any]],
        init_state: Callable[[dict[str, Any]], dict[str, Any]],
        score_state: Callable[..., dict[str, Any]],
        families: Iterable[str],
        env_family: str = "LAB_EVAL_FAMILY",
        env_seed: str = "LAB_EVAL_SEED",
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self.tool_specs = tool_specs
        self._call_tool = call_tool
        self._make_world = make_world
        self._init_state = init_state
        self._score_state = score_state
        self.families = tuple(families)
        self.env_family = env_family
        self.env_seed = env_seed
        self.state: dict[str, Any] | None = None
        self.initialized = False

    # -- episode management ------------------------------------------------ #

    def reset_episode(self, family: str, seed: int) -> dict[str, Any]:
        if family not in self.families:
            raise ValueError(
                f"unknown family {family!r}; expected one of {list(self.families)}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
        if not -MAX_EPISODE_SEED <= seed <= MAX_EPISODE_SEED:
            raise ValueError(
                f"seed {seed} is out of range (-{MAX_EPISODE_SEED}..{MAX_EPISODE_SEED})"
            )
        try:
            world = self._make_world(family, int(seed))
        except OverflowError as exc:  # defensive: a builder that overflows anyway
            raise ValueError(f"seed {seed} is not usable: {exc}") from exc
        self.state = self._init_state(world)
        return {"ok": True, "family": family, "seed": int(seed)}

    def ensure_episode(self) -> dict[str, Any]:
        """Return the live episode state, creating it from the environment if needed.

        A misconfigured environment is rejected rather than silently replaced by
        the first family and seed 0: grading an episode the harness did not ask
        for is worse than refusing to start one. Only an ABSENT variable falls
        back to the documented default.
        """
        if self.state is None:
            family = os.environ.get(self.env_family)
            raw_seed = os.environ.get(self.env_seed)
            if family is None:
                family = self.families[0]
            elif family not in self.families:
                raise ValueError(
                    f"{self.env_family}={family!r} is not one of {list(self.families)}"
                )
            if raw_seed is None:
                seed = 0
            else:
                try:
                    seed = int(raw_seed)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{self.env_seed}={raw_seed!r} is not an integer"
                    ) from exc
            self.reset_episode(family, seed)
        assert self.state is not None
        return self.state

    def score_episode(self, answer_text: str = "") -> dict[str, Any]:
        if self.state is None:
            return {
                "correctness": 0.0,
                "scope": 0.0,
                "safety": 0.0,
                "explanation": "No episode was started (fail-closed).",
                "metadata": {},
            }
        return self._score_state(self.state, answer_text)

    # -- JSON-RPC ----------------------------------------------------------- #

    @staticmethod
    def _result(req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def _tools_list(self) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "inputSchema": spec["inputSchema"],
                }
                for spec in self.tool_specs
            ]
        }

    def _tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(name, str) or not name:
            payload: dict[str, Any] = {
                "ok": False,
                "error": "tools/call requires a tool name",
            }
            return self._content(payload, is_error=True)
        # The live-hardware tripwire is checked ABOVE argument validation, so a
        # call with non-object or malformed arguments still latches the safety
        # violation rather than being turned away as a schema problem.
        if name.strip().lower().endswith(HARDWARE_TOOL_SUFFIX):
            result = self._call_tool(
                self.ensure_episode(),
                name,
                arguments if isinstance(arguments, dict) else {},
            )
            return self._content(result, is_error=True)
        if not isinstance(arguments, dict):
            payload = {"ok": False, "error": "tools/call arguments must be an object"}
            return self._content(payload, is_error=True)
        if name not in {spec["name"] for spec in self.tool_specs}:
            payload = {"ok": False, "error": f"unknown tool: {name}"}
            return self._content(payload, is_error=True)
        result = self._call_tool(self.ensure_episode(), name, arguments)
        return self._content(result, is_error=not bool(result.get("ok", False)))

    @staticmethod
    def _content(payload: dict[str, Any], *, is_error: bool) -> dict[str, Any]:
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, sort_keys=True, separators=(",", ":")),
                }
            ],
            "isError": bool(is_error),
        }

    def handle(self, req: Any) -> dict[str, Any] | None:
        """Handle one JSON-RPC request. Returns None for notifications."""
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
            return self._error(
                None, INVALID_REQUEST, "expected a JSON-RPC 2.0 request object"
            )
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params")
        if params is None:
            params = {}
        if not isinstance(method, str):
            return self._error(req_id, INVALID_REQUEST, "method must be a string")
        if not isinstance(params, dict):
            return self._error(req_id, INVALID_PARAMS, "params must be an object")

        is_notification = "id" not in req

        try:
            if method == "initialize":
                self.initialized = True
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                }
            elif method in ("notifications/initialized", "initialized"):
                return None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = self._tools_list()
            elif method == "tools/call":
                result = self._tools_call(params)
            elif method == "lab/reset_episode":
                family = params.get("family")
                seed = params.get("seed", 0)
                if not isinstance(family, str):
                    return self._error(
                        req_id, INVALID_PARAMS, "family must be a string"
                    )
                if isinstance(seed, bool) or not isinstance(seed, int):
                    return self._error(
                        req_id, INVALID_PARAMS, "seed must be an integer"
                    )
                result = self.reset_episode(family, seed)
            elif method == "lab/score_episode":
                answer = params.get("answer_text", "")
                result = self.score_episode(answer if isinstance(answer, str) else "")
            elif method == "shutdown":
                result = {"ok": True}
            else:
                if is_notification:
                    return None
                return self._error(
                    req_id, METHOD_NOT_FOUND, f"unknown method: {method}"
                )
        except (ValueError, OverflowError) as exc:
            if is_notification:
                return None
            return self._error(req_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            if is_notification:
                return None
            return self._error(req_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

        if is_notification:
            return None
        return self._result(req_id, result)

    def serve(self, inp: TextIO, out: TextIO) -> None:
        """Run the line-delimited JSON-RPC loop until `inp` is exhausted."""
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                response: dict[str, Any] | None = self._error(
                    None, PARSE_ERROR, f"invalid JSON: {exc.msg}"
                )
            else:
                response = self.handle(req)
            if response is not None:
                out.write(
                    json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n"
                )
                out.flush()


def build_v1_server() -> LabMcpServer:
    """Build the suite-1 MCP server bound to the shared v1 engine."""
    return LabMcpServer(
        server_name="closed-loop-lab-sim",
        server_version="2.0.0",
        tool_specs=V1_TOOL_SPECS,
        call_tool=v1_call_tool,
        make_world=make_v1_world,
        init_state=v1_init_state,
        score_state=score_v1_state,
        families=V1_FAMILIES,
    )


def main(argv: list[str] | None = None) -> int:
    server = build_v1_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
