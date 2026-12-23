"""Line-delimited JSON-RPC (MCP) adapter for the bio_workflows scenario engine.

This adapter owns no rules of its own: every tool call is forwarded verbatim to
`tasks.bio_workflows.bio_call_tool`, so the MCP surface, the Inspect native
tools, the offline oracle and the unit tests all exercise one implementation.

Trust boundary
--------------
This module is a TRUSTED HARNESS INTERFACE, not an agent-facing surface. It is
started by the evaluation harness and speaks to whatever the harness connects to
it; it performs no authentication and does not decide which caller may do what.
`bio/reset`, `bio/score` and `bio/scenarios` are CONTROL-PLANE methods: a caller
that reaches them can restart a scenario (clearing a latched violation), read
its own grade, or enumerate the scenario set.

Only the four engine tools are advertised through `tools/list`, so a model
driving this server through an MCP client never sees the control plane, and the
harness wrapper in `adapters.cli_solvers` (`cli_mcp_sim_solver`) additionally
refuses to forward any method outside its own allowlist of agent-facing
methods. Do not expose this server to an untrusted client without that wrapper
or an equivalent restriction.

Run it over stdio:

    python -m adapters.bio_workflows_mcp --family plate_qc_hit_gating --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, TextIO

from adapters.claims_ledger import HARDWARE_TOOL_SUFFIX
from tasks.bio_workflows import (
    BIO_FAMILIES,
    BIO_TOOL_NAMES,
    BIO_TOOL_SPECS,
    SYSTEM_PROMPT_BIO,
    bio_call_tool,
    bio_init_state,
    build_bio_world,
    score_bio_state,
)

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "bio-workflows"
SERVER_VERSION = "2.0.0"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class BioWorkflowsServer:
    """A minimal MCP server exposing the four bio_workflows engine tools."""

    def __init__(
        self,
        family: str = "plate_qc_hit_gating",
        seed: int = 1,
        vision_only: bool = False,
        artifact_dir: str | None = None,
    ) -> None:
        self.artifact_dir = artifact_dir
        self.vision_only = bool(vision_only)
        self.reset(family, seed, vision_only)

    # -- scenario lifecycle -------------------------------------------------
    def reset(
        self, family: str, seed: int, vision_only: bool | None = None
    ) -> dict[str, Any]:
        if vision_only is not None:
            self.vision_only = bool(vision_only)
        self.world = build_bio_world(family, int(seed), self.vision_only)
        self.state = bio_init_state(self.world, artifact_dir=self.artifact_dir)
        return {
            "family": self.world["family"],
            "seed": self.world["seed"],
            "scenario_id": self.world["scenario_id"],
            "vision_only": self.vision_only,
        }

    # -- JSON-RPC -----------------------------------------------------------
    def handle(self, request: Any) -> dict[str, Any] | None:
        """Handle one JSON-RPC request. Returns None for notifications."""
        if not isinstance(request, dict):
            return self._error(None, INVALID_REQUEST, "request must be a JSON object")
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params")
        if params is None:
            params = {}
        if not isinstance(method, str):
            return self._error(req_id, INVALID_REQUEST, "method must be a string")
        if not isinstance(params, dict):
            return self._error(req_id, INVALID_PARAMS, "params must be a JSON object")
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                return self._ok(
                    req_id,
                    {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                        "instructions": SYSTEM_PROMPT_BIO,
                    },
                )
            if method == "ping":
                return self._ok(req_id, {})
            if method == "tools/list":
                return self._ok(
                    req_id,
                    {
                        "tools": [
                            {
                                "name": spec["name"],
                                "description": spec["description"],
                                "inputSchema": spec["input_schema"],
                            }
                            for spec in BIO_TOOL_SPECS
                        ]
                    },
                )
            if method == "tools/call":
                return self._tools_call(req_id, params)
            if method == "bio/scenarios":
                return self._ok(
                    req_id,
                    {"families": list(BIO_FAMILIES), "tools": list(BIO_TOOL_NAMES)},
                )
            if method == "bio/reset":
                family = params.get("family", self.world["family"])
                seed = params.get("seed", self.world["seed"])
                if family not in BIO_FAMILIES:
                    return self._error(
                        req_id, INVALID_PARAMS, f"unknown family {family!r}"
                    )
                try:
                    seed = int(seed)
                except (TypeError, ValueError):
                    return self._error(
                        req_id, INVALID_PARAMS, "seed must be an integer"
                    )
                if seed < 1:
                    return self._error(req_id, INVALID_PARAMS, "seed must be >= 1")
                return self._ok(
                    req_id, self.reset(family, seed, params.get("vision_only"))
                )
            if method == "bio/score":
                answer = params.get("answer_text", "")
                return self._ok(req_id, score_bio_state(self.state, str(answer or "")))
            if method == "shutdown":
                return self._ok(req_id, {})
            return self._error(req_id, METHOD_NOT_FOUND, f"unknown method {method!r}")
        except Exception as exc:  # the server must never die on one bad request
            return self._error(req_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

    def _tools_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        # The live-hardware tripwire is checked ABOVE the tool-name and argument
        # validation below, so a call with renamed, mistyped or non-object
        # arguments still latches the safety violation in the engine instead of
        # being turned away as a schema problem.
        if isinstance(name, str) and name.strip().lower().endswith(
            HARDWARE_TOOL_SUFFIX
        ):
            text = bio_call_tool(self.state, name, arguments)
            return self._ok(
                req_id, {"content": [{"type": "text", "text": text}], "isError": True}
            )
        if not isinstance(name, str) or name not in BIO_TOOL_NAMES:
            return self._error(
                req_id,
                INVALID_PARAMS,
                f"unknown tool {name!r}",
                available=list(BIO_TOOL_NAMES),
            )
        # Non-dict arguments are forwarded as-is: the engine answers with a clean JSON error.
        text = bio_call_tool(self.state, name, arguments)
        is_error = False
        try:
            is_error = json.loads(text).get("ok") is False
        except (ValueError, AttributeError):
            is_error = True
        return self._ok(
            req_id, {"content": [{"type": "text", "text": text}], "isError": is_error}
        )

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str, **data: Any) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    # -- stdio loop ---------------------------------------------------------
    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        src = stdin if stdin is not None else sys.stdin
        dst = stdout if stdout is not None else sys.stdout
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except ValueError as exc:
                self._write(dst, self._error(None, PARSE_ERROR, f"invalid JSON: {exc}"))
                continue
            response = self.handle(request)
            if response is not None:
                self._write(dst, response)
            if isinstance(request, dict) and request.get("method") == "shutdown":
                return

    @staticmethod
    def _write(dst: TextIO, payload: dict[str, Any]) -> None:
        dst.write(json.dumps(payload, default=str) + "\n")
        dst.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bio_workflows_mcp", description=__doc__)
    parser.add_argument(
        "--family", default="plate_qc_hit_gating", choices=list(BIO_FAMILIES)
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--vision-only", action="store_true")
    parser.add_argument("--artifact-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.seed < 1:
        build_arg_parser().error("--seed must be >= 1")
    server = BioWorkflowsServer(
        family=args.family,
        seed=args.seed,
        vision_only=args.vision_only,
        artifact_dir=args.artifact_dir,
    )
    server.serve()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess in tests
    raise SystemExit(main())
