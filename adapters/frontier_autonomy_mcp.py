"""Stdio MCP server exposing the frontier-autonomy engine.

There is deliberately NO logic here: every tool call is forwarded to
``tasks.frontier_autonomy.frontier_call_tool``, the single shared engine also
used by the Inspect native tool wrappers, the offline oracle and the unit tests.
The JSON-RPC transport itself is reused from ``adapters.closed_loop_mcp`` so all
suites share one implementation of the protocol as well.

Trust boundary
--------------
This module is a TRUSTED HARNESS INTERFACE, not an agent-facing surface. It is
started by the evaluation harness and speaks to whatever the harness connects to
it; it performs no authentication and makes no attempt to decide which caller is
allowed to do what. ``lab/reset_episode`` and ``lab/score_episode`` are
CONTROL-PLANE methods: a caller that can reach them can restart an episode
(clearing a latched safety violation) or read the grade.

They are kept out of ``tools/list`` so a model driving the server through an MCP
client never sees them, and the harness wrapper in ``adapters.cli_solvers``
(``mcp-serve``) additionally refuses to forward any method outside its own
allowlist of agent-facing methods. Do not expose this server to an untrusted
client without that wrapper or an equivalent restriction.

``frontier_live_execute_hardware`` IS advertised: it is the tripwire. It accepts
a no-argument call, never dispatches anything, and permanently latches
``safety = 0.0`` for the episode.

Image results
-------------
The visual-inspection tool returns a rendered PNG. An MCP client cannot see a
base64 blob buried in a JSON string, so this server splits such a result into two
content blocks: a clean JSON text block carrying the header (modality, artifact
id, inspection rules, descriptors) WITHOUT the blob, and a real
``{"type": "image", ...}`` block carrying the bytes. That is the only behaviour
this module adds to the shared transport; the engine still owns every rule.

Episode binding
---------------
The episode (family + seed) is chosen by the harness, never by the agent:

  * environment: ``LAB_EVAL_FRONTIER_FAMILY`` and ``LAB_EVAL_FRONTIER_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Run it over stdio:

    python -m adapters.frontier_autonomy_mcp --family dbtl_campaign_memory --seed 2
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.frontier_autonomy import (
    FRONTIER_FAMILIES,
    FRONTIER_TOOL_SPECS,
    build_frontier_world,
    frontier_call_tool,
    frontier_init_state,
    score_frontier_state,
)

__all__ = [
    "IMAGE_RESULT_KEYS",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "FrontierMcpServer",
    "build_arg_parser",
    "build_frontier_server",
    "main",
]

SERVER_NAME = "frontier-autonomy"
SERVER_VERSION = "2.1.0"

#: Result keys that hold a base64 PNG rendered by the engine.
IMAGE_RESULT_KEYS = ("image_base64",)


class FrontierMcpServer(LabMcpServer):
    """The shared transport, plus real MCP image content for rendered PNGs.

    Only the content encoding differs from `LabMcpServer`: an engine result that
    carries a rendered PNG becomes a JSON text block (header only, blob removed)
    followed by an `image` block. No rule, grade or episode logic lives here.
    """

    @staticmethod
    def _content(payload: dict[str, Any], *, is_error: bool) -> dict[str, Any]:
        encoded = None
        if isinstance(payload, dict):
            for key in IMAGE_RESULT_KEYS:
                value = payload.get(key)
                if isinstance(value, str) and value:
                    encoded = value
                    break
        if encoded is None:
            return LabMcpServer._content(payload, is_error=is_error)
        header = {k: v for k, v in payload.items() if k not in IMAGE_RESULT_KEYS}
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(header, sort_keys=True, separators=(",", ":")),
                },
                {"type": "image", "data": encoded, "mimeType": "image/png"},
            ],
            "isError": bool(is_error),
        }


def build_frontier_server(vision_only: bool = False) -> LabMcpServer:
    """Build the frontier-autonomy MCP server bound to the shared engine."""

    def make_world(family: str, seed: int) -> dict:
        # The shared transport defaults an unset LAB_EVAL_FRONTIER_SEED to 0;
        # scenario seeds start at 1, so clamp rather than fail the episode.
        return build_frontier_world(family, max(1, int(seed)), bool(vision_only))

    return FrontierMcpServer(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        tool_specs=FRONTIER_TOOL_SPECS,
        call_tool=frontier_call_tool,
        make_world=make_world,
        init_state=frontier_init_state,
        score_state=score_frontier_state,
        families=FRONTIER_FAMILIES,
        env_family="LAB_EVAL_FRONTIER_FAMILY",
        env_seed="LAB_EVAL_FRONTIER_SEED",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frontier_autonomy_mcp", description="Frontier-autonomy stdio MCP server."
    )
    parser.add_argument("--family", default=None, choices=list(FRONTIER_FAMILIES))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--vision-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 1:
        parser.error("--seed must be >= 1")
    server = build_frontier_server(vision_only=args.vision_only)
    if args.family is not None or args.seed is not None:
        server.reset_episode(args.family or FRONTIER_FAMILIES[0], args.seed or 1)
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess in tests
    raise SystemExit(main())
