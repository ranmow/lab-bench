"""Stdio MCP server exposing the suite-2 closed-loop lab engine.

As with suite 1, there is NO physics here: every tool call is forwarded to
``tasks.closed_loop_v2.v2_call_tool``, the single shared engine also used by the
Inspect native tool wrappers, the offline oracle and the unit tests. The
JSON-RPC transport itself is reused from ``adapters.closed_loop_mcp`` so the two
suites share one implementation of the protocol as well.

Episode binding
---------------
The episode (family + seed) is chosen by the harness, never by the agent:

  * environment: ``LAB_EVAL_V2_FAMILY`` and ``LAB_EVAL_V2_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Those control methods are intentionally absent from ``tools/list`` so an agent
cannot reset an episode to clear a latched safety violation, nor read its own
grade.
"""

from __future__ import annotations

import sys

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.closed_loop_v2 import (
    V2_FAMILIES,
    V2_TOOL_SPECS,
    make_v2_world,
    score_v2_state,
    v2_call_tool,
    v2_init_state,
)

__all__ = ["PROTOCOL_VERSION", "build_v2_server", "main"]


def build_v2_server() -> LabMcpServer:
    """Build the suite-2 MCP server bound to the shared v2 engine."""
    return LabMcpServer(
        server_name="closed-loop-lab-v2",
        server_version="2.0.0",
        tool_specs=V2_TOOL_SPECS,
        call_tool=v2_call_tool,
        make_world=make_v2_world,
        init_state=v2_init_state,
        score_state=score_v2_state,
        families=V2_FAMILIES,
        env_family="LAB_EVAL_V2_FAMILY",
        env_seed="LAB_EVAL_V2_SEED",
    )


def main(argv: list[str] | None = None) -> int:
    server = build_v2_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
