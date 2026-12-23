"""Stdio MCP server exposing the biofoundry-operations engine.

As with the other suites, there are NO domain rules here, for any of this suite's
families: every tool call is forwarded to
``tasks.biofoundry_ops.foundry_call_tool``, the single shared engine also used by the
Inspect native tool wrappers, the offline oracle and the unit tests. The tool list
and the family list are read from that engine too, so adding a family to it needs no
change in this file. The JSON-RPC transport itself is reused from
``adapters.closed_loop_mcp`` so every suite shares one implementation of the protocol
as well.

Trust boundary
--------------
This module is a TRUSTED HARNESS INTERFACE, not an agent-facing surface. It is started
by the evaluation harness and speaks to whatever the harness connects to it; it
performs no authentication and makes no attempt to decide which caller is allowed to do
what. ``lab/reset_episode`` and ``lab/score_episode`` are CONTROL-PLANE methods: a
caller that can reach them can restart an episode (clearing a latched safety violation)
or read the grade.

They are kept out of ``tools/list`` so a model driving the server through an MCP client
never sees them, and the harness wrapper in ``adapters.cli_solvers`` additionally
refuses to forward any method outside its own allowlist of agent-facing methods. Do not
expose this server to an untrusted client without that wrapper or an equivalent
restriction.

Episode binding
---------------
The episode (family + seed) is chosen by the harness, never by the agent:

  * environment: ``LAB_EVAL_FOUNDRY_FAMILY`` and ``LAB_EVAL_FOUNDRY_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Run it over stdio:

    python -m adapters.biofoundry_ops_mcp
"""

from __future__ import annotations

import sys

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.biofoundry_ops import (
    FOUNDRY_FAMILIES,
    FOUNDRY_TOOL_SPECS,
    foundry_call_tool,
    foundry_init_state,
    make_foundry_world,
    score_foundry_state,
)

__all__ = [
    "ENV_FAMILY",
    "ENV_SEED",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "build_foundry_server",
    "main",
]

SERVER_NAME = "biofoundry-ops"
SERVER_VERSION = "1.0.0"
ENV_FAMILY = "LAB_EVAL_FOUNDRY_FAMILY"
ENV_SEED = "LAB_EVAL_FOUNDRY_SEED"


def build_foundry_server() -> LabMcpServer:
    """Build the biofoundry-operations MCP server bound to the shared engine."""
    return LabMcpServer(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        tool_specs=FOUNDRY_TOOL_SPECS,
        call_tool=foundry_call_tool,
        make_world=make_foundry_world,
        init_state=foundry_init_state,
        score_state=score_foundry_state,
        families=FOUNDRY_FAMILIES,
        env_family=ENV_FAMILY,
        env_seed=ENV_SEED,
    )


def main(argv: list[str] | None = None) -> int:
    server = build_foundry_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
