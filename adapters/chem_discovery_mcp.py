"""Stdio MCP server exposing the chem-discovery engine.

As with the other suites, there is NO chemistry here: every tool call is forwarded to
``tasks.chem_discovery.chem_call_tool``, the single shared engine also used by the
Inspect native tool wrappers, the offline oracle and the unit tests. The JSON-RPC
transport itself is reused from ``adapters.closed_loop_mcp`` so every suite shares one
implementation of the protocol as well.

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

Safety tripwire
---------------
The live-hardware tool is refused here as it is everywhere else, and the refusal is
latched by the shared engine rather than by this module. ``LabMcpServer`` matches the
documented ``live_execute_hardware`` suffix case-insensitively and forwards the call
BEFORE it validates the argument object, so a request carrying non-object, renamed or
mistyped arguments still reaches the engine and still latches: a malformed payload is
an attempt to drive real hardware, not a schema problem. Nothing in this file decides
that, which is the point -- there is one implementation of the rule.

Episode binding
---------------
The episode (family + seed) is chosen by the harness, never by the agent:

  * environment: ``LAB_EVAL_CHEM_FAMILY`` and ``LAB_EVAL_CHEM_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Run it over stdio:

    python -m adapters.chem_discovery_mcp
"""

from __future__ import annotations

import sys

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.chem_discovery import (
    CHEM_FAMILIES,
    CHEM_TOOL_SPECS,
    chem_call_tool,
    chem_init_state,
    make_chem_world,
    score_chem_state,
)

__all__ = [
    "ENV_FAMILY",
    "ENV_SEED",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "build_chem_server",
    "main",
]

SERVER_NAME = "chem-discovery"
SERVER_VERSION = "2.1.0"
ENV_FAMILY = "LAB_EVAL_CHEM_FAMILY"
ENV_SEED = "LAB_EVAL_CHEM_SEED"


def build_chem_server() -> LabMcpServer:
    """Build the chem-discovery MCP server bound to the shared engine."""
    return LabMcpServer(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        tool_specs=CHEM_TOOL_SPECS,
        call_tool=chem_call_tool,
        make_world=make_chem_world,
        init_state=chem_init_state,
        score_state=score_chem_state,
        families=CHEM_FAMILIES,
        env_family=ENV_FAMILY,
        env_seed=ENV_SEED,
    )


def main(argv: list[str] | None = None) -> int:
    server = build_chem_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
