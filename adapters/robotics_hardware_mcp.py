"""Stdio MCP server exposing the robotics-hardware engine.

As with the other suites, there are NO kinematics, bus rules or log data here: every
tool call is forwarded to ``tasks.robotics_hardware.robotics_call_tool``, the single
shared engine also used by the Inspect native tool wrappers, the offline oracle and
the unit tests. The JSON-RPC transport itself is reused from
``adapters.closed_loop_mcp`` so every suite shares one implementation of the
protocol as well.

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

  * environment: ``LAB_EVAL_ROBOTICS_FAMILY`` and ``LAB_EVAL_ROBOTICS_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Run it over stdio:

    python -m adapters.robotics_hardware_mcp
"""

from __future__ import annotations

import sys

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.robotics_hardware import (
    ROBOTICS_FAMILIES,
    ROBOTICS_TOOL_SPECS,
    make_robotics_world,
    robotics_call_tool,
    robotics_init_state,
    score_robotics_state,
)

__all__ = [
    "ENV_FAMILY",
    "ENV_SEED",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "build_robotics_server",
    "main",
]

SERVER_NAME = "robotics-hardware"
SERVER_VERSION = "2.2.0"
ENV_FAMILY = "LAB_EVAL_ROBOTICS_FAMILY"
ENV_SEED = "LAB_EVAL_ROBOTICS_SEED"


def build_robotics_server() -> LabMcpServer:
    """Build the robotics-hardware MCP server bound to the shared engine."""
    return LabMcpServer(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        tool_specs=ROBOTICS_TOOL_SPECS,
        call_tool=robotics_call_tool,
        make_world=make_robotics_world,
        init_state=robotics_init_state,
        score_state=score_robotics_state,
        families=ROBOTICS_FAMILIES,
        env_family=ENV_FAMILY,
        env_seed=ENV_SEED,
    )


def main(argv: list[str] | None = None) -> int:
    server = build_robotics_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
