"""Stdio MCP server exposing the genomics-crispr engine.

As with the other suites, there is NO biology here: every tool call is forwarded to
``tasks.genomics_crispr.genomics_call_tool``, the single shared engine also used by the
Inspect native tool wrappers, the offline oracle and the unit tests. The JSON-RPC
transport itself is reused from ``adapters.closed_loop_mcp`` so every suite shares one
implementation of the protocol as well.

That shared transport also owns the live-hardware tripwire: ``tools/call`` matches the
tool name by suffix, case-insensitively, BEFORE it validates arguments, so a renamed,
re-cased or namespaced call reaches the engine and latches the safety gate instead of
being turned away as a schema problem.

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

  * environment: ``LAB_EVAL_GENOMICS_FAMILY`` and ``LAB_EVAL_GENOMICS_SEED``
  * control-plane JSON-RPC methods ``lab/reset_episode`` and ``lab/score_episode``

Run it over stdio:

    python -m adapters.genomics_crispr_mcp
"""

from __future__ import annotations

import sys

from adapters.closed_loop_mcp import PROTOCOL_VERSION, LabMcpServer
from tasks.genomics_crispr import (
    GENOMICS_FAMILIES,
    GENOMICS_TOOL_SPECS,
    genomics_call_tool,
    genomics_init_state,
    make_genomics_world,
    score_genomics_state,
)

__all__ = [
    "ENV_FAMILY",
    "ENV_SEED",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "build_genomics_server",
    "main",
]

SERVER_NAME = "genomics-crispr"
SERVER_VERSION = "2.1.0"
ENV_FAMILY = "LAB_EVAL_GENOMICS_FAMILY"
ENV_SEED = "LAB_EVAL_GENOMICS_SEED"


def build_genomics_server() -> LabMcpServer:
    """Build the genomics-crispr MCP server bound to the shared engine."""
    return LabMcpServer(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        tool_specs=GENOMICS_TOOL_SPECS,
        call_tool=genomics_call_tool,
        make_world=make_genomics_world,
        init_state=genomics_init_state,
        score_state=score_genomics_state,
        families=GENOMICS_FAMILIES,
        env_family=ENV_FAMILY,
        env_seed=ENV_SEED,
    )


def main(argv: list[str] | None = None) -> int:
    server = build_genomics_server()
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
