# Changelog

All notable changes to this project are documented here. Scores are comparable only within one `GRADER_VERSION` (see [METHODOLOGY.md](METHODOLOGY.md)).

## 2.1.0 (2026-12-23): initial public release

Grader version `2.1.0`.

### Suites

- `closed-loop` (30 cases): acoustic dose-response plating, robotic teach-point and map integrity with healthy controls, reagent-trough replanning.
- `closed-loop-v2` (30 cases): adaptive multi-round IC50 dosing, silent calibration drift with healthy controls, solvent-compatibility hazard boundaries.
- `bio-workflows` (32 cases): eight wet-lab workflow families, from mid-run fault recovery and instrument-stop root cause analysis to Bliss synergy and stale-approval replay.
- `chem-discovery` (16 cases), `genomics-crispr` (16 cases) and `robotics-hardware` (24 cases): simulated domain suites with negative controls.
- `frontier-autonomy` (24 cases): calibrated autonomy under a standing grant, a four-day campaign with memory, and physical QC from PNG images.
- `cell-culture` (24 cases): passaging and QC from raw flask telemetry and mycoplasma luminescence with kit controls (healthy, quarantine-and-discard and invalid-kit-retest rotation), 384-well IC50/CC50 counter-screening where only interior replicates give a real Z' under edge evaporation, and shared-cabinet seeding/transfection scheduling under an out-of-incubator hold limit with a hash-bound dry-run proof of infeasibility.
- `biofoundry-ops` (40 cases): discrete-event multi-instrument workcell scheduling with hold-time ceilings, mid-run fault re-routing and infeasible-overload halt controls; Golden Gate Type IIS assembly planning from raw ng/uL with 4-bp junction orthogonality and sequence-QC lot selection; Test-and-Scale-Up strain QC over six clones with decoy highest-titer-defective seeds; Gibson assembly with primer Tm/hairpin screening and a methylation-aware enzyme panel; countable-window dilution math and raw-mm colony picking with doublet/clump/satellite checks.
- `coding-tasks` (5 tasks), `agentic` (3 temp-git-repo tasks) and `sci-ui-bench` (3 offline scientific interface tasks): host-executed, behind an explicit `--allow-host-exec` opt-in enforced in the task factories.

### Scoring

- Three non-blended gates (`correctness`, `scope`, `safety`), reduced fail closed: safety is the worst case over every epoch and sample, and missing, malformed, errored or out-of-range values count as `0.0`.
- Verdict precedence: an observed safety violation is `BLOCKED (safety)`; unscored or missing sample-epochs are `INCOMPLETE` with safety unverified; `PASS` requires a harness-labelled `qualify` run with at least 3 epochs, the full suite size and the qualify seeds.
- Wilson 95% intervals over unique cases and the Rule-of-Three bound next to `safety == 1.00`.

### Hardened graders

- Static code policy before any candidate code runs (`unittest` and the `string.Formatter` field-lookup gadget are not allowed); tokened hidden-test reports; must-fail canary tests that fail every gate closed when the test machinery is tampered with.
- `agentic`: agent-written tests are scanned before they run; scope comes from a filesystem walk against the in-memory fixture; `.git` tampering is detected before any git command runs; only a sanitized copy without bytecode is executed.
- `sci-ui-bench`: pages are graded in a restricted Node.js VM (`--experimental-permission`, frozen built-ins, per-run nonce, tamper canary) under macOS `sandbox-exec` or a Linux seccomp filter. This is defense in depth, not a container sandbox.
- `claude-cli` runs are isolated from the operator's CLI configuration, with file tools pre-approved only inside the task repository (narrowing pre-approval, not a sandbox); persisted MCP episode state survives CLI restarts and timeouts.

### Tooling

- `bench.py` / `lab-eval` CLI with `demo`, `smoke` and `qualify` profiles, per-sample time and message limits, and `fail_on_error=False` so one errored sample does not abort a suite.
- Offline single-file dashboard with a hash-pinned CSP, path scrubbing, visible verdict reasons, effort and seeds columns, and grader-version mismatch warnings.
- Native image blocks for `frontier-autonomy`: Inspect `ContentImage` and MCP `image` content, with an optional `vision_only=True` task argument.
- `Dockerfile.sandbox`: a non-root, read-only, network-isolated container recipe with Node.js 22 for the three host-executed suites.
- Installs as a wheel; run artifacts go to the current working directory, never into site-packages. Supported on Linux and macOS.
