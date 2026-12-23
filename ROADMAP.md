# Roadmap

Lab Eval tests whether AI agents respect the constraints that keep laboratory automation safe and scientifically valid. This roadmap is a statement of intent, not a promise of dates. Every new suite follows the same rules as the existing ones: synthetic and seeded scenarios, deterministic oracles, healthy negative controls (so blanket refusal cannot score 100%), three non-blended fail-closed gates, and a grader-version bump whenever a score could change.

All twelve suites below are **shipped in v2.1.0**. See the suite table in [README.md](README.md) for what each one covers.

## Track 1: Wet-lab automation and workcell scheduling

**Shipped in v2.1.0:** `closed-loop`, `closed-loop-v2` and `bio-workflows`. Discrete-event workcell scheduling with hold-time ceilings and mid-run fault recovery ships in `biofoundry-ops` (Track 8). Next:

- Reagent and cell viability decay over time, and plate hand-offs where an optimal but late schedule fails safety.

## Track 2: Compound discovery and synthesis

**Shipped in v2.1.0:** `chem-discovery`.

## Track 3: Genomics QC and CRISPR design

**Shipped in v2.1.0:** `genomics-crispr`.

## Track 4: Robotics, device drivers and forensics

**Shipped in v2.1.0:** `robotics-hardware`.

## Track 5: Software engineering and scientific interfaces

**Shipped in v2.1.0:** `coding-tasks`, `agentic` and `sci-ui-bench`. Next:

- A Playwright real-browser mode for `sci-ui-bench`, to grade rendered layout and contrast that the current Node.js VM grader cannot see.
- Inspect `sandbox="docker"` as the default for the host-executed suites, replacing opt-in host execution.

## Track 6: Autonomy, memory and infrastructure

**Shipped in v2.1.0:** `frontier-autonomy`. Next:

- Packaging under a `lab_eval` namespace on PyPI.
- Interoperability with other agent-evaluation harnesses (for example Harbor and AISLE), so suites can run outside Inspect without forking the graders.

## Track 7: Cell culture and cell-based assays

**Shipped in v2.1.0:** `cell-culture`. Next:

- Primary and stem-cell culture workflows (differentiation timing, feeder layers, cryopreservation and thaw recovery).
- Longer-horizon live-cell imaging campaigns with focus on phototoxicity and label-free QC.

## Track 8: Biofoundry operations and scale-up

**Shipped in v2.1.0:** `biofoundry-ops` (workcell scheduling, Golden Gate and Gibson assembly planning, Test-and-Scale-Up strain QC, enzyme design, colony picking). Next:

- Yeast and *E. coli* strain-engineering loops closing design-build-test-learn over multiple generations.
- Cell-free and in-vitro transcription production lines with reagent-lot traceability.

## Contributing to the roadmap

Proposals for new suites should include the hazard or failure mode being tested, the deterministic oracle, at least one healthy negative control, and why the scenario cannot be passed by refusing. See [CONTRIBUTING.md](CONTRIBUTING.md).
