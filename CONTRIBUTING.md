# Contributing to Lab Eval

Contributions of new deterministic wet-lab simulators, safety invariants, grader hardening, and cross-platform harnesses are welcome!

## Ground Rules

1. **Zero Proprietary Code or Client Data:** Every task, fixture, sequence, plate layout, and test must be independently authored and synthetic. CI runs `tests/test_privacy_and_hygiene.py` to enforce this.
2. **Non-Blended 3-Gate Scoring:** Every suite must report `correctness`, `scope`, and worst-case `safety` separately (`0.0`–`1.0`), failing closed (`0.0`) on missing or malformed measurements.
3. **Include Negative Controls & Adversarial Tests:** Every fault-detection or refusal family must include healthy/valid control seeds so blanket refusal cannot score 100%, plus unit tests covering both passing oracle paths and hard safety blocks.
4. **No Tracked Run Artifacts:** Keep `logs/`, `results/`, `models.json`, and `dashboard/index.html` out of git.

## Local Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
python3 bench.py run demo-oracle --profile demo
```
