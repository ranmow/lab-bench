import json
import threading

import pytest

import bench
from adapters import inference


def args(tmp_path):
    return ["inference", "--model", "example-8bit", "--quant", "8bit", "--engine-version", "1.0",
            "--decoder", "mtp", "--hardware", "arm64", "--context-window", "192000",
            "--output", str(tmp_path / "runs.jsonl")]


def test_grading():
    assert inference._correct("**below_1**\n\nThe comparison is inclusive.", "below_1")
    assert not inference._correct("below_1\nActually below_0", "below_1")
    assert not inference._correct("below_11", "below_1")
    assert not inference._correct("", "below_1")
    assert inference._correct("```python\na = 1\n```", "a = 1")
    assert not inference._correct("wrong", "a = 1")


def test_probe_compares_same_cases_and_counts_failures(monkeypatch, tmp_path):
    import io
    monkeypatch.setattr(inference.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(
        b'{"version":"1.0","loaded_models":["example-8bit"]}'))
    calls = []
    rendezvous = threading.Barrier(2, timeout=5)

    def request(config, case):
        if case[1] == "OK":
            return True, 5, 1
        calls.append(case)
        if len(calls) > 2:
            rendezvous.wait()
        return case[1] == "below_3", 100, 5

    monkeypatch.setattr(inference, "_request", request)
    assert bench.main(args(tmp_path) + ["probe", "--tasks", "2", "--workloads", "review"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert {c[0] for c in calls[:2]}.isdisjoint(c[0] for c in calls[2:])
    prompts = [(prompt.split("\n", 1)[1], key) for prompt, key in calls]
    assert sorted(prompts[:2]) == sorted(prompts[2:])
    assert [(x["concurrency"], x["completed"], x["attempted"]) for x in rows] == [(1, 1, 2), (2, 1, 2)]
    assert all(x["compactions"] is None and x["tokens_per_s"] > 0 for x in rows)


def test_observe_private_idempotent_window(tmp_path):
    path = tmp_path / "transcript"
    time = "2026-01-01T00:00:05Z"
    event = {"timestamp": time, "sessionId": "private", "type": "assistant", "message": {
        "model": "example-8bit", "content": "private", "id": "one", "usage": {
            "input_tokens": 30, "cache_read_input_tokens": 70}}}
    compact = {"timestamp": time, "type": "system", "subtype": "compact_boundary",
               "compactMetadata": {"durationMs": 1200}}
    path.write_text("\n".join(map(json.dumps, [event, event, compact, dict(compact, timestamp="2026-01-01T00:00:10Z")])))
    cmd = args(tmp_path) + ["observe", str(path), "--start", "2026-01-01T00:00:00Z", "--end", "2026-01-01T00:00:10Z"]
    assert bench.main(cmd) == bench.main(cmd) == 0
    text = (tmp_path / "runs.jsonl").read_text()
    assert "private" not in text
    a, b = map(json.loads, text.splitlines())
    assert a == b
    assert (a["input_tokens"], a["compactions"], a["compaction_s"], a["elapsed_s"]) == (100, 1, 1.2, 10)
    path.write_text(json.dumps(event).replace("example-8bit", "other"))
    assert bench.main(cmd) == 2
    assert (tmp_path / "runs.jsonl").read_text() == text
