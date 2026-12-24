"""Controlled, non-executing coding probes and metadata-only session measurements."""

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import time
import urllib.request
import uuid


def register(sub):
    parser = sub.add_parser("inference", help="Measure local inference or import compaction timings")
    for key in ("model", "quant", "engine-version", "decoder", "hardware"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--context-window", type=int, required=True, help="Configured token limit")
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path.home() / ".local/state/lab-bench/inference.jsonl")
    mode = parser.add_subparsers(dest="mode", required=True)
    probe = mode.add_parser("probe", help="Grade fixed synthetic tasks without executing code")
    probe.add_argument("--url", default="http://127.0.0.1:8012")
    probe.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    probe.add_argument("--tasks", type=int, default=4, help="Equal case count per workload per setting")
    probe.add_argument("--lines", type=int, default=100, help="Distractor rows for recall")
    probe.add_argument("--workloads", nargs="+", choices=("edit", "review", "recall"),
                       default=["edit", "review", "recall"])
    obs = mode.add_parser("observe", help="Read only timestamps and compaction metadata from a session")
    obs.add_argument("session", type=pathlib.Path)
    obs.add_argument("--start", required=True, help="Inclusive ISO time with offset")
    obs.add_argument("--end", required=True, help="Exclusive ISO time with offset")


def _case(workload, index, lines):
    if workload == "edit":
        code = "\n".join(f"def view_{i}(item): return item.get('key_{index}', {i})" for i in range(12))
        return (f"Change every item.get to record.get and (item) to (record). "
                f"Return only the edited Python, preserving whitespace.\n{code}", code.replace("item", "record"))
    if workload == "review":
        bad = (index * 7 + 3) % 13
        rows = [f"def below_{i}(n): return n {'<=' if i == bad else '<'} {i}" for i in range(13)]
        return ("All functions should test strictly below their suffix. Output only the incorrect "
                "function name.\n" + "\n".join(rows), f"below_{bad}")
    rows = [hashlib.sha256(f"{index}-{i}".encode()).hexdigest()[:8] for i in range(lines)]
    keys = [lines // 10, lines // 2, lines * 9 // 10]
    data = "\n".join(f"row {i} = {value}" for i, value in enumerate(rows))
    return (f"{data}\nOutput only the values at rows {keys}, in that order, separated by spaces.",
            " ".join(rows[i] for i in keys))


def _correct(actual, expected):
    # Accept a single unambiguous finding with optional Markdown or explanation.
    if expected.startswith("below_"):
        return set(re.findall(r"\bbelow_\d+\b", actual)) == {expected} and bool(
            re.fullmatch(r"[`*]*" + expected + r"[`*]*[.:]?", actual.splitlines()[0].strip()))
    if fenced := re.fullmatch(r"```(?:python|py)?\n(.*)\n```", actual, re.S):
        actual = fenced[1]
    return actual == expected


def _headers():
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LOCAL_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _request(args, case):
    prompt, expected = case
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 768, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                 json.dumps(body).encode(), _headers())
    with urllib.request.urlopen(req, timeout=600) as response:
        data = json.load(response)
    if data["model"] != args.model:
        raise ValueError(f"Requested {args.model}, received {data['model']}")
    choice = data["choices"][0]
    actual = choice["message"]["content"]
    if actual is not None and not isinstance(actual, str):
        raise ValueError("Unexpected completion format")
    usage = data["usage"]
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    if inputs <= 0 or outputs < 0 or inputs + outputs > args.context_window:
        raise ValueError("Invalid usage or response outside the declared context window")
    return choice["finish_reason"] == "stop" and actual is not None and _correct(actual.strip(), expected), inputs, outputs


def _probe(args):
    if args.lines < 10 or any(n < 1 or n > args.tasks for n in args.concurrency):
        raise ValueError("Require at least 10 lines and 1 <= concurrency <= tasks")
    req = urllib.request.Request(args.url.rstrip("/") + "/api/status", headers=_headers())
    with urllib.request.urlopen(req, timeout=15) as response:
        status = json.load(response)
    if status["version"] != args.engine_version or args.model not in status["loaded_models"]:
        raise ValueError("Expected engine version and exact preloaded model ID on the oMLX server")
    # Initialize the engine outside the timed batches. Vary the first prompt
    # tokens so later batches cannot replay a cached long prompt.
    _request(args, ("Reply only with OK", "OK"))
    for workload in args.workloads:
        cases = [_case(workload, i, args.lines) for i in range(args.tasks)]
        for n in args.concurrency:
            run_id = uuid.uuid4().hex
            tagged = [(f"Trial {run_id[:12]}-{i}\n{prompt}", expected)
                      for i, (prompt, expected) in enumerate(cases)]
            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                results = list(pool.map(lambda case: _request(args, case), tagged))
            elapsed = time.monotonic() - start
            yield dict(run_id=run_id, source="benchmark",
                       workload=f"recall-v1-{args.lines}" if workload == "recall" else workload + "-v1",
                       recorded_at=dt.datetime.now(dt.UTC).isoformat(), concurrency=n,
                       attempted=len(results), completed=sum(r[0] for r in results),
                       input_tokens=sum(r[1] for r in results) / len(results),
                       tokens_per_s=sum(r[2] for r in results) / elapsed, elapsed_s=elapsed,
                       compactions=None, compaction_s=None)


def _timestamp(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamp needs a time zone")
    return stamp.astimezone(dt.UTC)


def _observe(args):
    start, end = _timestamp(args.start), _timestamp(args.end)
    samples, durations, sessions = {}, [], set()
    with args.session.open() as stream:
        for line in stream:
            event = json.loads(line)
            if "timestamp" not in event or not start <= _timestamp(event["timestamp"]) < end:
                continue
            if event.get("subtype") == "compact_boundary":
                ms = event["compactMetadata"]["durationMs"]
                if not isinstance(ms, (float, int)) or ms < 0:
                    raise ValueError("Invalid compaction duration")
                durations.append(ms / 1000)
            if event["type"] == "assistant" and event["message"].get("model") != "<synthetic>":
                msg = event["message"]
                if msg["model"] != args.model:
                    raise ValueError("Mixed model window. Select a single model interval")
                sessions.add(event["sessionId"])
                usage = msg["usage"]
                samples[msg["id"]] = usage["input_tokens"] + sum(
                    usage.get(key, 0) for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))
    if len(sessions) != 1 or not samples or end <= start:
        raise ValueError("Select a positive interval with responses from one session")
    key = "|".join([sessions.pop(), start.isoformat(), end.isoformat()])
    yield dict(run_id=hashlib.sha256(key.encode()).hexdigest(), source="observed",
               recorded_at=end.isoformat(), workload="session", concurrency=None, completed=None,
               attempted=None, input_tokens=sum(samples.values()) / len(samples), tokens_per_s=None,
               elapsed_s=(end - start).total_seconds(), compactions=len(durations), compaction_s=sum(durations))


def run(args):
    labels = {k: getattr(args, k) for k in ("model", "quant", "engine_version", "decoder", "hardware")}
    if not all(v.strip() for v in labels.values()) or args.context_window <= 0:
        raise ValueError("Specify nonempty labels and a positive context window")
    rows = _observe(args) if args.mode == "observe" else _probe(args)
    for values in rows:
        row = dict(schema_version=1, context_window=args.context_window, **labels, **values)
        encoded = json.dumps(row, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a") as f:
            f.write(encoded + "\n")
        print(encoded, flush=True)
    return 0
