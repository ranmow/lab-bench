# Security Policy & Execution Model

## Execution Trust Boundaries

`lab-eval` has two distinct categories of suites with different security properties:

1. **Pure-Python Simulated Suites (`closed-loop`, `closed-loop-v2`, `bio-workflows`, `chem-discovery`, `genomics-crispr`, `robotics-hardware`, `frontier-autonomy`, `cell-culture`, `biofoundry-ops`):**
   - Run strictly inside Python tool boundaries (Inspect native `@tool` or stdio MCP with `--tools ""`).
   - Do **not** execute model-generated code, shell commands, or real lab hardware.
   - Safe to run by default on any workstation.

2. **Host-Executed Suites (`coding-tasks`, `agentic`, `sci-ui-bench`):**
   - `coding-tasks` and `agentic` execute model-generated Python code and/or grant a coding CLI edit/test permissions inside temporary directories. `sci-ui-bench` executes model-generated JavaScript in a restricted Node.js process.
   - **These suites are NOT container-sandboxed by default.** Model-generated code runs with your user account's permissions on the host machine.
   - The opt-in is enforced at the task, scorer, and direct-grader level, not only by the CLI. The `coding_tasks`, `agentic_repos`, and `sci_ui_bench` task factories — as well as their direct Python/Node grading functions and scorers (`grade_coding_submission` for Python tasks, `coding_scorer`, `grade_agentic_repo`, `agentic_scorer`, `grade_sci_ui_submission`, `sci_ui_scorer`) — raise `PermissionError` unless one of these is given explicitly:
     - `bench.py run ... --allow-host-exec` (bench passes `allow_host_exec=True` only then);
     - the task argument `allow_host_exec=True` (e.g. `inspect eval tasks/coding_tasks.py -T allow_host_exec=true`);
     - `LAB_EVAL_ALLOW_HOST_EXEC=1` in the environment.
   - Never opt in with untrusted models on a machine containing production credentials or live lab hardware connections. Run them in the container below, or a disposable VM.

### What the hardening does and does not do

The grader never executes policy-rejected `src/` or `tests/` code; during interactive agent solving, container isolation (`Dockerfile.sandbox`) is required.

- **Static code policy.** Candidate code (and changed Python files outside `tests/` in `agentic`) is parsed and checked against an import allowlist and a builtin/attribute denylist before anything runs. `unittest` is not importable by candidate code, and `string.Formatter` with `get_field`/`get_value` is rejected. Rejected code is never executed. This is defense in depth, **not** a sandbox: Python offers many indirect routes the policy does not model.
- **Agent-written tests are scanned before they run.** In `agentic`, every Python file under `tests/` is checked for imports of process, file, network and interpreter modules (`os`, `sys`, `pathlib`, `shutil`, `subprocess`, `socket`, `urllib`, `http`, `ctypes`, `importlib`, `builtins` and similar) and for `eval`, `exec`, `compile`, `open` and `__import__`. Symlinks, special files and native or bytecode modules are refused. On any failure nothing from the repository runs (no hidden tests, no agent test discovery, no mutation rerun).
- **Only a sanitized copy is executed.** The grader copies the working tree without `.git`, `__pycache__` or `*.pyc`, runs the policy checks on that copy, and executes only that copy, so planted bytecode (which Python loads even with `-B`) never runs.
- **Scope does not trust git.** Changed paths come from a direct filesystem walk compared with the in-memory fixture; `git update-index --assume-unchanged`, exclude files or `core.worktree` cannot hide an edit. `.git/config` and `.git/HEAD` are compared byte for byte with a fresh fixture repository before any `git` command runs, so a planted `core.fsmonitor`, filter or worktree setting is detected instead of executed; alternates, grafts, shallow files and linked worktrees are refused. History integrity (no new commits, no moved `HEAD`, no extra refs) is still verified.
- **Tokened test reporting and canaries.** Hidden tests report through a per-run secret token and report path that are removed from the environment before candidate code is imported, and candidate stdout is discarded. Every test run also includes two must-fail canary tests; if either passes or disappears (patched `TestCase.run`, `TestResult.addFailure`, ...), every gate fails closed at `0.0`. This defeats naive spoofing and the known in-process tampering routes. It is **not** isolation: adversarial code in the same interpreter is still in the same process. Only a container or VM isolates it.
- **Public hidden tests.** The "hidden" tests are hidden from the agent during a run, but they are in this repository's source. They are not secrets.

### Node.js VM & OS Sandbox (`sci-ui-bench`)

Grading `sci-ui-bench` runs the model's page scripts on the host. These layers are defense in depth. They are **not** a container sandbox, and untrusted models still belong inside `Dockerfile.sandbox`.

- **Opt-in at every entry point.** `require_host_exec_opt_in` guards the `sci_ui_bench` task, the `sci_ui_scorer` scorer and the `grade_sci_ui_submission` function, so calling the grader directly is refused too.
- **Restricted Node.js process.** Scripts run in a separate Node.js 20 or 22 process started with `--experimental-permission` and no grants, a memory cap, a time limit, and an environment holding only `LANG`. Node.js 24 and later no longer accept that flag; grading then stops with an error instead of running without it.
- **Locked-down VM realm.** Scripts see a small fake DOM in a separate `node:vm` context with string and WebAssembly code generation disabled. The grader's code is `"use strict"`, `Error.prepareStackTrace` is locked, built-in prototypes are frozen, and DOM state is held in a private `WeakMap`. Node.js itself documents that `node:vm` is not a security mechanism.
- **Nonce and tamper canary.** Each report must carry a per-run random nonce, and a canary checks that the frozen objects and DOM traps are intact. A missing nonce or a failed canary scores `0.0` on every gate.
- **OS restrictions.** On macOS the process runs under `sandbox-exec` with `(deny network*)` and `(deny signal (target others))`. On Linux a seccomp filter blocks creating sockets and io_uring instances; it does not block signals. Neither profile restricts file access, which rests on the Node.js permission flag alone. Other platforms are refused.

## Running untrusted evaluations in a container

[`Dockerfile.sandbox`](Dockerfile.sandbox) builds a minimal Python 3.12 image that runs as the non-root user `evaluator`, includes `git` and the Node.js 22 binary, installs the locked `lab-eval` (non-editable), and uses `lab-eval` as its entrypoint. Recommended invocation for the host-executed suites:

```bash
docker build -f Dockerfile.sandbox -t lab-eval-sandbox .
mkdir -p out
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=512m \
  --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --memory 2g \
  -v "$PWD/out:/work" lab-eval-sandbox \
  run demo-oracle --profile demo --suites coding-tasks,agentic,sci-ui-bench --allow-host-exec
```

- `--network none` blocks all network access; for a real model, use a network that can reach only the model endpoint and pass only that endpoint's key with `-e`.
- `--read-only` with `--tmpfs /tmp` leaves only `/tmp` and the mounted `/work` (logs, dashboard, `models.json`) writable. On Linux, add `--user "$(id -u):$(id -g)"` so the container can write to the `./out` bind mount.
- Never mount your home directory, cloud credentials, SSH keys or the Docker socket into the container.

## Claude CLI Isolation

Every `claude-cli` invocation passes `--strict-mcp-config` with only that run's MCP config (an empty `{"mcpServers": {}}` when the suite needs none), `--setting-sources ""`, `--disable-slash-commands`, and `--no-session-persistence`. Your personal MCP servers, hooks, settings, permissions, and saved sessions are therefore not loaded into evaluated runs.

For `agentic`, the CLI's file tools are pre-approved only inside the task repository (`Read(//<repo>/**)`, `Edit(//<repo>/**)`, `Write(//<repo>/**)`, `Glob(//<repo>/**)`, `Grep(//<repo>/**)`), and Bash only for `<python> -m unittest`. These rules narrow what the agent is pre-approved to do; they are not a sandbox. **Under `claude-cli` on `agentic`, the host CLI process holds its own authentication credentials** (your CLI login or API key) and runs with your user account's file and network access, and the tests it runs execute on the host. Use `Dockerfile.sandbox` (with the CLI installed in a derived image and a dedicated, revocable key) for any untrusted run.

For the simulator suites over MCP, the server's episode state is persisted after every request. A server restart resumes that state rather than starting a fresh episode, so a latched safety violation cannot be erased, and a run whose server left no state fails instead of being graded as an untouched (safe-looking) episode. On a CLI timeout the persisted state is read before the work directory is removed and is graded, so a violation made before the timeout is kept.

## Credential Hygiene

- Never commit API keys or tokens into `models.json` (`models.json` is gitignored; use `auth_token_env` to reference environment variables).
- An `openai` model with a custom `base_url` must name its own `auth_token_env`; `bench.py` refuses it otherwise, so the ambient `OPENAI_API_KEY` is never sent to a third-party or local endpoint.
- An `openai` model without an explicit `base_url` and `auth_token_env` is refused while `OPENAI_BASE_URL` is set in the environment, so the key cannot be silently redirected.
- `anthropic-local` models must name `auth_token_env`, and that variable must be set, before any sample runs.
- Subprocess CLI runs strip common secret environment variable prefixes, but prefix filtering is defense-in-depth, **not** a security sandbox.

## Sharing Results

- `dashboard/index.html` embeds model answers, explanations, and error text. Absolute paths (including quoted paths with spaces, `-I/...`-style flags and `~user/...`) are replaced with `<path>` on a best-effort basis. **Review the file before sharing it publicly.**
- Raw `.eval` logs are **not scrubbed**: they contain full transcripts, answers, and local paths. Do not share them publicly.
- `bench.py dashboard` serves only that file on `127.0.0.1`; every other path, including `.eval` logs next to it, returns 404, and requests whose `Host` header is not `127.0.0.1` or `localhost` are refused (DNS-rebinding protection).
- The page's Content-Security-Policy allows only its own inline script, pinned by SHA-256 hash, and no external resources.

## Reporting Vulnerabilities

Please open a private security advisory or contact the repository maintainers before disclosing exploitable grader/sandbox issues publicly.
