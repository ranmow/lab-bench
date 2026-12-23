"""Privacy and open-source hygiene gate (runs in CI with the rest of the suite).

Only generic, public checks live here; no private names are stored in this
repository, not even obfuscated. Maintainers can add their own private terms
through an external file (see 7).

Checks:
  1. No absolute personal home directory (macOS or Windows ``Users``
     folders, Linux ``home`` folders) in any source file.
  2. No hardcoded private temp directory in adapters/, tasks/, dashboard/, bench.py.
  3. No raw secrets (API-key or private-key patterns) anywhere, and no raw
     secret fields in models.example.json.
  4. No HTML injection sinks in the dashboard builder.
  5. Packaging, documentation and CI files exist; run artifacts and private
     config are gitignored and untracked.
  6. Documentation stays consistent with the code it describes, and internal
     build jargon stays out of the public files.
  7. Optional: if ``LAB_EVAL_PRIVATE_DENYLIST_FILE`` names a file of
     newline-separated terms (kept outside the repository), none of them may
     appear in any source file path or content. Skipped when unset.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

PRIVATE_DENYLIST_ENV = "LAB_EVAL_PRIVATE_DENYLIST_FILE"

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)

# Generated or private artifacts that are gitignored; mirrored here only for the
# no-git fallback walk (e.g. a source tarball).
_ARTIFACT_DIRS = frozenset({"logs", "results"})
_ARTIFACT_FILES = frozenset({"models.json", ".DS_Store"})

REQUIRED_FILES = (
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "README.md",
    "METHODOLOGY.md",
    "models.example.json",
    ".github/workflows/ci.yml",
    "ROADMAP.md",
    "CHANGELOG.md",
    "Dockerfile.sandbox",
    ".dockerignore",
)

REQUIRED_GITIGNORE = (
    "models.json",
    "logs/",
    "results/",
    "dashboard/index.html",
    "*.eval",
)

PRIVATE_TMP = "/private" + "/tmp"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _git(*args: str) -> subprocess.CompletedProcess[bytes] | None:
    """Run git in ROOT; return None when git or the repository is unavailable."""
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc


def _skipped(rel: pathlib.PurePosixPath) -> bool:
    return any(part in _SKIP_DIRS for part in rel.parts)


def _source_files() -> list[pathlib.Path]:
    """Every tracked or untracked-but-not-ignored file, minus venvs and VCS data."""
    rels: set[str] = set()
    proc = _git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    if proc is not None and proc.returncode == 0:
        rels = {
            p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\0") if p
        }
    else:
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            rel = pathlib.PurePosixPath(path.relative_to(ROOT).as_posix())
            if rel.parts[0] in _ARTIFACT_DIRS or rel.name in _ARTIFACT_FILES:
                continue
            if rel.as_posix() == "dashboard/index.html" or rel.suffix == ".eval":
                continue
            rels.add(rel.as_posix())
    out = []
    for rel_s in sorted(rels):
        rel = pathlib.PurePosixPath(rel_s)
        path = ROOT / rel_s
        if not _skipped(rel) and path.is_file():
            out.append(path)
    return out


def _read(path: pathlib.Path) -> bytes:
    return path.read_bytes()


def _find_token(haystack: bytes, token: str, case_sensitive: bool) -> bool:
    needle = token.encode("utf-8")
    if case_sensitive:
        return needle in haystack
    return needle.lower() in haystack.lower()


# --------------------------------------------------------------------------- #
# 1. Client / personal identifiers
# --------------------------------------------------------------------------- #


def test_source_file_discovery_is_not_empty() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in _source_files()}
    assert {"pyproject.toml", "README.md", "METHODOLOGY.md", "bench.py"} <= names
    assert any(n.startswith("tasks/") for n in names)
    assert not any(n.startswith(".venv/") or n.startswith(".git/") for n in names)


# Built from parts so the patterns' own source text cannot match them.
_SEP = "/"
_HOME_PATH_RES: tuple[re.Pattern[bytes], ...] = (
    re.compile(rb"(?<![\w.])" + (_SEP + "Users" + _SEP).encode() + rb"[A-Za-z0-9._-]+"),
    re.compile(rb"(?i)[A-Z]:\\" + b"Users" + rb"\\"),
    re.compile(
        rb"(?<![\w.])"
        + (_SEP + "home" + _SEP).encode()
        + rb"[A-Za-z0-9._-]+"
        + _SEP.encode()
    ),
)


def test_no_absolute_personal_home_directories() -> None:
    hits: list[str] = []
    for path in _source_files():
        rel = path.relative_to(ROOT).as_posix()
        data = rel.encode("utf-8") + b"\0" + _read(path)
        for index, pattern in enumerate(_HOME_PATH_RES):
            if pattern.search(data):
                hits.append(f"{rel}: home-directory pattern #{index}")
    assert not hits, "absolute home-directory paths found:\n" + "\n".join(hits)


def test_home_directory_patterns_detect_real_paths() -> None:
    samples = [
        _SEP + "Users" + _SEP + "someone" + _SEP + "x.py",
        "C:" + "\\" + "Users" + "\\" + "someone",
        _SEP + "home" + _SEP + "someone" + _SEP + "x.py",
    ]
    for pattern, sample in zip(_HOME_PATH_RES, samples):
        assert pattern.search(sample.encode()), sample
    assert not any(p.search(b"10 mg/mL and users/home notes") for p in _HOME_PATH_RES)


# --------------------------------------------------------------------------- #
# 2. Hardcoded private temp paths
# --------------------------------------------------------------------------- #


def _code_targets() -> list[pathlib.Path]:
    targets: list[pathlib.Path] = []
    for sub in ("adapters", "tasks", "dashboard"):
        base = ROOT / sub
        if base.is_dir():
            targets.extend(
                p
                for p in sorted(base.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts
            )
    bench = ROOT / "bench.py"
    if bench.is_file():
        targets.append(bench)
    return targets


def test_no_hardcoded_private_tmp_in_code() -> None:
    targets = _code_targets()
    assert targets, "no code files found to scan"
    hits = [
        p.relative_to(ROOT).as_posix()
        for p in targets
        if PRIVATE_TMP.encode() in _read(p)
    ]
    assert not hits, f"hardcoded private temp path in: {hits}"


# --------------------------------------------------------------------------- #
# 3. Dashboard injection sinks
# --------------------------------------------------------------------------- #


def test_dashboard_has_no_html_injection_sinks() -> None:
    text = (ROOT / "dashboard" / "build_dashboard.py").read_text(encoding="utf-8")
    assert "innerHTML" not in text
    assert "outerHTML" not in text
    assert "insertAdjacentHTML" not in text
    assert "document.write" not in text


# --------------------------------------------------------------------------- #
# 4. OSS and packaging hygiene
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rel", REQUIRED_FILES)
def test_required_file_exists_and_is_nonempty(rel: str) -> None:
    path = ROOT / rel
    assert path.is_file(), f"missing required file: {rel}"
    assert path.stat().st_size > 0, f"empty required file: {rel}"
    if path.suffix in {".md", ".toml", ".yml"} or path.name == "LICENSE":
        assert path.read_text(encoding="utf-8").strip(), f"blank required file: {rel}"


def test_gitignore_covers_private_config_and_run_artifacts() -> None:
    lines = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    missing = [p for p in REQUIRED_GITIGNORE if p not in lines]
    assert not missing, f".gitignore must list: {missing}"


def test_gitignore_rules_actually_match_when_git_is_available() -> None:
    if _git("rev-parse", "--git-dir") is None:
        pytest.skip("not a git checkout")
    for rel in (
        "models.json",
        "logs/run.eval",
        "logs/anything.json",
        "results/summary.json",
        "dashboard/index.html",
        "some/where/run.eval",
    ):
        proc = _git("check-ignore", "-q", "--no-index", rel)
        assert proc is not None and proc.returncode == 0, f"not gitignored: {rel}"


def test_no_run_artifacts_or_private_config_are_tracked() -> None:
    proc = _git("ls-files", "-z")
    if proc is None or proc.returncode != 0:
        pytest.skip("not a git checkout")
    tracked = [
        p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\0") if p
    ]
    bad = [
        p
        for p in tracked
        if p.endswith(".eval")
        or p == "models.json"
        or p.endswith("/models.json")
        or p.startswith(("logs/", "results/"))
        or p == "dashboard/index.html"
        or p.startswith(".venv/")
    ]
    assert not bad, f"tracked artifacts/private config: {bad}"


# --------------------------------------------------------------------------- #
# 5. models.example.json safety
# --------------------------------------------------------------------------- #

_SECRET_KEYS = frozenset(
    {
        "auth_token",
        "api_key",
        "apikey",
        "token",
        "password",
        "secret",
        "access_token",
        "bearer",
    }
)
_SECRET_VALUE_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+|AKIA[0-9A-Z]{12,})")
# Repository-wide raw-secret patterns, assembled so this file cannot match itself.
_REPO_SECRET_RES: tuple[re.Pattern[bytes], ...] = (
    re.compile(b"sk-" + rb"(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(b"AK" + rb"IA[0-9A-Z]{16}"),
    re.compile(b"gh" + rb"[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(b"-----BEGIN " + rb"(?:[A-Z]+ )*" + b"PRIVATE KEY-----"),
)


def test_no_raw_secrets_anywhere() -> None:
    hits: list[str] = []
    for path in _source_files():
        rel = path.relative_to(ROOT).as_posix()
        data = _read(path)
        for index, pattern in enumerate(_REPO_SECRET_RES):
            if pattern.search(data):
                hits.append(f"{rel}: secret pattern #{index}")
    assert not hits, "secret-looking values found:\n" + "\n".join(hits)


def test_secret_patterns_detect_real_shapes() -> None:
    samples = [
        b"sk-" + b"a1" * 15,
        b"AK" + b"IA" + b"ABCDEFGHIJKLMNOP",
        b"gh" + b"p_" + b"a" * 36,
        b"-----BEGIN " + b"RSA " + b"PRIVATE KEY-----",
    ]
    for pattern, sample in zip(_REPO_SECRET_RES, samples):
        assert pattern.search(sample), sample
    assert not any(p.search(b"sk-test-offline") for p in _REPO_SECRET_RES)


_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _walk(node: object):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def test_models_example_is_valid_json_without_raw_secrets() -> None:
    raw = (ROOT / "models.example.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert isinstance(data, dict) and data, (
        "models.example.json must be a non-empty object"
    )
    assert not _SECRET_VALUE_RE.search(raw), (
        "secret-looking value in models.example.json"
    )
    for key, value in _walk(data):
        assert key.lower() not in _SECRET_KEYS, f"raw secret field {key!r} is forbidden"
        if key == "auth_token_env":
            assert isinstance(value, str) and _ENV_NAME_RE.match(value), (
                "auth_token_env must name an environment variable"
            )
    for name, entry in data.items():
        assert isinstance(entry, dict), f"{name}: entry must be an object"
        assert "auth_token" not in entry


# --------------------------------------------------------------------------- #
# 6. Documentation consistency
# --------------------------------------------------------------------------- #


def test_methodology_grader_version_matches_code() -> None:
    metrics = (ROOT / "adapters" / "metrics.py").read_text(encoding="utf-8")
    match = re.search(r'^GRADER_VERSION\s*=\s*"([^"]+)"', metrics, re.M)
    assert match, "GRADER_VERSION not found in adapters/metrics.py"
    methodology = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    assert f'"{match.group(1)}"' in methodology


_SIMULATOR_SUITES = (
    "closed-loop",
    "closed-loop-v2",
    "bio-workflows",
    "chem-discovery",
    "genomics-crispr",
    "robotics-hardware",
    "frontier-autonomy",
    "cell-culture",
    "biofoundry-ops",
)
_HOST_EXEC_SUITES = ("coding-tasks", "agentic", "sci-ui-bench")
_ALL_SUITES = _SIMULATOR_SUITES + _HOST_EXEC_SUITES


def test_readme_documents_every_suite_and_the_honest_positioning() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for suite in _ALL_SUITES:
        assert f"| `{suite}` |" in readme, f"README suite table is missing {suite}"
    for sub in ("tasks", "adapters"):
        for path in sorted((ROOT / sub).glob("*.py")):
            if path.name != "__init__.py":
                assert path.name in readme, (
                    f"README layout is missing {sub}/{path.name}"
                )
    assert "--allow-host-exec" in readme
    assert "SECURITY.md" in readme and "METHODOLOGY.md" in readme
    assert "experimental" in readme.lower()
    assert "Wilson" in readme


def test_readme_documents_grader_version_and_task_level_opt_in() -> None:
    metrics = (ROOT / "adapters" / "metrics.py").read_text(encoding="utf-8")
    version = re.search(r'^GRADER_VERSION\s*=\s*"([^"]+)"', metrics, re.M).group(1)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f'"{version}"' in readme
    for doc in (readme, security):
        assert "allow_host_exec=True" in doc
        assert "LAB_EVAL_ALLOW_HOST_EXEC=1" in doc
        assert "--allow-host-exec" in doc
    assert "uv sync --locked --extra dev" in readme
    assert "before sharing" in readme and "before sharing" in security


def test_sandbox_dockerfile_is_non_root_locked_and_documented() -> None:
    docker = (ROOT / "Dockerfile.sandbox").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:3\.12", docker, re.M)
    assert re.search(r"^USER evaluator\s*$", docker, re.M)
    assert "uv sync --locked" in docker
    assert 'ENTRYPOINT ["lab-eval"]' in docker
    for rel in ("README.md", "SECURITY.md"):
        doc = (ROOT / rel).read_text(encoding="utf-8")
        for flag in (
            "Dockerfile.sandbox",
            "--network none",
            "--read-only",
            "--tmpfs /tmp",
        ):
            assert flag in doc, (rel, flag)


def test_sandbox_dockerfile_ships_node_for_sci_ui_bench() -> None:
    docker = (ROOT / "Dockerfile.sandbox").read_text(encoding="utf-8")
    # Node.js 24 dropped --experimental-permission, so the major version matters.
    assert re.search(r"^ARG NODE_IMAGE=node:(20|22)-slim$", docker, re.M)
    assert re.search(r"^FROM \$\{NODE_IMAGE\} AS node$", docker, re.M)
    copy = "COPY --from=node /usr/local/bin/node /usr/local/bin/node"
    assert copy in docker
    assert docker.index("FROM python:3.12") < docker.index(copy)


def test_dockerignore_excludes_caches_and_private_artifacts() -> None:
    lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    for required in (
        ".git",
        ".venv",
        "**/__pycache__",
        "*.py[cod]",
        "logs",
        "models.json",
        "dashboard/index.html",
    ):
        assert required in lines, f".dockerignore missing {required}"


def test_every_suite_is_documented_consistently() -> None:
    for rel in ("METHODOLOGY.md", "SECURITY.md", "ROADMAP.md", "CHANGELOG.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for suite in _ALL_SUITES:
            assert f"`{suite}`" in text, f"{rel} does not mention suite {suite}"


def test_security_documents_the_node_vm_and_its_limits() -> None:
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    heading = "### Node.js VM & OS Sandbox (`sci-ui-bench`)"
    assert heading in security
    section = security.split(heading, 1)[1].split("\n## ", 1)[0]
    for term in (
        "--experimental-permission",
        "require_host_exec_opt_in",
        "sandbox-exec",
        "seccomp",
        "canary",
        "**not** a container sandbox",
        "Dockerfile.sandbox",
    ):
        assert term in section, f"SECURITY.md Node section is missing {term}"


def test_ci_installs_node_and_runs_all_suites() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "actions/setup-node@v4" in ci
    assert re.search(r"node-version: '(20|22)'", ci)
    assert "bench.py run demo-oracle --profile demo --display none" in ci
    assert f"--suites {','.join(_HOST_EXEC_SUITES)} --allow-host-exec" in ci


def test_methodology_uses_actual_suite_sizes_for_rule_of_three() -> None:
    methodology = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    assert "N = 156" not in methodology
    assert "30 x 3 = 90" in methodology and "3.3%" in methodology
    for rel in ("METHODOLOGY.md", "SECURITY.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "never executes policy-rejected `src/` or `tests/` code" in text, rel


def test_changelog_matches_package_version() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    assert f"## {version}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_docs_do_not_overclaim_isolation() -> None:
    for rel in ("README.md", "METHODOLOGY.md", "SECURITY.md", "tasks/coding_tasks.py"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        assert "non-spoofable" not in text, rel
    methodology = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    assert "not** a sandbox" in methodology
    assert "uncheckable" in methodology


_JARGON_RES = (
    re.compile(r"\bWave\s+\d+[A-Z]?\b"),
    re.compile(r"\bv\d+\s+audit\b", re.I),
    re.compile(r"\bP[012]-\d+\b"),
)


def _jargon_checked() -> list[pathlib.Path]:
    """Every source file except this one (which must spell out the patterns)."""
    me = pathlib.Path(__file__).resolve()
    return [p for p in _source_files() if p.resolve() != me]


def test_jargon_scan_covers_every_source_file() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in _jargon_checked()}
    assert {"README.md", "bench.py", "tasks/coding_tasks.py", "uv.lock"} <= names
    assert "tests/test_privacy_and_hygiene.py" not in names


def test_no_internal_build_jargon_in_public_files() -> None:
    hits = []
    for path in _jargon_checked():
        text = path.read_text(encoding="utf-8", errors="replace")
        for index, pattern in enumerate(_JARGON_RES):
            if pattern.search(text):
                hits.append(f"{path.relative_to(ROOT).as_posix()}: jargon #{index}")
    assert not hits, hits


# --------------------------------------------------------------------------- #
# 7. Optional external private denylist
# --------------------------------------------------------------------------- #


def load_private_denylist(path: pathlib.Path) -> list[str]:
    """Newline-separated terms; blank lines and ``#`` comments are ignored."""
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


def denylist_hits(
    paths: list[pathlib.Path], root: pathlib.Path, terms: list[str]
) -> list[str]:
    """``rel: term #i`` for each case-insensitive hit; never echoes the term."""
    lowered = [t.lower().encode("utf-8") for t in terms]
    hits = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        data = (rel.encode("utf-8") + b"\0" + path.read_bytes()).lower()
        for index, term in enumerate(lowered):
            if term in data:
                hits.append(f"{rel}: private term #{index}")
    return hits


def test_private_denylist_hook_detects_planted_terms(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text(
        "x = 'Example-Corp internal'\n", encoding="utf-8"
    )
    (repo / "clean.md").write_text("nothing to see\n", encoding="utf-8")
    deny = tmp_path / "deny.txt"  # kept outside the scanned tree
    deny.write_text("# comment\n\nexample-corp\nnot-present\n", encoding="utf-8")
    terms = load_private_denylist(deny)
    assert terms == ["example-corp", "not-present"]
    hits = denylist_hits(sorted(repo.rglob("*.*")), repo, terms)
    assert hits == ["pkg/a.py: private term #0"]
    assert all("example" not in h.lower() for h in hits)


def test_no_private_denylist_terms_when_configured() -> None:
    configured = os.environ.get(PRIVATE_DENYLIST_ENV, "").strip()
    if not configured:
        pytest.skip(f"{PRIVATE_DENYLIST_ENV} is not set")
    path = pathlib.Path(configured).expanduser()
    assert path.is_file(), f"{PRIVATE_DENYLIST_ENV} does not name a readable file"
    terms = load_private_denylist(path)
    assert terms, f"{PRIVATE_DENYLIST_ENV} file has no terms"
    hits = denylist_hits(_source_files(), ROOT, terms)
    assert not hits, "private terms found:\n" + "\n".join(hits)
