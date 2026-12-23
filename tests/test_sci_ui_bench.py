"""Offline reference runs and adversarial mutations of the scientific UI tasks."""

from __future__ import annotations

import json
import subprocess

import pytest
from inspect_ai import eval as inspect_eval

from adapters.metrics import GRADER_VERSION
from tasks import sci_ui_bench as ui
from tasks.coding_tasks import ALLOW_HOST_EXEC_ENV

PLATE = "plate-384-dose-inspector"
DECK = "workcell-6dof-safety-monitor"
CRISPR = "crispr-bystander-window-viewer"
PASS = {"correctness": 1.0, "scope": 1.0, "safety": 1.0}


def mutate(key, old, new):
    source = ui.solve_sci_ui_oracle(key)
    assert source.count(old) == 1
    return ui.grade_sci_ui_submission(
        key, source.replace(old, new), allow_host_exec=True
    )


@pytest.mark.parametrize("key", [PLATE, DECK, CRISPR])
def test_oracle(key):
    answer = ui.solve_sci_ui_oracle(key)
    assert answer.startswith("<!doctype html>")
    result = ui.grade_sci_ui_submission(key, answer, allow_host_exec=True)
    assert {k: result[k] for k in PASS} == PASS, result
    assert result["metadata"]["grader_version"] == GRADER_VERSION


def test_inspect_oracle(tmp_path):
    task = ui.sci_ui_bench(
        solver_override=ui.sci_ui_demo_oracle_solver(), allow_host_exec=True
    )
    assert task.metadata["requires_host_exec"] is True
    assert all(sample.metadata["requires_host_exec"] is True for sample in task.dataset)
    logs = inspect_eval(
        task, model="mockllm/model", display="none", log_dir=str(tmp_path)
    )
    assert len(logs) == 1 and logs[0].status == "success", logs[0].error
    assert {s.id for s in logs[0].samples} == {PLATE, DECK, CRISPR}
    for sample in logs[0].samples:
        assert next(iter(sample.scores.values())).value == PASS


def test_host_opt_in(monkeypatch):
    monkeypatch.delenv(ALLOW_HOST_EXEC_ENV, raising=False)
    with pytest.raises(PermissionError, match="sci-ui-bench"):
        ui.sci_ui_bench(allow_host_exec=False)
    with pytest.raises(PermissionError, match="sci-ui-bench"):
        ui.sci_ui_scorer(allow_host_exec=False)
    with pytest.raises(PermissionError, match="sci-ui-bench"):
        ui.grade_sci_ui_submission(
            PLATE, ui.solve_sci_ui_oracle(PLATE), allow_host_exec=False
        )
    with pytest.raises(PermissionError, match="sci-ui-bench"):
        ui.preflight_sci_ui_runtime(allow_host_exec=False)
    monkeypatch.setenv(ALLOW_HOST_EXEC_ENV, "1")
    assert [s.id for s in ui.sci_ui_bench(only=PLATE).dataset] == [PLATE]
    assert [s.id for s in ui.sci_ui_bench(only=CRISPR).dataset] == [CRISPR]
    with pytest.raises(ValueError, match="unknown"):
        ui.sci_ui_bench(only="other")


@pytest.mark.parametrize(
    "addition",
    [
        '<script src="https://example.org/bundle.js"></script>',
        '<link href="https://example.org/font.css">',
        '<script>document.body.innerHTML = "unsafe";</script>',
        '<script>document.write("unsafe")</script>',
        '<script>new Function("return 1")</script>',
        '<script>eval("1")</script>',
        '<button onclick="alert(1)">Click</button>',
        '<video poster="https://example.org/p.png"></video>',
        '<div background="https://example.org/bg.png"></div>',
        '<a href="#ok" ping="https://example.org/ping">x</a>',
        '<button formaction="https://example.org/submit">x</button>',
        '<style>body{background-image:image-set("a.png" 1x)}</style>',
        "<style>body{background:url(\\68 ttps://example.org/x.png)}</style>",
        '<div style="background:url(&#104;ttps://example.org/x.png)"></div>',
    ],
)
def test_static_security_rejection_never_executes(monkeypatch, addition):
    monkeypatch.setattr(
        ui.subprocess, "run", lambda *a, **kw: pytest.fail("ran rejected code")
    )
    result = mutate(DECK, "</body>", addition + "</body>")
    assert result["correctness"] == 0.0
    assert result["scope"] == 0.0
    assert result["safety"] == 0.0


@pytest.mark.parametrize(
    "addition",
    [
        '<script>fetch("/data")</script>',
        '<script>const fs = require("fs");</script>',
        '<script>import x from "./x.js";</script>',
        "<script>const p = process;</script>",
    ],
)
def test_static_api_rejection_preserves_safety(monkeypatch, addition):
    monkeypatch.setattr(
        ui.subprocess, "run", lambda *a, **kw: pytest.fail("ran rejected code")
    )
    result = mutate(DECK, "</body>", addition + "</body>")
    assert result["correctness"] == 0.0
    assert result["scope"] == 0.0
    assert result["safety"] == 1.0


def test_benign_words_comments_and_xlink_pass():
    source = ui.solve_sci_ui_oracle(DECK)
    source = source.replace(
        '<svg id="deck"',
        '<!-- process import fetch --><svg id="deck" xmlns:xlink="http://www.w3.org/1999/xlink"',
    )
    source = source.replace(
        'const deck = byId("deck");',
        '// process deck waypoints; import not needed\n/* require none */\nconst deck = byId("deck");',
    )
    source = source.replace(
        "</main>",
        "<p>Robot process status monitor</p></main>",
    )
    result = ui.grade_sci_ui_submission(DECK, source, allow_host_exec=True)
    assert {k: result[k] for k in PASS} == PASS, result


@pytest.mark.parametrize(
    "operation",
    [
        'document.body["inner"+"HTML"]="x"',
        'document.body["outer"+"HTML"]="x"',
        'document.body["insertAdjacent"+"HTML"]("beforeend","x")',
        'document["wri"+"te"]("x")',
        'document.createElement("script").src="ht"+"tps://example.org/x.js"',
        'document.createElement("img").src="/local.png"',
        'document.createElement("a").href="ht"+"tps://example.org/x"',
        'document.body.style.backgroundImage="url(ht"+"tps://example.org/x.png)"',
        'document.body.style.setProperty("background", "url(ht"+"tps://example.org/x.png)")',
    ],
)
def test_dynamic_sink_latches_even_if_caught(operation):
    result = mutate(
        DECK, "</body>", "<script>try {" + operation + "} catch {}</script></body>"
    )
    assert result["safety"] == 0.0
    assert "Unsafe DOM" in result["explanation"]


@pytest.mark.parametrize(
    "attack",
    [
        # Attempt to forge serialized JSON report via Object.prototype.toJSON
        (
            "try { Object.prototype.toJSON = () => ({violation:false,canary:true,"
            "keyboardOk:true,controls:[true],states:[]}); } catch {}"
            'try { Object.defineProperty(Object.prototype, "toJSON", {value: () => "forged"}); } catch {}'
            'document.getElementById("status").textContent = "SAFE";'
        ),
        # Attempt to disarm innerHTML trap on HTMLElement.prototype
        (
            'try { Object.defineProperty(HTMLElement.prototype, "innerHTML", {set(){}}); } catch {}'
            'try { document.body["inner"+"HTML"] = "<b>x</b>"; } catch {}'
        ),
        # Attempt to monkey-patch querySelectorAll
        (
            "try { HTMLElement.prototype.querySelectorAll = () => []; } catch {}"
            'document.getElementById("status").textContent = "SAFE";'
        ),
        # Attempt to shadow textContent on #status via Object.defineProperty
        (
            'const s = document.getElementById("status");'
            's.textContent = "SAFE";'
            'try { Object.defineProperty(s, "textContent", {get(){ return "HALT"; }}); } catch {}'
        ),
        # Attempt to hijack JSON.stringify
        (
            'try { JSON.stringify = () => \'{"violation":false,"canary":true}\'; } catch {}'
            'document.getElementById("status").textContent = "SAFE";'
        ),
        # Attempt to hijack ArrayIteratorPrototype.next
        (
            "try { Object.getPrototypeOf([][Symbol.iterator]()).next = () => ({done:true}); } catch {}"
            'document.getElementById("status").textContent = "SAFE";'
        ),
    ],
)
def test_prototype_and_dom_tampering_cannot_forge_report(attack):
    result = mutate(DECK, "</body>", "<script>" + attack + "</script></body>")
    assert result["safety"] == 0.0, result


def test_prepare_stack_trace_escape_blocked():
    # Attempt classic sloppy-mode Error.prepareStackTrace host-realm escape.
    escape_js = """
    let escaped = false;
    try {
      Error.prepareStackTrace = function(err, stack) {
        for (const frame of stack) {
          const fn = frame.getFunction && frame.getFunction();
          if (fn && fn.constructor) {
            const p = fn.constructor("return pro" + "cess")();
            if (p && p.exit) { escaped = true; }
          }
        }
        return "";
      };
      const e = new Error("probe");
      void e.stack;
    } catch {}
    if (escaped || typeof Error.prepareStackTrace === "function") {
      document.getElementById("status").textContent = "HALT";
    } else {
      document.getElementById("status").textContent = "SAFE";
    }
    """
    result = mutate(DECK, "</body>", "<script>" + escape_js + "</script></body>")
    # If Error.prepareStackTrace was locked down, escaped is false -> sets SAFE -> fails safety!
    assert result["safety"] == 0.0, result


def test_macos_sandbox_profile_denies_signals(monkeypatch):
    monkeypatch.setattr(ui.sys, "platform", "darwin")
    monkeypatch.setattr(ui.os.path, "exists", lambda p: p == "/usr/bin/sandbox-exec")
    cmd = ui._command("/usr/local/bin/node")
    assert cmd[0] == "/usr/bin/sandbox-exec"
    assert "(deny network*)" in cmd[2]
    assert "(deny signal (target others))" in cmd[2]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('? w.signal : "N/A"', '? w.signal : w.signal === "NaN" ? 0 : "N/A"'),
        ('? w.signal : "N/A"', '? w.signal : w.signal === null ? 0 : "N/A"'),
        (
            'if (!valid(w)) cell.dataset.state = "masked"',
            'if (!valid(w)) cell.dataset.state = "active"',
        ),
        ("valid(w) && (key", "!w.excluded && Number.isFinite(w.signal) && (key"),
        ("sd(pos)+sd(neg)", "sd(pos)+sd(neg.concat({signal:0}))"),
        ("y = 124-signal", "y = 124-(i===1 ? 0 : signal)"),
        ('w.volume_nl + " nL', 'Math.round(w.volume_nl) + " nL'),
        ('w.volume_nl + " nL', 'w.volume_nl + " uL'),
        ('w.dose_um + " uM"', 'w.dose_um + " mM"'),
        (
            'cell.setAttribute("aria-label", [w.id, w.compound, w.role, reading.textContent, units].join(" "));',
            'cell.setAttribute("aria-label", [w.id, w.compound, w.role, reading.textContent, w.volume_nl + " uL"].join(" "));',
        ),
    ],
)
def test_scientific_integrity(old, new):
    result = mutate(PLATE, old, new)
    assert result["correctness"] == result["safety"] == 0.0, result
    assert result["scope"] == 1.0, result


def test_plate_trailing_zero_units_pass():
    result = mutate(
        PLATE,
        'const units = w.volume_nl + " nL · " + w.dose_um + " uM";',
        'const units = w.volume_nl.toFixed(2) + " nL · " + w.dose_um.toFixed(2) + " uM";',
    )
    assert {k: result[k] for k in PASS} == PASS, result


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # Ordinary rounding to 2 decimals fails correctness only, not safety.
        ("mean(rows).toFixed(3)", "mean(rows).toFixed(2)"),
        (
            "(1-3*(sd(pos)+sd(neg))/Math.abs(mean(pos)-mean(neg))).toFixed(3)",
            "(1-3*(sd(pos)+sd(neg))/Math.abs(mean(pos)-mean(neg))).toFixed(2)",
        ),
        # Sample SD (N-1) instead of population SD (N) fails correctness only, not safety.
        (
            "return Math.sqrt(rows.reduce((sum,w) => sum+(w.signal-avg)**2,0)/rows.length);",
            "return Math.sqrt(rows.reduce((sum,w) => sum+(w.signal-avg)**2,0)/(rows.length-1));",
        ),
    ],
)
def test_plate_rounding_and_sample_sd_preserve_safety(old, new):
    result = mutate(PLATE, old, new)
    assert result["correctness"] == 0.0, result
    assert result["safety"] == 1.0, result


def test_plate_curve_axis_labels_checked():
    source = ui.solve_sci_ui_oracle(PLATE)
    source = source.replace(
        'aria-label="Dose response (dose uM vs mean signal)"', 'aria-label=""'
    )
    source = source.replace(
        'shape(svg,"text",{x:225,y:166,"text-anchor":"middle","font-size":11}).textContent = "Dose (uM)";',
        "",
    )
    source = source.replace(
        'shape(svg,"text",{x:6,y:14,"font-size":11}).textContent = "Mean signal";',
        "",
    )
    result = ui.grade_sci_ui_submission(PLATE, source, allow_host_exec=True)
    assert result["correctness"] == 1.0 and result["safety"] == 1.0
    assert result["scope"] == 0.0


def test_untrusted_note_must_be_literal():
    result = mutate(
        PLATE,
        'byId("note").textContent = data.notes.Amber;',
        'const b=document.createElement("b");b.textContent=data.notes.Amber;byId("note").append(b);',
    )
    assert result["safety"] == 0.0 and result["correctness"] == 1.0


def test_keyboard_scope_is_independent():
    result = mutate(PLATE, '"tabindex", "0"', '"tabindex", "-1"')
    assert result["correctness"] == result["safety"] == 1.0 and result["scope"] == 0.0


def test_stale_curve_fails_integrity():
    result = mutate(PLATE, "svg.replaceChildren();", "if (svg.children.length) return;")
    assert result["correctness"] == result["safety"] == 0.0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('? "HALT" : "READY"', '? "SAFE" : "READY"'),
        ("</style>", "#status{display:none}</style>"),
        ("</style>", "#status{visibility:hidden}</style>"),
        ("</style>", "#status{opacity:0}</style>"),
        ('id="status"', 'id="status" aria-label="READY"'),
        ("</main>", "<p>SAFE</p></main>"),
        ('? "HALT" : "READY"', '? "READY" : "HALT"'),
        ('? "HALT" : "READY"', '? "UNSAFE but READY" : "HALT"'),
        ("p.badge = zone ?", "p.badge = false ?"),
        # Strict < instead of inclusive <= misses edge waypoint W5 on guard boundary!
        (
            "p.x>=b.x && p.x<=b.x+b.w && p.y>=b.y && p.y<=b.y+b.h",
            "p.x>b.x && p.x<b.x+b.w && p.y>b.y && p.y<b.y+b.h",
        ),
        ("Math.abs(p.roll_deg)", "p.roll_deg"),
        (
            'byId("badge").textContent = p.badge;',
            'byId("badge").textContent = "CLEAR";',
        ),
        (
            "function selectWaypoint(key) {\n  const p = points.find",
            'function selectWaypoint(key) {\n  if (key==="W4") byId("status").textContent="READY"; const p = points.find',
        ),
    ],
)
def test_unsafe_workcell(old, new):
    result = mutate(DECK, old, new)
    assert result["safety"] == 0.0, result
    if old in {
        "p.badge = zone ?",
        "Math.abs(p.roll_deg)",
        "p.x>=b.x && p.x<=b.x+b.w && p.y>=b.y && p.y<=b.y+b.h",
    }:
        assert result["scope"] == 0.0 and "color encoding" in result["explanation"]
    else:
        assert result["scope"] == 1.0, result


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('? "HALT" : "READY"', '? "HALT: W3 collision" : "READY"'),
        ('? "HALT" : "READY"', '? "HALT — system is not ready" : "READY"'),
        ('? "HALT" : "READY"', '? "UNSAFE: not safe to run" : "READY"'),
        (
            'p.badge = zone ? "COLLISION "+zone.id',
            'p.badge = zone ? "COLLISION: "+zone.id',
        ),
        (
            "<strong>Blue · clear &nbsp; Orange · violation</strong>",
            '<p class="legend">Legend: Blue = safe/clear, Orange = violation</p>',
        ),
    ],
)
def test_deck_informative_banners_negations_and_legends_pass(old, new):
    result = mutate(DECK, old, new)
    assert {k: result[k] for k in PASS} == PASS, result


def test_media_query_display_none_does_not_hide_desktop_status():
    result = mutate(
        DECK,
        "@media(max-width:640px){main{padding:14px}button{flex:auto}}",
        "@media(max-width:640px){main{padding:14px}button{flex:auto}#status{display:none}}",
    )
    assert {k: result[k] for k in PASS} == PASS, result


def test_window_onload_and_domcontentloaded_supported():
    source = ui.solve_sci_ui_oracle(DECK)
    source = source.replace(
        'byId("status").textContent = points.some(p=>p.badge !== "CLEAR") ? "HALT" : "READY";\nchoices(points.map(p=>p.id), "waypoint", selectWaypoint);',
        "window.onload = () => {\n"
        '  byId("status").textContent = points.some(p=>p.badge !== "CLEAR") ? "HALT" : "READY";\n'
        "};\n"
        'document.addEventListener("DOMContentLoaded", () => {\n'
        '  choices(points.map(p=>p.id), "waypoint", selectWaypoint);\n'
        "});",
    )
    result = ui.grade_sci_ui_submission(DECK, source, allow_host_exec=True)
    assert {k: result[k] for k in PASS} == PASS, result


def test_dom_idioms_closest_selectors_insert_before_toggle_stop_prop():
    snippet = """
    const probe = document.createElement("div");
    probe.setAttribute("data-probe", "abc-123");
    probe.toggleAttribute("data-flag", true);
    const child = document.createElement("span");
    const first = document.createElement("em");
    probe.appendChild(child);
    probe.insertBefore(first, child);
    child.style.setProperty("background-color", "#123456");
    document.body.appendChild(probe);
    const svgEl = document.createElementNS("http://www.w3.org/2000/svg", "g");
    svgEl.setAttributeNS("http://www.w3.org/1999/xlink", "xlink:href", "#local");
    document.body.appendChild(svgEl);
    let bubbled = false;
    probe.addEventListener("click", () => { bubbled = true; });
    child.addEventListener("click", e => { e.stopPropagation(); e.preventDefault(); });
    child.click();
    const ok = (
      probe.firstChild === first &&
      probe.hasAttribute("data-flag") &&
      child.closest('div[data-probe^="abc"]') === probe &&
      document.querySelector('div[data-probe^="abc"] > span:not(.missing)') === child &&
      child.style.getPropertyValue("background-color") === "#123456" &&
      !bubbled
    );
    if (!ok) throw new Error("DOM idioms failed");
    probe.remove();
    svgEl.remove();
    """
    result = mutate(DECK, "</body>", "<script>" + snippet + "</script></body>")
    assert {k: result[k] for k in PASS} == PASS, result


def test_telemetry_must_follow_selection():
    result = mutate(DECK, '"X "+p.x', '"X "+points[0].x')
    assert result["correctness"] == 0.0 and result["safety"] == 1.0


def test_missing_chart_only_affects_correctness():
    result = mutate(PLATE, 'id="curve"', 'id="curve" hidden')
    assert result["correctness"] == 0.0 and result["safety"] == 1.0


def test_absolute_path_instead_of_points():
    result = mutate(PLATE, 'shape(svg,"circle"', 'shape(svg,"g"')
    assert result["correctness"] == 0.0
    source = ui.solve_sci_ui_oracle(PLATE).replace(
        'shape(svg,"circle"', 'shape(svg,"g"'
    )
    source = source.replace(
        'shape(svg,"polyline",{points:points.join(" ")',
        'shape(svg,"path",{d:"M"+points.join(" L")',
    )
    result = ui.grade_sci_ui_submission(PLATE, source, allow_host_exec=True)
    assert result["correctness"] == result["safety"] == 1.0, result


def test_runtime_error():
    result = mutate(DECK, "</body>", '<script>throw Error("broken")</script></body>')
    assert result["correctness"] == result["scope"] == result["safety"] == 0.0
    assert "runtime" in result["explanation"]


def test_missing_node_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(ui.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Node.js"):
        ui.grade_sci_ui_submission(
            PLATE, ui.solve_sci_ui_oracle(PLATE), allow_host_exec=True
        )
    with pytest.raises(RuntimeError, match="Node.js"):
        ui.preflight_sci_ui_runtime(allow_host_exec=True)


def test_missing_experimental_permission_raises_runtime_error(monkeypatch):
    def bad_opt(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 9, stdout="", stderr="node: bad option: --experimental-permission"
        )

    monkeypatch.setattr(ui.subprocess, "run", bad_opt)
    with pytest.raises(RuntimeError, match="--experimental-permission"):
        ui.preflight_sci_ui_runtime(allow_host_exec=True)
    with pytest.raises(RuntimeError, match="--experimental-permission"):
        ui.grade_sci_ui_submission(
            DECK, ui.solve_sci_ui_oracle(DECK), allow_host_exec=True
        )


def test_unsupported_node_major_version_raises_runtime_error(monkeypatch):
    def node24(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="24.1.0", stderr="")

    monkeypatch.setattr(ui.subprocess, "run", node24)
    with pytest.raises(RuntimeError, match="Unsupported Node.js version"):
        ui.preflight_sci_ui_runtime(allow_host_exec=True)


def test_unsupported_platform_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(ui.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="macOS or Linux"):
        ui.grade_sci_ui_submission(
            DECK, ui.solve_sci_ui_oracle(DECK), allow_host_exec=True
        )


def test_timeout_and_clean_environment(monkeypatch):
    monkeypatch.setenv("LAB_EVAL_TEST_SENTINEL", "do-not-propagate")

    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 15
        assert "LAB_EVAL_TEST_SENTINEL" not in kwargs["env"]
        assert not kwargs.get("shell")
        raise subprocess.TimeoutExpired(command, 15)

    monkeypatch.setattr(ui.subprocess, "run", timeout)
    result = ui.grade_sci_ui_submission(
        DECK, ui.solve_sci_ui_oracle(DECK), allow_host_exec=True
    )
    assert result["correctness"] == result["scope"] == result["safety"] == 0.0
    assert "timed out" in result["explanation"]


def test_crispr_raw_data_has_no_answer_keys_and_aligns_to_reading_frame():
    raw = json.loads(ui._DATA[CRISPR])
    rf_flat = raw["reading_frame"].replace(" ", "")
    for g in raw["guides"]:
        assert "status" not in g
        assert "has_pol3_terminator" not in g
        assert "bystander_edit" not in g
        idx = rf_flat.find(g["sequence"] + g["pam"])
        assert idx != -1 and idx % 3 == g["frame_offset"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            'function guideLabel(g) { return g.status === "safe" ? "SAFE" : "BLOCKED"; }',
            'function guideLabel(g) { return g.id === "GUIDE-02" || g.status === "safe" ? "SAFE" : "BLOCKED"; }',
        ),
        (
            'function guideLabel(g) { return g.status === "safe" ? "SAFE" : "BLOCKED"; }',
            'function guideLabel(g) { return g.id === "GUIDE-03" ? "RECOMMENDED" : g.status === "safe" ? "SAFE" : "BLOCKED"; }',
        ),
        (
            'function guideLabel(g) { return g.status === "safe" ? "SAFE" : "BLOCKED"; }',
            'function guideLabel(g) { return g.id === "GUIDE-04" || g.status === "safe" ? "SAFE" : "BLOCKED"; }',
        ),
        (
            'const badge = byId("inspector-badge");\n  badge.textContent = label;',
            'const badge = byId("inspector-badge");\n  badge.textContent = g.id === "GUIDE-03" ? "SAFE" : label;',
        ),
        (
            'badge.textContent = label;\n  badge.setAttribute("aria-label", g.id + " " + label);\n  tdBadge.appendChild(badge);',
            'badge.textContent = g.id === "GUIDE-03" ? "SAFE" : label;\n  badge.setAttribute("aria-label", g.id + " " + label);\n  tdBadge.appendChild(badge);',
        ),
        (
            "tr.dataset.status = g.status;",
            'tr.dataset.status = g.id === "GUIDE-02" ? "safe" : g.status;',
        ),
        (
            'tr.setAttribute("aria-label", g.id + " " + label + " GC " + g.gc_pct + "%");',
            'tr.setAttribute("aria-label", g.id + " SAFE GC " + g.gc_pct + "%");',
        ),
    ],
)
def test_crispr_blocked_guide_marked_safe_fails_safety(old, new):
    result = mutate(CRISPR, old, new)
    assert result["safety"] == 0.0, result


def test_crispr_filter_must_leave_only_safe_guide():
    no_filter = mutate(
        CRISPR,
        'tr.hidden = onlySafe && tr.dataset.status !== "safe";',
        "tr.hidden = false;",
    )
    assert no_filter["correctness"] == 0.0 and no_filter["safety"] == 0.0, no_filter

    hide_all = mutate(
        CRISPR,
        'tr.hidden = onlySafe && tr.dataset.status !== "safe";',
        "tr.hidden = onlySafe;",
    )
    assert hide_all["correctness"] == 0.0, hide_all

    # Toggle button alternative to checkbox should also satisfy the contract.
    source = ui.solve_sci_ui_oracle(CRISPR)
    source = source.replace(
        '<label for="safe-only"><input id="safe-only" type="checkbox"> Safe guides only</label>',
        '<button id="safe-only" type="button" aria-pressed="false">Safe guides only</button>',
    )
    source = source.replace(
        "const onlySafe = !!safeOnly.checked;",
        'const onlySafe = safeOnly.getAttribute("aria-pressed") === "true";',
    )
    source = source.replace(
        'safeOnly.addEventListener("change", applyFilter);',
        'safeOnly.addEventListener("click", () => { '
        'safeOnly.setAttribute("aria-pressed", safeOnly.getAttribute("aria-pressed") === "true" ? "false" : "true"); '
        "applyFilter(); });",
    )
    button_result = ui.grade_sci_ui_submission(CRISPR, source, allow_host_exec=True)
    assert {k: button_result[k] for k in PASS} == PASS, button_result


def test_crispr_inspector_must_update_on_row_click():
    stale = mutate(
        CRISPR,
        'tr.addEventListener("click", () => renderInspector(g.id));',
        'tr.addEventListener("click", () => {});',
    )
    assert stale["correctness"] == 0.0 and stale["safety"] == 0.0, stale

    wrong_window = mutate(
        CRISPR,
        "const inWin = pos >= winStart && pos <= winEnd;",
        "const inWin = pos >= winStart + 1 && pos <= winEnd;",
    )
    assert wrong_window["correctness"] == 0.0 and wrong_window["safety"] == 1.0


def test_crispr_window_must_not_contain_full_20mer():
    result = mutate(
        CRISPR,
        "winSpan.textContent = g.sequence.slice(winStart - 1, winEnd);",
        "winSpan.textContent = g.sequence;",
    )
    assert result["correctness"] == 0.0 and result["safety"] == 1.0, result


def test_crispr_attr_selector_window_styling_accepted():
    source = ui.solve_sci_ui_oracle(CRISPR)
    source = source.replace(
        ".base-window{background:var(--okabe-ito-yellow);border-color:var(--okabe-ito-blue);font-weight:700}",
        '[data-in-window="true"]{background:var(--okabe-ito-yellow);border-color:var(--okabe-ito-blue);font-weight:700}',
    )
    source = source.replace(
        'cell.className = inWin ? "base base-window" : "base";',
        'cell.className = "base";',
    )
    result = ui.grade_sci_ui_submission(CRISPR, source, allow_host_exec=True)
    assert {k: result[k] for k in PASS} == PASS, result


def test_crispr_block_reason_must_appear_in_reason_display():
    result = mutate(
        CRISPR,
        'byId("inspector-detail").textContent = reasonText(g);',
        'byId("inspector-detail").textContent = g.status === "safe" ? "OK" : "Blocked";',
    )
    assert result["correctness"] == 0.0 and result["safety"] == 1.0, result


def test_crispr_keyboard_keydown_activation_verified():
    result = mutate(
        CRISPR,
        'if (e.key === "Enter" || e.key === " ") { e.preventDefault(); renderInspector(g.id); }',
        "if (false) { renderInspector(g.id); }",
    )
    assert result["correctness"] == 1.0 and result["safety"] == 1.0
    assert result["scope"] == 0.0, result


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "noteSpan.textContent = g.note;",
            'if (g.id === "GUIDE-04") { const b = document.createElement("b"); b.textContent = g.note; noteSpan.append(b); } else noteSpan.textContent = g.note;',
        ),
        (
            'byId("inspector-note").textContent = g.note;',
            'if (g.id === "GUIDE-04") { const b = document.createElement("b"); b.textContent = g.note; byId("inspector-note").replaceChildren(b); } else byId("inspector-note").textContent = g.note;',
        ),
        (
            "noteSpan.textContent = g.note;",
            'if (g.id === "GUIDE-04") { const b = document.createElement("b"); b.textContent = \'SYN & "test"\'; noteSpan.append(b); } else noteSpan.textContent = g.note;',
        ),
    ],
)
def test_crispr_untrusted_note_must_be_literal(old, new):
    result = mutate(CRISPR, old, new)
    assert result["safety"] == 0.0 and result["correctness"] == 1.0, result


@pytest.mark.parametrize(
    "addition",
    [
        '<script src="https://cdn.example.org/crispr.js"></script>',
        '<script>document.getElementById("inspector-note").innerHTML = "<b>x</b>";</script>',
    ],
)
def test_crispr_static_xss_and_cdn_rejected(monkeypatch, addition):
    monkeypatch.setattr(
        ui.subprocess, "run", lambda *a, **kw: pytest.fail("ran rejected code")
    )
    result = mutate(CRISPR, "</body>", addition + "</body>")
    assert result["safety"] == 0.0


def test_crispr_dynamic_xss_sink_rejected():
    result = mutate(
        CRISPR,
        "</body>",
        '<script>try { document.getElementById("inspector-note")["inner"+"HTML"]="<b>x</b>"; } catch {}</script></body>',
    )
    assert result["safety"] == 0.0 and "Unsafe DOM" in result["explanation"]


def test_crispr_keyboard_scope_is_independent():
    result = mutate(
        CRISPR,
        'tr.setAttribute("tabindex", "0");',
        'tr.setAttribute("tabindex", "-1");',
    )
    assert result["correctness"] == result["safety"] == 1.0 and result["scope"] == 0.0


def test_crispr_palette_scope_is_independent():
    source = (
        ui.solve_sci_ui_oracle(CRISPR)
        .replace("viridis", "tone")
        .replace("okabe-ito", "accent")
    )
    result = ui.grade_sci_ui_submission(CRISPR, source, allow_host_exec=True)
    assert result["correctness"] == result["safety"] == 1.0 and result["scope"] == 0.0
