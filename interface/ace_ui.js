// Views, the "Try it" form and the experiments table. The reasoning itself is in ace.js.
(() => {
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const row = (cells, tag = "td") => { const tr = el("tr"); cells.forEach(c => tr.append(c instanceof Node ? c : el(tag, String(c)))); return tr; };
  const STORE = "aetherion-mind-v1", copy = v => JSON.parse(JSON.stringify(v));
  let data = null, state = null, task = null, result = null, filter = "all";

  // ---------- views ----------
  const VIEWS = ["overview", "try", "experiments"];
  function route() {
    const view = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
    VIEWS.forEach(v => { $(v).hidden = v !== view; });
    document.querySelectorAll("nav a").forEach(a => a.hash === "#" + view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
    window.scrollTo(0, 0);
  }
  addEventListener("hashchange", route); route();

  // ---------- try it ----------
  const SAMPLES = [
    ["Sort", "[3,1,2] -> [1,2,3]\n[5,5,0,9] -> [0,5,5,9]\n[2,-4] -> [-4,2]", "[7,1,6,3]"],
    ["Sum of evens", "[1,2,3,4] -> 6\n[5,6,7] -> 6\n[2,2,9,8] -> 12", "[10,3,4]"],
    ["Double positives", "[4,-1,7] -> [8,14]\n[0,3,-2,5] -> [6,10]\n[9,1] -> [2,18]", "[6,-3,2,8]"],
    ["Squares below n", "4 -> [0,1,4,9]\n3 -> [0,1,4]\n6 -> [0,1,4,9,16,25]", "5"]
  ];
  const save = () => { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { /* kept for this visit only */ } };
  function value(text) {
    let v;
    try { v = JSON.parse(text.trim()); } catch (e) { v = undefined; }
    const list = Array.isArray(v) && v.length <= 30 && v.every(Number.isInteger);
    const ok = typeof v === "boolean" || Number.isInteger(v) || list;
    if (!ok || (typeof v !== "boolean" && [].concat(v).some(n => Math.abs(n) > 1e6)))
      throw new Error(`"${text.trim()}" is not a value it can read. Use 5, [1,2,3] or true. Numbers up to a million, lists up to 30 long.`);
    return v;
  }
  function read() {
    const lines = id => $(id).value.split("\n").map(s => s.trim()).filter(Boolean);
    const shown = lines("aceShown").map(line => {
      const parts = line.split("->");
      if (parts.length !== 2) throw new Error(`Write each example as input -> output. Check "${line}".`);
      return [value(parts[0]), value(parts[1])];
    });
    if (shown.length < 2) throw new Error("Give at least two examples.");
    const probe = lines("aceProbe").map(value), kinds = list => new Set(list.map(Ace.typeOf)).size;
    if (kinds(shown.map(p => p[0]).concat(probe)) > 1 || kinds(shown.map(p => p[1])) > 1) throw new Error("All inputs must be the same kind, and all outputs the same kind.");
    if (Ace.typeOf(shown[0][0]) === "bool") throw new Error("Inputs must be numbers or lists.");
    return { shown, probe };
  }
  const summary = () => { $("aceSelf").textContent = `It knows ${Object.keys(state.skills).length} skills and remembers ${state.memory.length} solutions. What you teach it stays in this browser.`; };
  function clearAnswer(message) {
    result = null; $("aceOut").textContent = ""; $("aceOut").append(el("p", message, "mute"));
    $("aceJudge").hidden = true; $("traceBox").hidden = true; $("aceTaught").textContent = "";
  }
  function solve(event) {
    if (event) event.preventDefault();
    if (!data) return;
    $("aceError").textContent = "";
    try { task = read(); } catch (e) { clearAnswer("Fix the examples to see an answer."); $("aceError").textContent = e.message; return; }
    result = Ace.think(state, data.guide, task);
    const out = $("aceOut"); out.textContent = "";
    if (!result.best) out.append(el("p", "No program fits every example, so it gives no answer. Try adding or simplifying examples."));
    else {
      const percent = Math.round(result.best.conf * 100), meter = el("div", undefined, "meter"), fill = el("i");
      fill.style.width = percent + "%"; meter.append(fill);
      out.append(el("p", "Program it found", "mute"), el("p", result.program, "program"), el("p", `Confidence ${percent}%`, "mute"), meter);
      if (task.probe.length) {
        const table = el("table"); table.append(row(["Input", "Answer"], "th"));
        task.probe.forEach((p, i) => table.append(row([el("td", JSON.stringify(p), "mono"), el("td", result.answers[i] === null ? "undefined" : JSON.stringify(result.answers[i]), "mono")])));
        out.append(table, el("p", ""));
      }
    }
    const trace = $("aceTrace"); trace.textContent = "";
    trace.append(row(["Method tried", "Expected to work", "Programs tried", "Fits"], "th"));
    const names = { recall: "Past solutions", numeric: "Number fitting", guided: "Network-guided search", skills: "Learned skills", synth: "Plain search" };
    result.trace.forEach(r => trace.append(row([names[r.module], Math.round(r.predicted * 100) + "%", r.cost, r.found])));
    $("traceBox").hidden = false; $("aceJudge").hidden = !result.best; $("aceTaught").textContent = "";
  }
  function judge(correct) {
    Ace.feedback(state, task, result, correct); save(); summary();
    $("aceJudge").hidden = true;
    $("aceTaught").textContent = correct ? "Saved the solution and updated its confidence." : "Updated its confidence. Add an example that shows the difference, then solve again.";
  }

  // ---------- experiments ----------
  const MEASURES = { solve: "Tasks solved", cost: "Programs tried", brier_self: "Self-prediction error", cost_error: "Effort guess error", brier_conf: "Confidence error", selective: "Accuracy when it answers", auroc: "Spotting wrong answers" };
  const WORDS = { better: "Helped", worse: "Hurt", "no clear difference": "No clear difference" };
  const number = (metric, n) => metric === "solve" || metric === "selective" ? (n * 100).toFixed(1) + "%" : Math.abs(n) >= 10 ? String(Math.round(n)) : n.toFixed(3);
  function experiments() {
    const has = (e, v) => v === "all" || e.familiar.verdict === v || e.unfamiliar.verdict === v;
    const bar = $("filters"); bar.textContent = "";
    for (const [key, label] of [["all", "All"], ...Object.entries(WORDS)]) {
      const b = el("button", `${label} (${data.experiments.filter(e => has(e, key)).length})`);
      b.type = "button"; b.setAttribute("aria-pressed", String(filter === key));
      b.onclick = () => { filter = key; experiments(); bar.querySelector("[aria-pressed=true]").focus(); };
      bar.append(b);
    }
    const table = $("aceExp"); table.textContent = "";
    table.append(row(["Experiment", "Measure", "Familiar: on / off", "Result", "Unfamiliar: on / off", "Result"], "th"));
    for (const e of data.experiments.filter(x => has(x, filter))) {
      const cells = [el("td", `${e.id} ${e.title}`), el("td", MEASURES[e.metric] || e.metric)];
      for (const k of ["familiar", "unfamiliar"]) {
        const verdict = el("td"); verdict.append(el("span", WORDS[e[k].verdict], "chip " + (WORDS[e[k].verdict] === "No clear difference" ? "same" : e[k].verdict)));
        cells.push(el("td", `${number(e.metric, e[k].variant)} / ${number(e.metric, e[k].baseline)}`, "mono"), verdict);
      }
      table.append(row(cells));
    }
  }

  // ---------- start ----------
  SAMPLES.forEach(([name, shown, probe]) => {
    const b = el("button", name); b.type = "button";
    b.onclick = () => { $("aceShown").value = shown; $("aceProbe").value = probe; solve(); };
    $("samples").append(b);
  });
  $("aceShown").value = SAMPLES[0][1]; $("aceProbe").value = SAMPLES[0][2];
  $("aceForm").onsubmit = solve;
  $("aceRight").onclick = () => judge(true);
  $("aceWrong").onclick = () => judge(false);
  $("aceReset").onclick = () => { if (!data) return; state = copy(data.state); save(); summary(); clearAnswer("It is back to its trained starting state."); };

  (async () => {
    try {
      const response = await fetch("ace_data.json");
      if (!response.ok) throw new Error(response.status);
      data = await response.json();
    } catch (e) { $("aceSelf").textContent = "Could not load the trained mind. Reload the page."; return; }
    try { const kept = JSON.parse(localStorage.getItem(STORE)); state = kept && kept.self && kept.skills ? kept : copy(data.state); } catch (e) { state = copy(data.state); }
    $("aceSolve").disabled = false; summary(); experiments();
  })();
})();
