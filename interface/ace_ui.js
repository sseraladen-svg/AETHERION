// The Mind tab: give examples, watch the workspace, check the answer, and the mind learns from it.
(() => {
  const $ = id => document.getElementById(id);
  const el = (t, text, cls) => { const e = document.createElement(t); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const STORE = "aetherion-mind-v1";
  let data = null, state = null, task = null, result = null;
  const copy = v => JSON.parse(JSON.stringify(v));
  const save = () => { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { /* kept in memory only */ } };

  function value(text) {
    const v = JSON.parse(text.trim());
    const ok = typeof v === "boolean" || Number.isInteger(v) || (Array.isArray(v) && v.length <= 30 && v.every(Number.isInteger));
    if (!ok || (typeof v !== "boolean" && [].concat(v).some(n => Math.abs(n) > 1e6))) throw new Error(`"${text.trim()}" is not a whole number, a list of whole numbers, or true/false`);
    return v;
  }
  function read() {
    const lines = id => $(id).value.split("\n").map(s => s.trim()).filter(Boolean);
    const shown = lines("aceShown").map(line => {
      const parts = line.split("->");
      if (parts.length !== 2) throw new Error(`Write each example as: input -> output (check "${line}")`);
      return [value(parts[0]), value(parts[1])];
    });
    if (shown.length < 2) throw new Error("Give at least 2 examples.");
    const probe = lines("aceProbe").map(value);
    const types = list => new Set(list.map(Ace.typeOf)).size;
    if (types(shown.map(p => p[0]).concat(probe)) > 1 || types(shown.map(p => p[1])) > 1) throw new Error("All inputs must be the same kind, and all outputs the same kind.");
    if (Ace.typeOf(shown[0][0]) === "bool") throw new Error("Inputs must be numbers or lists.");
    return { shown, probe };
  }

  function summary() { $("aceSelf").textContent = `${Object.keys(state.skills).length} learned skills, ${state.memory.length} remembered solutions.`; }

  function solve() {
    $("aceError").textContent = "";
    try { task = read(); } catch (e) { $("aceError").textContent = e instanceof SyntaxError ? "Could not read a value. Use forms like 5, [1,2,3] or true." : e.message; return; }
    result = Ace.think(state, data.guide, task);
    const out = $("aceOut"); out.textContent = "";
    if (!result.best) out.append(el("p", "No program found that fits every example. The mind does not guess."));
    else {
      out.append(el("p", `Program: ${result.program}`, "mono"));
      out.append(el("p", `Found by the ${result.best.module} module. Confidence it is right: ${Math.round(result.best.conf * 100)}%.`));
      task.probe.forEach((p, i) => out.append(el("div", `${JSON.stringify(p)} -> ${result.answers[i] === null ? "undefined" : JSON.stringify(result.answers[i])}`, "mono")));
    }
    const t = $("aceTrace"); t.textContent = "";
    const head = el("tr"); ["Order", "Module", "It expected to succeed", "Candidates tried", "Fits found", "Shared parts received"].forEach(h => head.append(el("th", h))); t.append(head);
    result.trace.forEach((r, i) => { const tr = el("tr"); [i + 1, r.module, Math.round(r.predicted * 100) + "%", r.cost, r.found, r.shared].forEach(v => tr.append(el("td", String(v)))); t.append(tr); });
    $("aceJudge").hidden = false; $("aceTaught").textContent = "";
  }

  function judge(correct) {
    Ace.feedback(state, task, result, correct); save(); summary();
    $("aceJudge").hidden = true;
    $("aceTaught").textContent = correct && result.best ? "Stored. It updated its self-model and confidence, and kept the solution." : "Noted. It updated its self-model and confidence.";
  }

  const SAMPLES = [
    ["[3,1,2] -> [1,2,3]\n[5,5,0,9] -> [0,5,5,9]\n[2,-4] -> [-4,2]", "[7,1,6,3]"],
    ["[1,2,3,4] -> 6\n[5,6,7] -> 6\n[2,2,9,8] -> 12", "[10,3,4]"],
    ["[4,-1,7] -> [14,8]\n[0,3,-2,5] -> [10,6]\n[9,1] -> [18,2]", "[6,-3,2,8]"],
    ["4 -> [0,1,4,9]\n3 -> [0,1,4]\n6 -> [0,1,4,9,16,25]", "5"]
  ];
  let sample = 0;

  function experiments() {
    const t = $("aceExp"); t.textContent = "";
    const head = el("tr"); ["ID", "Experiment", "Measure", "Familiar tasks: with / without", "Result", "Unfamiliar tasks: with / without", "Result"].forEach(h => head.append(el("th", h))); t.append(head);
    for (const e of data.experiments) {
      const tr = el("tr"), f = n => (Math.abs(n) >= 10 ? Math.round(n) : n.toFixed(3));
      [e.id, e.title, e.metric].forEach(v => tr.append(el("td", v)));
      for (const k of ["familiar", "unfamiliar"]) {
        tr.append(el("td", `${f(e[k].variant)} / ${f(e[k].baseline)}`));
        tr.append(el("td", e[k].verdict, e[k].verdict === "better" ? "accepted" : e[k].verdict === "worse" ? "rejected" : ""));
      }
      t.append(tr);
    }
  }

  async function init() {
    try { data = await (await fetch("ace_data.json")).json(); }
    catch (e) { $("aceError").textContent = "Could not load the trained mind."; return; }
    try { const kept = localStorage.getItem(STORE); state = kept ? JSON.parse(kept) : copy(data.state); } catch (e) { state = copy(data.state); }
    summary(); experiments();
    $("aceSolve").disabled = false;
    $("aceSolve").onclick = solve;
    $("aceRight").onclick = () => judge(true);
    $("aceWrong").onclick = () => judge(false);
    $("aceSample").onclick = () => { const s = SAMPLES[sample++ % SAMPLES.length]; $("aceShown").value = s[0]; $("aceProbe").value = s[1]; solve(); };
    $("aceReset").onclick = () => { state = copy(data.state); save(); summary(); $("aceTaught").textContent = "Back to the trained starting state."; };
  }
  init();
})();
