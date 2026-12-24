// JavaScript copy of aetherion/ace: typed program search, learned guide, workspace, self-model, confidence check.
const Ace = (() => {
  const I = "int", L = "list", B = "bool", MODULES = ["recall", "numeric", "guided", "skills", "synth"], X = ["x"];
  const num = v => (v >= -1e6 && v <= 1e6 ? v : null);
  const lst = v => (v.length <= 30 && v.every(a => Math.abs(a) <= 1e6) ? v : null);
  const mod = (a, b) => ((a % b) + b) % b;
  const sum = a => a.reduce((s, v) => s + v, 0);
  const sorted = a => [...a].sort((p, q) => p - q);
  const OPS = {
    reverse: [[L], L, a => [...a].reverse()], sort: [[L], L, sorted], unique: [[L], L, a => [...new Set(a)]],
    tail: [[L], L, a => a.slice(1)], init: [[L], L, a => a.slice(0, -1)],
    evens: [[L], L, a => a.filter(v => mod(v, 2) === 0)], odds: [[L], L, a => a.filter(v => mod(v, 2))],
    positives: [[L], L, a => a.filter(v => v > 0)], negatives: [[L], L, a => a.filter(v => v < 0)],
    double: [[L], L, a => lst(a.map(v => v * 2))], inc_all: [[L], L, a => lst(a.map(v => v + 1))],
    negate_all: [[L], L, a => a.map(v => -v)], square_all: [[L], L, a => lst(a.map(v => v * v))],
    abs_all: [[L], L, a => a.map(Math.abs)],
    cumsum: [[L], L, a => { let t = 0; return lst(a.map(v => (t += v))); }],
    diffs: [[L], L, a => a.slice(1).map((v, i) => v - a[i])],
    sum: [[L], I, a => num(sum(a))], length: [[L], I, a => a.length],
    max: [[L], I, a => (a.length ? Math.max(...a) : null)], min: [[L], I, a => (a.length ? Math.min(...a) : null)],
    first: [[L], I, a => (a.length ? a[0] : null)], last: [[L], I, a => (a.length ? a[a.length - 1] : null)],
    inc: [[I], I, a => num(a + 1)], dec: [[I], I, a => num(a - 1)], twice: [[I], I, a => num(a * 2)],
    square: [[I], I, a => num(a * a)], half: [[I], I, a => Math.floor(a / 2)], neg: [[I], I, a => -a],
    range: [[I], L, a => (a >= 0 && a <= 30 ? [...Array(a).keys()] : null)],
    is_even: [[I], B, a => mod(a, 2) === 0], is_positive: [[I], B, a => a > 0],
    is_sorted: [[L], B, a => sorted(a).every((v, i) => v === a[i])],
    add: [[I, I], I, (a, b) => num(a + b)], sub: [[I, I], I, (a, b) => num(a - b)], mul: [[I, I], I, (a, b) => num(a * b)],
    mod: [[I, I], I, (a, b) => (b > 0 ? mod(a, b) : null)], greater: [[I, I], B, (a, b) => a > b],
    take: [[I, L], L, (n, a) => (n >= 0 ? a.slice(0, n) : null)], drop: [[I, L], L, (n, a) => (n >= 0 ? a.slice(n) : null)],
    add_each: [[I, L], L, (n, a) => lst(a.map(v => v + n))], times_each: [[I, L], L, (n, a) => lst(a.map(v => v * n))],
    above: [[I, L], L, (n, a) => a.filter(v => v > n)], concat: [[L, L], L, (a, b) => lst(a.concat(b))]
  };
  const NAMES = Object.keys(OPS);
  const typeOf = v => (typeof v === "boolean" ? B : typeof v === "number" ? I : L);
  const key = v => JSON.stringify(v);
  const fits = (kind, v) => typeOf(v) === kind;

  function run(e, x, extra) {
    if (e[0] === "x") return x;
    if (e[0] === "c") return e[1];
    const args = e.slice(1).map(a => run(a, x, extra));
    if (args.some(a => a === null)) return null;
    const op = OPS[e[0]];
    if (!op) return extra[e[0]] ? run(extra[e[0]][2], args[0], extra) : null;
    return args.every((a, i) => fits(op[0][i], a)) ? op[2](...args) : null;
  }
  const substitute = (b, a) => (b[0] === "x" ? a : b[0] === "c" ? b : [b[0], ...b.slice(1).map(p => substitute(p, a))]);
  function expand(e, extra) {
    if (e[0] === "x" || e[0] === "c") return e;
    const args = e.slice(1).map(a => expand(a, extra));
    return OPS[e[0]] ? [e[0], ...args] : substitute(expand(extra[e[0]][2], extra), args[0]);
  }
  const size = e => (e[0] === "x" || e[0] === "c" ? 1 : 1 + e.slice(1).reduce((s, a) => s + size(a), 0));
  const usesInput = e => e[0] === "x" || (e[0] !== "c" && e.slice(1).some(usesInput));
  const show = e => (e[0] === "x" ? "x" : e[0] === "c" ? String(e[1]) : `${e[0]}(${e.slice(1).map(show).join(", ")})`);

  function similarity(values, target) {
    let s = 0;
    values.forEach((v, i) => {
      const t = target[i];
      if (key(v) === key(t)) s += 1;
      else if (Array.isArray(t) && Array.isArray(v) && t.length) {
        const a = new Set(v), b = new Set(t), both = [...a].filter(q => b.has(q)).length;
        s += 0.8 * both / Math.max(new Set([...a, ...b]).size, 1) + 0.2 * (v.length === t.length);
      } else if (typeof t === "number" && typeof v === "number") s += 0.5 / (1 + Math.abs(v - t));
    });
    return s / target.length;
  }

  function search(task, budget, ops, extra, leaves) {
    const inputs = task.shown.map(p => p[0]), target = task.shown.map(p => p[1]), wanted = key(target);
    const outType = typeOf(target[0]), seen = new Set(), res = { matches: [], partials: [], cost: 0 }, near = [];
    if (budget <= 0) return res;
    const bank = [null, { int: [], list: [], bool: [] }];
    const offer = (level, e, kind, values) => {
      const k = kind + key(values);
      if (seen.has(k)) return;
      seen.add(k); level[kind].push([e, values]);
      if (kind !== outType) return;
      if (key(values) === wanted) res.matches.push(e);
      else if (e[0] !== "x" && e[0] !== "c") { const s = similarity(values, target); if (s > 0.25) near.push([s, e]); }
    };
    offer(bank[1], X, typeOf(inputs[0]), inputs);
    for (const c of [0, 1, 2, 3]) offer(bank[1], ["c", c], I, inputs.map(() => c));
    for (const e of leaves) {
      const values = inputs.map(x => run(e, x, extra)); res.cost++;
      if (!values.includes(null)) offer(bank[1], e, typeOf(values[0]), values);
    }
    const sigs = ops.map(n => [n, ...(OPS[n] || [extra[n][0], extra[n][1], null])]);
    for (let s = 2; s <= 9 && !res.matches.length && res.cost < budget; s++) {
      const level = bank[s] = { int: [], list: [], bool: [] };
      for (const [name, types, out, fn] of sigs) {
        const apply = cols => {
          res.cost++;
          const values = cols[0].map((v, i) => (fn ? fn(...cols.map(c => c[i])) : run(extra[name][2], v, extra)));
          return values.includes(null) ? null : values;
        };
        if (types.length === 1) {
          for (const [e, v] of bank[s - 1][types[0]]) {
            if (res.cost >= budget) break;
            const out_ = apply([v]); if (out_) offer(level, [name, e], out, out_);
          }
        } else for (let a = 1; a < s - 1; a++) for (const [l, lv] of bank[a][types[0]]) {
          if (res.cost >= budget) break;
          for (const [r, rv] of bank[s - 1 - a][types[1]]) {
            if (res.cost >= budget) break;
            const out_ = apply([lv, rv]); if (out_) offer(level, [name, l, r], out, out_);
          }
        }
      }
    }
    near.sort((a, b) => b[0] - a[0] || size(a[1]) - size(b[1]));
    res.partials = near.slice(0, 4); res.matches = res.matches.slice(0, 8);
    return res;
  }

  function recall(task, memory, extra, budget) {
    const res = { matches: [], partials: [], cost: 0 }, target = task.shown.map(p => p[1]), near = [];
    for (let i = memory.length - 1; i >= 0 && res.cost < budget && res.matches.length < 4; i--) {
      res.cost++;
      const values = task.shown.map(p => run(memory[i], p[0], extra));
      if (values.includes(null) || typeOf(values[0]) !== typeOf(target[0])) continue;
      if (key(values) === key(target)) res.matches.push(memory[i]);
      else { const s = similarity(values, target); if (s > 0.25) near.push([s, memory[i]]); }
    }
    res.partials = near.sort((a, b) => b[0] - a[0]).slice(0, 4);
    return res;
  }

  function fit(rows, y) { // least squares by normal equations; null if not uniquely determined
    const n = rows[0].length;
    const m = [...Array(n)].map((_, i) => [...Array(n)].map((_, j) => sum(rows.map(r => r[i] * r[j]))).concat(sum(rows.map((r, k) => r[i] * y[k]))));
    for (let c = 0; c < n; c++) {
      const p = m.slice(c).reduce((best, r, i) => (Math.abs(r[c]) > Math.abs(m[best][c]) ? i + c : best), c);
      if (Math.abs(m[p][c]) < 1e-9) return null;
      [m[c], m[p]] = [m[p], m[c]];
      for (let r = 0; r < n; r++) if (r !== c) { const f = m[r][c] / m[c][c]; m[r] = m[r].map((v, j) => v - f * m[c][j]); }
    }
    return m.map((r, i) => Math.round(r[n] / r[i]));
  }

  function numeric(task, leaves, extra, budget) {
    const res = { matches: [], partials: [], cost: 0 }, y = task.shown.map(p => p[1]);
    if (typeof y[0] !== "number") return res;
    const base = typeOf(task.shown[0][0]) === I ? [X, ["square", X]] : ["length", "sum", "max", "min", "first", "last"].map(n => [n, X]);
    const cols = base.concat(leaves).map(e => [e, task.shown.map(p => run(e, p[0], extra))]).filter(c => c[1].every(v => typeof v === "number"));
    for (let i = 0; i < cols.length; i++) for (let j = i; j < cols.length; j++) {
      if (res.cost >= budget) return res;
      res.cost++;
      const pair = i !== j, rows = cols[i][1].map((v, k) => (pair ? [v, cols[j][1][k], 1] : [v, 1]));
      const coef = fit(rows, y);
      if (!coef || !rows.every((r, k) => sum(r.map((v, q) => v * coef[q])) === y[k]) || coef.slice(0, -1).some(c => Math.abs(c) > 20)) continue;
      let e = null;
      [cols[i][0], pair ? cols[j][0] : null].slice(0, coef.length - 1).forEach((part, q) => {
        if (!coef[q]) return;
        const term = coef[q] === 1 ? part : ["mul", ["c", coef[q]], part];
        e = e ? ["add", e, term] : term;
      });
      const c = coef[coef.length - 1];
      if (e) { res.matches.push(c ? ["add", e, ["c", c]] : e); return res; }
    }
    return res;
  }

  function features(task) {
    const rows = task.shown.map(([x, y]) => {
      const xs = Array.isArray(x) ? x : [x], ys = Array.isArray(y) ? y : [Number(y)], n = xs.length, m = ys.length;
      const k = Math.min(n, m), pairs = [...Array(k).keys()].map(i => [xs[i], ys[i]]);
      const all = f => pairs.length > 0 && pairs.every(([a, b]) => f(a, b)), t = v => Math.tanh(v);
      return [Array.isArray(x), Array.isArray(y), typeof y === "boolean",
        m === n, m < n, m > n, m === n - 1, m === 1, m === 0,
        ys.every(v => xs.includes(v)), key(ys) === key(sorted(ys)), key(ys) === key(sorted(ys).reverse()),
        ys.every(v => mod(v, 2) === 0), ys.every(v => mod(v, 2) !== 0),
        ys.every(v => v > 0), ys.every(v => v < 0), ys.every(v => v >= 0),
        new Set(ys).size === m,
        key(ys) === key([...xs].reverse()), key(ys) === key(sorted(xs)),
        m > 0 && xs.includes(ys[0]), m > 0 && ys[0] === xs[0], m > 0 && ys[0] === xs[n - 1],
        all((a, b) => b === 2 * a), all((a, b) => b === a + 1), all((a, b) => b === a * a), all((a, b) => b === -a),
        t(sum(ys) / 30), t((sum(ys) - sum(xs)) / 30), t(m / 8), t(n / 8),
        t((m ? Math.max(...ys) : 0) / 20), m > 0 && n > 0 && Math.max(...ys) === Math.max(...xs),
        m > 0 && n > 0 && Math.min(...ys) === Math.min(...xs), m === 1 && ys[0] === n, m === 1 && ys[0] === sum(xs)].map(Number);
    });
    return rows[0].map((_, i) => sum(rows.map(r => r[i])) / rows.length);
  }

  function guideTop(w, task, k) {
    const [w1, b1, w2, b2] = w, f = features(task);
    const h = b1.map((b, j) => Math.tanh(b + sum(f.map((v, i) => v * w1[i][j]))));
    const scores = b2.map((b, j) => b + sum(h.map((v, i) => v * w2[i][j])));
    return scores.map((s, i) => [s, NAMES[i]]).sort((a, b) => b[0] - a[0]).slice(0, k).map(p => p[1]);
  }

  const logistic = (w, x) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, sum(w.map((v, i) => v * x[i]))))));
  const learn = (w, x, y, rate) => { const e = rate * (y - logistic(w, x)); w.forEach((_, i) => (w[i] += e * x[i])); };
  function look(task, skills) {
    const f = features(task);
    return [1, f[0], f[1], f[2], f[3], f[4], f[7], f[9], f[10], f[12], f[14], f[29], Math.min(skills, 40) / 40, f[18] + f[19]];
  }

  // state: {self:{w,tried,spent}, meta, memory, skills, uses, born}; guide: network weights
  function think(state, guide, task, cfg = {}) {
    const c = Object.assign({ budget: 4000, cycles: 1, ignition: 0.6, guideTop: 14 }, cfg);
    const x = look(task, Object.keys(state.skills).length), extra = state.skills;
    const predicted = Object.fromEntries(MODULES.map(m => [m, logistic(state.self.w[m], x)]));
    const order = [...MODULES].sort((a, b) => predicted[b] / (state.self.spent[b] + 500) - predicted[a] / (state.self.spent[a] + 500));
    const total = sum(order.map(m => 0.3 + predicted[m])), board = new Map(), trace = [];
    let leaves = [], best = null, spent = 0;
    const confident = () => best && best.conf >= c.ignition;
    for (let cycle = 0; cycle < c.cycles && !confident(); cycle++) {
      for (const m of order) {
        let share = Math.floor(c.budget * (0.3 + predicted[m]) / total / c.cycles);
        if (cycle === c.cycles - 1 && m === order[order.length - 1]) share = Math.max(share, c.budget - spent);
        share = Math.min(share, c.budget - spent);
        if (share <= 0) continue;
        const skillNames = Object.keys(extra);
        const r = m === "recall" ? recall(task, state.memory, extra, share)
          : m === "numeric" ? numeric(task, leaves, extra, share)
          : m === "guided" ? search(task, share, guideTop(guide, task, c.guideTop), extra, leaves)
          : m === "skills" ? search(task, skillNames.length ? share : 0, [...skillNames].reverse().concat(NAMES), extra, leaves)
          : search(task, share, NAMES, extra, leaves);
        spent += r.cost;
        const found = r.matches.filter(usesInput);
        trace.push({ module: m, cost: r.cost, found: found.length, shared: leaves.length, predicted: predicted[m] });
        for (const e of found) if (!board.has(key(e))) board.set(key(e), [e, m]);
        for (const [, e] of r.partials) if (usesInput(e) && size(e) > 1 && !leaves.some(l => key(l) === key(e))) leaves.push(e);
        leaves = leaves.slice(-6);
        for (const e of found.slice(0, 3)) {
          const who = board.get(key(e))[1], probe = task.probe.length ? task.probe : task.shown.map(p => p[0]);
          const chosen = probe.map(i => run(e, i, extra));
          const others = [...board.values()].map(v => v[0]).filter(o => key(o) !== key(e));
          const same = others.length ? sum(others.map(o => sum(probe.map((i, k) => Number(key(run(o, i, extra)) === key(chosen[k])))) / probe.length)) / others.length : 1;
          const ev = [1, size(e) / 4, same, Math.min(others.length, 7) / 7, ...MODULES.map(q => Number(who === q)), chosen.filter(v => v !== null).length / chosen.length];
          const conf = logistic(state.meta, ev);
          if (!best || conf > best.conf) best = { conf, expr: e, module: who, evidence: ev };
        }
        if (confident()) break;
      }
    }
    return { best, spent, trace, x, program: best && show(expand(best.expr, extra)), answers: best ? task.probe.map(i => run(best.expr, i, extra)) : [] };
  }

  // Call once the answer has been checked.
  function feedback(state, task, result, correct) {
    const winners = new Set(result.trace.filter(t => t.found).map(t => t.module));
    for (const t of result.trace) {
      learn(state.self.w[t.module], result.x, Number(winners.has(t.module)), 0.15);
      state.self.tried[t.module]++;
      state.self.spent[t.module] += 0.1 * (t.cost - state.self.spent[t.module]);
    }
    if (!result.best) return;
    learn(state.meta, result.best.evidence, Number(correct), 0.1);
    if (!correct) return;
    for (const n of Object.keys(state.skills)) if (key(result.best.expr).includes(`"${n}"`)) state.uses[n]++;
    const flat = expand(result.best.expr, state.skills);
    if (!state.memory.some(m => key(m) === key(flat))) state.memory = state.memory.concat([flat]).slice(-200);
    if (size(flat) >= 3 && !Object.values(state.skills).some(s => key(s[2]) === key(flat))) {
      state.born++;
      const name = "skill_" + state.born;
      state.skills[name] = [[typeOf(task.shown[0][0])], typeOf(task.shown[0][1]), flat];
      state.uses[name] = 0;
      while (Object.keys(state.skills).length > 24) {
        const victim = Object.keys(state.skills).slice(0, -1).reduce((a, b) => (state.uses[b] < state.uses[a] ? b : a));
        delete state.skills[victim]; delete state.uses[victim];
      }
    }
  }
  return { think, feedback, run, show, typeOf, MODULES };
})();
if (typeof module !== "undefined") module.exports = Ace;
