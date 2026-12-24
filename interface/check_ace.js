// Parity check: node interface/check_ace.js
const Ace = require("./ace.js"), data = require("./ace_data.json");
let right = 0;
for (const task of data.held) {
  const state = JSON.parse(JSON.stringify(data.state));
  const result = Ace.think(state, data.guide, { shown: task.shown, probe: task.hidden.map(p => p[0]) });
  right += result.best ? Number(task.hidden.every((p, i) => JSON.stringify(result.answers[i]) === JSON.stringify(p[1]))) : 0;
}
console.log(`javascript solves ${right} / ${data.held.length}, python ${data.python_right}`);
if (Math.abs(right - data.python_right) > 3) process.exit(1);
