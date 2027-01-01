import { mulberry32, randn } from "./lib/stats.js";
import { experiment, rollingSet, splitRadius, train } from "./lib/rolling.js";

const el = (id) => document.getElementById(id), ALPHA = 0.1, STREAMS = 400;
const line = (x1, x2, y, color, width) =>
  `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="${width}"/>`;

function fan(opts) {
  const rng = mulberry32(12), { path, res, gauss } = train(rng, opts), x = gauss();
  const at = (w) => w.reduce((s, v, j) => s + v * x[j], 0);
  const pred = path.slice(opts.burn, opts.n).map(at), late = res.slice(opts.burn);
  const set = rollingSet(pred, late, ALPHA), now = at(path[opts.n]), r = splitRadius(late, ALPHA);
  const reach = Math.max(6, ...set.flat().map((v) => Math.abs(v - now)), r) * 1.15;
  const X = (v) => Math.max(120, Math.min(630, 375 + (v - now) / reach * 255));
  const every = Math.max(1, Math.ceil(pred.length / 60)), rows = [];
  for (let i = 0; i < pred.length; i += every) rows.push(i);
  let s = rows.map((i, k) => line(X(pred[i] - late[i]), X(pred[i] + late[i]), 8 + k * 215 / rows.length, "#9a9aa4", 1.4)).join("");
  s += `<text x="0" y="20">earlier models</text><text x="0" y="220">later models</text>`;
  s += set.map(([a, b]) => line(X(a), X(b), 248, "var(--accent)", 8)).join("") + `<text x="0" y="252">rolling set</text>`;
  s += line(X(now - r), X(now + r), 280, "var(--warn)", 8) + `<text x="0" y="284">current model</text>`;
  el("fan").innerHTML = s;
}

function update() {
  const n = +el("n").value, burn = Math.round(n * el("burn").value), opts = { n, burn, decay: +el("decay").value };
  fan(opts);
  const r = experiment(opts, STREAMS, 1);
  let worst = 0;
  for (const k in r) {
    el(k + "-cov").textContent = (100 * r[k].cov[0]).toFixed(1) + "%";
    el(k + "-len").textContent = r[k].len[0].toFixed(2);
    worst = Math.max(worst, r[k].cov[1]);
  }
  el("rolling-kept").textContent = n - burn;
  el("cap").textContent = `Averages over ${STREAMS} training runs, ten new cases each`;
  el("se").textContent = `Simulation error in the coverages is at most ±${(200 * worst).toFixed(1)} points (two standard errors).`;
}

for (const id of ["n", "burn", "decay"]) el(id).onchange = update;
update();
