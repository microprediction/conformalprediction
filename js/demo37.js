import { allocation, shortest, finite } from "./lib/coverageAllocation.js";
import { normPdf } from "./lib/stats.js";

const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const spread = el("spread"), share = el("share"), size = el("size");
let mode = "equal";

function percent(p) {
  if (p > 0 && p < 0.000001) return "<0.0001%";
  if (p < 1 && p > 0.999999) return ">99.9999%";
  const digits = Math.min(p, 1 - p) < 0.01 ? 4 : 2;
  return Number((100 * p).toFixed(digits)) + "%";
}

function population(s) {
  const equal = allocation(0.9, s);
  const row = mode === "short" ? shortest(s) : allocation(+share.value / 100, s);
  if (mode === "short") share.value = row.b * 100;
  for (const id of ["short", "equal"]) {
    el(id).setAttribute("aria-pressed", mode === id ? "true" : "false");
  }
  put("share-value", percent(row.b));
  share.setAttribute("aria-valuetext", percent(row.b));
  put("spread-value", s + "×");
  spread.setAttribute("aria-valuetext", s + " times the spread of A");
  const maxWidth = 2 * Math.max(equal.rb, allocation(0, s).ra);
  for (const [id, count] of [["a", 950], ["b", 50]]) {
    const width = 2 * row["r" + id];
    put(id + "-rate", percent(row[id]));
    put(id + "-hits", Number((row[id] * count).toFixed(2)) + " of " + count);
    el(id + "-bar").style.width = (100 * width / maxWidth) + "%";
    put(id + "-width", width.toFixed(2));
  }
  put("length", row.length.toFixed(3));
  put("score", row.score.toFixed(3));

  const moved = Number((50 * (0.9 - row.b)).toFixed(2));
  const count = moved === 1 ? "hit" : "hits";
  if (s === 1 && row.b === 0.9) {
    put("explain", "With equal spreads the two rules agree. Covering 90% in each group also gives the shortest mean length.");
  } else if (mode === "short" && row.b === 0) {
    put("explain", "A’s interval grows from " + (2 * equal.ra).toFixed(2) + " to " +
      (2 * row.ra).toFixed(2) + ". That buys 45 more hits in A, enough to give up all 45 in B. " +
      "Mean length falls by " + (100 * (1 - row.length / equal.length)).toFixed(1) +
      "% while the mean interval score rises from " + equal.score.toFixed(3) + " to " + row.score.toFixed(3) + ".");
  } else if (row.b === 0.9) {
    put("explain", "855 hits in A and 45 in B make 900. Choose “Shortest mean length” to see where those 45 hits go.");
  } else {
    const change = 100 * (row.length / equal.length - 1);
    const comparison = Math.abs(change) < 0.05 ? "changes by less than 0.05%" :
      (change < 0 ? "falls by " : "rises by ") + Math.abs(change).toFixed(1) + "%";
    put("explain", "Compared with 90% in each group, A gains " + moved + " " + count +
      " and B loses the same number. Mean length " + comparison +
      ". The mean interval score goes from " + equal.score.toFixed(3) + " to " + row.score.toFixed(3) + ".");
  }
}

// The two curves share both axes. Only their positive halves near zero are shown.
const x = value => 48 + 110 * value;
const y = height => 160 - 360 * height;
const edge = normPdf(2);
function axes() {
  const ticks = [];
  for (let j = 0; j <= 4; j++) {
    const h = y(j / 10);
    ticks.push('<line x1="48" x2="488" y1="' + h + '" y2="' + h + '"/>',
      '<text x="39" y="' + (h + 5) + '" text-anchor="end">' + (j / 10).toFixed(1) + '</text>',
      '<text x="' + x(j) + '" y="181" text-anchor="middle">' + j + '</text>');
  }
  el("ticks").innerHTML = ticks.join("");
}

function curves(s) {
  for (const [id, scale, value] of [["a", 1, 2], ["b", s, 0]]) {
    const points = Array.from({ length: 201 }, (_, i) =>
      x(i / 50).toFixed(2) + "," + y(normPdf(i / 50, 0, scale)).toFixed(2));
    el("curve-" + id).setAttribute("d", "M" + points.join("L"));
    el("point-" + id).setAttribute("cx", x(value));
    el("point-" + id).setAttribute("cy", y(normPdf(value, 0, scale)));
  }
  el("drop").setAttribute("y1", y(edge));
  const peak = normPdf(0, 0, s);
  put("edge", edge.toFixed(4));
  put("peak", peak.toFixed(4));
  put("chart-desc", "Density in A at 2 is " + edge.toFixed(4) +
    ". The peak density in B is " + peak.toFixed(4) + ".");
  const optimum = shortest(s);
  if (edge > peak) {
    put("reason", "Even two units from the centre of A, an extra sliver of interval covers more probability than it would at the very centre of B.");
  } else if (optimum.b === 0) {
    put("reason", "B’s peak now exceeds A’s height at 2. But A reaches the target even earlier, before its density drops to B’s peak.");
  } else {
    put("reason", "B’s peak is high enough for B to enter before A reaches the target. The shortest rule covers " +
      percent(optimum.b) + " of B at this spread.");
  }
}

function calibration(s) {
  const n = +size.value;
  const {standard, density, excluded} = finite(n, s);
  put("parameters", "B’s spread " + s + "× A’s · rank " + (0.9 * (n + 1)).toLocaleString("en-US"));
  put("finite-a", percent(density.a));
  put("finite-b", percent(density.b));
  for (const [id, row] of [["std", standard], ["den", density]]) {
    put(id + "-length", row.length.toFixed(3));
    put(id + "-score", row.score.toFixed(3));
  }
  put("exclusion", s === 1 ? "Both groups have the same spread, so the two rankings coincide." :
    "The density rule gives B zero coverage in " + percent(excluded) +
    " of calibration samples. Averaging over all samples, it covers " + percent(density.b) +
    " of new B cases. Both rules still cover 90% overall.");
}

function update() {
  const s = +spread.value;
  population(s);
  curves(s);
  calibration(s);
}

el("equal").onclick = () => { mode = "equal"; share.value = 90; population(+spread.value); };
el("short").onclick = () => { mode = "short"; population(+spread.value); };
share.oninput = () => { mode = +share.value === 90 ? "equal" : "custom"; population(+spread.value); };
spread.oninput = update;
size.onchange = () => calibration(+spread.value);
el("reset").onclick = () => {
  mode = "equal";
  share.value = 90;
  spread.value = 10;
  size.value = 999;
  update();
};
axes();
update();
