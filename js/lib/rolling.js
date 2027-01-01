// Three ways to calibrate a model trained one case at a time. Used by demo 38.
import { mulberry32, randn } from "./stats.js";

// Rolling conformal set of Cheng, Liang & Foygel Barber (arXiv:2609.26951, eq. 4) for absolute
// residuals: keep y when #{i : |y - pred[i]| > res[i]} < (1 - alpha)(n + 1).
// pred[i] is the i-th past model's prediction at the new input, res[i] its own next-case error.
// Returns disjoint [lo, hi] pieces. An infinite piece means too few comparisons.
export function rollingSet(pred, res, alpha) {
  const n = pred.length, need = n - (1 - alpha) * (n + 1) + 1e-9;   // keep when #covering > need
  if (need < 0) return [[-Infinity, Infinity]];
  const ev = [];
  for (let i = 0; i < n; i++) ev.push([pred[i] - res[i], 1], [pred[i] + res[i], -1]);
  ev.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const out = [];
  let c = 0, start = null;
  for (const [x, d] of ev) {
    c += d;
    if (start === null && c > need) start = x;
    else if (start !== null && c <= need) { out.push([start, x]); start = null; }
  }
  return out;
}

export function splitRadius(res, alpha) {
  const k = Math.ceil((1 - alpha) * (res.length + 1) - 1e-9);
  return k > res.length ? Infinity : Float64Array.from(res).sort()[k - 1];
}

const dot = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; };

// One training run: y = x'theta + noise, a linear model updated by one gradient step per case.
// The learning rate is step * (1 + i/40)^-decay, so decay = 0 keeps it constant.
// path[i] is the model just before case i and res[i] its absolute error on that case.
export function train(rng, { n, decay = 0, d = 10, step = 0.05 }) {
  const gauss = () => Float64Array.from({ length: d }, () => randn(rng));
  const theta = gauss(), path = [new Float64Array(d)], res = [], X = [], Y = [];
  for (let i = 0; i < n; i++) {
    const x = gauss(), y = dot(x, theta) + randn(rng), w = path[i], e = y - dot(x, w);
    const rate = step * (1 + i / 40) ** -decay;
    res.push(Math.abs(e)); X.push(x); Y.push(y);
    path.push(w.map((v, j) => v + rate * e * x[j]));
  }
  return { gauss, theta, path, res, X, Y };
}

// Coverage and length for one training run. Every method sees the same n cases. burn is the
// number of early cases left out of calibration by the two methods that use the training path.
export function stream(rng, opts) {
  const { n, burn, alpha = 0.1, tests = 10 } = opts, half = Math.floor(n / 2);
  const { gauss, theta, path, res, X, Y } = train(rng, opts);
  const held = [];
  for (let i = half; i < n; i++) held.push(Math.abs(Y[i] - dot(X[i], path[half])));
  const late = res.slice(burn), rOne = splitRadius(late, alpha), rSplit = splitRadius(held, alpha);
  const sum = { rolling: [0, 0], one: [0, 0], split: [0, 0] };
  for (let t = 0; t < tests; t++) {
    const x = gauss(), y = dot(x, theta) + randn(rng);
    const set = rollingSet(path.slice(burn, n).map((w) => dot(x, w)), late, alpha);
    sum.rolling[0] += set.some(([lo, hi]) => lo <= y && y <= hi);
    sum.rolling[1] += set.reduce((s, [lo, hi]) => s + hi - lo, 0);
    sum.one[0] += Math.abs(y - dot(x, path[n])) <= rOne; sum.one[1] += 2 * rOne;
    sum.split[0] += Math.abs(y - dot(x, path[half])) <= rSplit; sum.split[1] += 2 * rSplit;
  }
  for (const k in sum) sum[k] = sum[k].map((v) => v / tests);
  return sum;
}

// Means over streams, with standard errors computed between streams.
export function experiment(opts, streams = 200, seed = 1) {
  const rng = mulberry32(seed), acc = {};
  for (let s = 0; s < streams; s++) {
    const r = stream(rng, opts);
    for (const k in r) {
      const a = acc[k] ??= { cov: [], len: [] };
      a.cov.push(r[k][0]); a.len.push(r[k][1]);
    }
  }
  const stat = (v) => {
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    return [m, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length)];
  };
  const out = {};
  for (const k in acc) out[k] = { cov: stat(acc[k].cov), len: stat(acc[k].len) };
  return out;
}
