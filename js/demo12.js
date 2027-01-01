// Demo 12 — A certified safety envelope for robotics and control.
// Coverage is exactly the right object here: a controller does not need a sharp forecast
// of the next state, it needs a *region* the true state is guaranteed to lie in, so it can
// prove it stays clear of an obstacle. The certificate is about a whole run, so each past
// rollout contributes ONE score, its largest error over the horizon. The pointwise tube
// (errors pooled over time points) is drawn for contrast: it does not certify the run.
import { mulberry32, sampleNormal, linspace, conformalQuantile, pct, fmt } from "./lib/stats.js";
import { Plot, autoResize } from "./lib/plot.js";
import { slider, readouts, button } from "./lib/ui.js";

const main = new Plot(document.getElementById("main"), {
  xlim: [0, 30], ylim: [0, 7], xlabel: "time step", ylabel: "position",
});

const setRO = readouts(document.getElementById("readouts"),
  ["target 1−α", "whole runs inside the tube", "whole runs inside the pointwise tube", "clearance margin", "certified clear?"]);

const ctrls = document.getElementById("controls");
let seed = 53;

const state = { alpha: 0.05, sigma: 0.45, ceiling: 6.0, horizon: 30 };

// nominal predicted trajectory: accelerate, then level off below the obstacle
const path = (t) => 1 + 3.2 * (1 - Math.exp(-t / 7));

function simulate() {
  const rng = mulberry32(seed);
  const T = state.horizon, sg = state.sigma;
  const steps = Array.from({ length: T }, (_, i) => i + 1);
  // one rollout: errors of the predictor against the realised state at each step
  const rollout = () => steps.map(() => sampleNormal(rng, 0, sg));
  const maxAbs = (r) => Math.max(...r.map(Math.abs));
  // calibration: one score per rollout (its maximum) for the certified tube, and one
  // error at a random step per rollout for the pointwise tube
  const maxScores = [], pointScores = [];
  for (let r = 0; r < 400; r++) {
    const e = rollout();
    maxScores.push(maxAbs(e));
    pointScores.push(Math.abs(e[Math.floor(rng() * T)]));
  }
  const q = conformalQuantile(maxScores, state.alpha);
  const qPoint = conformalQuantile(pointScores, state.alpha);
  // fresh rollouts: how often is the ENTIRE run inside each tube? The first is drawn.
  const NTEST = 2000;
  let inTube = 0, inPoint = 0, shown = null;
  for (let r = 0; r < NTEST; r++) {
    const e = rollout(), m = maxAbs(e);
    if (!shown) shown = e;
    if (m <= q) inTube++;
    if (m <= qPoint) inPoint++;
  }
  const teT = steps, teY = steps.map((t, i) => path(t) + shown[i]);
  // certified clear if the whole tube stays below the ceiling over the horizon
  const tubeTop = Math.max(...steps.map(t => path(t) + q));
  const margin = state.ceiling - tubeTop;
  return { q, qPoint, teT, teY, cov: inTube / NTEST, covPoint: inPoint / NTEST, margin, certified: margin > 0, T };
}

function draw() {
  const S = simulate();
  main.setLimits([0, S.T], [0, Math.max(7, state.ceiling + 1.2)]);
  main.clear("#fff");
  main.axes({ grid: true });

  // keep-out zone above the ceiling
  const gt = linspace(0, S.T, 120);
  main.band(gt, gt.map(() => state.ceiling), gt.map(() => Infinity), { color: "rgba(185,28,28,0.08)" });
  main.hline(state.ceiling, { color: "rgba(185,28,28,0.8)", dash: [5, 4], width: 2, label: "obstacle" });

  // conformal safety tube
  const glo = gt.map(t => path(t) - S.q), ghi = gt.map(t => path(t) + S.q);
  main.band(gt, glo, ghi, { color: "rgba(21,128,61,0.14)" });
  for (const sgn of [-1, 1]) main.line(gt, gt.map(t => path(t) + sgn * S.qPoint), { color: "rgba(0,0,0,0.45)", width: 1.2, dash: [2, 4] });
  main.line(gt, gt.map(t => path(t)), { color: "#15803d", width: 2 });

  // realised states, coloured by containment
  const inX = [], inY = [], outX = [], outY = [];
  for (let k = 0; k < S.teT.length; k++) {
    const t = S.teT[k], y = S.teY[k];
    const inside = y >= path(t) - S.q && y <= path(t) + S.q;
    (inside ? inX : outX).push(t);
    (inside ? inY : outY).push(y);
  }
  main.points(inX, inY, { color: "rgba(21,128,61,0.7)", radius: 2.2 });
  main.points(outX, outY, { color: "rgba(185,28,28,0.95)", radius: 3.0 });
  main.legend([
    { label: "predicted state", color: "#15803d" },
    { label: "safety tube (whole run)", color: "rgba(21,128,61,0.4)" },
    { label: "pointwise tube (not a certificate)", color: "rgba(0,0,0,0.5)", dash: [2, 4] },
    { label: "realised, contained", color: "rgba(21,128,61,0.75)" },
    { label: "realised, escaped", color: "rgba(185,28,28,0.95)" },
  ], { x: main.X(0) + 8, y: main.Y(Math.max(7, state.ceiling + 1.2)) + 8 });

  setRO("target 1−α", pct(1 - state.alpha, 0));
  setRO("whole runs inside the tube", pct(S.cov, 1), S.cov >= 1 - state.alpha - 0.02 ? "good" : "warn");
  setRO("whole runs inside the pointwise tube", pct(S.covPoint, 1), "bad");
  setRO("clearance margin", fmt(S.margin, 2));
  setRO("certified clear?", S.certified ? "yes ✓" : "no", S.certified ? "good" : "bad");
}

slider(ctrls, { label: "risk budget α", min: 0.005, max: 0.2, step: 0.005, value: state.alpha, fmt: v => v.toFixed(3) },
  v => { state.alpha = v; draw(); });
slider(ctrls, { label: "process noise σ", min: 0.1, max: 1.2, step: 0.05, value: state.sigma, fmt: v => v.toFixed(2) },
  v => { state.sigma = v; draw(); });
slider(ctrls, { label: "obstacle height", min: 3.5, max: 7.0, step: 0.1, value: state.ceiling, fmt: v => v.toFixed(1) },
  v => { state.ceiling = v; draw(); });
slider(ctrls, { label: "horizon", min: 10, max: 40, step: 1, value: state.horizon, fmt: v => v.toFixed(0) },
  v => { state.horizon = v; draw(); });
button(ctrls, "↻ new rollout", () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; draw(); });

autoResize(main, draw);
draw();
