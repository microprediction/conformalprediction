// Run with Node 22+ using node --test tests/rolling.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { rollingSet, experiment } from "../js/lib/rolling.js";
import { mulberry32, randn } from "../js/lib/stats.js";

test("the interval sweep agrees with the definition of the rolling set", () => {
  const rng = mulberry32(5);
  for (let rep = 0; rep < 200; rep++) {
    const n = 5 + Math.floor(60 * rng()), alpha = [0.05, 0.1, 0.3][rep % 3];
    const pred = Array.from({ length: n }, () => 2 * randn(rng));
    const res = Array.from({ length: n }, () => Math.abs(randn(rng)));
    const set = rollingSet(pred, res, alpha);
    for (let k = 0; k < 200; k++) {
      const y = 16 * rng() - 8;
      const worse = pred.filter((p, i) => Math.abs(y - p) > res[i]).length;
      assert.equal(set.some(([lo, hi]) => lo <= y && y <= hi), worse < (1 - alpha) * (n + 1));
    }
  }
});

test("coverage respects the guarantees: 80% for rolling, 90% for split", () => {
  for (const [n, burn] of [[100, 0], [400, 0], [400, 200]]) {
    const r = experiment({ n, burn }, 200, 3);
    assert.ok(r.rolling.cov[0] > 0.8);
    assert.ok(r.split.cov[0] > 0.9 - 4 * r.split.cov[1]);
    for (const k in r) assert.ok(Number.isFinite(r[k].len[0]));
  }
});
