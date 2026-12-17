// Run with Node 22+ using node --test tests/coverageAllocation.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { allocation, shortest, finite } from "../js/lib/coverageAllocation.js";

function close(actual, expected, tolerance = 1e-7) {
  assert.ok(Math.abs(actual - expected) < tolerance, actual + " differs from " + expected);
}

test("the population example moves all 45 expected hits from B to A", () => {
  const equal = allocation(0.9, 10), best = shortest(10);
  close(50 * equal.b, 45);
  close(950 * (best.a - equal.a), 45);
  assert.equal(best.b, 0);
  close(best.length, 3.68206987);
  close(best.score, 12.04134007);
});

test("both objectives and coverage across the slider range", () => {
  for (let s = 1; s <= 12; s += 0.5) {
    const best = shortest(s), equal = allocation(0.9, s);
    close(0.95 * best.a + 0.05 * best.b, 0.9);
    for (let i = 0; i <= 900; i++) {
      const row = allocation(i / 1000, s);
      close(0.95 * row.a + 0.05 * row.b, 0.9);
      assert.ok(row.length >= best.length - 1e-7);
      assert.ok(row.score >= equal.score - 1e-7);
    }
    for (const n of [99, 999, 1999]) {
      const {standard, density, excluded} = finite(n, s);
      close(0.95 * density.a + 0.05 * density.b, 0.9);
      assert.ok(excluded >= 0 && excluded <= 1);
      assert.ok(density.b >= 0 && density.b <= 1 - excluded + 1e-8);
      assert.ok(density.length <= standard.length + 1e-7);
      if (s === 1) assert.deepEqual(density, standard);
    }
  }
});

test("finite calibration agrees with independent beta quantile integration", () => {
  // n, P(B excluded), P(hit | B), mean length and interval score for density ordering
  for (const [n, excluded, b, length, score] of [
    [99,   0.7286773155, 0.06568433, 3.78993730, 11.48444708],
    [999,  0.9856591504, 0.0007816144, 3.69469304, 12.04618907],
    [1999, 0.9990791633, 0.0000285148, 3.68832438, 12.0478958]
  ]) {
    const result = finite(n, 10);
    close(result.excluded, excluded);
    close(result.density.b, b);
    close(result.density.length, length);
    close(result.density.score, score);
  }
  const {standard} = finite(999, 10);
  close(standard.length, 4.77512659);
  close(standard.score, 5.98819796);
});
