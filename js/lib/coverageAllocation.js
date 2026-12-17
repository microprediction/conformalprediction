// Group A has N(0,1) outcomes, B has N(0,s²), 1 <= s <= 12.
import { betaCdf, betaPdf, normInv, normPdf } from "./stats.js";

const A = 0.95, B = 0.05, target = 0.9;

// P(|Z| <= z) for Z standard normal. Small errors in this probability
// are magnified by the beta CDF. Use the positive series obtained by
// factoring 2φ(z) out of the integral, for the radii here (0 <= z < 6).
function mass(z) {
  let term = z, sum = z;
  for (let i = 3; term > 1e-16 * sum; i += 2) {
    term *= z * z / i;
    sum += term;
  }
  return 2 * normPdf(z) * sum;
}

// Expected 90% interval score in standard deviations, c = P(|Z| <= z).
function loss(z, c) {
  return 2 * z + 40 * (normPdf(z) - z * (1 - c) / 2);
}

function summary(a, b, za, zb, s) {
  return {
    a, b, ra: za, rb: s * zb,
    length: 2 * (A * za + B * s * zb),
    score: A * loss(za, a) + B * s * loss(zb, b)
  };
}

// Choose coverage b in B, then solve for A's share of the same 90% total.
export function allocation(b, s) {
  const a = (target - B * b) / A;
  return summary(a, b, normInv((1 + a) / 2), normInv((1 + b) / 2), s);
}

// At a common density cutoff, the two squared standardized radii differ
// by 2 log s, unless even the peak of B falls short.
export function shortest(s) {
  const gap = 2 * Math.log(s);
  if (s === 1) return allocation(target, s);
  if (A * mass(Math.sqrt(gap)) >= target) return allocation(0, s);
  let lo = 0, hi = 2;
  for (let i = 0; i < 48; i++) {
    const z = (lo + hi) / 2;
    if (A * mass(Math.sqrt(gap + z * z)) + B * mass(z) < target) lo = z;
    else hi = z;
  }
  return allocation(mass((lo + hi) / 2), s);
}

// For n = 99, 999 or 1999, the pooled coverage Q given calibration
// has law Beta(k,n+1-k). Integrate in radius coordinates so that there
// is no inverse-normal singularity at Q = 1. The omitted tail past five
// standard deviations has negligible beta mass even at n = 99.
export function finite(n, s) {
  const k = target * (n + 1), l = n + 1 - k;
  const gap = 2 * Math.log(s), start = Math.sqrt(gap);
  const excluded = betaCdf(A * mass(start), k, l);

  function average(equal) {
    let total = 0, b = 0, length = 0, score = 0;
    // Composite Simpson quadrature, with dQ/dz as the Jacobian.
    function integrate(end, radii) {
      if (!end) return;
      const steps = 800, h = end / steps;
      for (let i = 0; i <= steps; i++) {
        const [za, zb, dq] = radii(i * h);
        const ca = mass(za), cb = mass(zb);
        const q = A * ca + B * cb;
        const factor = i === 0 || i === steps ? 1 : i % 2 ? 4 : 2;
        const w = h / 3 * factor * dq * betaPdf(q, k, l);
        const row = summary(ca, cb, za, zb, s);
        total += w;
        b += w * cb;
        length += w * row.length;
        score += w * row.score;
      }
    }
    if (equal) {
      integrate(5, z => [z, z, 2 * normPdf(z)]);
    } else {
      // Before B enters, vary A's radius. Then vary B's and recover A's.
      integrate(start, z => [z, 0, 2 * A * normPdf(z)]);
      integrate(5, z => {
        const za = Math.sqrt(gap + z * z);
        const slope = za === 0 ? 1 : z / za;
        return [za, z, 2 * (A * normPdf(za) * slope + B * normPdf(z))];
      });
    }
    b = equal ? target : b / total;
    return { a: (target - B * b) / A, b, length: length / total, score: score / total };
  }

  const standard = average(true);
  return { standard, density: s === 1 ? standard : average(false), excluded };
}
