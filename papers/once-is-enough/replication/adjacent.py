"""Randomized rank laws, exact on Fraction inputs. Ranks in the code start at 0."""
from bisect import bisect_left, bisect_right
from fractions import Fraction as F


def rows(scores, c=F(1, 4)):
    """Return the conditional bin probabilities for every sorted position."""
    a = sorted(scores)
    N = len(a)
    assert N >= 2 and 0 <= a[0] <= a[-1] <= 1 and 0 <= c < F(1, 2)
    gap = [b - a0 for a0, b in zip([0] + a, a + [1])]
    swap = [0] + [c * (gap[j-1] + gap[j+1]) for j in range(1, N)] + [0]
    out = []
    for i in range(N):
        p = [F(0)] * N
        if i:
            p[i-1] = swap[i]
        if i < N-1:
            p[i+1] = swap[i+1]
        p[i] = 1 - swap[i] - swap[i+1]
        out.append(p)
    return out


def kernel(batch, candidate, c=F(1, 4)):
    """Use the average of the rows of a tie block."""
    z = sorted([*batch, candidate])
    i = bisect_left(z, candidate)
    j = bisect_right(z, candidate)
    return [sum(col)*F(1, j-i) for col in zip(*rows(z, c)[i:j])]


def quantile(p, tau):
    """The same tau must be used at all candidates on a predictive curve."""
    assert 0 <= tau <= 1
    if tau == 0 or tau == 1:
        return tau
    for i, mass in enumerate(p):
        if mass and tau <= mass:
            return (i + tau / mass) / len(p)
        tau -= mass
    raise ArithmeticError('rank masses did not sum to one')


def mean(p):
    return sum(m * F(2*i+1, 2*len(p)) for i, m in enumerate(p))


def encode(scores, selected, c):
    """Export the left and right segment limits of the mean rank.

    scores are original percentiles at ordered vertices of a candidate curve.
    The vertices include 0, 1 and every calibration cut. selected indexes the
    calibration cuts, allowing repeats. The decoder receives only rank levels.
    """
    batch = [scores[j] for j in selected]
    segments = []
    for a, b in zip(scores[:-1], scores[1:]):
        # Two interior evaluations give the exact one-sided limits, since the
        # mean is affine in the score between successive calibration cuts.
        left = mean(kernel(batch, (2*a+b)/3, c))
        right = mean(kernel(batch, (a+2*b)/3, c))
        segments.append((2*left-right, 2*right-left))
    return segments


def recover(segments, N, c):
    """No original scores, rank indices, or batch values supplied."""
    result = [F(0)]
    for lo, hi in segments:
        i = int(N * (lo+hi)/2)
        slope = c/N if i in (0, N-1) else 2*c/N
        result.append(result[-1] + (hi-lo)/slope)
    return result


def check():
    from itertools import combinations_with_replacement
    from random import Random
    c = F(1, 4)
    grid = [F(i, 6) for i in range(7)]
    count = 0
    for N in range(2, 8):
        for bag in combinations_with_replacement(grid, N):
            # Check every choice of the held-out label, including tied ones.
            laws = [kernel(bag[:i] + bag[i+1:], v, c) for i, v in enumerate(bag)]
            assert all(min(p) >= 0 and sum(p) == 1 for p in laws)
            assert all(sum(col) == 1 for col in zip(*laws))
            # Conditional excess over the sorted coupling.
            diff = sum(2*u*(F(2*i+1,2*N)-mean(laws[i])) for i,u in enumerate(bag))/N
            g = [b-a for a,b in zip((0,)+bag,bag+(1,))]
            rhs = 2*c*sum(g[i]*(g[i-1]+g[i+1]) for i in range(1,N))/N**2
            assert diff == rhs
            count += 1
        for batch in combinations_with_replacement(grid[1:-1], N-1):
            laws = [kernel(batch,v,c) for v in grid]
            for a,b in zip(laws[:-1], laws[1:]):
                assert all(sum(a[:i]) >= sum(b[:i]) for i in range(1,N))
                assert mean(b) - mean(a) >= c/(6*N)
                assert all(quantile(a,F(i,8)) <= quantile(b,F(i,8)) for i in range(9))
    print('Exact rational checks on augmented bags, including ties:', count)
    rng = Random(183)
    original = [F(i*i, 40*40) for i in range(41)]
    current = original
    for j in range(100):
        selected = rng.choices(range(1,40), k=15)
        rep = encode(current, selected, c)
        current = recover(rep, 16, c)
        assert current == original
    assert rep == encode(original, selected, c)
    print('100 replacements with overlapping batches recovered every vertex exactly.')


if __name__ == '__main__':
    check()
