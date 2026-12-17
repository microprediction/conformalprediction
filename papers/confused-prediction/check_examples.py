"""Checks for Confused Prediction. Run with Python 3.9+ using the standard library.

Checks only the mathematical constructions, never the spurious implication (S).
Probabilities are exact fractions. Clock matrices use the truth for the row
and the first guess for the column.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod


def check_families():
    targets = range(4)
    orders = list(permutations(targets))
    options = [[{j for j in targets if mask >> j & 1}
                for mask in range(16) if mask >> i & 1] for i in targets]
    counts = Counter()
    for sets in product(*options):
        # A permutation assigns a distinct score to every vertex.
        hist = Counter(tuple(sum(score[j] <= score[i] for j in A)
                             for i, A in enumerate(sets)) for score in orders)
        sizes = tuple(map(len, sets))
        marg = [Counter() for _ in targets]
        for ranks, freq in hist.items():
            for i, r in enumerate(ranks):
                marg[i][r] += freq
        n = len(orders)
        # Check factorization on the whole product support, including missing tuples.
        mutual = all(hist[r] * n**3 == prod(marg[i][r[i]] for i in targets)
                     for r in product(*(range(1, a+1) for a in sizes)))
        records = forest = True
        for i, j in combinations(targets, 2):
            A, B = sets[i], sets[j]
            a, b, u = len(A), len(B), len(A | B)
            joint = sum(k for r, k in hist.items() if r[i] == a and r[j] == b)
            expected = {(True, True): 0, (True, False): Fraction(1, a*u),
                        (False, True): Fraction(1, b*u),
                        (False, False): Fraction(a+b, a*b*u)}[i in B, j in A]
            assert Fraction(joint, n) == expected
            records &= joint*n == marg[i][a]*marg[j][b]
            forest &= A.isdisjoint(B) or (A < B and j not in A) or (B < A and i not in B)
        assert mutual == records == forest, (sets, mutual, records, forest)
        counts[mutual, records, forest] += 1
    assert sum(counts.values()) == 4096
    print('families (independent ranks, pairwise independent records, forest):', dict(counts))
    print('orders per family:', len(orders), 'pair checks:', 4096*6)


def window_probability(past, future, lag):
    # Count linear extensions from smallest to largest. Each target must be
    # preceded by every other member of its window.
    width = past + 1 + future
    size = width + lag
    need = [0] * size
    for start in (0, lag):
        t = start + past
        need[t] = (((1 << width)-1) << start) ^ (1 << t)

    @lru_cache(None)
    def count(left):
        if not left:
            return 1
        return sum(count(left ^ (1 << i)) for i in range(size)
                   if left >> i & 1 and not (need[i] & left))
    return Fraction(count((1 << size)-1), factorial(size))



def check_rotations():
    """The cycle on yesterday's file cancels all but the last swap."""
    for n in range(2, 30):
        # c=(0,...,n-2), d=(0,...,n-1), composed right to left.
        inv_c = [(i - 1) % (n - 1) for i in range(n - 1)] + [n - 1]
        difference = [inv_c[(i + 1) % n] for i in range(n)]
        assert difference == list(range(n - 2)) + [n - 1, n - 2]
    print("one-place rotations: checked file sizes 2..29")


def check_clocks():
    """Each word is an event. Run both the independent and copied-coin laws."""
    for n in range(1, 9):
        for word in product((-1, 1), repeat=n):
            for p in (Fraction(1, 2**n), Fraction(int(len(set(word)) == 1), 2)):
                sets, confusion = Counter(), Counter()
                for hand, step in product(range(3), (1, -1)):
                    first = (hand + step) % 3
                    mass = (p if step == 1 else 1 - p) / 3
                    sets[frozenset((hand, first))] += mass
                    confusion[hand, first] += mass
                assert len(sets) == 3 and set(sets.values()) == {Fraction(1, 3)}
                assert 3 * confusion[0, 1] == p
                assert sum(confusion.values()) == 1
                # Given the uniform pair law, each mark appears with probability 2/3.
                u = Fraction(2, 3)
                for i, j in combinations(range(3), 2):
                    joint = sets[frozenset((i, j))]
                    assert (joint - u**2) / (u * (1 - u)) == Fraction(-1, 2)
    print("three-hour clock: checked both laws for all words of length 1..8")


def triangle(i, j, m):
    # Sparse integer matrix. Noon has index m-1.
    a = Counter()
    for u, v in ((i, j), (j, m - 1), (m - 1, i)):
        a[u, v], a[v, u] = 1, -1
    return a


def bracket(a, b):
    # Counter subtraction discards negative entries. Accumulate with signs instead.
    c = Counter()
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if j == k:
                c[i, l] += x * y
            if l == i:
                c[k, j] -= y * x
    return c


def check_triangles():
    for m in range(3, 13):
        edges = {(i, j): triangle(i, j, m) for i, j in permutations(range(m-1), 2)}
        for a in edges.values():
            assert all(sum(a[i, j] for j in range(m)) == 0 for i in range(m))
            assert all(a[i, j] == -a[j, i] for i, j in a)
        for i, j, k in permutations(range(m-1), 3):
            a, b, c = edges[i, j], edges[j, k], edges[i, k]
            diff = bracket(a, b)
            diff.update(a)
            diff.update(b)
            diff.subtract(c)
            diff.subtract(c)
            assert not any(diff.values())
    print("invisible directions and commutators: checked clocks with 3..12 marks")


if __name__ == '__main__':
    check_rotations()
    check_clocks()
    check_triangles()
    check_families()
    for past, future in [(5, 4), (4, 5)]:
        observed = [window_probability(past, future, d) for d in range(1, 7)]
        assert observed == [0]*4 + [Fraction(1, 150), Fraction(1, 80)]
        print(f'{past} past + {future} future, joint records at lags 1..6:',
              ', '.join(map(str, observed)))
