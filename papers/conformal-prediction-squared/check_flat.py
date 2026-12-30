"""Reproduce the Melbourne example using the Python standard library.

Run python check_flat.py to check the bundled 240 preceding percentiles.
To verify these against refitted forecasts, run python check_flat.py data/victoria.npz.
"""
from bisect import bisect_left, bisect_right
from datetime import date
from itertools import pairwise
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
N = 15
DEPTH = 16


def rank(history, u, tau=0.5):
    low = bisect_left(history, u)
    high = bisect_right(history, u)
    return (low + tau * (1 + high - low)) / (N + 1)


def previous_percentiles(path):
    # Only the optional comparison to the original model needs NumPy.
    import numpy as np
    with np.load(path) as data:
        slot = data['slot'] == 31  # 15:30 local, including daylight saving time
        yday = date(2014, 1, 10).timetuple().tm_yday
        target = slot & (data['year'] == 2014) & (data['day'] == yday)
        t, = np.flatnonzero(target)
        return data['u'][:t][slot[:t]][-N * DEPTH:].tolist()


def replay(z):
    assert len(z) == N * DEPTH
    knots = sorted(z[-N:])
    assert len(set(knots)) == N and 0 < knots[0] and knots[-1] < 1
    gaps = [(a + b) / 2 for a, b in pairwise([0, *knots, 1])]
    # Include the calibration points as well as one point in every gap.
    test = [0, *knots, 1, 0.01, 0.50, 0.99]
    for depth in range(1, DEPTH + 1):
        history = sorted(z[-N:])
        test = [rank(history, v) for v in test]
        gaps = [rank(history, v) for v in gaps]
        yield depth, history, test, gaps
        # No target appears in its own calibration window.
        z = [rank(sorted(z[t-N:t]), z[t]) for t in range(N, len(z))]


if __name__ == '__main__':
    raw = json.loads((HERE / 'trace.json').read_text())
    if len(sys.argv) == 2:
        regenerated = previous_percentiles(sys.argv[1])
        assert max(abs(a-b) for a,b in zip(raw,regenerated,strict=True)) < 1e-10
    layers = list(replay(raw))
    assert [len(set(row[3])) for row in layers] == [16,16,13,9,6,4,4,4,4,4,2,2,2,2,2,1]
    print('Layer   Ranges  Minimum  Maximum  Ranks at original percentiles 1, 50 and 99')
    for depth, history, test, gaps in layers:
        print(f'{depth:5d}   {len(set(gaps)):6d}  {min(test):7.5f}  {max(test):7.5f}  {test[-3:]}')
    _, history, test, gaps = layers[-1]
    assert history[5] == 5/32 and history[6] == 11/32
    previous = layers[-2][2]
    assert (min(previous),max(previous)) == (6/32,8/32)
    assert set(test + gaps) == {13/32}
    for tau in (0, 0.25, 0.5, 0.75, 1):
        assert {rank(history, v, tau) for v in previous} == {(6+tau)/16}
    print('Layer 16 is constant for each fixed randomizer.')
