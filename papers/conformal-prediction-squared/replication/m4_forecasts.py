"""Calculate one-step percentiles for all 414 M4 hourly series."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from skaters.api import laplace


def read(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected version of {path}")
    with path.open(newline="") as source:
        rows = csv.reader(source)
        next(rows)
        return {sid: [float(x) for x in xs if x not in ("", "NA")] for sid, *xs in rows}


def score(pair):
    train, test = pair
    assert len(test) == 48 and len(train) > 500
    transform = math.log if min(train) > 0 else float
    levels = list(map(transform, train[-1001:] + test))
    model = laplace(1, tails="gpd")
    dist, state = None, None
    u = []
    for j in range(1, len(levels)):
        change = levels[j] - levels[j - 1]
        if j >= len(levels) - 496:
            # Evaluate the preceding forecast before incorporating this observation.
            u.append(float(dist[0].cdf(change)))
        dist, state = model(change, state)
    assert len(u) == 496 and np.isfinite(u).all()
    return u


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train = read(Path("inputs/Hourly-train.csv"),
                 "ea59b7783573c49077a835ab6465c7d66f1474783360f310988a9a737fbca62f")
    test = read(Path("inputs/Hourly-test.csv"),
                "71a57fccb15e534d973626ada4fb87febf789e9317715b7cc6dd3b5f90db6f42")
    assert set(train) == set(test) and len(test) == 414
    with ProcessPoolExecutor(args.workers) as pool:
        u = list(pool.map(score, ((train[s], test[s]) for s in train)))
    np.savez_compressed("data/m4.npz", sid=list(train), u=u)
