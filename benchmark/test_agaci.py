"""Checks for the AgACI implementation. Run: python test_agaci.py

The reference files in testdata/ come from BOA.R and loss.R in the OPERA R package
(github.com/Dralliag/opera), run by testdata/make_reference.R on fixed inputs.
Columns are the aggregated prediction, then the expert weights.
"""
import os
import numpy as np
import ts_methods as M

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata")


def test_boa_matches_opera():
    y = np.loadtxt(os.path.join(D, "boa_y.csv"))
    X = np.loadtxt(os.path.join(D, "boa_experts.csv"), delimiter=",")
    for tau, f in ((0.05, "boa_r_tau05.csv"), (0.95, "boa_r_tau95.csv")):
        ref = np.loadtxt(os.path.join(D, f), delimiter=",")
        pred, W = M.boa_pinball(y, X, tau)
        assert np.allclose(pred, ref[:, 0], atol=1e-10)
        assert np.allclose(W, ref[:, 1:], atol=1e-10)


def test_agaci_is_causal_and_covers():
    rng = np.random.default_rng(0)
    warm, y = rng.standard_normal(300), rng.standard_normal(3000)
    lo, hi = M.agaci(np.zeros(3000), y, 0.1, warm=warm)
    assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()
    assert abs(np.mean((lo <= y) & (y <= hi)) - 0.9) < 0.02
    y2 = y.copy(); y2[2000:] += 50.0                  # the future must not move the past
    lo2, hi2 = M.agaci(np.zeros(3000), y2, 0.1, warm=warm)
    assert np.array_equal(lo[:2001], lo2[:2001]) and np.array_equal(hi[:2001], hi2[:2001])


if __name__ == "__main__":
    test_boa_matches_opera(); test_agaci_is_causal_and_covers()
    print("ok")
