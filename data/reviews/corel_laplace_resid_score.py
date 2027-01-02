"""Score the laplace-on-residuals dump from corel_laplace_resid.py on CoRel's test slice: coverage gap, width,
Winkler score and per-sensor coverage at alpha = 0.1. Usage: corel_laplace_resid_score.py <base run dir> <dump.npz>"""
import sys, numpy as np, pandas as pd
D, Z = sys.argv[1], sys.argv[2]; a = 0.1
t = pd.read_hdf(D+'/residuals.h5', 'target'); m = pd.read_hdf(D+'/residuals.h5', 'target_mask').values.astype(bool)
R = np.where(m, t.values, np.nan); i = np.load(D+'/indices.npz'); vt = i['valid_target_indices']; row = {p: r for r, p in enumerate(vt)}
tst = np.array(sorted({row[k+23] for k in i['test_indices'] if k+23 in row})); tst = tst[tst >= 12]
Q = np.load(Z)['Q']; lo, hi = Q[tst, :, 0], Q[tst, :, 2]; y = R[tst]; ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
w = (hi-lo) + (2/a)*np.maximum(lo-y, 0) + (2/a)*np.maximum(y-hi, 0); cov = (y >= lo) & (y <= hi)
node = np.array([cov[:, j][ok[:, j]].mean() for j in range(y.shape[1])])
print(f'scored {ok.sum()} of {np.isfinite(y).sum()} targets; mean |GRU residual| (its MAE) {np.nanmean(np.abs(y)):.2f}')
print(f'dCov {100*(cov[ok].mean()-(1-a)):.2f}  width {(hi-lo)[ok].mean():.2f} (median {np.median((hi-lo)[ok]):.2f})  Winkler {w[ok].mean():.2f}  '
      f'sensor coverage p10/p90 {100*np.percentile(node,10):.1f}/{100*np.percentile(node,90):.1f}')
