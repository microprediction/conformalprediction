"""Compare distinct-case union with treating overlapping windows as new data."""
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
from recover import vector_decode, vector_traces
from experiment import adjacent_score

HERE = Path(__file__).resolve().parent


def check(name, data):
    N = len(data)
    x, y = data[:, :-1], data[:,-1]
    assert x.shape[1] == 240
    z = np.sort(x, axis=1)
    assert (np.diff(z,axis=1)>0).all()
    windows = sliding_window_view(x,30,axis=1)[:,::15,:]
    assert windows.shape == (N,15,30)
    repeated = windows.reshape(N,-1)
    a,d = adjacent_score(repeated,y,.25)
    print(name,'count overlaps again', np.mean(a+d))
    for i in range(15):
        # Compare the decoder with each direct union. This audit assumes access
        # to exact cut positions. Decode each step from the current direct fit.
        direct = np.sort(x[:, :30+15*i],axis=1)
        l,r = vector_traces(direct)
        inferred = vector_decode(l,r)
        assert abs(inferred-direct).max() < 3e-12
    truth,delta = adjacent_score(z,y,.25)
    print('  Final distinct-case union',np.mean(truth+delta))
    print('  Days/series where union improves vs repeated counts',
          ((truth+delta-a-d).reshape(-1,48).mean(axis=1)<0).sum(),'of',N//48)


if __name__ == '__main__':
    with np.load(HERE/'percentiles.npz') as data:
        v, m = data['victoria'],data['m4']
    slots = np.load(HERE/'times.npz')['slot']
    t = np.arange(len(v))
    rows = np.vstack([sliding_window_view(t[slots==j],241) for j in range(48)])
    rows = rows[rows[:,-1]>=17520]
    check('Victoria', v[rows[np.argsort(rows[:,-1])]])
    check('M4',sliding_window_view(m,241,axis=1)[:,-48:].reshape(-1,241))
