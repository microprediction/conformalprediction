"""Replacement and pooling when the original model remains available.
Compare with the mean-only interface in portable.py. Use double precision.
"""
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from portable import grid, params, mean_rank, read
from experiment import adjacent_score


class Ranks:
    """An ordinary randomized rank predictor for a fixed original model.

    base(case) gives a percentile. A case includes the candidate outcome.
    The IDs are unique across distinct observations, including at ties.
    """
    def __init__(self, base, scores=None):
        self.base = base
        self.scores = {} if scores is None else dict(scores)
        self.cuts = np.sort(np.fromiter(self.scores.values(), dtype=np.float64))

    def fit(self, cases, pool=False):
        scores = self.scores.copy() if pool else {}
        for key, case in cases:
            u = float(self.base(case))
            if not 0 <= u <= 1 or (key in scores and scores[key] != u):
                raise ValueError('Invalid percentile or conflicting observation')
            scores[key] = u
        if not scores:
            raise ValueError('Empty sample')
        return Ranks(self.base, scores)

    def predict(self, case, tau):
        if not self.scores or not 0 <= tau <= 1:
            raise ValueError('Fit a sample and supply a randomizer in [0,1]')
        u = self.base(case)
        lo = self.cuts.searchsorted(u,'left')
        hi = self.cuts.searchsorted(u,'right')
        return (lo + (1+hi-lo)*tau)/(1+len(self.cuts))


def audit():
    root = Ranks(lambda z: z)
    a = [(10,.2),(11,.8)]
    b = [(12,.3),(13,.5)]
    first = root.fit(a)
    assert first.predict(.4,.5) == first.predict(.6,.5)
    assert first.fit(b).predict(.4,.5) < first.fit(b).predict(.6,.5)
    assert len(root.fit(a).fit(a+[(14,.2)],pool=True).cuts)==3
    try:
        root.fit(a).fit([(10,.6)],pool=True)
        raise AssertionError('Expected ID conflict')
    except ValueError:
        pass
    rng = np.random.default_rng(482)
    x = rng.integers(0,40,240)/40
    pool = direct = current = root
    for j in range(0,211,15):
        cases = [(i,x[i]) for i in range(j,j+30)]
        current = current.fit(cases)
        pool = pool.fit(cases,pool=True)
        direct = root.fit(list(enumerate(x[:j+30])))
        assert np.array_equal(current.cuts,root.fit(cases).cuts)
        assert np.array_equal(pool.cuts,direct.cuts)
    for u in np.arange(101)/100:
        for tau in (0,.25,.5,.75,1):
            assert pool.predict(u,tau)==direct.predict(u,tau)
    print('Stored scores, tied cases, overlap, conflicting IDs and replacement passed.')


def integral(z,y,M,q):
    """Exact piecewise integration in original percentile units (floating point)."""
    batch = np.sort(grid(z,M),axis=1)
    n = z.shape[1]
    N = n+1
    y = y[:,None]
    def part(a,b,l,r):
        width = np.maximum(b-a,0)
        below = np.minimum(np.maximum(y-a,0),width)
        m = (l+r)/(2*N)
        var = ((r-l)/N)**2/12
        return (width*var+below*m*m+(width-below)*(1-m)**2).sum(axis=1)
    k = np.arange(N)
    # Grid cells strictly between occupied cells have tie-free ranks.
    a = np.column_stack((np.zeros(len(batch)),(batch+1)/M))
    b = np.column_stack((batch/M,np.ones(len(batch))))
    hard = part(a,b,k,k+1)
    # Count each occupied cell exactly once, using the entire tie block.
    left = np.diff(batch,axis=1,prepend=-1)>0
    right = np.diff(batch,axis=1,append=M)>0
    last = np.minimum.accumulate(np.where(right,k[1:],n)[:,::-1],axis=1)[:,::-1]
    hard += part(batch/M,(batch+left)/M,k[:-1],last+1)
    # Half-interval component. Integrate its conditional second moment
    # and its reflected version above the observed percentile.
    j = np.floor(M*y)
    partial = (j*(j-1)/2+j*(M*y-j))/(M*M)
    full = (M-1)/(2*M)
    tilt = (1/3+(2*partial-full-(2*y-1)*batch.mean(1,keepdims=True)/M)/4).ravel()
    return hard+(tilt-hard)/(1+q*N)


def check_integral():
    rng = np.random.default_rng(147)
    for M,q in ((2,1),(8,2),(64,8)):
        for n in (1,2,5,15,240):
            z = rng.random((20,n))
            y = rng.random(20)
            y[:2] = [0.,1.]
            x = np.tile(np.arange(M),(len(z),1))
            l,r,d,a = params(grid(z,M),x,M,q)
            m = mean_rank(l,r,d,a)
            second = (1-a)*(l*l+l*r+r*r)/3+a*(1/3+d/4)
            above = np.clip((x+1)/M-y[:,None],0,1/M)
            expected = (second/M+above*(1-2*m)).sum(1)
            np.testing.assert_allclose(integral(z,y,M,q),expected,atol=1e-14,rtol=0)
    print('Grid integration checked on 300 cases including ties and endpoint outcomes.')


def evaluate(label,data):
    # Columns 0..239 are stable case identifiers in each history.
    totals = []
    for chunk in np.array_split(data,24):
        z,y = chunk[:,:-1],chunk[:,-1]
        # Vectorized stored-score implementation. Every replacement drops
        # its predecessor. Every pool update uses original scores and IDs.
        ids = np.arange(240)
        kept = {}
        for j in range(0,211,15):
            kept.update({i:z[:,i] for i in ids[j:j+30]})
        pooled = np.column_stack([kept[i] for i in sorted(kept)])
        assert np.array_equal(pooled,z)
        for j in range(0,240,15):
            replacement = z[:,j:j+15].copy()
        assert np.array_equal(replacement,z[:,-15:])
        raw15 = adjacent_score(replacement,y,0)[0]
        raw240 = adjacent_score(pooled,y,0)[0]
        columns = [raw15,raw240]
        for M,q,storage in [(65536,256,12),(1024,8,'single')]:
            x = grid(chunk,M)
            # Queries are the still unused batches followed by the test case.
            # After the first fit only the reported means are passed on.
            state = x.copy()
            for j in range(0,240,15):
                p = params(state[:,:15],state[:,15:],M,q)
                m = mean_rank(*p)
                stored = m.astype('float32') if storage=='single' else np.round(m,storage)
                state = read(stored,16,M,q)
                assert np.array_equal(state,x[:,j+15:]-x[:,j+15:j+16])
            direct = params(x[:,-16:-1],x[:,-1:],M,q)
            for a,b in zip(p,direct):
                np.testing.assert_array_equal(a,b)
            # For an independent 240-case fit, include every case in the
            # query set and verify that all contrasts survive storage.
            bulk = mean_rank(*params(x[:,:240],x,M,q))
            stored = bulk.astype('float32') if storage=='single' else np.round(bulk,storage)
            assert np.array_equal(read(stored,241,M,q),x-x[:,:1])
            columns.extend([integral(z[:,-15:],y,M,q),integral(z,y,M,q)])
        totals.append(np.column_stack(columns))
    values = np.vstack(totals)
    print(label,len(data),'histories. No differences from direct fit.')
    for which,v in zip(['retained','12 decimals','single'],values.mean(axis=0).reshape(-1,2)):
        print('  %-12s last 15 %.10f, all 240 %.10f'%(which,*v))


if __name__=='__main__':
    audit()
    check_integral()
    here = Path(__file__).resolve().parent
    with np.load(here/'percentiles.npz') as f:
        v,m = f['victoria'],f['m4']
    slots = np.load(here/'times.npz')['slot']
    t = np.arange(len(v))
    rows = np.vstack([sliding_window_view(t[slots==k],241) for k in range(48)])
    rows = rows[rows[:,-1]>=17520]
    evaluate('Victoria',v[rows[np.argsort(rows[:,-1])]])
    evaluate('M4',sliding_window_view(m,241,axis=1)[:,-48:].reshape(-1,241))
