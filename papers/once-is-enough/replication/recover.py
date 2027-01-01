"""Decode a forecast from one fixed randomizer (one half) and the batch size.

Within each open calibration gap we store the one-sided traces of the
midpoint curve, plus evaluation values if wanted. No original score levels
are passed to the decoder. Indices in the formulas in the paper start at one.
"""
from fractions import Fraction as F
from random import Random
import numpy as np
from adjacent import kernel, quantile

HALF = F(1, 2)


def limits(b, c=F(1, 4)):
    """Independent limits via virtual insertions immediately after or before a cut."""
    from adjacent import rows
    b = sorted(b)
    edges = [F(0)] + b + [F(1)]
    traces = []
    for i, (a,d) in enumerate(zip(edges[:-1], edges[1:])):
        if a == d:
            continue
        # For a one-sided limit the candidate has its limiting position i,
        # unlike at a tie where the kernel averages over all tied positions.
        traces.append(tuple(quantile(rows(b+[v], c)[i], HALF) for v in (a,d)))
    return traces


def decode(traces, N, c=F(1, 4)):
    # Rank positions and any skipped (zero width) gaps follow from the traces.
    out = [F(0)]*N
    for a, b in traces:
        k = int(N*a)
        assert int(N*b) == k
        L, R = N*a-k, N*b-k
        if k == 0:
            out[k] = HALF/c*(1/L - 1/R)
        elif k == N-1:
            out[k] = HALF/c*(1/(1-R) - 1/(1-L))
        else:
            out[k] = (1-L/R)*(HALF/c - out[k-1])
    return out


def invert(y_mid, traces, N, c=F(1,4)):
    # For a point strictly inside a gap. At a cut use its continuous limit.
    widths = decode(traces, N, c)
    k = int(N*y_mid)
    a,b = next(t for t in traces if int(t[0]*N) == k)
    L,R,z = N*a-k,N*b-k,N*y_mid-k
    if k == 0:
        return HALF/c*(1/L - 1/z)
    if k == N-1:
        return 1-HALF/c*(1/(1-R) - 1/(1-z))
    return sum(widths[:k]) + (z-L)/R*(HALF/c-widths[k-1])


def exact():
    from itertools import combinations_with_replacement, accumulate
    rng = Random(241)
    count = 0
    for n in range(1, 6):
        for b in combinations_with_replacement([F(i,4) for i in range(5)], n):
            t = limits(b)
            w = decode(t, n+1)
            assert list(accumulate(w)) == [*b,F(1)]
            for x in [F(i,8) for i in (1,3,5,7)]:
                assert invert(quantile(kernel(b,x),HALF),t,n+1) == x
            count += 1
    print('Bags decoded from midpoint traces, including repeated and endpoint cuts:',count)
    # B includes points of A. Query ties via the two limits of the candidate curve.
    for _ in range(100):
        a = sorted(F(i, 101) for i in rng.sample(range(1,101),15))
        fresh = rng.sample([F(i,101) for i in range(1,101) if F(i,101) not in a], 8)
        b = rng.sample(a,7) + fresh
        traces = limits(a)
        old = list(accumulate(decode(traces,16)))[:-1]
        replayed = [old[a.index(x)] if x in a else invert(
            quantile(kernel(a,x),HALF),traces,16) for x in b]
        assert old == a and replayed == b
        assert sorted(set(old + replayed)) == sorted(set(a+b))
        assert limits(replayed) == limits(b)
    print('100 exact replacements and unions, each with 7 shared cases, passed.')


def vector_traces(b, c=.25):
    """Vectorized left/right limits of midpoint rank, B sorted and distinct."""
    N = b.shape[1]+1
    g = np.diff(np.column_stack((np.zeros(len(b)),b,np.ones(len(b)))),axis=1)
    left, right = np.roll(g,1,axis=1),np.roll(g,-1,axis=1)
    k = np.arange(N)
    def midpoint(h):
        down = c*(left+g-h)*(k>0)
        up = c*(h+right)*(k<N-1)
        return (k+(.5-down)/(1-up-down))/N
    return midpoint(0), midpoint(g)


def vector_decode(l,r,c=.25):
    """Trace arrays have one column per rank. Missing columns have zero width."""
    N = l.shape[1]
    k = np.arange(N)
    assert (np.floor(N*l) == k).all() and (np.floor(N*r) == k).all()
    L,R = l*N-k,r*N-k
    g = np.zeros_like(l)
    g[:,0] = (.5/c)*(1/L[:,0] - 1/R[:,0])
    for i in range(1,N-1):
        g[:,i] = (1-L[:,i]/R[:,i])*(.5/c-g[:,i-1])
    g[:,-1] = .5/c*(1/(1-R[:,-1])-1/(1-L[:,-1]))
    return np.cumsum(g,axis=1)[:,:-1]


def precision():
    rng = np.random.default_rng(20261230)
    for n in (15, 240):
        b = np.sort(rng.random((3000,n)),axis=1)
        lo,hi = vector_traces(b)
        # Check vectorized expressions independently against the rational implementation.
        example = [F.from_float(u) for u in b[0]]
        truth = np.asarray(limits(example),dtype=float)
        np.testing.assert_allclose(truth,np.stack((lo[0],hi[0]),axis=1),atol=1e-14,rtol=0)
        for bits in (None,24,16,12):
            def rnd(m):
                return m if bits is None else np.rint(m*(2**bits))/(2**bits)
            a,d = rnd(lo),rnd(hi)
            err = np.max(abs(vector_decode(a,d)-b),axis=1)
            print('n=%d bits=%s median max %.8g, p95 %.8g, any flat %.4f'%(n,bits,np.median(err),
                  np.quantile(err,.95),(a==d).any(axis=1).mean()))


if __name__ == '__main__':
    exact()
    precision()
