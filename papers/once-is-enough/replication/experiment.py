"""Scores in original percentile units. Integrate exactly over the final randomizer."""
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import quad
from scipy.special import expit
import numpy as np

HERE = Path(__file__).resolve().parent


def oracle(N, c):
    hard = 1/(6*N)
    lower = c/(4*N*(N+1)*(N+2))
    move = 4*c*(N-1)/(N**2*(N+1)*(N+2))
    return hard, lower, move


def race(N, beta):
    extra = 2*(N-1)/N * quad(lambda z: z*(1-z)*expit(-beta*z), 0., 1.)[0]
    smallest = expit(-beta - np.log(N-1))
    return extra, smallest


def adjacent_score(z, y, c):
    # z has one row per forecast date. One column per calibration score.
    N = z.shape[1] + 1
    edges = np.column_stack((np.zeros(len(z)), np.sort(z), np.ones(len(z))))
    left, right = edges[:, :-1], edges[:, 1:]
    width = right-left
    prev = np.roll(width, 1, axis=1)
    after = np.roll(width, -1, axis=1)
    k = np.arange(N)
    split = np.clip(y[:, None], left, right)
    scores = np.zeros((len(y), N))
    delta = np.zeros_like(scores)
    for l, r, hit in [(left, split, 0), (split, right, 1)]:
        # The extra loss is affine inside each half gap, so midpoint integration is exact.
        point = (l + r)/2
        down = (k > 0)*c*(prev + right-point)
        up = (k < N-1)*c*(point-left + after)
        scores += (r-l)*(((k+.5)/N-hit)**2 + 1/(12*N*N))
        delta += (r-l)*2/N*(down*(hit-k/N) + up*((k+1)/N-hit))
    return scores.sum(axis=1), delta.sum(axis=1)


def check_score():
    from adjacent import kernel
    rng = np.random.default_rng(110)
    for N in (2, 3, 5, 16):
        B = rng.integers(0, 11, (20, N-1))/10
        Y = rng.uniform(size=20)
        hard, change = adjacent_score(B, Y, .25)
        for row, y, estimate in zip(B, Y, hard+change):
            points = np.unique([0., 1., y, *row])
            exact = 0.
            for a,b in zip(points[:-1], points[1:]):
                u = (a+b)/2
                law = kernel(row, u, .25)
                centers = (np.arange(N)+.5)/N
                exact += (b-a)*np.dot(law,(centers-int(u>=y))**2 + 1/(12*N*N))
            assert abs(exact-estimate) < 1e-12
    print('Independent check of 80 integrated scores passed.')


def ordinary_nested(z, y, n):
    # Start at the oldest block. All later observations and probes pass
    # through the same fixed score for a given layer. Midpoint for internal ties.
    edges = np.column_stack((np.zeros(len(z)), np.sort(z[:,:n]), np.ones(len(z))))
    width = np.diff(edges, axis=1)
    below = np.clip(y[:,None]-edges[:,:-1], 0., width)
    scores = np.column_stack((z, edges[:,:-1]+width/2))
    for _ in range(z.shape[1]//n):
        x = scores[:,:n]
        q = scores[:,n:]
        # Midpoint comparisons for the first layer are exact on open gaps.
        low = (x[:,:,None] < q[:,None,:]).sum(axis=1)
        high = (x[:,:,None] <= q[:,None,:]).sum(axis=1)
        scores = (low+high+1)/(2*(n+1))
    variance = ((1+high-low)/(n+1))**2/12
    return (below*scores**2 + (width-below)*(1-scores)**2 + width*variance).sum(axis=1)


def evaluate(name, data):
    rows = []
    for chunk in np.array_split(data, 48):
        x, y = chunk[:, :-1], chunk[:, -1]
        base = (y**3+(1-y)**3)/3
        hard, extra = adjacent_score(x[:,-15:], y, .25)
        pooled, px = adjacent_score(x, y, .25)
        deep = ordinary_nested(x, y, 15)
        rows.append(np.column_stack((base,hard,hard+extra,deep,pooled,pooled+px)))
    scores = np.vstack(rows)
    print(name, len(scores), 'forecasts')
    for label, value in zip(('original','hard 15','adjacent 15','hard 16 x 15','hard 240','adjacent 240'), scores.mean(0)):
        print('  %-18s %.10f' % (label,value))
    print('  Adjacent 15 vs ordinary composition, number of blocks with lower score:')
    a = scores[:,2]-scores[:,3]
    print(' ', int((a.reshape(-1,48).mean(1)<0).sum()), 'of', len(a)//48)
    return scores


def main():
    check_score()
    with np.load(HERE/'percentiles.npz') as d:
        victoria, m4 = d['victoria'], d['m4']
    slot = np.load(HERE/'times.npz')['slot']
    # Match clock time in Melbourne including DST. Restore chronological order.
    t = np.arange(len(victoria))
    same = np.vstack([sliding_window_view(t[slot==i],241) for i in range(48)])
    same = same[same[:,-1]>=17520]
    same = same[np.argsort(same[:,-1])]
    np.testing.assert_array_equal(same[:,-1], np.arange(17520,35040))
    v = evaluate('Victoria',victoria[same])
    h = evaluate('M4', sliding_window_view(m4,241,axis=1)[:,-48:].reshape(-1,241))
    np.testing.assert_allclose([v[:,3].mean(),h[:,3].mean()],
                               [.19357633700114704,.18590907872040138],rtol=0,atol=2e-12)
    print('N, hard excess, lower bound on surcharge, actual surcharge, surcharge/hard')
    for N in (2,4,8,16,32,64,128,241):
        a,b,d = oracle(N,.25)
        print(N, a,b,d,d/a)
    print('Gumbel race at N=16. beta, additional loss, worst top probability')
    for beta in (8,32,64,96,128,256):
        print(beta,*race(16,beta))
    # Streaming coefficient updates. Do not refit the base forecaster.
    for name,z,test in [('Victoria',victoria[None,:],17520),('M4',m4,48)]:
        s = np.where(z[:,:-1]>.5,1.,-1.)
        u = z[:,1:]
        r = 3*s*(1-2*u)
        previous = np.cumsum(r,axis=1)[:,:-1]/np.arange(1,r.shape[1])
        c = previous[:,-test:].clip(-.99,.99)
        score = np.log1p(c*r[:,-test:]/3)
        print(name,'expanding log gain',score.mean(), 'series with positive mean', (score.mean(1)>0).sum())


if __name__ == '__main__':
    main()
