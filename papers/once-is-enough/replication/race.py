"""Independent checks of the Plackett-Luce construction for small bags."""
from itertools import permutations
import numpy as np
from scipy.special import expit, logit
from experiment import race


def rank_matrix(raw, beta):
    # Row i gives the probabilities of ranks 0 (smallest) through N-1 (largest).
    w = np.exp(beta*(raw - raw.max()))
    N = len(w)
    q = np.zeros((N,N))
    for order in permutations(range(N)):
        rates = w[list(order)]
        prob = np.prod(rates/np.cumsum(rates[::-1])[::-1])
        q[order, np.arange(N-1,-1,-1)] += prob
    return q


def test():
    rng = np.random.default_rng(139)
    beta = 4.
    for N in range(2,8):
        v = rng.integers(0,10,N)/10
        mat = rank_matrix(v,beta)
        np.testing.assert_allclose(mat.sum(0),1,atol=2e-13,rtol=0)
        np.testing.assert_allclose(mat.sum(1),1,atol=2e-13,rtol=0)
        np.testing.assert_allclose(mat[:,-1],np.exp(beta*v)/np.exp(beta*v).sum(),atol=2e-13,rtol=0)
        # Decode scores relative to a common first calibration batch.
        cal = rng.uniform(size=3)
        old = np.array([rank_matrix(np.r_[cal,x],beta)[-1,-1] for x in v])
        recovered = logit(old)/beta
        np.testing.assert_allclose(rank_matrix(recovered,beta),mat,rtol=0,atol=3e-13)
        # Cross-check conditional loss by summing over all rankings.
        a = (np.arange(N)+.5)/N
        hard = np.sort(v) @ a
        diff = 2*(hard-v@mat@a)/N
        d = abs(v[:,None]-v)
        np.testing.assert_allclose(diff,(d*expit(-beta*d)).sum()/N**2,atol=3e-13,rtol=0)
    print('Gumbel enumeration, bin sums, replacement and conditional loss passed for N=2 to 7.')
    for beta in (8, 32, 96):
        print('N=16, beta, excess over hard rank, lower limit on top-bin probability',beta,*race(16,beta))


if __name__ == '__main__':
    test()
