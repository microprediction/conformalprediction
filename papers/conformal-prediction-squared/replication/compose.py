"""The wrapper receives and returns a whole predictive system.
Each model is a function (candidate, tau) -> randomized rank on the unit interval.
A single tau must be used over all candidate values of the same predictive curve.
"""
from dataclasses import dataclass
import numpy as np

def original(u,tau=.5):
    return np.asarray(u,dtype=float)

@dataclass(frozen=True)
class Conformal:
    previous: object
    sample_scores: np.ndarray
    previous_tau: float=.5

    @classmethod
    def fit(cls,previous,batch,previous_tau=.5):
        if not 0<previous_tau<1: raise ValueError('Use an interior value for the incoming score')
        scores=np.sort(previous(np.asarray(batch),previous_tau))
        if scores.ndim!=1 or not len(scores): raise ValueError('Supply a nonempty vector')
        return cls(previous,scores,previous_tau)

    def __call__(self,u,tau=.5):
        v=self.previous(u,self.previous_tau)
        l=np.searchsorted(self.sample_scores,v,'left')
        h=np.searchsorted(self.sample_scores,v,'right')
        return (l+tau*(1+h-l))/(1+len(self.sample_scores))

if __name__=='__main__':
    from system import statistics
    rng=np.random.default_rng(240512)
    for n in [3,15,39]:
        for case in ['same','new','ties']:
            data=rng.random((16,n))
            if case=='same': data[:]=data[0].copy()
            if case=='ties': data=np.round(data,1)
            y=.4
            edges=np.unique(np.r_[0,1,y,data[0]])
            u=(edges[:-1]+edges[1:])/2
            model=original
            test=statistics(data[None,:,:],np.array([y]))
            for j,(sample,fast) in enumerate(zip(data,test,strict=True)):
                model=Conformal.fit(model,sample)
                l,h=model(u,0),model(u,1)
                q=model(u)
                score=np.diff(edges)@((q-(u>=y))**2+(h-l)**2/12)
                lo,hi=model(y,0),model(y,1)
                hit=max(0,min(.95,hi)-max(.05,lo))/(hi-lo)
                assert np.allclose(fast[0],[score,hit,len(np.unique(q))],atol=1e-12,rtol=0)
                if j==0:first=q
                if case=='same':assert np.array_equal(first,q)
            print(n,case,'levels after 16 fits',len(np.unique(q)))
