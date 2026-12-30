"""Chronological experiment. Each level uses its predecessor's archived scores.
Also compare a single pooled calibration, evaluated with the identical records.
"""
import numpy as np,pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

def evaluate(z,n,D,test,rolling,rng=None):
    nobs=len(z)
    if rolling:length=n
    else:length=n*D
    a=sliding_window_view(z,length+1)
    first=np.sort(a[:,:-1],axis=1)
    y=a[:,-1]
    w=np.diff(first,axis=1,prepend=0.,append=1.)
    lo=np.sum(first<y[:,None],axis=1)
    hi=np.sum(first<=y[:,None],axis=1)
    edges=np.cumsum(w,axis=1)-w
    below=np.clip(y[:,None]-edges,0,w)
    left=right=np.broadcast_to(np.arange(length+1),w.shape)
    out=[]
    for layer in range(1,(D if rolling else 1)+1):
        if layer>1:
            hist=sliding_window_view(mid_target,length+1)[:,:-1]
            target=mid_target[length:]
            lo=np.sum(hist<target[:,None],axis=1);hi=np.sum(hist<=target[:,None],axis=1)
            # searchsorted, per row, without assuming absence of ties
            order=np.sort(hist,axis=1)
            vals=mid[length:]
            left=np.stack([np.searchsorted(x,t,'left') for x,t in zip(order,vals)])
            right=np.stack([np.searchsorted(x,t,'right') for x,t in zip(order,vals)])
            w=w[length:];below=below[length:]
        mid=(left+right+1)/(2*(length+1))
        mid_target=(lo+hi+1)/(2*(length+1))
        var=((right-left+1)/(length+1))**2/12
        assert len(mid_target)>=test
        crps=(below*mid**2+(w-below)*(1-mid)**2+w*var).sum(1)
        low=lo/(length+1);high=(hi+1)/(length+1)
        cov=(np.minimum(.95,high)-np.maximum(.05,low)).clip(0)/(high-low)
        finite=np.where(w>0,mid,-1.)
        before=np.maximum.accumulate(np.column_stack([-np.ones(len(w)),finite[:,:-1]]),axis=1)
        cells=(finite>before).sum(1)
        out.append(np.column_stack([crps,cov,cells,cells==1])[-test:])
        if rng is not None:
            tau=rng.random(len(mid))
            mid=(left+tau[:,None]*(1+right-left))/(length+1)
            mid_target=(lo+tau*(1+hi-lo))/(length+1)
    return np.stack(out)
def main():
    rows=[]
    for dataset in ['demand','m4','uniform']:
        if dataset=='demand':
            d=np.load('data/victoria.npz')
            samples=[d['u'][d['slot']==s] for s in range(48)]
            tests=[sum((d['slot']==s)&(d['year']==2014)) for s in range(48)]
            assert sum(tests)==17520
        if dataset=='m4':
            samples=np.load('data/m4.npz')['u'];tests=[48]*len(samples)
        if dataset=='uniform':
            rng=np.random.default_rng(47820)
            samples=rng.random((140,800));tests=[480]*len(samples)
        for n,D in [(15,16),(39,8)]:
            for mode in ['issued','pool','random']:
                rolling=mode!='pool'
                rand=np.random.default_rng(30517) if mode=='random' else None
                v=np.concatenate([evaluate(z,n,D,t,rolling,rand) for z,t in zip(samples,tests)],axis=1)
                for j,r in enumerate(v):
                    rows.append([dataset,n,D,mode,j+1 if rolling else 1,r.shape[0],*r.mean(0)])
    ans=pd.DataFrame(rows,columns=['dataset','n','D','kind','pass','obs','score','hit','cells','flat'])
    ans.to_csv('results/issued.csv',index=False)
    print(ans[ans['pass'].isin([1,2,4,8,16])].round(5).to_string(index=False))
if __name__=='__main__':main()
