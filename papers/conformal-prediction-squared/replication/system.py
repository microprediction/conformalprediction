"""Iterate Eq (2) of Vovk et al. (2020) on the original percentile scale.
All columns of a row are evaluations of one forecast. Use one tie value per curve.
"""
import numpy as np,pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

def statistics(x,u):
    """Calculate scores on the exact partition, including tied calibration values."""
    N,D,n=x.shape
    first=x[:,0,:]
    edges=np.column_stack([np.zeros(N),np.sort(first,axis=1),np.ones(N)])
    w=np.diff(edges,axis=1)
    below=np.clip(u[:,None]-edges[:,:-1],0,w)
    # The 2*n+1 positions interleave the open gaps and the data points.
    # For a tie occupying [j+1,...,j+h], its midpoint rank is at index 2*j+h.
    def locate(values):
        a=first[:,None,:];b=values[:,:,None]
        return np.sum(a<b,axis=2)+np.sum(a<=b,axis=2)
    hit=locate(u[:,None])[:,0]
    j=np.arange(N)
    for t in range(D):
        if t==0:
            mid=np.broadcast_to((np.arange(2*n+1)+1)/(2*(n+1)),(N,2*n+1))
            count=np.zeros((N,n+1))
            lo=np.sum(first<u[:,None],axis=1)/(n+1)
            hi=(1+np.sum(first<=u[:,None],axis=1))/(n+1)
        else:
            vals=np.take_along_axis(mid,locate(x[:,t,:]),axis=1)
            # Sorted row-wise searches avoid allocating a large comparison cube.
            order=np.sort(vals,axis=1)
            left=np.stack([np.searchsorted(a,b,'left') for a,b in zip(order,mid)])
            right=np.stack([np.searchsorted(a,b,'right') for a,b in zip(order,mid)])
            count=(right-left)[:,::2]
            lo=left[j,hit]/(n+1)
            hi=(1+right[j,hit])/(n+1)
            mid=(left+right+1)/(2*(n+1))
        q=mid[:,::2]
        randomvar=((count+1)/(n+1))**2/12
        crps=(below*q**2+(w-below)*(1-q)**2+w*randomvar).sum(axis=1)
        c=(np.minimum(.95,hi)-np.maximum(.05,lo)).clip(0)/(hi-lo)
        # Count positive-length cells with different values. Zero-width gaps are ignored.
        finite=np.where(w>0,q,-1.)
        before=np.maximum.accumulate(np.column_stack([-np.ones(N),finite[:,:-1]]),axis=1)
        cells=(finite>before).sum(axis=1)
        yield np.column_stack([crps,c,cells])

def real():
    rows=[]; series=[]
    for dataset,n,D,season in [('demand',15,16,True),('demand',15,16,False),('demand',39,8,True),('demand',39,8,False),('m4',15,16,False),('m4',39,8,False),('m4',7,2,True)]:
        if dataset=='demand':
            d=np.load('data/victoria.npz')
            z=d['u']; year=d['year'];slot=d['slot'] if season else np.zeros(len(z))
            batches=[]
            for v in np.unique(slot):
                sel=slot==v
                a=sliding_window_view(z[sel],n*D+1)
                batches.append(a[year[sel][n*D:]==2014])
            full=np.concatenate(batches);assert len(full)==17520
        else:
            d=np.load('data/m4.npz')
            z=d['u']; lag=24 if season else 1
            full=z[:,np.arange(z.shape[1]-48,z.shape[1])[:,None]-lag*np.arange(n*D,-1,-1)].reshape(-1,n*D+1)
        ix=np.arange(len(full))
        sample=full[ix]
        target=sample[:,-1]
        ref=(target**3+(1-target)**3)/3
        for dpt in [1,2,4,8,16]:
            if dpt>D:continue
            z=sample[:,-1-n*dpt:-1].reshape(len(ix),dpt,n)
            pieces=[]
            for j in range(0,len(ix),1600):
                for v in statistics(z[j:j+1600],target[j:j+1600]):pass
                pieces.append(v)
            score,cov,cells=np.concatenate(pieces).T
            row=[dataset,'slot' if season else 'recent',n,dpt,len(full),len(ix),ref.mean(),score.mean(),score.mean()/ref.mean(),cov.mean(),cells.mean()]
            rows.append(row);print(row,flush=True)
            if dataset=='m4':
                for i,id_ in enumerate(d['sid']):
                    sel=ix//48==i
                    if sel.any():series.append([id_,*row[1:4],sum(sel),ref[sel].mean(),score[sel].mean(),cov[sel].mean(),cells[sel].mean()])
    pd.DataFrame(rows,columns=['dataset','history','n','depth','all','valid','ref','crps','ratio','coverage','cells']).to_csv('results/system_real.csv',index=False)
    pd.DataFrame(series,columns=['series','history','n','depth','valid','ref','crps','coverage','cells']).to_csv('results/system_m4.csv',index=False)
if __name__=='__main__':real()
