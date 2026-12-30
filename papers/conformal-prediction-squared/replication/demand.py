import numpy as np,pandas as pd
from update import windows,run

def evaluate():
    d=np.load('data/victoria.npz')
    u,slot,year,month,day=[d[k] for k in ['u','slot','year','month','day']]
    print('2014 MAE and naive',*[abs(d[x][year==2014]).mean() for x in ['err','naive']])
    daily=[];summ=[];clock=[]
    for kind,n,parts in [('slot',31,2),('recent',31,2),('recent',127,2),('recent',671,2),('slot',127,2),('slot',39,10),('recent',39,10)]:
        ix,cut=windows(u,n,parts,slot if kind=='slot' else None)
        assert (year[ix]==2014).sum()==17520
        opt=['reset','carry','anchor']+(['separate'] if kind=='slot' else [])
        key=f'{kind}-{n}-{parts}'
        for method in opt:
            if method=='separate':
                values=np.empty((len(ix),4))
                for j in range(48):
                    sel=slot[ix]==j
                    values[sel]=run(u[ix[sel]],cut[sel])
            else:
                values=run(u[ix],cut,mode=method)
            df=pd.DataFrame(values,columns=['gain','middle','hit','KL'])
            df['real_middle']=(np.abs(u[ix]-.5)<1/6)
            df['year']=year[ix];df['day']=day[ix];df['slot']=slot[ix]
            df['cut']=cut[:,parts//2-1]
            df['month']=month[ix];df['origin']=ix
            sub=df[df.year==2014]
            r=dict(design=key,method=method,obs=len(sub),init=len(ix)-len(sub),
                   **sub[['gain','middle','real_middle','hit','KL']].mean().to_dict(),
                   days_positive=(sub.groupby('day').gain.sum()>0).sum(),
                   months_positive=(sub.groupby('month').gain.sum()>0).sum(),
                   worst=sub.gain.min(),best=sub.gain.max())
            print(key,method,*(round(r[x],6) for x in ['gain','middle','hit','days_positive','months_positive']),flush=True)
            summ.append(r)
            daily.append(df.groupby(['year','day']).mean().reset_index().assign(design=key,method=method))
            clock.append(sub.groupby('slot').mean().reset_index().assign(design=key,method=method))
    pd.DataFrame(summ).to_csv('results/demand.csv',index=False)
    pd.concat(daily).to_csv('results/demand_day.csv',index=False)
    pd.concat(clock).to_csv('results/demand_slot.csv',index=False)
if __name__=='__main__':evaluate()
