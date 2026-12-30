"""Construct one-step predictive percentiles for half-hourly operational demand."""
import argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import stdtr,stdtrit
from sklearn.ensemble import HistGradientBoostingRegressor

def forecast(file):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()=='6fa81bc3552f8822e984900f727584b82b3f10f41d78a1a0cdda2879a29a122e'
    d=pd.read_csv(file)
    time=pd.DatetimeIndex(pd.to_datetime(d.Time,utc=True)).tz_convert('Australia/Melbourne')
    assert np.all(np.diff(time.asi8)==1800*10**9)
    assert np.all(time.strftime('%Y-%m-%d')==d.Date)
    slot=np.asarray(2*time.hour+(time.minute//30))
    y=d.Demand
    delta=y.diff()
    features=[slot,time.dayofweek,time.month,d.Holiday,d.Temperature.shift(1),
        *(y.shift(i) for i in [1,2,3,4,48,96,336]),
        *(delta.shift(i) for i in [1,2,3,4,47,48,49,335,336,337])]
    X=np.column_stack(features).astype(float)
    tr=(time.year==2012)&(np.arange(len(y))>=338)
    pred=time.year>=2013
    assert np.isfinite(X[tr|pred]).all()
    def fit(p):
        h=HistGradientBoostingRegressor(loss='quantile',quantile=p,max_iter=250,
            learning_rate=.075,max_leaf_nodes=15,min_samples_leaf=40,
            l2_regularization=1,early_stopping=False,random_state=20261230)
        return h.fit(X[tr],delta[tr]).predict(X[pred])
    q=np.stack([fit(p) for p in [.1,.5,.9]])
    print('fitting sample',tr.sum(),'crossed',np.any(np.diff(q,axis=0)<0,axis=0).sum())
    low,mid,hi=np.sort(q,axis=0)
    sigma=(hi-low)/(2*stdtrit(5,.9))
    assert (sigma>0).all()
    err=delta[pred].to_numpy()-mid
    u=stdtr(5,err/sigma)
    assert ((0<u)&(u<1)).all()
    test=time.year[pred]==2014
    print('base MAE, persistence MAE, base median hit, middle third',
          np.abs(err[test]).mean(),np.abs(delta[pred].to_numpy()[test]).mean(),
          (u[test]<.5).mean(),(abs(u[test]-.5)<1/6).mean())
    np.savez_compressed('data/victoria.npz',u=u,slot=slot[pred],year=time.year[pred].to_numpy(),
        month=time.month[pred].to_numpy(),day=time.dayofyear[pred].to_numpy(),err=err,sigma=sigma,
        naive=delta[pred].to_numpy())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('csv',nargs='?',default='vic_electricity.csv')
    forecast(a.parse_args().csv)
