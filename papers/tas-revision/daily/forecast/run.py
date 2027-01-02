# one-step forecasts for the last 1064 changes of up to N qualifying series: bolt | chronos2 | chronos3 -> 9 or 21 quantiles
import csv,glob,sys,os,numpy as np
def series(d,N=200,need=128+1064+1):
    import random; fs=sorted(glob.glob(d+'/*.csv')); random.Random(3).shuffle(fs); out=[]
    for f in fs:
        v=[]
        for r in list(csv.reader(open(f)))[1:]:
            try: v.append(float(r[1]))
            except (ValueError,IndexError): pass
        v=np.array(v)
        if len(v)<need+1: continue
        c=np.diff(np.log(v)) if (v>0).all() else np.diff(v)
        if len(set(c[-64:].tolist()))<20: continue       # continuous-valued series
        out.append((os.path.basename(f)[:-4],c))
        if len(out)==N: break
    return out
if __name__=='__main__':
    import torch; d,m,o,dev=sys.argv[1:5]; Z=series(d); K=1064; print('series',len(Z),flush=True)
    X=np.array([c[t-128:t] for _,c in Z for t in range(len(c)-K,len(c))],dtype=np.float32); Y=np.array([c[-K:] for _,c in Z])
    if m=='chronos2':
        from chronos import Chronos2Pipeline as P; p=P.from_pretrained('amazon/chronos-2',revision='29ec3766d36d6f73f0696f85560a422f50e8498c',device_map=dev); f=lambda x:np.stack([np.asarray(a.cpu(),float)[0,:,0] for a in p.predict(torch.from_numpy(x[:,None,:]),prediction_length=1,batch_size=512,cross_learning=False,limit_prediction_length=False)])
    Q=[]
    import time; t=time.time()
    with torch.no_grad():
        for i in range(0,len(X),8192): Q.append(np.sort(f(X[i:i+8192]),1)); print(i,round(time.time()-t),flush=True)
    np.savez(o,ids=np.array([s for s,_ in Z]),y=Y,q=np.concatenate(Q).reshape(len(Z),K,-1)); print('saved',flush=True)
