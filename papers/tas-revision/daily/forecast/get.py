import json,random,sys,time,urllib.request,os
from concurrent.futures import ThreadPoolExecutor
ids=json.load(open(sys.argv[1]))['series']; random.Random(7).shuffle(ids); out=sys.argv[2]
def g(s):
    p=f'{out}/{s}.csv'
    if os.path.exists(p): return 1
    for k in range(3):
        try:
            b=urllib.request.urlopen(urllib.request.Request(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2005-01-01'),timeout=40).read()
            if b[:16].startswith(b'observation_date') or b[:4]==b'DATE': open(p,'wb').write(b); time.sleep(.3); return 1
            return 0
        except Exception: time.sleep(3*(k+1))
    return 0
with ThreadPoolExecutor(4) as ex: r=list(ex.map(g,ids[:420]))
print('fetched',sum(r),'of',len(r))
