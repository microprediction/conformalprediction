"""Download the daily FRED series and freeze the panel that every forecaster reads.

    python panel.py STORE N        # writes STORE/data/<id>.csv, STORE/panel.npz and panel_manifest.csv beside this file

The candidate ids are series_ids.json, shuffled with seed 7 and taken in that order until N series qualify, so a
panel of 400 is the first half of a panel of 800. Observations after 2026-12-31 are ignored.

A series qualifies on what is known BEFORE its evaluation block, the last 564 changes:
  it has at least 1193 changes;
  its changes are log differences if every value before the block is positive, and plain differences otherwise;
  the 64 changes just before the block take at least 20 distinct values.
A series given log differences whose later values are not all positive cannot be continued and is left out
(status "nonpositive in block"); the manifest counts them.
"""
import csv, hashlib, json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); END = '2026-12-31'; BLOCK = 564; KEEP = 2600; NEED = 1193


def fetch(store, s):
    p = f'{store}/data/{s}.csv'
    if os.path.exists(p): return True
    for k in range(4):
        try:
            b = urllib.request.urlopen(urllib.request.Request(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2005-01-01&coed={END}'), timeout=40).read()
            if b[:16].startswith(b'observation_date') or b[:4] == b'DATE':
                open(p, 'wb').write(b); time.sleep(.3); return True
            return False
        except Exception: time.sleep(3 * (k + 1))
    return False


def read(path):
    d, v = [], []
    for r in list(csv.reader(open(path)))[1:]:
        try: x = float(r[1])
        except (ValueError, IndexError): continue
        if r[0] <= END and np.isfinite(x): d.append(r[0]); v.append(x)
    return d, np.array(v)


def qualify(v):
    """(status, transformation, changes) from the values of one series."""
    if len(v) - 1 < NEED: return 'short', '', None
    logs = bool((v[:-BLOCK] > 0).all())
    if logs and not (v > 0).all(): return 'nonpositive in block', 'log', None
    c = np.diff(np.log(v)) if logs else np.diff(v)
    if len(set(c[-BLOCK-64:-BLOCK].tolist())) < 20: return 'fewer than 20 distinct', 'log' if logs else 'plain', None
    return 'selected', 'log' if logs else 'plain', c


def load(store, limit=None):
    """ids and changes of the frozen panel: a list of (id, changes), oldest change first."""
    z = np.load(f'{store}/panel.npz'); out = [(str(s), c[-int(n):].astype(float)) for s, c, n in zip(z['ids'], z['c'], z['n'])]
    return out[:limit] if limit else out


if __name__ == '__main__':
    store, N = sys.argv[1], int(sys.argv[2]); os.makedirs(f'{store}/data', exist_ok=True)
    ids = json.load(open(f'{HERE}/series_ids.json'))['series']; random.Random(7).shuffle(ids)
    rows, sel, i = [], [], 0
    while len(sel) < N and i < len(ids):
        batch = ids[i:i + 40]; i += 40
        with ThreadPoolExecutor(4) as ex: got = list(ex.map(lambda s: fetch(store, s), batch))
        for s, ok in zip(batch, got):
            if len(sel) == N: rows.append([s, 'not needed', '', '', '', '', '']); continue
            if not ok: rows.append([s, 'download failed', '', '', '', '', '']); continue
            d, v = read(f'{store}/data/{s}.csv'); st, tr, c = qualify(v)
            rows.append([s, st, len(v), d[0] if d else '', d[-1] if d else '', tr, hashlib.sha256(open(f'{store}/data/{s}.csv', 'rb').read()).hexdigest()[:16]])
            if c is not None: sel.append((s, c))
        print(i, 'scanned', len(sel), 'selected', flush=True)
    C = np.full((len(sel), KEEP), np.nan); n = []
    for j, (s, c) in enumerate(sel): c = c[-KEEP:]; C[j, KEEP - len(c):] = c; n.append(len(c))
    assert all(np.isfinite(c[-NEED:]).all() for _, c in sel)
    np.savez_compressed(f'{store}/panel.npz', ids=np.array([s for s, _ in sel]), c=C, n=np.array(n))
    with open(f'{HERE}/panel_manifest.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['series', 'status', 'observations', 'first_date', 'last_date', 'transformation', 'sha256_16']); o.writerows(rows)
    from collections import Counter
    print(len(sel), 'series selected;', dict(Counter(r[1] for r in rows)))
