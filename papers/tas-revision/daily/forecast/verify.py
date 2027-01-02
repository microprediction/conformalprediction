"""Check that the forecast stores were made from the frozen panel.

    python verify.py STORE N [--stamp SKATERS]

1. Every selected series' downloaded file has the hash recorded in panel_manifest.csv.
2. The changes recomputed from those files by the rule in panel.py equal the ones in STORE/panel.npz.
3. No per-series forecast file in STORE/out/MODEL/ is older than STORE/panel.npz.
4. Each assembled store STORE/out/MODEL.N.npz lists the panel's first N ids in order, and its targets are the
   panel's last 564 changes.
With --stamp, and only if every check passes, a forecast file that has no fingerprint is given the one forecast.py
would write for it today (see forecast.fingerprint). The files of the first run predate the fingerprint, and step 3 is
the evidence that they were made from this panel. Files that already carry a fingerprint are checked against it.
"""
import csv, glob, hashlib, os, sys
import numpy as np
import panel

store, N = sys.argv[1], int(sys.argv[2]); stamp = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == '--stamp' else None; HERE = os.path.dirname(os.path.abspath(__file__))
M = [r for r in csv.DictReader(open(f'{HERE}/panel_manifest.csv')) if r['status'] == 'selected'][:N]
Z = panel.load(store, N); assert [s for s, _ in Z] == [r['series'] for r in M], 'manifest and panel disagree on ids or order'
for r, (s, c) in zip(M, Z):
    p = f'{store}/data/{s}.csv'; assert hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] == r['sha256_16'], ('file changed', s)
    st, tr, c2 = panel.qualify(panel.read(p)[1]); assert st == 'selected' and tr == r['transformation'], s
    assert np.array_equal(c2[-len(c):], c), ('changes differ', s)
print(len(Z), 'series: files match the manifest and reproduce the panel')
t0 = os.path.getmtime(f'{store}/panel.npz'); ids = {s for s, _ in Z}
for d in sorted(glob.glob(f'{store}/out/*/')):
    f = [x for x in glob.glob(d + '*.npy') if os.path.basename(x)[:-4] in ids]; old = [x for x in f if os.path.getmtime(x) < t0]
    assert not old, ('forecast older than the panel', old[:3]); print(os.path.basename(d[:-1]), len(f), 'forecast files, none older than the panel')
Y = np.array([c[-panel.BLOCK:] for _, c in Z])
for p in sorted(glob.glob(f'{store}/out/*.{N}.npz')):
    z = np.load(p); assert [str(s) for s in z['ids']] == [s for s, _ in Z], p; assert np.array_equal(z['y'], Y), p
    print(os.path.basename(p), 'ids and targets equal the panel')
if stamp:
    import forecast
    for d in sorted(glob.glob(f'{store}/out/*/')):
        m = os.path.basename(d[:-1]); new = 0
        for s, c in Z:
            if not os.path.exists(f'{d}{s}.npy'): continue
            fp = forecast.fingerprint(m, stamp, c)
            if os.path.exists(f'{d}{s}.sha'): assert open(f'{d}{s}.sha').read().strip() == fp, ('fingerprint differs', m, s)
            else: open(f'{d}{s}.sha', 'w').write(fp); new += 1
        print(m, new, 'files stamped')
