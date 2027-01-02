"""A stored forecast is rejected when its inputs change.    python test_fingerprint.py SKATERS"""
import os, sys, tempfile
import numpy as np
import forecast

skaters = sys.argv[1]; c = np.arange(2000.0); d = tempfile.mkdtemp(); fp = forecast.fingerprint('bolt', skaters, c)
assert not forecast.done(d, 'A', fp)                                         # nothing stored yet
forecast.save(d, 'A', np.zeros((3, 9)), fp); assert forecast.done(d, 'A', fp)
c2 = c.copy(); c2[-1] += 1e-9                                                # the same series id with one change revised
for other in (forecast.fingerprint('bolt', skaters, c2), forecast.fingerprint('chronos2', skaters, c)):
    assert other != fp
    try: forecast.done(d, 'A', other); raise AssertionError('a stale forecast was accepted')
    except SystemExit: pass
os.remove(f'{d}/A.sha')
try: forecast.done(d, 'A', fp); raise AssertionError('an unstamped forecast was accepted')
except SystemExit: pass
print('ok')
