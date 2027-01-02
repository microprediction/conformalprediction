"""Dates of the scored changes of each series, for the comparison with checkpoint dates.

    python block_dates.py STORE N      # writes block_dates.csv: series, date of the first and of the last of its 64 scored changes
"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forecast'))
import panel
from calib import T

HERE = os.path.dirname(os.path.abspath(__file__)); store, N = sys.argv[1], int(sys.argv[2])
with open(f'{HERE}/block_dates.csv', 'w', newline='') as f:
    o = csv.writer(f); o.writerow(['series', 'first_scored', 'last_scored'])
    for s, c in panel.load(store, N):
        d, v = panel.read(f'{store}/data/{s}.csv'); assert len(v) - 1 >= len(c)
        o.writerow([s, d[-T], d[-1]])
