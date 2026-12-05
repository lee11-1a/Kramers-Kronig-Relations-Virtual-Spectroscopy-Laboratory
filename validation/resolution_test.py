# -*- coding: utf-8 -*-
"""Test whether the sharp Drude edge is under-resolved."""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from kk_analyzer.kk_numeric import kk_transform


def drude(w, wp, g):
    e1 = 1.0 - wp**2/(w**2 + g**2)
    e2 = wp**2*g/(w*(w**2 + g**2))
    return e1, e2


def l2(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


wp, g = 9.013, 0.018
cases = {}

# uniform grids
for N in (2000, 4000):
    w = np.linspace(0.01, 30.0, N)
    cases["uniform N=%d (dw=%.4f)" % (N, w[1]-w[0])] = w

# nonuniform: half uniform + half concentrated around the plasma edge
w1 = np.linspace(0.01, 30.0, 2000)
w2 = np.linspace(wp-0.4, wp+0.4, 2000)
w = np.unique(np.concatenate([w1, w2]))
cases["nonuniform N=%d (edge dw=%.5f)" % (len(w), np.min(np.diff(w2)))] = w

for name, w in cases.items():
    e1, e2 = drude(w, wp, g)
    rec = 1.0 + kk_transform(w, e2, kind="epsilon", method="staggered",
                             extrapolate={"low": "drude", "high": "power_law",
                                          "high_power": 3.0, "extend_factor": 10.0})
    d = rec - e1
    near = np.abs(w - wp) < 0.2
    print("%-38s L2=%.3e  max|d|=%.2e  max|d| near wp=%.2e  d(wp)=%.2e"
          % (name, l2(rec, e1), np.max(np.abs(d)),
             np.max(np.abs(d[near])), np.interp(wp, w, d)))
