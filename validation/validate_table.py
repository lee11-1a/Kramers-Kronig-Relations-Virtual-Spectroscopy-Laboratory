# -*- coding: utf-8 -*-
"""Build a fair validation table for the eight Ordal metals."""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from kk_analyzer import KKAnalyzer

ORDAL = {
    "Ag": (9.013, 0.0180),
    "Au": (9.026, 0.0267),
    "Cu": (7.389, 0.0091),
    "Al": (14.75, 0.0818),
    "Pb": (7.651, 0.187),
    "W":  (6.007, 0.274),
    "Ni": (4.364, 0.159),
    "Pt": (5.146, 0.380),
}


def drude(w, wp, g):
    e1 = 1.0 - wp**2/(w**2 + g**2)
    e2 = wp**2*g/(w*(w**2 + g**2))
    mod = np.sqrt(e1**2 + e2**2)
    n = np.sqrt((mod + e1)/2.0)
    k = np.sqrt(np.maximum((mod - e1)/2.0, 0.0))
    r = (n + 1j*k - 1.0)/(n + 1j*k + 1.0)
    return e1, e2, n, k, np.abs(r)**2


def l2(a, b):
    return float(np.linalg.norm(a - b)/np.linalg.norm(b))


def pw(a, b, mask=None):
    if mask is None:
        mask = np.ones_like(b, dtype=bool)
    d = (a[mask] - b[mask])/np.maximum(np.abs(b[mask]), 1e-30)
    return float(np.sqrt(np.mean(d**2)))


N = 2000
w = np.linspace(0.01, 30.0, N)
mask_bulk = np.ones(N, dtype=bool); mask_bulk[:5] = False
mask_01 = w >= 0.1
mask_e1 = mask_01 & (np.abs(np.zeros(N)) == 0)

print("metal  method      eps->eps L2(all)  L2(no first5)  L2(>0.1eV)  pwRMS(>0.1, |e1|>1)   k->n L2(>0.1)   R->n pwRMS")
for name, (wp, g) in ORDAL.items():
    e1, e2, n, k, R = drude(w, wp, g)
    row = []
    for method in ("staggered", "maclaurin"):
        an = KKAnalyzer(method=method, extrapolate={
            "low": "drude", "high": "power_law",
            "high_power": 3.0, "extend_factor": 10.0})
        re = an.epsilon2_to_all(e2, w)
        rk = an.extinction_to_all(k, w)
        m_e1 = mask_01 & (np.abs(e1) > 1.0)
        row.append((method,
                    l2(re["epsilon1"], e1),
                    l2(re["epsilon1"][mask_bulk], e1[mask_bulk]),
                    l2(re["epsilon1"][mask_01], e1[mask_01]),
                    pw(re["epsilon1"], e1, m_e1),
                    l2(rk["n"][mask_01], n[mask_01])))
    an = KKAnalyzer(method="staggered", extrapolate={
        "low": "drude", "high": "power_law",
        "high_power": 3.0, "extend_factor": 10.0})
    t0 = time.time()
    rR = an.reflectance_to_all(R, w)
    rn = pw(rR["n"], n)
    rk_ = pw(rR["k"], k)
    dt = time.time() - t0
    for method, a, b, c, d, e in row:
        print("%-5s  %-10s  %.3e      %.3e      %.3e     %.3e          %.3e      %.3e"
              % (name, method, a, b, c, d, e, rn))
    print("       R->n pwRMS=%.3e  R->k pwRMS=%.3e  (%.1fs)" % (rn, rk_, dt))
