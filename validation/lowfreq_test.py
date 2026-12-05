# -*- coding: utf-8 -*-
"""Is the low-frequency extrapolation the culprit for eps2->eps1?"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from kk_analyzer.kk_numeric import _kk_staggered, _compute_G
from kk_analyzer import KKAnalyzer


def drude(w, wp, g):
    e1 = 1.0 - wp**2/(w**2 + g**2)
    e2 = wp**2*g/(w*(w**2 + g**2))
    return e1, e2


def kk_no_extrap(w, f):
    """staggered transform with no extrapolation, interpolated back."""
    G = _compute_G(w, f, "epsilon")
    wout, r = _kk_staggered(w, f, "epsilon")
    return np.interp(w, wout, r)


wp, g = 9.013, 0.018
w_disp = np.linspace(0.01, 30.0, 2000)
e1_d, e2_d = drude(w_disp, wp, g)

# (1) project's drude extrapolation, data from 0.01
an = KKAnalyzer(method="staggered", extrapolate={"low": "drude",
                                                 "high": "power_law",
                                                 "high_power": 3.0,
                                                 "extend_factor": 10.0})
bad = an.epsilon2_to_all(e2_d, w_disp)["epsilon1"]

# (2) exact Drude on a wide log grid (1e-5 to 30 eV)
w_full = np.unique(np.concatenate([
    np.logspace(np.log10(1e-5), np.log10(0.01), 600, endpoint=False),
    w_disp,
    np.logspace(np.log10(30.0*1.001), np.log10(300.0), 100),
]))
e1_f, e2_f = drude(w_full, wp, g)
good = kk_no_extrap(w_full, e2_f) + 1.0     # transform returns eps1-1

for e in (0.01, 0.03, 0.1, 0.3, 1.0, 5.0):
    i = np.argmin(np.abs(w_disp - e))
    print("E=%.1f  analytic=%10.1f  project=%10.1f  wide-grid=%10.1f"
          % (e, e1_d[i], np.interp(e, w_disp, bad), np.interp(e, w_full, good)))

print("\nL2 project   = %.3e" % (np.linalg.norm(bad - e1_d)/np.linalg.norm(e1_d)))
print("L2 wide-grid = %.3e" % (np.linalg.norm(np.interp(w_disp, w_full, good) - e1_d)
                                 / np.linalg.norm(e1_d)))

# (3) exact low-frequency data only below 0.01, then project grid above
w_mix = np.unique(np.concatenate([
    np.logspace(np.log10(1e-5), np.log10(0.01), 600, endpoint=False),
    w_disp,
]))
e1_m, e2_m = drude(w_mix, wp, g)
mix = kk_no_extrap(w_mix, e2_m) + 1.0
print("L2 exact-low + data = %.3e"
      % (np.linalg.norm(np.interp(w_disp, w_mix, mix) - e1_d)
         / np.linalg.norm(e1_d)))
