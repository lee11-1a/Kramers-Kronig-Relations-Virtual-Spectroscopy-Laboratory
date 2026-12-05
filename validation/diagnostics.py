# -*- coding: utf-8 -*-
"""Diagnostics: why do pointwise relative errors blow up for low-damping metals?"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from kk_analyzer import KKAnalyzer


def l2_rel(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def pointwise_rms(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.sqrt(np.mean(((a - b) / np.maximum(np.abs(b), 1e-30))**2)))


def drude(w, wp, g):
    e1 = 1.0 - wp**2/(w**2 + g**2)
    e2 = wp**2*g/(w*(w**2 + g**2))
    mod = np.sqrt(e1**2 + e2**2)
    n = np.sqrt((mod + e1)/2.0)
    k = np.sqrt(np.maximum((mod - e1)/2.0, 0.0))
    return e1, e2, n, k


def run(name, wp, g, N=2000):
    w = np.linspace(0.01, 30.0, N)
    e1, e2, n, k = drude(w, wp, g)
    print("\n=== %s  wp=%.3f gamma=%.4f ===" % (name, wp, g))
    for method in ("staggered", "maclaurin"):
        an = KKAnalyzer(method=method, extrapolate={"low": "drude",
                                                    "high": "power_law",
                                                    "high_power": 3.0,
                                                    "extend_factor": 10.0})
        r = an.epsilon2_to_all(e2, w)
        d = r["epsilon1"] - e1
        idx = np.argmax(np.abs(d) / np.maximum(np.abs(e1), 1e-30))
        print("  eps2->eps1 %-10s L2=%.3e  pwRMS=%.3e  |d|max=%.3e at %.3f eV (e1=%.2e)"
              % (method, l2_rel(r["epsilon1"], e1), pointwise_rms(r["epsilon1"], e1),
                 np.max(np.abs(d)), w[idx], e1[idx]))
        rk = an.extinction_to_all(k, w)
        dk = rk["n"] - n
        idk = np.argmax(np.abs(dk) / np.maximum(np.abs(n), 1e-30))
        print("  k->n       %-10s L2=%.3e  pwRMS=%.3e  |d|max=%.3e at %.3f eV (n=%.2e)"
              % (method, l2_rel(rk["n"], n), pointwise_rms(rk["n"], n),
                 np.max(np.abs(dk)), w[idk], n[idk]))


if __name__ == "__main__":
    run("Ag", 9.013, 0.0180)
    run("Cu", 7.389, 0.0091)
    run("Au", 9.026, 0.0267)
    run("Pt", 5.146, 0.3800)
