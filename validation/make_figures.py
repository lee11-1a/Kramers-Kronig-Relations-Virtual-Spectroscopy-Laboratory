# -*- coding: utf-8 -*-
"""Generate figures for the KK analyzer report."""
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from kk_analyzer import KKAnalyzer
from kk_analyzer import kk_numeric as kn

# --------------------------------------------------------------------------
# Global style
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1f5fbf"
C_RED = "#c0392b"
C_GREEN = "#1e8449"
C_ORANGE = "#d35400"
C_PURPLE = "#7d3c98"
C_GRAY = "#555555"


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------------
# Analytic models
# --------------------------------------------------------------------------
def lorentz(w, wp=5.0, w0=3.0, g=0.5):
    den = (w0**2 - w**2)**2 + (g*w)**2
    e1 = 1.0 + wp**2*(w0**2 - w**2)/den
    e2 = wp**2*g*w/den
    mod = np.sqrt(e1**2 + e2**2)
    n = np.sqrt((mod + e1)/2.0)
    k = np.sqrt(np.maximum((mod - e1)/2.0, 0.0))
    r = (n + 1j*k - 1.0)/(n + 1j*k + 1.0)
    R = np.abs(r)**2
    th = np.angle(r)
    return e1, e2, n, k, R, th


def drude(w, wp, g):
    e1 = 1.0 - wp**2/(w**2 + g**2)
    e2 = wp**2*g/(w*(w**2 + g**2))
    mod = np.sqrt(e1**2 + e2**2)
    n = np.sqrt((mod + e1)/2.0)
    k = np.sqrt(np.maximum((mod - e1)/2.0, 0.0))
    r = (n + 1j*k - 1.0)/(n + 1j*k + 1.0)
    R = np.abs(r)**2
    return e1, e2, n, k, R


def rms_rel(a, b, floor=0.0):
    den = np.maximum(np.abs(b), floor if floor > 0 else 1e-30)
    return float(np.sqrt(np.mean(((a - b)/den)**2)))


# --------------------------------------------------------------------------
# Fig 1: Lorentz oscillator reconstruction
# --------------------------------------------------------------------------
def fig_lorentz():
    w = np.linspace(0.5, 12.0, 2000)
    e1, e2, n, k, R, th = lorentz(w)
    an = KKAnalyzer(method="staggered",
                    extrapolate={"low": "zero", "high": "power_law",
                                 "high_power": 3.0, "extend_factor": 5.0})
    res = an.reflectance_to_all(R, w)

    fig, axs = plt.subplots(2, 3, figsize=(10.2, 5.6))
    ax = axs[0, 0]
    ax.plot(w, R, color=C_BLUE)
    ax.set_title("(a) 输入反射率 $R(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$R$")

    ax = axs[0, 1]
    ax.plot(w, th, color=C_ORANGE)
    ax.set_title("(b) KK 恢复的反射相位 $\\theta(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$\\theta$ (rad)")

    ax = axs[0, 2]
    ax.plot(w, n, color=C_GREEN, label="KK 反演")
    ax.plot(w, n, color=C_GRAY, ls="--", lw=1.0, label="解析解")
    ax.set_title("(c) 折射率 $n(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$n$")
    ax.legend(loc="best")

    ax = axs[1, 0]
    ax.plot(w, res["k"], color=C_GREEN, label="KK 反演")
    ax.plot(w, k, color=C_GRAY, ls="--", lw=1.0, label="解析解")
    ax.set_title("(d) 消光系数 $k(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$k$")
    ax.legend(loc="best")

    ax = axs[1, 1]
    ax.plot(w, res["epsilon1"], color=C_PURPLE, label="KK 反演")
    ax.plot(w, e1, color=C_GRAY, ls="--", lw=1.0, label="解析解")
    ax.set_title("(e) 介电实部 $\\varepsilon_1(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$\\varepsilon_1$")
    ax.legend(loc="best")

    ax = axs[1, 2]
    ax.plot(w, res["epsilon2"], color=C_PURPLE, label="KK 反演")
    ax.plot(w, e2, color=C_GRAY, ls="--", lw=1.0, label="解析解")
    ax.set_title("(f) 介电虚部 $\\varepsilon_2(\\omega)$")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$\\varepsilon_2$")
    ax.legend(loc="best")

    fig.tight_layout()
    save(fig, "fig_lorentz")


# --------------------------------------------------------------------------
# Fig 2: Drude metal (Ag) reconstruction + residual
# --------------------------------------------------------------------------
def fig_drude():
    wp, g = 9.013, 0.0180   # Ordal (1985) Ag
    w = np.linspace(0.01, 15.0, 1500)   # first point is a boundary point
    e1, e2, n, k, R = drude(w, wp, g)
    an = KKAnalyzer(method="staggered",
                    extrapolate={"low": "drude", "high": "power_law",
                                 "high_power": 3.0, "extend_factor": 10.0})
    t0 = time.time()
    resR = an.reflectance_to_all(R, w)
    print("  drude R channel %.1fs" % (time.time() - t0))
    rese = an.epsilon2_to_all(e2, w)

    # plot region: drop the first boundary point
    sel = w >= 0.1
    ww = w[sel]

    fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.2))
    ax = axs[0, 0]
    ax.plot(ww, R[sel], color=C_BLUE)
    ax.axvline(wp, color=C_GRAY, ls=":", lw=1)
    ax.text(wp*1.02, 0.45, "$\\omega_p$", color=C_GRAY, fontsize=9)
    ax.set_title("(a) 银的反射率（Ordal 1985 参数）")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$R$")

    ax = axs[0, 1]
    ax.loglog(ww, n[sel], color=C_GRAY, ls="--", lw=1.2, label="解析 $n$")
    ax.loglog(ww, resR["n"][sel], color=C_RED, lw=1.2, label="KK $n$")
    ax.loglog(ww, k[sel], color=C_GRAY, ls=":", lw=1.2, label="解析 $k$")
    ax.loglog(ww, resR["k"][sel], color=C_GREEN, lw=1.2, label="KK $k$")
    ax.set_title("(b) $n,k$：KK 与解析解对比")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$n,\\ k$")
    ax.legend(ncol=2, loc="lower left")

    ax = axs[1, 0]
    ax.loglog(ww, np.abs(resR["n"][sel] - n[sel]), color=C_RED, label="$|\\Delta n|$")
    ax.loglog(ww, np.maximum(np.abs(resR["k"][sel] - k[sel]), 1e-16),
              color=C_GREEN, label="$|\\Delta k|$")
    ax.set_title("(c) $R\\to n,k$ 通道的绝对残差")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("绝对误差")
    ax.legend(loc="best")

    ax = axs[1, 1]
    sel2 = w >= 1.0
    w2 = w[sel2]
    ax.plot(w2, e1[sel2], color=C_GRAY, ls="--", lw=1.2, label="解析 $\\varepsilon_1$")
    ax.plot(w2, rese["epsilon1"][sel2], color=C_PURPLE, lw=1.2, label="KK $\\varepsilon_1$")
    ax.plot(w2, e2[sel2], color=C_GRAY, ls=":", lw=1.2, label="解析 $\\varepsilon_2$")
    ax.plot(w2, rese["epsilon2"][sel2], color=C_ORANGE, lw=1.2, label="KK $\\varepsilon_2$")
    ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_title("(d) $\\varepsilon_2\\to\\varepsilon_1$ 通道（1–15 eV）")
    ax.set_xlabel("能量 (eV)"); ax.set_ylabel("$\\varepsilon$")
    ax.legend(ncol=2, loc="best")

    fig.tight_layout()
    save(fig, "fig_drude")


# --------------------------------------------------------------------------
# Fig 3: convergence of the three quadrature schemes
# --------------------------------------------------------------------------
def fig_methods():
    Ns = [100, 200, 400, 800, 1600]
    methods = ("staggered", "trapezoid_skip", "maclaurin")
    colors = {"staggered": C_BLUE, "trapezoid_skip": C_RED, "maclaurin": C_GREEN}
    marks = {"staggered": "o", "trapezoid_skip": "s", "maclaurin": "^"}
    errs = {5.0: {m: [] for m in methods}, 100.0: {m: [] for m in methods}}
    for fac in (5.0, 100.0):
        for N in Ns:
            w = np.linspace(0.5, 12.0, N)
            e1, e2, *_ = lorentz(w)
            for m in methods:
                rec = kn.kk_transform(w, e2, kind="epsilon", method=m,
                                      extrapolate={"low": "zero",
                                                   "high": "power_law",
                                                   "high_power": 3.0,
                                                   "extend_factor": fac})
                errs[fac][m].append(
                    float(np.linalg.norm(1.0 + rec - e1)/np.linalg.norm(e1)))
            print("  fac=%5.0f N=%4d " % (fac, N) +
                  "  ".join("%s=%.2e" % (m, errs[fac][m][-1]) for m in methods))

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    Nref = np.array(Ns, dtype=float)
    for ax, fac, tag in ((axs[0], 5.0, "(a) 窄外推：高频扩至 $5\\,\\omega_{\\max}$"),
                         (axs[1], 100.0, "(b) 宽外推：高频扩至 $100\\,\\omega_{\\max}$")):
        for m in methods:
            ax.loglog(Ns, errs[fac][m], marks[m] + "-", color=colors[m],
                      label={"staggered": "交错网格", "trapezoid_skip": "梯形跳过",
                             "maclaurin": "Maclaurin 减除"}[m])
        ax.loglog(Nref, errs[fac]["staggered"][0]*(Nref/Ns[0])**-1,
                  "k:", lw=1.0, alpha=0.5, label="$O(N^{-1})$")
        ax.set_xlabel("网格点数 $N$")
        ax.set_title(tag, fontsize=10)
        ax.legend(loc="lower left", fontsize=8)
    axs[0].set_ylabel("$\\varepsilon_1$ 的 $L^2$ 相对误差")
    fig.tight_layout()
    save(fig, "fig_methods")
    return errs


# --------------------------------------------------------------------------
# Fig 4: effect of spectral window truncation
# --------------------------------------------------------------------------
def fig_truncation():
    # panel (a): lower cut-off, fixed upper cut-off
    lows = [0.3, 0.5, 1.0, 2.0, 3.0]
    e_lo = []
    for lo in lows:
        w = np.linspace(lo, 12.0, 1200)
        e1, e2, n, k, R, th = lorentz(w)
        an = KKAnalyzer(method="staggered", extrapolate={"low": "zero",
                                                         "high": "power_law",
                                                         "high_power": 3.0,
                                                         "extend_factor": 5.0})
        res = an.reflectance_to_all(R, w)
        e_lo.append(rms_rel(res["n"], n))
        print("  low cut %.1f  n=%.3e" % (lo, e_lo[-1]))

    # panel (b): extrapolation scheme for epsilon channel, truncated [2,8]
    w = np.linspace(2.0, 8.0, 1200)
    e1, e2, *_ = lorentz(w)
    schemes = [("zero", "低频置零"), ("const", "低频常值"), ("drude", "Drude $1/\\omega$")]
    vals = []
    for key, _ in schemes:
        an = KKAnalyzer(method="staggered",
                        extrapolate={"low": key, "high": "power_law",
                                     "high_power": 3.0, "extend_factor": 5.0})
        r = an.epsilon2_to_all(e2, w)
        vals.append(float(np.linalg.norm(r["epsilon1"] - e1)/np.linalg.norm(e1)))
        print("  extrap %s -> %.3e" % (key, vals[-1]))

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axs[0]
    ax.semilogy(lows, e_lo, "o-", color=C_RED, label="$n$ 的相对 RMS 误差")
    ax.set_xlabel("数据窗口下边界 $E_{\\min}$ (eV)，$E_{\\max}=12$ eV")
    ax.set_ylabel("相对 RMS 误差")
    ax.set_title("(a) 光谱窗口截断的影响（$R\\to n,k$）")
    ax.legend()

    ax = axs[1]
    ax.bar([s[1] for s in schemes], vals,
           color=[C_BLUE, C_ORANGE, C_GREEN], width=0.55)
    ax.set_ylabel("$\\varepsilon_1$ 的 $L^2$ 相对误差")
    ax.set_title("(b) 低频外推方案（数据窗口 2–8 eV）")
    for i, v in enumerate(vals):
        ax.text(i, v*1.08, "%.1f%%" % (v*100), ha="center", fontsize=8)
    ax.set_ylim(0, max(vals)*1.35)
    fig.tight_layout()
    save(fig, "fig_truncation")


# --------------------------------------------------------------------------
# Fig 5: extrapolation model illustration
# --------------------------------------------------------------------------
def fig_extrap():
    w = np.linspace(0.5, 12.0, 600)
    e1, e2, *_ = lorentz(w)
    wl = np.logspace(np.log10(0.05), np.log10(0.5), 120)
    wh = np.logspace(np.log10(12.0), np.log10(60.0), 120)

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.loglog(w, e2, color=C_BLUE, label="实验窗口内的 $\\varepsilon_2$")
    ax.loglog(wl, np.zeros_like(wl), color=C_RED, ls="--", label="低频置零")
    ax.loglog(wl, np.full_like(wl, e2[0]), color=C_ORANGE, ls="-.",
              label="低频常值")
    ax.loglog(wl, e2[0]*(w[0]/wl), color=C_GREEN, ls=":",
              label="低频 Drude $\\propto 1/\\omega$")
    nfit = max(5, int(len(w)*0.2))
    lw, lf = np.log(w[-nfit:]), np.log(np.abs(e2[-nfit:]))
    c = np.polyfit(lw, lf, 1)
    p = max(-c[0], 1.5)
    A = np.exp(c[1])
    ax.loglog(wh, A*wh**(-p), color=C_PURPLE, ls="-",
              label="高频幂律拟合 $\\propto\\omega^{-%.2f}$" % p)
    ax.axvspan(0.5, 12.0, color="0.9", zorder=0)
    ax.set_xlim(0.05, 60)
    ax.set_ylim(1e-4, 3e1)
    ax.set_xlabel("能量 (eV)")
    ax.set_ylabel("$\\varepsilon_2$")
    ax.set_title("KK 积分所需的外推模型（灰色为实测窗口）")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_extrap")


if __name__ == "__main__":
    print("== lorentz ==");    fig_lorentz()
    print("== drude ==");      fig_drude()
    print("== methods ==");    fig_methods()
    print("== truncation =="); fig_truncation()
    print("== extrap ==");     fig_extrap()
    print("done")
