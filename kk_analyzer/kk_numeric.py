"""
kk_numeric.py — 数值 Kramers–Kronig 变换核心。

提供三种 KK 数值积分方法和自动外推处理。
所有能量以 eV 为单位，单调递增。
"""

from typing import Optional, Dict, Tuple

import numpy as np


# =========================================================================
# 内部辅助：构造被积函数分子 G(ω')
# =========================================================================

def _compute_G(omega: np.ndarray, f: np.ndarray, kind: str) -> np.ndarray:
    """根据 kind 类型构造被积函数分子 G(ω')。

    Parameters
    ----------
    omega : (N,) ndarray  频率网格
    f : (N,) ndarray      输入函数值
    kind : str            "epsilon" | "logr"

    Returns
    -------
    G : (N,) ndarray
    """
    if kind == "epsilon":
        return omega * f
    elif kind == "logr":
        return f.copy()
    raise ValueError(f"未知的 kind 参数: {kind}，可选 'epsilon' 或 'logr'")


# =========================================================================
# 外推处理
# =========================================================================

def _extrapolate_low(
    omega: np.ndarray,
    f: np.ndarray,
    method: str = "zero",
    n_extrap: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """低频外推（ω < ω_min）。

    Parameters
    ----------
    method : "zero" | "drude" | "const"
    n_extrap : int  外推点数

    Returns
    -------
    omega_ext, f_ext : (n_extrap,) ndarray, (n_extrap,) ndarray
    """
    w_min = omega[0]
    if w_min <= 0:
        return np.array([]), np.array([])

    if method == "zero":
        w_ext = np.logspace(np.log10(max(w_min * 1e-4, 1e-12)),
                            np.log10(w_min * 0.99), n_extrap)
        f_ext = np.zeros_like(w_ext)

    elif method == "const":
        w_ext = np.linspace(max(w_min * 0.01, 1e-12), w_min * 0.99, n_extrap)
        f_ext = np.full_like(w_ext, f[0])

    elif method == "drude":
        w_ext = np.logspace(np.log10(max(w_min * 1e-4, 1e-12)),
                            np.log10(w_min * 0.99), n_extrap)
        f_ext = f[0] * (w_min / w_ext)

    else:
        raise ValueError(f"未知的低频外推方法: {method}")

    # 确保外推能量严格小于原始最低能量
    mask = w_ext < w_min
    return w_ext[mask], f_ext[mask]


def _extrapolate_high(
    omega: np.ndarray,
    f: np.ndarray,
    method: str = "power_law",
    power: float = 3.5,
    extend_factor: float = 10.0,
    n_extrap: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """高频外推（ω > ω_max）。

    Parameters
    ----------
    method : "power_law" | "const" | "none"
    power : float        默认可选幂指数（当自动拟合失效时）
    extend_factor : float 外推扩展至 ω_max × factor
    n_extrap : int       外推点数

    Returns
    -------
    omega_ext, f_ext : (n_extrap,) ndarray, (n_extrap,) ndarray
        若 method="none" 则返回空数组。
    """
    if method == "none":
        return np.array([]), np.array([])

    w_max = omega[-1]

    if method == "power_law":
        # 用尾部 20% 拟合幂律
        n_fit = max(5, int(len(omega) * 0.2))
        w_fit = omega[-n_fit:]
        f_fit = np.abs(f[-n_fit:])
        mask = (f_fit > 1e-30) & (w_fit > 0)
        if mask.sum() >= 3:
            log_w = np.log(w_fit[mask])
            log_f = np.log(f_fit[mask])
            coeffs = np.polyfit(log_w, log_f, 1)
            p_fit = -coeffs[0]
            A = np.exp(coeffs[1])
            p = max(p_fit, 1.5)
        else:
            p = power
            A = np.abs(f[-1]) * w_max**p if np.abs(f[-1]) > 1e-30 else 1.0

        w_high_end = w_max * extend_factor
        w_ext = np.logspace(np.log10(w_max * 1.001),
                            np.log10(w_high_end), n_extrap)
        f_ext = A * w_ext ** (-p)

    elif method == "const":
        w_ext = np.logspace(np.log10(w_max * 1.001),
                            np.log10(w_max * extend_factor), n_extrap)
        f_ext = np.full_like(w_ext, f[-1])

    else:
        raise ValueError(f"未知的高频外推方法: {method}")

    return w_ext, f_ext


def _extend_grid(
    omega: np.ndarray,
    f: np.ndarray,
    kind: str,
    extrapolate: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """在给定网格上附加外推点，返回扩展后的网格和函数值。

    Parameters
    ----------
    extrapolate : dict 或 None
        外推参数字典，支持键: "low", "high", "high_power", "extend_factor"。
        None 表示不进行外推。

    Returns
    -------
    omega_ext, f_ext : ndarray, ndarray
    """
    if extrapolate is None:
        return omega.copy(), f.copy()

    params = {
        "low": "zero",
        "high": "power_law",
        "high_power": 3.5,
        "extend_factor": 10.0,
    }
    if extrapolate:
        params.update(extrapolate)

    w_lo, f_lo = _extrapolate_low(omega, f, params["low"])
    w_hi, f_hi = _extrapolate_high(
        omega, f, params["high"], params["high_power"], params["extend_factor"]
    )

    omega_ext = np.concatenate([w_lo, omega, w_hi])
    f_ext = np.concatenate([f_lo, f, f_hi])

    return omega_ext, f_ext


# =========================================================================
# KK 变换方法实现
# =========================================================================

def _kk_staggered(
    omega: np.ndarray, f: np.ndarray, kind: str
) -> Tuple[np.ndarray, np.ndarray]:
    """交错网格法（Staggered grid）。

    输出求值点在输入网格的区间中点 (ωⱼ+ωⱼ₊₁)/2。
    由于求值点与网格点错开，分母 ω'² − ω_out² 永不归零，
    无需 Cauchy 主值特殊处理，可直接使用梯形法则。

    Parameters
    ----------
    omega : (N,) ndarray
    f : (N,) ndarray
    kind : str

    Returns
    -------
    omega_out : (M,) ndarray   交错网格 (M = N-1)
    result : (M,) ndarray      变换值
    """
    N = len(omega)
    M = N - 1

    G = _compute_G(omega, f, kind)

    w_L = omega[:-1]                     # (M,)
    w_R = omega[1:]                      # (M,)
    G_L = G[:-1]
    G_R = G[1:]
    dw = w_R - w_L

    w_out = 0.5 * (w_L + w_R)           # (M,)

    # 全向量化梯形积分: 形状 (M, M)
    denom_L = w_L[np.newaxis, :] ** 2 - w_out[:, np.newaxis] ** 2
    denom_R = w_R[np.newaxis, :] ** 2 - w_out[:, np.newaxis] ** 2

    contrib = (0.5 * (G_L[np.newaxis, :] / denom_L
                       + G_R[np.newaxis, :] / denom_R)
               * dw[np.newaxis, :])

    integral = np.sum(contrib, axis=1)
    result = integral * (2.0 / np.pi)

    result = np.where(np.isfinite(result), result, 0.0)
    return w_out, result


def _kk_trapezoid_skip(
    omega: np.ndarray, f: np.ndarray, kind: str
) -> Tuple[np.ndarray, np.ndarray]:
    """梯形跳过法：输出与输入在同一网格，跳过含奇异点的区间。

    Parameters
    ----------
    omega : (N,) ndarray
    f : (N,) ndarray
    kind : str

    Returns
    -------
    omega_out : (N,) ndarray
    result : (N,) ndarray
    """
    N = len(omega)
    G = _compute_G(omega, f, kind)
    result = np.zeros(N)

    for i in range(N):
        integral = 0.0
        w_i = omega[i]
        for j in range(N - 1):
            if j == i or j + 1 == i:
                continue
            dL = omega[j] ** 2 - w_i ** 2
            dR = omega[j + 1] ** 2 - w_i ** 2
            dw = omega[j + 1] - omega[j]
            integral += 0.5 * (G[j] / dL + G[j + 1] / dR) * dw
        result[i] = integral * (2.0 / np.pi)

    return omega.copy(), result


def _kk_maclaurin(
    omega: np.ndarray, f: np.ndarray, kind: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Maclaurin 奇点减除法（推荐用于 kind='logr'）。

    核心思想：对有奇异性的被积函数做减除，
        P∫ G/(ω'²−ω²) dω' = ∫ [G(ω')−G(ω)]/(ω'²−ω²) dω'
    右侧的被积函数在 ω'=ω 处光滑，极限值为 G'(ω)/(2ω)，
    因此可直接使用标准数值积分，无需主值处理。

    Parameters
    ----------
    omega : (N,) ndarray
    f : (N,) ndarray
    kind : str

    Returns
    -------
    omega_out : (N,) ndarray
    result : (N,) ndarray
    """
    N = len(omega)
    G = _compute_G(omega, f, kind)
    result = np.zeros(N)

    # 用中心差分估算导数 G'(ω)
    dG = np.zeros(N)
    dG[1:-1] = (G[2:] - G[:-2]) / (omega[2:] - omega[:-2])
    dG[0] = (G[1] - G[0]) / (omega[1] - omega[0])
    dG[-1] = (G[-1] - G[-2]) / (omega[-1] - omega[-2])

    for i in range(N):
        wi = omega[i]
        Gi = G[i]
        # 极限值 G'(ωᵢ)/(2ωᵢ)
        Gi_prime = dG[i]
        limit_val = Gi_prime / (2.0 * wi) if wi > 0 else 0.0

        integral = 0.0
        for j in range(N - 1):
            wL = omega[j]
            wR = omega[j + 1]
            dw = wR - wL

            # 若区间不含奇异点，用梯形法则
            if wR <= wi or wL >= wi:
                denom_L = wL ** 2 - wi ** 2
                denom_R = wR ** 2 - wi ** 2
                HL = (G[j] - Gi) / denom_L if abs(denom_L) > 1e-30 else limit_val
                HR = (G[j + 1] - Gi) / denom_R if abs(denom_R) > 1e-30 else limit_val
                integral += 0.5 * (HL + HR) * dw
            else:
                # 含奇异点的区间：用极限值近似（区间很小则误差可控）
                integral += limit_val * dw

        result[i] = integral * (2.0 / np.pi)

    return omega.copy(), result


def _logr_kk_wide(omega: np.ndarray, f: np.ndarray,
                   n_grid: int = 5000,
                   w_min_factor: float = 0.001,
                   w_max_factor: float = 1000.0,
                   n_tail_pts: int = 200) -> np.ndarray:
    """logr 型 KK 专用实现：解析高频尾 + Maclaurin 减除。

    ln|r̃|→θ 的 KK 需要 [0,∞) 积分，被积函数 ~1/ω'² 收敛极慢。
    本函数对高频段 (ω > ω_max) 使用解析渐近模型：
        ln|r̃(ω)| ≈ ln(A) − 2·ln(ω)    对于 ω ≫ ωₚ
    其中 A 从输入数据尾部拟合。

    Parameters
    ----------
    omega : (N,) ndarray  原始能量网格
    f : (N,) ndarray     ln|r̃|
    n_grid : int         对数网格总点数（包含数据区和尾区）
    w_min_factor : float 最低能量 = omega[0] * w_min_factor
    w_max_factor : float 最高能量 = omega[-1] * w_max_factor
    n_tail_pts : int     高频渐近区的网格点数

    Returns
    -------
    theta : (N,) ndarray  KK 变换结果 θ(ω)
    """
    w_min_data = omega[0]
    w_max_data = omega[-1]
    w_min_ext = max(w_min_data * w_min_factor, 1e-12)
    w_max_ext = w_max_data * w_max_factor

    # 从尾部拟合渐近模型 ln|r̃| = ln(A) − 2·ln(ω)
    # 在 ω_max 处匹配：ln_A = f(ω_max) + 2·ln(ω_max)
    ln_A = f[-1] + 2.0 * np.log(w_max_data)

    # 构造对数网格：低频区 [w_min_ext, w_min_data] + 数据区 + 高频尾
    n_data = max(2000, n_grid - n_tail_pts - 200)
    n_low = max(100, n_grid - n_data - n_tail_pts)

    w_low = np.logspace(np.log10(w_min_ext), np.log10(w_min_data), n_low, endpoint=False)
    w_data = omega
    w_tail = np.logspace(np.log10(w_max_data * 1.01),
                         np.log10(w_max_ext), n_tail_pts)

    w_fine = np.concatenate([w_low, w_data, w_tail])

    # 构造 f 值
    f_fine = np.empty(len(w_fine))
    # 低频：常数
    f_fine[:n_low] = f[0]
    # 数据区
    f_fine[n_low:n_low + len(omega)] = f
    # 高频尾：渐近模型
    w_tail_vals = w_fine[n_low + len(omega):]
    f_fine[n_low + len(omega):] = ln_A - 2.0 * np.log(w_tail_vals)

    # Maclaurin 减除
    N = len(w_fine)
    dG = np.zeros(N)
    dG[1:-1] = (f_fine[2:] - f_fine[:-2]) / (w_fine[2:] - w_fine[:-2])
    dG[0] = (f_fine[1] - f_fine[0]) / (w_fine[1] - w_fine[0])
    dG[-1] = (f_fine[-1] - f_fine[-2]) / (w_fine[-1] - w_fine[-2])

    result = np.empty(N)
    for i in range(N):
        wi = w_fine[i]
        fi = f_fine[i]
        limit_val = dG[i] / (2.0 * wi) if wi > 0 else 0.0

        integral = 0.0
        for j in range(N - 1):
            wL = w_fine[j]
            wR = w_fine[j + 1]
            dw = wR - wL

            if wR <= wi or wL >= wi:
                denom_L = wL ** 2 - wi ** 2
                denom_R = wR ** 2 - wi ** 2
                HL = (f_fine[j] - fi) / denom_L if abs(denom_L) > 1e-30 else limit_val
                HR = (f_fine[j + 1] - fi) / denom_R if abs(denom_R) > 1e-30 else limit_val
                integral += 0.5 * (HL + HR) * dw
            else:
                integral += limit_val * dw

        result[i] = integral * (2.0 / np.pi)

    theta_fine = -w_fine * result
    return np.interp(omega, w_fine, theta_fine)


# =========================================================================
# 主入口
# =========================================================================

_KK_METHODS = {
    "staggered": _kk_staggered,
    "trapezoid_skip": _kk_trapezoid_skip,
    "maclaurin": _kk_maclaurin,
}


def kk_transform(
    omega: np.ndarray,
    f: np.ndarray,
    kind: str = "epsilon",
    method: Optional[str] = None,
    extrapolate: Optional[Dict] = None,
) -> np.ndarray:
    """Kramers–Kronig 变换统一入口。

    实现统一形式的 KK 变换：

        kind="logr"    :  g(ω) = (2/π) P∫ f(ω')/(ω'²−ω²) dω'
        kind="epsilon" :  h(ω) = (2/π) P∫ ω'·f(ω')/(ω'²−ω²) dω'

    自动选择最优数值方法：
      - kind="epsilon" → "staggered"（交错网格，快速无奇点）
      - kind="logr"    → "maclaurin"（奇点减除，精度更高）

    Parameters
    ----------
    omega : (N,) ndarray
        能量网格，单调递增（eV）。
    f : (N,) ndarray
        输入函数值。
    kind : str
        "epsilon" 带 ω' 因子；"logr" 不带。
    method : str 或 None
        "staggered" | "trapezoid_skip" | "maclaurin" | None（自动选择）。
    extrapolate : dict 或 None
        外推参数字典，详见 _extend_grid。

    Returns
    -------
    result : (N,) ndarray
        变换结果，与 omega 形状相同。
    """
    # 自动选择方法
    if method is None:
        method = "maclaurin" if kind == "logr" else "staggered"
    if method not in _KK_METHODS:
        raise ValueError(f"未知方法 '{method}'，可选 {list(_KK_METHODS.keys())}")

    # 扩展网格（logr 型需要更宽的低频外推）
    ep = dict(extrapolate) if extrapolate else {}
    if kind == "logr" and "low" not in ep:
        ep["low"] = "const"
    if "extend_factor" not in ep:
        ep["extend_factor"] = 10.0

    omega_ext, f_ext = _extend_grid(omega, f, kind, ep)

    # 执行变换
    w_out, r_ext = _KK_METHODS[method](omega_ext, f_ext, kind)

    # 插值回原始网格
    result = np.interp(omega, w_out, r_ext)
    return result
