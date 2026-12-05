"""
preprocessing.py — 光谱数据加载、重采样、平滑。

提供加载实验光谱文件、统一能量网格、去噪等预处理功能。
"""
from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, interp1d
from scipy.signal import savgol_filter


# =========================================================================
# 能量单位转换
# =========================================================================

_EV_PER_NM = 1239.84193       # hc/e  (eV·nm)
_EV_PER_CM = 1.23984193e-4    # hc/e  (eV·cm)
_EV_PER_THZ = 4.135667696e-3  # h/e · 10¹²  (eV/THz)
_EV_PER_HZ = 4.135667696e-15  # h/e  (eV/Hz)


def _convert_energy(energy: np.ndarray, from_unit: str, to_unit: str = "eV") -> np.ndarray:
    """能量单位转换。

    Parameters
    ----------
    energy : ndarray
    from_unit : str   "eV" | "nm" | "um" | "cm-1" | "THz" | "Hz"
    to_unit : str     目前仅支持 "eV"

    Returns
    -------
    ndarray
    """
    if from_unit == to_unit:
        return energy.copy()

    # 先全部转换到 eV
    if from_unit == "eV":
        ev = energy.copy()
    elif from_unit == "nm":
        ev = _EV_PER_NM / np.maximum(energy, 1e-12)
    elif from_unit == "um":
        ev = _EV_PER_NM / (np.maximum(energy, 1e-12) * 1e3)
    elif from_unit == "cm-1":
        ev = _EV_PER_CM * energy
    elif from_unit == "THz":
        ev = _EV_PER_THZ * energy
    elif from_unit == "Hz":
        ev = _EV_PER_HZ * energy
    else:
        raise ValueError(f"不支持的能量单位: {from_unit}")

    # 确保单调递减→单调递增（波长→能量时方向反转）
    if len(ev) > 1 and ev[0] > ev[-1]:
        ev = ev[::-1]
        # 注意：调用者需自行反转对应的信号数组

    return ev


# =========================================================================
# 加载光谱文件
# =========================================================================

def load_spectrum(
    filepath: str,
    column_energy: int = 0,
    column_signal: int = 1,
    delimiter: Optional[str] = None,
    skip_rows: int = 0,
    energy_unit: str = "eV",
) -> Tuple[np.ndarray, np.ndarray]:
    """从文本文件加载光谱数据。

    支持常见分隔符（空格、制表符、逗号），自动检测。

    Parameters
    ----------
    filepath : str
    column_energy : int  能量列索引（0-based）
    column_signal : int  信号列索引
    delimiter : str 或 None  None → 自动检测
    skip_rows : int       跳过文件头行数
    energy_unit : str     "eV" | "nm" | "um" | "cm-1" | "THz" | "Hz"

    Returns
    -------
    energy : ndarray  能量（eV）
    signal : ndarray  光谱信号
    """
    if delimiter is None:
        # 自动检测分隔符
        with open(filepath, "r", encoding="utf-8") as fh:
            sample = fh.read(4096)
        lines = [ln for ln in sample.splitlines() if ln.strip()][skip_rows:skip_rows + 10]
        if lines:
            if "," in lines[0]:
                delimiter = ","
            elif "\t" in lines[0]:
                delimiter = "\t"
            else:
                delimiter = None  # 让 numpy 自动推断

    data = np.loadtxt(filepath, delimiter=delimiter, skiprows=skip_rows)
    if data.ndim != 2 or data.shape[1] <= max(column_energy, column_signal):
        raise ValueError(
            f"数据形状 {data.shape} 不满足列索引需求 "
            f"(energy={column_energy}, signal={column_signal})"
        )

    raw_energy = data[:, column_energy]
    raw_signal = data[:, column_signal]

    # 去除 NaN / Inf
    mask = np.isfinite(raw_energy) & np.isfinite(raw_signal)
    raw_energy, raw_signal = raw_energy[mask], raw_signal[mask]

    # 单位转换
    energy = _convert_energy(raw_energy, energy_unit)

    # 若单位转换导致方向反转，同步反转 signal
    if len(raw_energy) > 1 and raw_energy[0] > raw_energy[-1] and energy_unit != "eV":
        # _convert_energy 已反转 energy，需要反转 signal
        signal = raw_signal[::-1][mask][:len(energy)]
    else:
        signal = raw_signal[mask][:len(energy)]

    # 确保单调递增
    if len(energy) > 1 and energy[0] > energy[-1]:
        energy = energy[::-1]
        signal = signal[::-1]

    return energy, signal


# =========================================================================
# 重采样到统一网格
# =========================================================================

def resample(
    energy: np.ndarray,
    signal: np.ndarray,
    new_grid: Optional[np.ndarray] = None,
    n_points: int = 2000,
    method: str = "cubic",
) -> Tuple[np.ndarray, np.ndarray]:
    """将光谱重采样到统一的能量网格。

    Parameters
    ----------
    energy : ndarray  原始能量（eV）
    signal : ndarray  原始信号
    new_grid : ndarray 或 None  目标网格；None 则自动生成等间距网格。
    n_points : int    若 new_grid 为 None，此参数控制点数。
    method : str      "linear" | "cubic" | "akima"

    Returns
    -------
    energy_new : ndarray  网格能量
    signal_new : ndarray  插值后的信号
    """
    # 去重（相同能量取平均）
    _, idx = np.unique(energy, return_index=True)
    if len(idx) < len(energy):
        energy = energy[np.sort(idx)]
        signal = signal[np.sort(idx)]

    # 排序
    order = np.argsort(energy)
    energy = energy[order]
    signal = signal[order]

    if new_grid is None:
        e_min, e_max = energy[0], energy[-1]
        new_grid = np.linspace(e_min, e_max, n_points)

    method = method.lower()
    if method == "linear":
        interpolator = interp1d(energy, signal, kind="linear",
                                bounds_error=False, fill_value="extrapolate")
    elif method == "cubic":
        # 仅当点数 ≥ 4 时使用 CubicSpline
        if len(energy) >= 4:
            interpolator = CubicSpline(energy, signal, bc_type="natural",
                                       extrapolate=True)
        else:
            interpolator = interp1d(energy, signal, kind="linear",
                                    bounds_error=False, fill_value="extrapolate")
    elif method == "akima":
        interpolator = Akima1DInterpolator(energy, signal)
    else:
        raise ValueError(f"未知插值方法: {method}")

    signal_new = interpolator(new_grid)
    return new_grid, np.asarray(signal_new)


# =========================================================================
# 平滑去噪
# =========================================================================

def smooth(
    energy: np.ndarray,
    signal: np.ndarray,
    method: str = "savgol",
    window: int = 11,
    order: int = 3,
) -> np.ndarray:
    """对光谱信号进行平滑去噪。

    Parameters
    ----------
    energy : ndarray  未使用，仅用于接口一致性
    signal : ndarray  输入信号
    method : str      "savgol" | "gaussian"
    window : int      Savitzky–Golay 窗口宽度（必须奇数）
    order : int       多项式阶数

    Returns
    -------
    ndarray  平滑后的信号
    """
    _ = energy  # 保留以保持接口一致性

    if method == "savgol":
        if window % 2 == 0:
            window += 1
        return savgol_filter(signal, min(window, len(signal) | 1), order)

    elif method == "gaussian":
        from scipy.ndimage import gaussian_filter1d
        sigma = max(1.0, window / 5.0)
        return gaussian_filter1d(signal, sigma=sigma, mode="nearest")

    else:
        raise ValueError(f"未知平滑方法: {method}")
