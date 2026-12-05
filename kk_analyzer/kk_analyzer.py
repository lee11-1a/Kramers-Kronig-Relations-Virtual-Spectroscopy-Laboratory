"""
kk_analyzer.py — KKAnalyzer 主类。

基于 Kramers–Kronig 关系，从不完整的光谱实验数据出发，
重建完整的复光学函数。

支持四种通道：
  1. R → n, k, ε₁, ε₂     （反射率 → 全光学常数）
  2. k → n, ε₁, ε₂, R      （消光系数 → 全光学常数）
  3. ε₂ → ε₁, n, k, R      （介电虚部 → 全光学常数）
  4. θ → |r̃|, R            （相位 → 反射振幅）
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np

from .kk_numeric import kk_transform, _logr_kk_wide
from .preprocessing import load_spectrum, resample, smooth


def _unpack_input(data, energy, name, lo=0.0, hi=np.inf):
    """将 (N,2) 或 (N,)+energy 两种输入形式统一为 (energy, signal)。

    Returns
    -------
    energy, signal : ndarray, ndarray
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 2 and data.shape[1] == 2:
        e = data[:, 0]
        s = data[:, 1]
    elif data.ndim == 1:
        e = np.asarray(energy, dtype=float) if energy is not None else None
        s = data
    else:
        raise ValueError(f"{name}: 输入须为 (N,) 或 (N,2) 数组")

    if e is None:
        raise ValueError(f"{name}: 一维输入时必须提供 energy 参数")

    if len(s) != len(e):
        raise ValueError(f"{name}: 能量({len(e)})与信号({len(s)})长度不匹配")
    return e, s


class KKAnalyzer:
    """Kramers–Kronig 光谱分析器。

    Parameters
    ----------
    energy : ndarray 或 None
        预设能量轴（eV）。若为 None，由各方法中传入的 data 决定。
    method : str
        KK 数值积分方法："staggered"（默认）| "trapezoid_skip" | "maclaurin"。
    extrapolate : dict 或 None
        外推参数；None 表示使用缺省值。
    """

    # =====================================================================
    # 初始化
    # =====================================================================

    def __init__(
        self,
        energy: Optional[np.ndarray] = None,
        method: str = "staggered",
        extrapolate: Optional[Dict] = None,
    ):
        self._energy = energy
        self._method = method
        self._extrapolate = extrapolate or {}

    # =====================================================================
    # 输入验证
    # =====================================================================

    @staticmethod
    def _validate_energy(energy: np.ndarray, label: str = "energy") -> np.ndarray:
        """验证能量轴：单调递增、长度 ≥ 10、有限值。"""
        energy = np.asarray(energy, dtype=float)
        if energy.ndim != 1:
            raise ValueError(f"{label} 必须是一维数组，实际 shape={energy.shape}")
        if len(energy) < 10:
            raise ValueError(f"{label} 长度不足 ({len(energy)} < 10)")
        if not np.all(np.isfinite(energy)):
            raise ValueError(f"{label} 包含非有限值")
        if not np.all(np.diff(energy) > 0):
            raise ValueError(f"{label} 不是严格单调递增")
        return energy

    @staticmethod
    def _validate_signal(
        signal: np.ndarray, name: str, lo: float = 0.0, hi: float = np.inf
    ) -> np.ndarray:
        """验证信号：有限值、非负等。"""
        signal = np.asarray(signal, dtype=float)
        if not np.all(np.isfinite(signal)):
            raise ValueError(f"{name} 包含非有限值")
        if np.any(signal < lo):
            raise ValueError(f"{name} 不满足下界 {lo}")
        if np.any(signal > hi):
            raise ValueError(f"{name} 不满足上界 {hi}")
        return signal

    @staticmethod
    def _unpack(data, energy, name="data", lo=0.0, hi=np.inf):
        """统一解析输入并验证。"""
        e, s = _unpack_input(data, energy, name, lo, hi)
        return KKAnalyzer._validate_energy(e), s

    # =====================================================================
    # 通道 1：反射率 R(ω) → 全光学常数
    # =====================================================================

    def reflectance_to_all(
        self,
        R: np.ndarray,
        energy: Optional[np.ndarray] = None,
        angle: float = 0.0,
        polarization: str = "s",
    ) -> Dict[str, np.ndarray]:
        """从垂直入射反射率 R(ω) 重建全光学常数。

        步骤:
          |r̃| = √R → ln|r̃| --KK--> θ → r̃ = |r̃|·exp(iθ)
          → ñ = (1+r̃)/(1-r̃) → n, k → ε₁, ε₂

        Parameters
        ----------
        R : (N,) 或 (N,2) ndarray
            反射率，取值 [0, 1]。若为 (N,2)，第一列为能量。
        energy : (N,) ndarray 或 None
            能量轴，R 为一维时必需。
        angle : float
            入射角（度），0 为垂直入射。
        polarization : str
            偏振态 "s" | "p" | "unpolarized"；仅垂直入射时有效。

        Returns
        -------
        dict
            energy, R, theta, n, k, epsilon1, epsilon2, channel, method
        """
        energy_arr, R_arr = self._unpack(R, energy, "R", 0.0, 1.0)

        # 避免 log(0)
        safe_R = np.clip(R_arr, 1e-30, 1.0)

        # a) 反射振幅模
        r_mod = np.sqrt(safe_R)
        ln_r_mod = np.log(r_mod)

        # b) KK 变换得到相位
        # 注意：ln|r̃|→θ 的 KK 需要极宽频率范围，使用专用的
        # 对数网格 Maclaurin 方法以获得足够精度
        theta = _logr_kk_wide(energy_arr, ln_r_mod)

        # c) 复反射振幅
        r_tilde = r_mod * np.exp(1j * theta)

        # d) Fresnel 反解 → 复折射率
        n_tilde = (1.0 + r_tilde) / (1.0 - r_tilde)

        # e) n, k
        n = np.real(n_tilde)
        k = np.maximum(np.imag(n_tilde), 0.0)

        # f) 介电函数
        eps1 = n ** 2 - k ** 2
        eps2 = 2.0 * n * k

        return {
            "energy": energy_arr,
            "R": R_arr,
            "theta": theta,
            "n": n,
            "k": k,
            "epsilon1": eps1,
            "epsilon2": eps2,
            "channel": "R→n,k",
            "method": self._method,
        }

    # =====================================================================
    # 通道 2：消光系数 k(ω) → 全光学常数
    # =====================================================================

    def extinction_to_all(
        self,
        k: np.ndarray,
        energy: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """从消光系数 k(ω) 重建全光学常数。

        n(ω)−1 = (2/π) P∫ ω'·k(ω')/(ω'²−ω²) dω'

        Parameters
        ----------
        k : (N,) 或 (N,2) ndarray
            消光系数，非负。
        energy : (N,) ndarray 或 None

        Returns
        -------
        dict
            energy, n, k, epsilon1, epsilon2, R, channel, method
        """
        energy_arr, k_arr = self._unpack(k, energy, "k", 0.0)

        # KK 变换得 n
        n = 1.0 + kk_transform(
            energy_arr, k_arr, kind="epsilon",
            method=self._method, extrapolate=self._extrapolate
        )

        eps1 = n ** 2 - k_arr ** 2
        eps2 = 2.0 * n * k_arr

        # 反射率
        n_tilde = n + 1j * k_arr
        r_tilde = (n_tilde - 1.0) / (n_tilde + 1.0)
        R = np.abs(r_tilde) ** 2

        return {
            "energy": energy_arr,
            "n": n,
            "k": k_arr,
            "epsilon1": eps1,
            "epsilon2": eps2,
            "R": R,
            "channel": "k→n,k",
            "method": self._method,
        }

    # =====================================================================
    # 通道 3：介电函数虚部 ε₂(ω) → 全光学常数
    # =====================================================================

    def epsilon2_to_all(
        self,
        epsilon2: np.ndarray,
        energy: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """从介电函数虚部 ε₂(ω) 重建全光学常数。

        ε₁(ω)−1 = (2/π) P∫ ω'·ε₂(ω')/(ω'²−ω²) dω'

        Parameters
        ----------
        epsilon2 : (N,) 或 (N,2) ndarray
            介电虚部，非负。
        energy : (N,) ndarray 或 None

        Returns
        -------
        dict
            energy, epsilon1, epsilon2, n, k, R, channel, method
        """
        energy_arr, eps2_arr = self._unpack(epsilon2, energy, "epsilon2", 0.0)

        # KK 变换得 ε₁
        eps1 = 1.0 + kk_transform(
            energy_arr, eps2_arr, kind="epsilon",
            method=self._method, extrapolate=self._extrapolate
        )

        # 反解 n, k
        modulus = np.sqrt(eps1 ** 2 + eps2_arr ** 2)
        n = np.sqrt((modulus + eps1) / 2.0)
        k = np.sqrt(np.maximum((modulus - eps1) / 2.0, 0.0))

        # 反射率
        n_tilde = n + 1j * k
        r_tilde = (n_tilde - 1.0) / (n_tilde + 1.0)
        R = np.abs(r_tilde) ** 2

        return {
            "energy": energy_arr,
            "epsilon1": eps1,
            "epsilon2": eps2_arr,
            "n": n,
            "k": k,
            "R": R,
            "channel": "ε₂→ε₁",
            "method": self._method,
        }

    # =====================================================================
    # 通道 4：相位 → 反射振幅
    # =====================================================================

    def phase_to_reflectance(
        self,
        theta: np.ndarray,
        energy: Optional[np.ndarray] = None,
        r_ref: Optional[float] = None,
        energy_ref: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """从反射相位 θ(ω) 重建反射率。

        利用 KK 反演：
            ln|r̃(ω)| = (2/π) P∫ ω'·θ(ω')/(ω'²−ω²) dω' + const

        常数由参考频率点的已知 |r̃| 确定。

        Parameters
        ----------
        theta : (N,) 或 (N,2) ndarray
            反射相位（rad）。
        energy : (N,) ndarray 或 None
        r_ref : float 或 None
            参考点的反射振幅模 |r̃|。
        energy_ref : float 或 None
            参考点的能量。

        Returns
        -------
        dict
            energy, theta, ln_r_mod, R, channel, method
        """
        energy_arr, theta_arr = self._unpack(theta, energy, "theta")

        # KK 变换
        ln_r_transform = kk_transform(
            energy_arr, theta_arr, kind="epsilon",
            method=self._method, extrapolate=self._extrapolate
        )

        # 确定常数
        const = 0.0
        if r_ref is not None and energy_ref is not None:
            ln_r_ref = np.log(r_ref)
            idx_ref = np.argmin(np.abs(energy_arr - energy_ref))
            const = ln_r_ref - ln_r_transform[idx_ref]
        elif r_ref is not None:
            # 默认使用第一个频率点
            const = np.log(r_ref) - ln_r_transform[0]

        ln_r_mod = ln_r_transform + const
        r_mod = np.exp(ln_r_mod)
        R = np.clip(r_mod ** 2, 0.0, 1.0)

        return {
            "energy": energy_arr,
            "theta": theta_arr,
            "ln_r_mod": ln_r_mod,
            "R": R,
            "channel": "θ→|r̃|",
            "method": self._method,
        }

    # =====================================================================
    # 通用 KK 变换
    # =====================================================================

    def kk_transform(
        self,
        f: np.ndarray,
        energy: Optional[np.ndarray] = None,
        kind: str = "epsilon",
    ) -> np.ndarray:
        """通用 KK 变换接口。

        Parameters
        ----------
        f : (N,) 或 (N,2) ndarray  输入函数
        energy : (N,) ndarray 或 None
        kind : str   "epsilon" | "logr"

        Returns
        -------
        result : (N,) ndarray  变换结果
        """
        energy_arr, f_arr = self._unpack(f, energy, "f")

        return kk_transform(
            energy_arr, f_arr, kind=kind,
            method=self._method, extrapolate=self._extrapolate
        )

    # =====================================================================
    # 自洽性检验
    # =====================================================================

    def self_consistency_check(
        self, result_dict: Dict[str, np.ndarray], rtol: float = 0.02
    ) -> Dict:
        """检验结果的自洽性。

        对结果中的 ε₂ 再次做 KK 变换得到 ε₁'，与原始 ε₁ 比较。

        Parameters
        ----------
        result_dict : dict
            由 reflectance_to_all / extinction_to_all / epsilon2_to_all 返回。
        rtol : float
            相对容差（默认 0.02 = 2%）。

        Returns
        -------
        dict
            epsilon2_original, epsilon1_original, epsilon1_recovered,
            rms_error, max_error, pass
        """
        energy = result_dict["energy"]
        eps1_orig = result_dict["epsilon1"]
        eps2_orig = result_dict["epsilon2"]

        eps1_rec = 1.0 + kk_transform(
            energy, eps2_orig, kind="epsilon",
            method=self._method, extrapolate=self._extrapolate
        )

        # 相对误差
        denom = np.maximum(np.abs(eps1_orig), 1e-30)
        rel_err = np.abs(eps1_rec - eps1_orig) / denom

        rms = np.sqrt(np.mean(rel_err ** 2))
        mx = np.max(rel_err)

        return {
            "epsilon2_original": eps2_orig,
            "epsilon1_original": eps1_orig,
            "epsilon1_recovered": eps1_rec,
            "rms_error": rms,
            "max_error": mx,
            "pass": bool(rms < rtol),
        }

    # =====================================================================
    # 不确定度传递
    # =====================================================================

    def reflectance_uncertainty(
        self,
        R: np.ndarray,
        dR: Union[float, np.ndarray],
        energy: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """估计反射率测量不确定度 → 光学常数的误差传递。

        对 R ± dR 各做一次全通道计算，取差值。

        Parameters
        ----------
        R : (N,) 或 (N,2) ndarray
        dR : float 或 ndarray  测量不确定度
        energy : (N,) ndarray 或 None

        Returns
        -------
        dict
            n_err, k_err, epsilon1_err, epsilon2_err
        """
        energy_arr, R_arr = self._unpack(R, energy, "R", 0.0, 1.0)

        dR_arr = np.broadcast_to(np.asarray(dR, dtype=float), R_arr.shape)

        R_plus = np.clip(R_arr + dR_arr, 0.0, 1.0)
        R_minus = np.clip(R_arr - dR_arr, 0.0, 1.0)

        res_plus = self.reflectance_to_all(R_plus, energy_arr)
        res_minus = self.reflectance_to_all(R_minus, energy_arr)

        return {
            "n_err": np.abs(res_plus["n"] - res_minus["n"]) / 2.0,
            "k_err": np.abs(res_plus["k"] - res_minus["k"]) / 2.0,
            "epsilon1_err": np.abs(res_plus["epsilon1"] - res_minus["epsilon1"]) / 2.0,
            "epsilon2_err": np.abs(res_plus["epsilon2"] - res_minus["epsilon2"]) / 2.0,
        }

    # =====================================================================
    # 静态方法：数据预处理（委派给 preprocessing 模块）
    # =====================================================================

    @staticmethod
    def load_spectrum(
        filepath: str,
        column_energy: int = 0,
        column_signal: int = 1,
        delimiter: Optional[str] = None,
        skip_rows: int = 0,
        energy_unit: str = "eV",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """加载光谱文件。

        Parameters
        ----------
        filepath : str  文件路径
        column_energy : int  能量列索引
        column_signal : int  信号列索引
        delimiter : str 或 None  分隔符
        skip_rows : int  跳过行数
        energy_unit : str  单位: "eV" | "nm" | "um" | "cm-1" | "THz" | "Hz"

        Returns
        -------
        energy, signal : ndarray, ndarray
        """
        return load_spectrum(filepath, column_energy, column_signal,
                             delimiter, skip_rows, energy_unit)

    @staticmethod
    def resample(
        energy: np.ndarray,
        signal: np.ndarray,
        new_grid: Optional[np.ndarray] = None,
        n_points: int = 2000,
        method: str = "cubic",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """重采样到统一能量网格。

        Returns
        -------
        energy_new, signal_new : ndarray, ndarray
        """
        return resample(energy, signal, new_grid, n_points, method)

    @staticmethod
    def smooth(
        energy: np.ndarray,
        signal: np.ndarray,
        method: str = "savgol",
        window: int = 11,
        order: int = 3,
    ) -> np.ndarray:
        """平滑去噪。"""
        return smooth(energy, signal, method, window, order)
