"""
kk_analyzer_web/app.py — 虚拟光谱实验室 Web 服务
"""
import base64
import io
import sys
import os
from typing import Dict

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS

# 将上级目录加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kk_analyzer import KKAnalyzer
from kk_analyzer.kk_numeric import kk_transform


def _tolist(x):
    """安全地将 ndarray 或其他类型转换为 list。"""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return x


app = Flask(__name__)
CORS(app)

# =========================================================================
# 模型生成器
# =========================================================================

def lorentz_oscillator(omega: np.ndarray, wp: float, w0: float, gamma: float):
    """Lorentz 振子模型 ε(ω) = 1 + ωₚ²/(ω₀² − ω² − iγω)"""
    denom = (w0 ** 2 - omega ** 2) ** 2 + (gamma * omega) ** 2
    eps1 = 1.0 + wp ** 2 * (w0 ** 2 - omega ** 2) / denom
    eps2 = wp ** 2 * gamma * omega / denom
    mod = np.sqrt(eps1 ** 2 + eps2 ** 2)
    n = np.sqrt((mod + eps1) / 2.0)
    k = np.sqrt(np.maximum((mod - eps1) / 2.0, 0.0))
    nt = n + 1j * k
    r = (nt - 1.0) / (nt + 1.0)
    return {
        "omega": omega.tolist(), "eps1": eps1.tolist(), "eps2": eps2.tolist(),
        "n": n.tolist(), "k": k.tolist(), "R": (np.abs(r) ** 2).tolist(),
        "theta": np.angle(r).tolist(),
        "label": f"Lorentz (ωₚ={wp}, ω₀={w0}, γ={gamma})",
    }


def drude_model(omega: np.ndarray, wp: float, gamma: float):
    """Drude 金属模型 ε(ω) = 1 − ωₚ²/(ω² + iγω)"""
    eps1 = 1.0 - wp ** 2 / (omega ** 2 + gamma ** 2)
    eps2 = wp ** 2 * gamma / (omega * (omega ** 2 + gamma ** 2))
    mod = np.sqrt(eps1 ** 2 + eps2 ** 2)
    n = np.sqrt((mod + eps1) / 2.0)
    k = np.sqrt(np.maximum((mod - eps1) / 2.0, 0.0))
    nt = n + 1j * k
    r = (nt - 1.0) / (nt + 1.0)
    return {
        "omega": omega.tolist(), "eps1": eps1.tolist(), "eps2": eps2.tolist(),
        "n": n.tolist(), "k": k.tolist(), "R": (np.abs(r) ** 2).tolist(),
        "theta": np.angle(r).tolist(),
        "label": f"Drude (ωₚ={wp}, γ={gamma})",
    }


def tauc_lorentz(omega, Eg, A, E0, C, eps_inf=1.0):
    """Tauc-Lorentz 模型（非晶半导体）"""
    eps2 = np.zeros_like(omega)
    mask = omega > Eg
    E = omega[mask]
    eps2[mask] = (A * E0 * C * (E - Eg) ** 2 /
                  ((E ** 2 - E0 ** 2) ** 2 + C ** 2 * E ** 2) / E)
    # KK 得到 eps1
    eps1 = eps_inf + kk_transform(omega, eps2, kind="epsilon")
    mod = np.sqrt(eps1 ** 2 + eps2 ** 2)
    n = np.sqrt((mod + eps1) / 2.0)
    k = np.sqrt(np.maximum((mod - eps1) / 2.0, 0.0))
    nt = n + 1j * k
    r = (nt - 1.0) / (nt + 1.0)
    return {
        "omega": omega.tolist(), "eps1": eps1.tolist(), "eps2": eps2.tolist(),
        "n": n.tolist(), "k": k.tolist(), "R": (np.abs(r) ** 2).tolist(),
        "theta": np.angle(r).tolist(),
        "label": f"Tauc-Lorentz (Eg={Eg}, E₀={E0})",
    }


# =========================================================================
# API: 生成测试数据
# =========================================================================

@app.route("/api/generate", methods=["POST"])
def api_generate():
    body = request.get_json() or {}
    model = body.get("model", "lorentz")
    wp = float(body.get("wp", 5.0))
    w0 = float(body.get("w0", 3.0))
    gamma = float(body.get("gamma", 0.5))
    n_pts = int(body.get("n_points", 2000))
    e_min = float(body.get("e_min", 0.1))
    e_max = float(body.get("e_max", 15.0))

    omega = np.linspace(e_min, e_max, n_pts)

    if model == "drude":
        result = drude_model(omega, wp, gamma)
    elif model == "tauc-lorentz":
        Eg = float(body.get("Eg", 1.5))
        A = float(body.get("A", 100))
        E0 = float(body.get("E0", 3.5))
        C = float(body.get("C", 2.0))
        result = tauc_lorentz(omega, Eg, A, E0, C)
    else:
        result = lorentz_oscillator(omega, wp, w0, gamma)

    return jsonify(result)


# =========================================================================
# API: 执行 KK 分析
# =========================================================================

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    body = request.get_json() or {}

    # 解析输入数据
    input_type = body.get("input_type", "generate")  # generate | upload
    channel = body.get("channel", "reflectance")  # reflectance | extinction | epsilon2

    if input_type == "generate":
        # 从生成的数据中取输入信号
        gen = body.get("generated", {})
        if not gen.get("omega"):
            return jsonify({"error": "请先生成测试数据"}), 400
        omega = np.array(gen["omega"])
        if channel == "reflectance":
            input_signal = np.array(gen["R"])
        elif channel == "extinction":
            input_signal = np.array(gen["k"])
        else:
            input_signal = np.array(gen["eps2"])
    else:
        # 用户上传的数据
        raw = body.get("data", {})
        omega = np.array(raw.get("energy", []))
        input_signal = np.array(raw.get("signal", []))
        if len(omega) < 10 or len(input_signal) < 10:
            return jsonify({"error": "数据点数不足"}), 400

    # KK 分析器参数
    method = body.get("method", "staggered")
    low_extrap = body.get("low_extrap", "zero")
    high_extrap = body.get("high_extrap", "power_law")
    high_power = float(body.get("high_power", 3.0))
    ext_factor = float(body.get("ext_factor", 10.0))

    extrapolate = {
        "low": low_extrap,
        "high": high_extrap,
        "high_power": high_power,
        "extend_factor": ext_factor,
    }

    analyzer = KKAnalyzer(method=method, extrapolate=extrapolate)

    try:
        if channel == "reflectance":
            # 确保 R 在 [0,1]
            input_signal = np.clip(input_signal, 0, 1)
            result = analyzer.reflectance_to_all(input_signal, omega)
        elif channel == "extinction":
            input_signal = np.maximum(input_signal, 0)
            result = analyzer.extinction_to_all(input_signal, omega)
        else:  # epsilon2
            input_signal = np.maximum(input_signal, 0)
            result = analyzer.epsilon2_to_all(input_signal, omega)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # 自洽性检验
    try:
        consistency = analyzer.self_consistency_check(result)
        consistency_pass = consistency["pass"]
        consistency_rms = consistency["rms_error"]
    except Exception:
        consistency_pass = False
        consistency_rms = -1

    output = {
        "energy": result["energy"].tolist(),
        "n": result["n"].tolist(),
        "k": result["k"].tolist(),
        "epsilon1": result["epsilon1"].tolist(),
        "epsilon2": result["epsilon2"].tolist(),
        "R": _tolist(result.get("R", [])),
        "theta": _tolist(result.get("theta", [])),
        "channel": str(result.get("channel", "")),
        "method": str(result.get("method", "")),
        "consistency": {"pass": bool(consistency_pass), "rms_error": float(consistency_rms)},
    }

    # 如果生成了数据，附上用于对比的精确值
    if input_type == "generate" and gen:
        output["exact_n"] = gen.get("n", [])
        output["exact_k"] = gen.get("k", [])
        output["exact_eps1"] = gen.get("eps1", [])
        output["exact_eps2"] = gen.get("eps2", [])

    return jsonify(output)


# =========================================================================
# API: 截断扫描（低频截断 → 误差响应，教学演示用）
# =========================================================================

def _generate_model(model: str, omega: np.ndarray, params: Dict) -> Dict:
    """按模型名生成解析光谱数据（复用上方模型函数）。"""
    if model == "drude":
        return drude_model(omega, float(params.get("wp", 9.2)),
                           float(params.get("gamma", 0.03)))
    elif model == "tauc-lorentz":
        return tauc_lorentz(
            omega,
            float(params.get("Eg", 1.5)),
            float(params.get("A", 100)),
            float(params.get("E0", 3.5)),
            float(params.get("C", 2.0)),
        )
    return lorentz_oscillator(omega, float(params.get("wp", 5.0)),
                              float(params.get("w0", 3.0)),
                              float(params.get("gamma", 0.5)))


@app.route("/api/sweep", methods=["POST"])
def api_sweep():
    """截断实验：对一组截断下界 e_min 分别生成解析数据 → KK 反演 → 与解析对照。

    请求体:
        model, params            模型名与参数（同 /api/generate）
        e_max: float             扫描时固定的能量上界
        n_points: int            每个截断点的网格点数（≤4000）
        channel: str             reflectance | extinction | epsilon2
        kk: dict                 method, low_extrap, high_extrap, high_power, ext_factor
        e_min_list: [float]      截断下界序列（≤24 个）

    返回:
        sweep: [{e_min, l2, rms_pw, max_abs}]
        rep:   {e_min, energy, exact, kk}   最大误差点的代表性曲线（画残差用）
    """
    body = request.get_json() or {}
    model = body.get("model", "lorentz")
    params = body.get("params", {}) or {}
    e_max = float(body.get("e_max", 15.0))
    n_points = min(int(body.get("n_points", 800)), 4000)
    channel = body.get("channel", "reflectance")
    kk = body.get("kk", {}) or {}
    e_min_list = [float(x) for x in body.get("e_min_list", [])][:24]

    if not e_min_list:
        return jsonify({"error": "e_min_list 为空"}), 400
    e_min_list = sorted(e for e in e_min_list if 0 < e < e_max)
    if not e_min_list:
        return jsonify({"error": "e_min_list 无有效值"}), 400

    method = kk.get("method", "staggered")
    extrapolate = {
        "low": kk.get("low_extrap", "zero"),
        "high": kk.get("high_extrap", "power_law"),
        "high_power": float(kk.get("high_power", 3.0)),
        "extend_factor": float(kk.get("ext_factor", 10.0)),
    }
    analyzer = KKAnalyzer(method=method, extrapolate=extrapolate)

    def _exact(gen):
        return {"reflectance": gen["n"], "extinction": gen["n"],
                "epsilon2": gen["eps1"]}[channel]

    def _signal(gen):
        return {"reflectance": gen["R"], "extinction": gen["k"],
                "epsilon2": gen["eps2"]}[channel]

    def _run(sig):
        sig = np.asarray(sig, dtype=float)
        if channel == "reflectance":
            return analyzer.reflectance_to_all(np.clip(sig, 0.0, 1.0), omega)
        return analyzer.extinction_to_all(np.maximum(sig, 0.0), omega) \
            if channel == "extinction" \
            else analyzer.epsilon2_to_all(np.maximum(sig, 0.0), omega)

    sweep, rep = [], None
    worst = -1.0
    skip_boundary = 5  # 剔除首点边界伪影(与项目报告口径一致)
    try:
        for e_min in e_min_list:
            omega = np.linspace(e_min, e_max, n_points)
            gen = _generate_model(model, omega, params)
            out = _run(_signal(gen))
            exact = np.asarray(_exact(gen), dtype=float)
            kk_val = out["n"] if channel in ("reflectance", "extinction") \
                else out["epsilon1"]
            mask = np.ones(len(omega), dtype=bool)
            mask[:skip_boundary] = False
            ex_m, kk_m = exact[mask], kk_val[mask]
            l2 = float(np.linalg.norm(kk_m - ex_m) / np.linalg.norm(ex_m))
            rel = np.abs(kk_m - ex_m) / np.maximum(np.abs(ex_m), 1e-30)
            sweep.append({
                "e_min": e_min,
                "l2": l2,
                "rms_pw": float(np.sqrt(np.mean(rel ** 2))),
                "max_abs": float(np.max(np.abs(kk_m - ex_m))),
            })
            if l2 > worst:
                worst = l2
                rep = {"e_min": e_min, "energy": omega[mask].tolist(),
                       "exact": ex_m.tolist(), "kk": kk_m.tolist()}
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "sweep": sweep,
        "rep": rep,
        "quantity": "n" if channel in ("reflectance", "extinction") else "eps1",
        "channel": channel,
        "model": model,
        "skip_boundary": skip_boundary,
    })


# =========================================================================
# 主页面
# =========================================================================

@app.route("/")
def index():
    return render_template("index.html")


# =========================================================================
# Drude 专属界面
# =========================================================================

@app.route("/drude")
def drude_page():
    return render_template("drude.html")


def _refracted_angle_real(n_tilde, theta_deg):
    """计算吸收介质中折射波等相位面的真实传播角度。

    对于复折射率 ñ = n + ik，Snell 定律给出复折射角：
        sin(θ_t) = sin(θ_i) / ñ

    等相位面传播方向由波矢实部决定：
        tan(θ_t_real) = sin(θ_i) / Re[√(ñ² − sin²(θ_i))]

    Parameters
    ----------
    n_tilde : complex ndarray  复折射率
    theta_deg : float          入射角（度）

    Returns
    -------
    theta_t_real : ndarray     真实折射角（度），形状同 n_tilde
    """
    theta_i = np.deg2rad(theta_deg)
    sin_i = np.sin(theta_i)

    if abs(theta_deg) < 0.001:
        return np.zeros_like(np.real(n_tilde))

    # s = ñ² − sin²(θ_i)  (complex)
    s = n_tilde ** 2 - sin_i ** 2

    # Re[√s] = √((|s| + Re(s)) / 2)
    abs_s = np.abs(s)
    re_s = np.real(s)
    re_sqrt_s = np.sqrt(np.maximum((abs_s + re_s) / 2.0, 0.0))

    # tan(θ_t_real) = sin(θ_i) / Re[√s]
    tan_t = np.where(re_sqrt_s > 1e-30, sin_i / re_sqrt_s, 0.0)
    theta_t_real = np.arctan(tan_t)

    return np.rad2deg(theta_t_real)


def _fresnel_reflectance(n_tilde, theta_deg, polarization="unpolarized"):
    """计算斜入射 Fresnel 反射率。

    Parameters
    ----------
    n_tilde : complex ndarray  复折射率 ñ = n + ik
    theta_deg : float          入射角（度），0=垂直入射
    polarization : str         "s" | "p" | "unpolarized"

    Returns
    -------
    R : ndarray  反射率
    """
    theta = np.deg2rad(theta_deg)
    cos_i = np.cos(theta)
    sin_i = np.sin(theta)

    # Snell: sin(θ_t) = sin(θ_i) / ñ (complex)
    # cos(θ_t) = sqrt(1 - sin²(θ_t))
    sin_t = sin_i / n_tilde
    cos_t = np.sqrt(1.0 - sin_t ** 2)

    if polarization == "s":
        # s-polarization (TE)
        r = (cos_i - n_tilde * cos_t) / (cos_i + n_tilde * cos_t)
    elif polarization == "p":
        # p-polarization (TM)
        r = (n_tilde * cos_i - cos_t) / (n_tilde * cos_i + cos_t)
    else:
        # unpolarized: average
        r_s = (cos_i - n_tilde * cos_t) / (cos_i + n_tilde * cos_t)
        r_p = (n_tilde * cos_i - cos_t) / (n_tilde * cos_i + cos_t)
        R = 0.5 * (np.abs(r_s) ** 2 + np.abs(r_p) ** 2)
        return np.clip(R, 0.0, 1.0)

    return np.clip(np.abs(r) ** 2, 0.0, 1.0)


# =========================================================================
# API: Drude 专属 — 快速频谱计算
# =========================================================================

@app.route("/api/drude/spectrum", methods=["POST"])
def api_drude_spectrum():
    """直接计算 Drude 金属全光谱（不经 KK，解析公式）。

    请求体:
        wp, gamma: float          Drude 参数
        e_min, e_max: float       能量范围 (eV)
        n_points: int             点数
        angle: float              入射角（度），0=垂直
        polarization: str         偏振态 "s"|"p"|"unpolarized"

    返回:
        omega, eps1, eps2, n, k, R, theta, absorption
    """
    body = request.get_json() or {}
    wp = float(body.get("wp", 9.2))
    gamma = float(body.get("gamma", 0.03))
    e_min = float(body.get("e_min", 0.1))
    e_max = float(body.get("e_max", 15.0))
    n_pts = int(body.get("n_points", 500))
    angle = float(body.get("angle", 0.0))
    polarization = body.get("polarization", "unpolarized")

    omega = np.linspace(e_min, e_max, n_pts)

    # Drude 介电函数
    eps1 = 1.0 - wp ** 2 / (omega ** 2 + gamma ** 2)
    eps2 = wp ** 2 * gamma / (omega * (omega ** 2 + gamma ** 2))

    # 复折射率 ñ = n + ik
    mod_dielectric = np.sqrt(eps1 ** 2 + eps2 ** 2)
    n_drude = np.sqrt((mod_dielectric + eps1) / 2.0)
    k_drude = np.sqrt(np.maximum((mod_dielectric - eps1) / 2.0, 0.0))
    n_tilde = n_drude + 1j * k_drude

    # 反射率（考虑入射角）
    if abs(angle) < 0.001:
        # 垂直入射
        r_normal = (n_tilde - 1.0) / (n_tilde + 1.0)
        R = np.abs(r_normal) ** 2
        theta_phase = np.angle(r_normal)
    else:
        R = _fresnel_reflectance(n_tilde, angle, polarization)
        # 相位粗略估计（使用垂直入射近似）
        r_normal = (n_tilde - 1.0) / (n_tilde + 1.0)
        theta_phase = np.angle(r_normal)

    absorption = 1.0 - R

    # 折射角（吸收介质中复 Snell 定律的真实传播方向）
    refracted_angle = _refracted_angle_real(n_tilde, angle)

    # 取 ω ≈ ωₚ 处的折射角（最有物理意义的频率点）
    idx_wp = np.argmin(np.abs(omega - wp))
    refracted_angle_at_wp = float(refracted_angle[idx_wp]) if abs(angle) > 0.001 else 0.0

    return jsonify({
        "omega": omega.tolist(),
        "eps1": eps1.tolist(),
        "eps2": eps2.tolist(),
        "n": n_drude.tolist(),
        "k": k_drude.tolist(),
        "R": R.tolist(),
        "theta": theta_phase.tolist(),
        "absorption": absorption.tolist(),
        "refracted_angle": refracted_angle.tolist(),
        "refracted_angle_at_wp": refracted_angle_at_wp,
        "label": f"Drude (ωₚ={wp}, γ={gamma})",
    })


# =========================================================================
# API: Drude + KK 对比（误差残差分析）
# =========================================================================

@app.route("/api/drude/kk-compare", methods=["POST"])
def api_drude_kk_compare():
    """用 Drude 解析模型生成反射率，再经 KK 分析反演，输出对比误差。

    请求体:
        wp, gamma, angle, ...   同 spectrum
        method, low_extrap, ...  KK 参数

    返回:
        energy, analytical_n, analytical_k, kk_n, kk_k, ...
    """
    body = request.get_json() or {}
    wp = float(body.get("wp", 9.2))
    gamma = float(body.get("gamma", 0.03))
    e_min = float(body.get("e_min", 0.1))
    e_max = float(body.get("e_max", 15.0))
    n_pts = int(body.get("n_points", 500))
    angle = float(body.get("angle", 0.0))
    polarization = body.get("polarization", "unpolarized")

    omega = np.linspace(e_min, e_max, n_pts)

    # --- Drude 解析值 ---
    eps1 = 1.0 - wp ** 2 / (omega ** 2 + gamma ** 2)
    eps2 = wp ** 2 * gamma / (omega * (omega ** 2 + gamma ** 2))
    mod_dielectric = np.sqrt(eps1 ** 2 + eps2 ** 2)
    n_analytic = np.sqrt((mod_dielectric + eps1) / 2.0)
    k_analytic = np.sqrt(np.maximum((mod_dielectric - eps1) / 2.0, 0.0))
    n_tilde_a = n_analytic + 1j * k_analytic

    if abs(angle) < 0.001:
        r_a = (n_tilde_a - 1.0) / (n_tilde_a + 1.0)
        R_analytic = np.abs(r_a) ** 2
    else:
        R_analytic = _fresnel_reflectance(n_tilde_a, angle, polarization)

    # --- KK 分析 ---
    method = body.get("method", "staggered")
    low_extrap = body.get("low_extrap", "zero")
    high_extrap = body.get("high_extrap", "power_law")
    high_power = float(body.get("high_power", 3.0))

    analyzer = KKAnalyzer(method=method, extrapolate={
        "low": low_extrap,
        "high": high_extrap,
        "high_power": high_power,
        "extend_factor": 10.0,
    })

    try:
        R_safe = np.clip(R_analytic, 0.0, 1.0)
        kk_result = analyzer.reflectance_to_all(R_safe, omega)
        kk_n = kk_result["n"]
        kk_k = kk_result["k"]
        kk_eps1 = kk_result["epsilon1"]
        kk_eps2 = kk_result["epsilon2"]
        kk_R = kk_result["R"]
        kk_ok = True
    except Exception as e:
        kk_n = np.zeros_like(omega)
        kk_k = np.zeros_like(omega)
        kk_eps1 = np.zeros_like(omega)
        kk_eps2 = np.zeros_like(omega)
        kk_R = np.zeros_like(omega)
        kk_ok = False

    return jsonify({
        "energy": omega.tolist(),
        # 解析值
        "n_analytic": n_analytic.tolist(),
        "k_analytic": k_analytic.tolist(),
        "eps1_analytic": eps1.tolist(),
        "eps2_analytic": eps2.tolist(),
        "R_analytic": R_analytic.tolist(),
        # KK 反演值
        "n_kk": kk_n.tolist(),
        "k_kk": kk_k.tolist(),
        "eps1_kk": kk_eps1.tolist(),
        "eps2_kk": kk_eps2.tolist(),
        "R_kk": kk_R.tolist(),
        "kk_ok": kk_ok,
    })


# =========================================================================
# 入口
# =========================================================================

if __name__ == "__main__":
    import webbrowser
    import threading
    # 自动打开浏览器
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5050")).start()
    print("=" * 50)
    print("  虚拟光谱实验室已启动")
    print("  本地访问: http://127.0.0.1:5050")
    print("  按 Ctrl+C 停止服务")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5050, debug=False)
