"""
example.py — KKAnalyzer 使用示例。

展示四个通道的用法和可视化。
"""
import matplotlib.pyplot as plt
import numpy as np

from kk_analyzer import KKAnalyzer

# =========================================================================
# 1. 生成测试数据：Lorentz 振子
# =========================================================================
print("=" * 60)
print("虚拟光谱实验室 — KKAnalyzer 使用示例")
print("=" * 60)

omega = np.linspace(0.5, 12.0, 2000)

# 模型参数
omega_p = 5.0   # 等离子体频率 (eV)
omega_0 = 3.0   # 共振频率 (eV)
gamma = 0.5     # 阻尼 (eV)

# 解析计算
denom = (omega_0 ** 2 - omega ** 2) ** 2 + (gamma * omega) ** 2
eps1_exact = 1.0 + omega_p ** 2 * (omega_0 ** 2 - omega ** 2) / denom
eps2_exact = omega_p ** 2 * gamma * omega / denom
modulus = np.sqrt(eps1_exact ** 2 + eps2_exact ** 2)
n_exact = np.sqrt((modulus + eps1_exact) / 2.0)
k_exact = np.sqrt(np.maximum((modulus - eps1_exact) / 2.0, 0.0))
R_exact = np.abs(((n_exact + 1j * k_exact) - 1.0) /
                  ((n_exact + 1j * k_exact) + 1.0)) ** 2

# =========================================================================
# 2. 初始化分析器
# =========================================================================
analyzer = KKAnalyzer(
    method="staggered",
    extrapolate={
        "low": "zero",           # 低频外推：绝缘体透明区
        "high": "power_law",     # 高频外推：幂律衰减
        "high_power": 3.0,
        "extend_factor": 5.0,
    },
)

# =========================================================================
# 3. 通道 1：反射率 → 全光学常数
# =========================================================================
print("\n--- 通道 1: R(ω) → n, k, ε₁, ε₂ ---")
result_R = analyzer.reflectance_to_all(R_exact, omega)
rms_n = np.sqrt(np.mean(((result_R["n"] - n_exact) / np.maximum(n_exact, 1e-10)) ** 2))
rms_k = np.sqrt(np.mean(((result_R["k"] - k_exact) / np.maximum(k_exact, 1e-10)) ** 2))
print(f"  R → n  RMS 误差: {rms_n:.4%}")
print(f"  R → k  RMS 误差: {rms_k:.4%}")

# =========================================================================
# 4. 通道 2：消光系数 → 全光学常数
# =========================================================================
print("\n--- 通道 2: k(ω) → n, ε₁, ε₂, R ---")
result_k = analyzer.extinction_to_all(k_exact, omega)
rms_n2 = np.sqrt(np.mean(((result_k["n"] - n_exact) / np.maximum(n_exact, 1e-10)) ** 2))
print(f"  k → n  RMS 误差: {rms_n2:.4%}")

# =========================================================================
# 5. 通道 3：介电虚部 → 全光学常数
# =========================================================================
print("\n--- 通道 3: ε₂(ω) → ε₁, n, k, R ---")
result_eps = analyzer.epsilon2_to_all(eps2_exact, omega)
rms_e1 = np.sqrt(np.mean(((result_eps["epsilon1"] - eps1_exact)
                           / np.maximum(np.abs(eps1_exact), 1e-10)) ** 2))
print(f"  ε₂ → ε₁ RMS 误差: {rms_e1:.4%}")

# =========================================================================
# 6. 自洽性检验
# =========================================================================
print("\n--- 自洽性检验 ---")
check = analyzer.self_consistency_check(result_eps)
print(f"  RMS 误差: {check['rms_error']:.4%}")
print(f"  检验结果: {'✅ PASS' if check['pass'] else '❌ FAIL'}")

# =========================================================================
# 7. 不确定度估计
# =========================================================================
print("\n--- 不确定度估计 (dR = 0.01) ---")
unc = analyzer.reflectance_uncertainty(R_exact, dR=0.01, energy=omega)
print(f"  n 平均不确定度:    {np.mean(unc['n_err']):.4e}")
print(f"  k 平均不确定度:    {np.mean(unc['k_err']):.4e}")
print(f"  ε₁ 平均不确定度:  {np.mean(unc['epsilon1_err']):.4e}")
print(f"  ε₂ 平均不确定度:  {np.mean(unc['epsilon2_err']):.4e}")

# =========================================================================
# 8. 可视化
# =========================================================================
print("\n--- 绘制结果 ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("KKAnalyzer — 虚拟光谱实验室", fontsize=14, fontweight="bold")

ax = axes[0, 0]
ax.plot(omega, result_R["R"], "b-", label="R (输入)")
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("反射率 R")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(omega, result_R["n"], "r-", label="n (KK)")
ax.plot(omega, n_exact, "k--", label="n (解析)", alpha=0.7)
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("折射率 n")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 2]
ax.plot(omega, result_R["k"], "g-", label="k (KK)")
ax.plot(omega, k_exact, "k--", label="k (解析)", alpha=0.7)
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("消光系数 k")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(omega, result_eps["epsilon1"], "m-", label="ε₁ (KK)")
ax.plot(omega, eps1_exact, "k--", label="ε₁ (解析)", alpha=0.7)
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("介电实部 ε₁")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(omega, result_eps["epsilon2"], "c-", label="ε₂ (输入)")
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("介电虚部 ε₂")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 2]
ax.plot(omega, result_R["theta"], "orange", label="θ(ω)")
ax.set_xlabel("能量 (eV)")
ax.set_ylabel("反射相位 (rad)")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("kk_analyzer_demo.png", dpi=150)
plt.show()

print("\n示例完成！结果已保存至 kk_analyzer_demo.png")
