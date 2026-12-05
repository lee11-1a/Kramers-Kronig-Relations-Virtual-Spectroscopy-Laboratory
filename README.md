# 虚拟光谱实验室(KKAnalyzer)

**基于 Kramers–Kronig 关系的光学常数反演系统 —— Python 核心库 + 教学演示 Web 平台**

从只能覆盖有限谱段、且往往只测到一个分量的实验光谱出发,利用因果性要求的响应函数上半平面解析性(KK 色散关系),重建材料完整的复光学响应:n、k、ε₁、ε₂、R、θ。

![工作台](docs/screenshot-workbench.png)

![Drude 专题](docs/screenshot-drude.png)

## 功能特性

### 核心库(kk_analyzer)

- **四条反演通道**,任选一种易测量推全套光学常数:
  | 通道 | 输入 → 输出 |
  |---|---|
  | 反射率 | R(ω) → θ → ñ → n, k, ε₁, ε₂ |
  | 消光系数 | k(ω) → n, ε₁, ε₂, R |
  | 介电虚部 | ε₂(ω) → ε₁, n, k, R |
  | 反射相位 | θ(ω) → \|r̃\|, R |
- **三种 KK 数值积分方法**:交错网格(默认,向量化)、梯形跳过(对照基线)、Maclaurin 奇点减除
- **自动外推**:低频 zero / const / Drude(1/ω),高频幂律(自动拟合尾部指数)
- **ln|r̃|→θ 专用算法**:对数网格 + 解析高频尾,覆盖近六个数量级频段
- **误差评估**:自洽性检验、往返闭合检验(R→n,k→Fresnel→R′ 达机器精度)、±ΔR 扰动误差传递
- **预处理**:CSV/TXT 光谱加载(支持 eV/nm/µm/cm⁻¹ 单位换算)、重采样、Savitzky–Golay 平滑

### Web 平台(kk_analyzer_web)

- 明亮教学风界面,面向课堂演示;Okabe–Ito 色盲友好曲线色板
- **滑杆实时联动**:解析参考线即时重算,KK 曲线自动跟进(多级 CDN 回退,弱网可用)
- **对比模式**:不同数值方法/外推配置叠画 + 残差子图,外推伪影一目了然
- **截断实验**:扫描截断下界 E_min,实时呈现"低频谱重缺失 → 误差增长"的响应曲线
- **Drude 金属专题**:复 Snell 定律光路图随入射角实时联动、八种金属预设、R→KK 反演 vs 解析对比
- 原理讲解卡片(KaTeX 公式,CDN 全部失败时自动降级为纯 HTML 公式)
- 上传 CSV/TXT 实验数据直接分析

## 快速开始

```bash
# 依赖:Python 3.10+
pip install -r requirements.txt

# 运行 12 项单元测试
python kk_analyzer/test_kk.py

# 用 Ordal (1985) 八种金属参数做文献验证
python kk_analyzer/validate_drude.py

# 启动 Web 平台(默认 http://127.0.0.1:5050)
python kk_analyzer_web/app.py
```

Windows 用户可双击 `scripts/启动实验室.bat` 一键启动(脚本为 GBK 编码,适配中文版 cmd)。

### 代码示例

```python
import numpy as np
from kk_analyzer import KKAnalyzer

omega = np.linspace(0.1, 15.0, 2000)
R = ...  # 实验或模型反射率,形状 (N,)

analyzer = KKAnalyzer(
    method="maclaurin",                      # staggered | maclaurin | trapezoid_skip
    extrapolate={"low": "drude",             # 金属选 drude,绝缘体选 zero
                 "high": "power_law",
                 "extend_factor": 10.0},
)
result = analyzer.reflectance_to_all(R, omega)
# result 包含: n, k, epsilon1, epsilon2, theta, R
```

## 验证结果

以 Lorentz/Drude 解析模型与 Ordal (1985) 八种金属参数(Ag、Au、Cu、Al、Pb、W、Ni、Pt)验证,0.01–30 eV:

| 指标 | 结果 |
|---|---|
| 往返闭合 R → n,k → Fresnel → R′ | 相对 RMS ≈ 10⁻¹⁵(机器精度) |
| R → n(逐点相对 RMS,八种金属) | **0.37% – 2.12%** |
| ε₂ → ε₁(L²,剔除边界 5 点) | 0.08% – 15.3% |
| k → n(L²,剔除边界 5 点) | 0.35% – 4.65% |
| 单元测试 | 12 项全部通过 |

低阻尼金属(Cu,γ=0.0091 eV)的 ε₂→ε₁ 误差偏大源于**网格分辨率**而非公式错误:γ 小于均匀网格步长时等离子体边欠采样,建议加密网格或改用 R 通道。详见 `validation/` 下的诊断脚本与 `validation/figs/` 收敛曲线。

## 项目结构

```
kk-analyzer/
├── kk_analyzer/            # 核心库
│   ├── kk_analyzer.py      # KKAnalyzer 主类:四条通道 + 自洽检验 + 误差传递
│   ├── kk_numeric.py       # 三种 KK 数值积分 + 外推 + ln|r|→θ 专用算法
│   ├── preprocessing.py    # 光谱加载 / 重采样 / 平滑
│   ├── example.py          # 使用示例(matplotlib 出图)
│   ├── test_kk.py          # 12 项单元测试
│   └── validate_drude.py   # Ordal (1985) 八金属文献验证
├── kk_analyzer_web/        # Web 平台(Flask + Plotly + KaTeX)
│   ├── app.py              # 服务与 API(/api/generate /analyze /sweep /drude/*)
│   ├── static/             # 设计系统 CSS 与共享 JS(CDN 多级回退)
│   └── templates/          # 分析工作台 + Drude 专题页
├── validation/             # 验证/诊断脚本与生成图表
├── scripts/                # Windows 一键脚本(GBK 编码)
└── docs/                   # 界面截图
```

## 已知局限(诚实清单)

- **首点边界伪影**:数据下边界处交错网格与外推衔接不光滑,最低能点误差可被放大;评估指标建议剔除前几个点
- **Maclaurin 有限域偏差**:奇点减除恒等式严格成立于 [0,∞),有限域截断未补偿第二项,窄外推下出现 ~3% 平台;外推 ≥100×ω_max 可消除
- **R 通道性能**:相位恢复需极宽频段,纯 Python O(N²),1200 点约 2.4 s;ε₂/k 通道为向量化实现(~0.1 s)
- **斜入射不支持**:R→KK 反演链路假设垂直入射,斜入射 Fresnel 数据不能直接反演(Web 端已做拦截提示)
- **高频渐近指数**:ln|r̃|→θ 的解析尾硬编码 1/ω² 衰减律,对未进入渐近区的实验数据可能引入系统偏差
- **自洽性检验的性质**:ε₂ 通道下为恒等校验(数值可重复性),不是独立物理检验

## 参考文献

- M. A. Ordal et al., *Optical properties of the metals Al, Co, Cu, Au, Fe, Pb, Ni, Pd, Pt, Ag, Ti, and W in the infrared and far infrared*, Appl. Opt. **24**, 4493 (1985)
- L. D. Landau, E. M. Lifshitz, *Electrodynamics of Continuous Media*
- W. H. Press et al., *Numerical Recipes*, 3rd ed., Cambridge University Press (2007)

## 许可

尚未指定,计划采用 MIT License(见 LICENSE 文件)。
