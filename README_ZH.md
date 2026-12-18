# Optima Lab · 交互式优化算法实验室

**让每个人都能亲眼看见数学算法是如何工作的。**

[在线体验（Pages 发布后可用）](https://novopower.github.io/optima-theory/#lang=zh) · [English](README.md) · [离线构建](lab/README.md) · [Python 求解器](#python-求解器)

![五种算法从同一起点出发，在 Himmelblau 曲面上探索](lab/demo.gif)

**同一起点，三个谷底。** 在默认的第 32 步，观察梯度下降、重球法和 Nesterov 的位置。切到 2D 看轨迹，再回到起点，改变动量重试。Adam 和 AdaGrad 也共用这个学习率，适合观察参数的影响，不宜据此给算法排名。

**强凸函数上也会陷入循环吗？** 打开「失败实验 → 重球法 · 三周期」。从 3.3 静止出发，取 α = 1/9、β = 4/9，第 58–60 步约为 −1.80245、2.11592 和 0.64653。再单步前进三次，和[原仓库测试](tests/test_momentum.py)对照。

无需账号或 API 密钥。拖动旋转，滚轮或双指缩放。在线分享链接，离线发送 HTML 和实验代码。「数学原理」附有可运行的 NumPy 示例。欢迎[附实验代码反馈问题](https://github.com/novopower/optima-theory/issues)。

## Python 求解器

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Verification Tests](https://img.shields.io/badge/Verification%20Tests-26%2F26%20Passing-brightgreen.svg)](#验证与复现)
[![SymPy Certificates](https://img.shields.io/badge/SymPy%20Proofs-7%2F7%20Certified-blueviolet.svg)](src/optima_theory/symbolic_proofs.py)
[![Papers](https://img.shields.io/badge/Papers-3%20AMS%20PDFs-orange.svg)](papers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 一个自洽的开源数学研究仓库：包含 **3 篇完整的 AMS 风格数学论文（`.tex` 源码 + 编译好的 `.pdf`）**、**7 项 SymPy 机器校验的代数证明证书**、**可直接安装的 Python 求解器包 `optima_theory`**，以及 **6 张高分辨率实验验证图**。

---

## 三篇数学论文一览（`papers/`）

| 论文 | 核心主题与贡献 | 文件 |
| :--- | :--- | :--- |
| **论文 1** | Polyak 重球法的 Schur–Cohn 精确稳定域与极小极大谱半径、Nesterov 加速的全局 Lyapunov 收缩，以及非二次分段目标的精确有理 3-周期反例 | [`paper1_momentum_stability.pdf`](papers/paper1_momentum_stability.pdf) · [`tex`](papers/paper1_momentum_stability.tex) |
| **论文 2** | 无需曲率调参的 Polyak 步长、AdaGrad-Norm 望远镜紧界与尺度不变性，以及概率单纯形上熵镜像下降的维度对数加速 | [`paper2_adaptive_mirror_bounds.pdf`](papers/paper2_adaptive_mirror_bounds.pdf) · [`tex`](papers/paper2_adaptive_mirror_bounds.tex) |
| **论文 3** | Chebyshev 多项式与共轭梯度法（CG）的极小极大谱界、SVRG 方差缩减复杂度，以及 Jacobi 对角预处理的精确边界与 3×3 变差反例 | [`paper3_spectral_chebyshev_svrg.pdf`](papers/paper3_spectral_chebyshev_svrg.pdf) · [`tex`](papers/paper3_spectral_chebyshev_svrg.tex) |

*学术说明*：三篇论文均为系统性的数学综述、SymPy 形式化代数校验与可复现数值基准研究，完整引用了 Polyak、Nesterov、Lessard–Recht–Packard、Bansal–Gupta、Duchi–Hazan–Singer、Ward–Wu–Bottou、Nemirovski–Yudin、Hestenes–Stiefel、Johnson–Zhang、Forsythe–Straus 与 van der Sluis 等经典与现代工作；所有数值指标均严格由本仓库代码与 `figures/benchmark_summary.json` 自动生成。

---

## 核心实验结果摘要

1. **动量稳定性与极限环（图 1–2）**：
   - 在 $\kappa=100, d=50$ 强凸二次问题上运行 100 步，重球法达到 `1.21e-13`，NAG 达到 `2.56e-10`，自适应重启 NAG 达到 `2.13e-08`，经典 GD 为 `1.80e-02`。
   - 在 Lessard–Recht–Packard（$\mu=1, L=25$）分段二次反例上从 $x_0 = 3.3$ 静止出发，重球法被精确吸引子 3-周期 $\{792/1225, -2208/1225, 2592/1225\}$ 捕获（60 步误差仅 `1.82e-09`），而 NAG 的 Lyapunov 能量严格单调下降（最大单步收缩比 `0.4758 ≤ 0.8000`）。
2. **自适应步长与镜像几何（图 3–4）**：
   - 未知 $L$ 的 Polyak 步长在 $\kappa=50$ 二次函数上 120 步达到 $\|x-x^*\|^2 = 1.42 \times 10^{-11}$，优于精确调参的 $\alpha=1/L$ GD（`6.65e-04`）。
   - 目标函数缩放 $100\times$（$c \in \{0.1, 1.0, 10.0\}$）时，AdaGrad-Norm 保持完全一致的归一化残差 `9.70e-41`，而固定步长 GD 在 $c=10$ 时发散。
   - 在 $d=5000$ 概率单纯形上，熵镜像下降平均迭代误差为 `0.1399`，相比欧氏投影梯度下降（`0.8398`）降低 **`6.00×`**，验证了 $\sqrt{\ln d}$ 对 $\sqrt{d}$ 的维度优势。
3. **谱加速、SVRG 与 Jacobi 预处理边界（图 5–6）**：
   - $\kappa=400$ 时，Chebyshev 迭代 60 步相对 $A$-范数误差为 `3.52e-03`（严格低于理论极小极大上界 `4.93e-03`），CG 为 `9.19e-05`，GD 为 `0.1664`。
   - 有限和岭回归（$n=1200, d=30$，$\rho_{\mathrm{SVRG}} = 0.451$）上，SVRG 在 10 个 epoch 内降至机器精度 `0.0`，优于全批量 GD（`2.58e-12`）与 SGD（`2.44e-03`）。
   - 在病态尺度 $50\times 50$ SPD 系统上，Jacobi 预处理将条件数从 `1.12e+06` 降至 `3.997`（**`2.80e+05×`** 改善，CG 步数减半）；同时 SymPy 严格验证了我们的显式 $3\times 3$ 反例：Jacobi 缩放会令条件数从 $(9+\sqrt{33})/2 \approx 7.3723$ 恶化至 $8.0$。

---

## 验证与复现

```bash
git clone https://github.com/novopower/optima-theory.git
cd optima-theory
pip install -e ".[dev]"

# 运行全部 26 项测试（含符号验证）
PYTHONPATH=src python -m unittest discover -s tests -v

# 复现全部 6 张图表与 benchmark_summary.json
PYTHONPATH=src python experiments/run_all_benchmarks.py

# 从 benchmark_summary.json 重新编译 3 篇 PDF 论文
PYTHONPATH=src python papers/build_papers.py
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
