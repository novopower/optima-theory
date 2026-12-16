# GitHub 发布、仓库包装与 OpenAI 开源计划申请指南

这份指南帮你把 **`optima-theory`**（新建的 3 篇论文 + 求解器 + 符号验证仓库）以及你截图里已有的 **`pcm-enthalpy-analysis`** 一起打理到“一打开就专业、容易被搜索到、容易收获 Star、且符合开源计划审核要求”的状态。

---

## 一、先完善你截图里 `pcm-enthalpy-analysis` 的 GitHub 元信息

在你上传的截图右侧 **“关于（About）”** 一栏目前是空的（`未提供描述、网站或主题`）。**这会直接导致 GitHub 搜索几乎搜不到你的项目。**

打开 `https://github.com/novopower/pcm-enthalpy-analysis` → 点击右侧 **About 旁的小齿轮图标** → 直接复制填写：

- **Description（简介，350 字以内）**：
  ```text
  Mathematical analysis, AMS LaTeX paper, Lean 4 machine-checked proofs (22 theorems, 0 sorry), and reproducible 1D Python benchmarks for PCM enthalpy, secant AHC, Landau front-tracking, and non-equilibrium supercooling.
  ```
- **Topics（主题标签，逗号或回车分隔）**：
  ```text
  mathematics, pde, stefan-problem, phase-change-materials, lean4, formal-verification, numerical-analysis, scientific-computing, python, latex
  ```
- 顺便在仓库右侧 **Releases → Create a new release** 创建一个 `v1.0.0` 正式版本（把 `paper/pcm_enthalpy_analysis.pdf` 附在 Release Assets 里），访客和审核人员一眼就能看到这是一个完整发布的工程/学术成果。

---

## 二、把本仓库 `optima-theory` 一键推送到 GitHub

1. 在 GitHub（账号 `novopower`）新建一个 **Public（公开）** 空仓库，仓库名填：`optima-theory`（不要勾选自动生成 README/License，本地已经全部就绪）。
2. 在 PowerShell 中直接复制执行以下全部命令即可完成首次提交并推送：
   ```powershell
   cd C:\Users\demon\.gemini\antigravity\scratch\optima-theory
   git config user.name "novopower"
   git config user.email "你的GitHub绑定邮箱"
   git commit -m "Initial release: 3 optimization papers, SymPy proof certificates, solvers, and benchmarks"
   git remote add origin https://github.com/novopower/optima-theory.git
   git branch -M main
   git push -u origin main
   ```
3. 推送完成后，在 GitHub 仓库右侧 **About 小齿轮** 填写：
   - **Description**：
     ```text
     3 AMS-style mathematical papers (PDF+LaTeX), 7 SymPy machine-checked proof certificates, and reproducible Python solvers for Heavy Ball, Nesterov NAG, Polyak/AdaGrad-Norm, Mirror Descent, Chebyshev, CG, SVRG & Jacobi bounds.
     ```
   - **Topics**：
     ```text
     optimization, convex-optimization, mathematics, sympy, symbolic-verification, numerical-analysis, scientific-computing, nesterov, mirror-descent, python
     ```
4. 同样创建一个 **`v1.0.0` Release**，把 `papers/` 目录下的 3 篇 `.pdf` 作为 Release Assets 上传，方便读者免克隆直接下载阅读。
5. 推送后去仓库的 **Actions** 标签页，确认 `Optima-Theory Mathematical Verification CI` 自动跑出绿色对勾（23/23 测试 + 6 张图 + 3 篇 PDF 全部在云端复现通过）。

---

## 三、如何合规、有效地上涨 Star 与参与 OpenAI 开源计划

1. **不要刷虚假 Star 或互刷账号**：GitHub 和 OpenAI 的审核都会检查异常刷星行为，一旦被判定为人为刷赞，不仅账号风险高，也会直接失去申请资格。
2. **让真实用户愿意 Star 的 4 个有效做法**：
   - **把图和结论放进 README 第一屏**：现在 `README.md` 已经内置了绿色 CI 徽章、定理对比表和 6 张高清实验图，读者 10 秒内就能看懂项目价值。
   - **同时提供可安装 Python 包与 PDF**：既能 `pip install -e .` 直接调用求解器和 SymPy 证明，又能直接读 3 篇完整论文，兼顾“论文读者”和“代码用户”。
   - **绑定 Zenodo DOI（强烈推荐）**：登录 [zenodo.org](https://zenodo.org) 用 GitHub 授权绑定仓库后发一次 Release，会自动生成一个永久学术引用 DOI 徽章，数学/科研社区非常认这个。
   - **在相关技术社区分享**：去知乎、V2EX、Reddit (`r/math`, `r/MachineLearning`, `r/compsci`)、Hacker News Show HN 或专业优化交流群，写一篇清晰的导读（例如：“用 SymPy 自动验证动量法 3-周期极限环与 Nesterov Lyapunov 证明的 3 篇开源数学笔记与求解器”），真诚的科普与可复现代码最容易带来自然 Star。
3. **关于 OpenAI Codex for Open Source 等开源支持计划**：
   - 该计划并没有硬性的最低 Star 门槛，审核看重的是**你作为核心维护者、项目是否真实有用且持续维护**。
   - 建议保持至少几周的真实迭代（例如后续补充新章节、Benchmark 脚本、Issues/PR 文档、Release 说明），再去提交申请，并在申请表中说明你在维护 `pcm-enthalpy-analysis`（带 Lean 4 形式化证明）和 `optima-theory`（带 SymPy 证明和 Python 求解器）。
