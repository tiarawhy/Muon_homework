# 面向大语言模型训练的 Muon 类优化算法：收敛性分析与数值仿真

同济大学课程大作业配套仿真代码、实验日志与 LaTeX 论文工程。仓库将仿真代码（`code/`）与论文源码（`paper/`）独立分离，支持从存档日志一键重绘全部图表，也支持完整重跑所有矩阵与语言模型实验。

## 目录结构

```text
Muon_homework/
├── README.md                    # 项目说明与复现命令
├── requirements.txt             # Python 依赖（PyTorch / NumPy / Matplotlib）
├── reproduce.py                 # 从既有原始日志一键重绘全部论文矢量图与数据表
├── code/                        # 仿真代码、公开语料与原始实验日志（可直接作为公开代码仓库）
│   ├── optimizers.py            # 精确极因子、五步 Newton-Schulz、Muon/Moonlight/NorMuon/MuonClip 实现
│   ├── train_lm.py              # 2 层因果 Transformer（419,328 参数）与 Tiny Shakespeare 语料加载器
│   ├── run_matrix.py            # 不同条件数（kappa = 1, 10, 100）的矩阵回归对比
│   ├── noise_experiment.py      # 随机动量采样噪声与梯度漂移分解验证
│   ├── theory_experiments.py    # 二维轨迹、确定性/随机收敛界检验与固定动量深度对照
│   ├── controlled.py            # 零衰减下正交化步数 K 消融与 96 份真实动量重放诊断
│   ├── family.py                # 6 组变体独立调参、3 种子主对照、QK-Clip 压力测试与敏感性实验
│   ├── widths.py                # 匹配衰减下的 2x2 分层宽度步幅析因实验
│   ├── check_results.py         # 仅需 Python 标准库的日志与算例一键核验脚本
│   ├── paper_figures.py         # 矩阵曲线、主实验曲线与宏观表生成脚本
│   ├── controlled_figures.py    # 奇异谱响应、动量诊断与噪声汇总表生成脚本
│   ├── lm_analysis.py           # 等步/等时/目标损失预算、分层诊断与 QK-Clip 越界率绘图脚本
│   ├── data/tinyshakespeare.txt # Tiny Shakespeare 字符语料（来源与 SHA-256 见 DATA_SOURCE.txt）
│   └── results/                 # 原始 CSV / JSON 实验轨迹与配置日志
└── paper/                       # LaTeX 论文源码（XeLaTeX + BibTeX 编译）
    ├── main.tex                 # 中文学术论文主文件
    ├── refs.bib                 # 16 条已核验 BibTeX 参考文献
    ├── figures/                 # 自动生成的 7 组矢量 PDF 论文插图
    └── tables/                  # 自动生成的三线表与统计宏文件
```

## 快速复现

### 1. 仅核验存档日志与数值算例（仅需 Python 标准库）

```bash
python3 code/check_results.py
```

### 2. 从既有日志一键重绘论文全部图表与数据表

```bash
pip install -r requirements.txt
python3 reproduce.py
```

### 3. 从头重跑全部矩阵与语言模型仿真

> 注：重跑会覆盖 `code/results/` 中的原始日志（包括本机计时）。

```bash
python3 code/run_matrix.py
python3 code/noise_experiment.py
python3 code/theory_experiments.py
python3 code/controlled.py
python3 code/family.py
python3 code/family.py --stress
python3 code/family.py --sensitivity
python3 code/widths.py
python3 reproduce.py
```

### 4. 编译 LaTeX 论文

```bash
cd paper
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```
