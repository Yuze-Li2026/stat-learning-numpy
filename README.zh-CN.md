# stat-learning-numpy —《统计学习方法》(第2版) 纯 NumPy 复现

> [English](README.md) · **中文** · [在线算法图鉴与 59 图墙 (GitHub Pages)](https://yuze-li2026.github.io/stat-learning-numpy/)

[![Online Atlas](https://img.shields.io/badge/Online%20Atlas-59%20Plots%20%C2%B7%20KaTeX-0f766e.svg)](https://yuze-li2026.github.io/stat-learning-numpy/)
[![CI](https://github.com/Yuze-Li2026/stat-learning-numpy/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuze-Li2026/stat-learning-numpy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b3b6f.svg)](LICENSE)
[![Models: 19](https://img.shields.io/badge/Pure%20NumPy-19%20Chapters-9a3412.svg)](#目录结构)

用纯 NumPy 逐章复现李航《统计学习方法》（第 2 版，清华大学出版社）的核心算法，配套[零安装在线算法图鉴与实验图墙](https://yuze-li2026.github.io/stat-learning-numpy/)（可直接在浏览器中按范式筛选 19 章、阅读 KaTeX 推导、点击放大全部 59 张实测图表并浏览纯 NumPy 源码）。
每章目录包含：

- `model.py` —— 模型实现，仅使用 NumPy 与 Python 标准库（无 scipy/sklearn/torch/pandas）
- `demo.py` —— 可运行示例，matplotlib 绘图，图片输出到本章 `fig/`
- `model.md` —— 本章笔记：模型概述、公式推导、算法步骤、接口说明与实验结果
- `fig/` —— 演示生成的 PNG 图片

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stat-learning-map-dark.svg" />
  <img src="assets/stat-learning-map.svg" alt="Statistical Learning 19-Chapter Map" width="100%" />
</picture>

## 实测可视化样例

仓库自带 59 张纯 NumPy 运行实测图表（位于各章 `fig/` 目录），以下节选 4 例：

| RBF 核支持向量机（Ch. 07） | EM 高斯混合模型（Ch. 09） |
| :---: | :---: |
| ![RBF SVM](ch07-svm/fig/svm_iris_rbf.png) | ![EM GMM](ch09-em/fig/em_gmm_iris.png) |
| **SVD 奇异值图像压缩（Ch. 15）** | **空手道俱乐部 PageRank（Ch. 21）** |
| ![SVD Compression](ch15-svd/fig/svd_compression_grid.png) | ![PageRank](ch21-pagerank/fig/pagerank_karate.png) |

## 目录结构

```
├── README.md
├── requirements.txt
├── common/
│   └── datasets.py         # 数据集下载与缓存工具（urllib，缓存到 data/）
├── data/                   # 官方数据集缓存目录（命中缓存不重复下载）
├── ch02-perceptron/        # 第2章 感知机
├── ch03-knn/               # 第3章 k 近邻法
├── ch04a-naive-bayes/      # 第4章 朴素贝叶斯法（朴素贝叶斯）
├── ch04b-bayes-estimation/ # 第4章 朴素贝叶斯法（贝叶斯估计）
├── ch05-decision-tree/     # 第5章 决策树
├── ch06-logistic-maxent/   # 第6章 逻辑斯谛回归与最大熵模型
├── ch07-svm/               # 第7章 支持向量机
├── ch08-boosting/          # 第8章 提升方法
├── ch09-em/                # 第9章 EM算法
├── ch10-hmm/               # 第10章 隐马尔可夫模型
├── ch11-crf/               # 第11章 条件随机场
├── ch14-clustering/        # 第14章 聚类方法
├── ch15-svd/               # 第15章 奇异值分解
├── ch16-pca/               # 第16章 主成分分析
├── ch17-lsa/               # 第17章 潜在语义分析
├── ch18-plsa/              # 第18章 概率潜在语义分析
├── ch19-mcmc/              # 第19章 马尔可夫链蒙特卡罗法
├── ch20-lda/               # 第20章 潜在狄利克雷分配
└── ch21-pagerank/          # 第21章 PageRank算法
```

## 安装与运行

使用 Python 3.6 或更高版本。建议在虚拟环境中安装依赖。

```bash
python -m pip install -r requirements.txt
python run_demos.py --list
python run_demos.py ch02-perceptron ch03-knn
python run_demos.py --output-dir demo-output
```

省略章节名会运行全部示例。默认把图片写入各章 `fig/`；上例最后一条命令会把图片写入 `demo-output/<章节目录>/`。也可以直接运行 `python ch02-perceptron/demo.py`。每个示例会在终端打印关键指标，批量运行时如有失败会汇总章节名并返回非零退出码。

中文图表使用系统字体。若图中文字显示为方框，可安装 Noto Sans CJK SC 或微软雅黑后重跑。

## 回归测试

```bash
python -W error::RuntimeWarning -m unittest discover -s tests
```

## 接口约定

- 监督模型：`fit(X, y)` / `predict(X)`，部分模型另提供 `predict_proba(X)`
- 无监督与序列模型：`fit(X, y=None)` / `predict(X)`（返回聚类标签 / 状态序列 / 排序结果等）
- 降维模型：`fit(X)` / `transform(X)`
- 随机算法使用局部的 `np.random.RandomState(42)`，不使用全局随机状态

## 数据集

仓库自带全部示例所需的公开数据缓存，可以离线运行。缓存缺失时，示例会先下载再写入 `data/`：

- UCI Iris（`data/iris/`）
- 20 Newsgroups（`data/20news/`）
- scikit-image astronaut 图像（`data/skimage/`）
- Newman network data: Zachary karate club（`data/karate/`）

书中例题的小规模数据直接内嵌于 `demo.py` 并注明表号（如“《统计学习方法》表 5.1”）。

## 章节对照

| 目录 | 本书章节 | 核心内容 | 状态 |
| --- | --- | --- | --- |
| ch02-perceptron | 第2章 感知机 | 感知机原始/对偶形式 | ✅ 完成 |
| ch03-knn | 第3章 k近邻法 | kNN / KD 树 | ✅ 完成 |
| ch04a-naive-bayes | 第4章 4.1 | 朴素贝叶斯 | ✅ 完成 |
| ch04b-bayes-estimation | 第4章 4.2 | 贝叶斯估计（拉普拉斯平滑） | ✅ 完成 |
| ch05-decision-tree | 第5章 决策树 | ID3 / C4.5 / CART | ✅ 完成 |
| ch06-logistic-maxent | 第6章 | 逻辑斯谛回归 / 最大熵模型(IIS) | ✅ 完成 |
| ch07-svm | 第7章 支持向量机 | SVM（SMO、核技巧） | ✅ 完成 |
| ch08-boosting | 第8章 提升方法 | AdaBoost | ✅ 完成 |
| ch09-em | 第9章 EM算法 | 三硬币模型 / GMM | ✅ 完成 |
| ch10-hmm | 第10章 隐马尔可夫模型 | 前向后向 / Viterbi / Baum-Welch | ✅ 完成 |
| ch11-crf | 第11章 条件随机场 | 线性链 CRF | ✅ 完成 |
| ch14-clustering | 第14章 聚类方法 | KMeans / AGNES / DBSCAN | ✅ 完成 |
| ch15-svd | 第15章 奇异值分解 | 幂法 SVD / 图像压缩 | ✅ 完成 |
| ch16-pca | 第16章 主成分分析 | PCA | ✅ 完成 |
| ch17-lsa | 第17章 潜在语义分析 | LSA（截断 SVD） | ✅ 完成 |
| ch18-plsa | 第18章 概率潜在语义分析 | PLSA（EM） | ✅ 完成 |
| ch19-mcmc | 第19章 马尔可夫链蒙特卡罗法 | MH / Gibbs 采样 | ✅ 完成 |
| ch20-lda | 第20章 潜在狄利克雷分配 | LDA（collapsed Gibbs） | ✅ 完成 |
| ch21-pagerank | 第21章 PageRank算法 | PageRank 幂迭代 | ✅ 完成 |

## 参考

李航. 统计学习方法（第2版）. 北京：清华大学出版社, 2019.

## 关联开源 CS & AI 自学体系

以下开源项目共同构成从**数学基础 → 算法与数据结构 → 统计学习 → 现代机器学习与大模型核心**的完整自学路径：

| 学习阶段 | 开源仓库 | 核心内容与形态 |
| --- | --- | --- |
| 数学基础 | [discrete-mathematics](https://github.com/Yuze-Li2026/discrete-mathematics) | MIT 6.042J 离散数学 25 讲中文讲义、速查表、习题与 Python 校验脚本 |
| 数学基础 | [linear-algebra-map](https://github.com/Yuze-Li2026/linear-algebra-map) | MIT 18.06（Gilbert Strang）线性代数 30 篇 Obsidian 知识图谱与前置依赖有向图 |
| 算法与数据结构 | [algorithm-atlas](https://github.com/Yuze-Li2026/algorithm-atlas) | DivCon 交互式算法学习图谱（12 分支、135 知识点、间隔复习、Web / Android / Windows） |
| 统计学习 | [stat-learning-numpy](https://github.com/Yuze-Li2026/stat-learning-numpy) | 李航《统计学习方法》（第 2 版）19 章纯 NumPy 从零复现、推导笔记与测试套件 |
| 现代 ML 与 LLM | [machine-learning-dojo](https://github.com/Yuze-Li2026/machine-learning-dojo) | 15 个递进式纯 NumPy 实操单元（线性回归至 Micro-GPT）与 Pyodide 在线计算可视化 |
