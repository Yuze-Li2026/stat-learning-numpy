# stat-learning-numpy —《统计学习方法》(第2版) 纯 NumPy 复现

用纯 NumPy 逐章复现李航《统计学习方法》（第 2 版，清华大学出版社）的核心算法。
每章目录包含：

- `model.py` —— 模型实现，仅使用 NumPy 与 Python 标准库（无 scipy/sklearn/torch/pandas）
- `demo.py` —— 可运行示例，matplotlib 绘图，图片输出到本章 `fig/`
- `model.md` —— 本章笔记：模型概述、公式推导、算法步骤、接口说明与实验结果
- `fig/` —— 演示生成的 PNG 图片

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

```bash
pip install -r requirements.txt
cd ch02-perceptron
python demo.py
```

生成的图片位于各章 `fig/` 目录；demo 末尾会打印关键指标（准确率、对数似然等）。

## 接口约定

- 监督模型：`fit(X, y)` / `predict(X)`，部分模型另提供 `predict_proba(X)`
- 无监督与序列模型：`fit(X, y=None)` / `predict(X)`（返回聚类标签 / 状态序列 / 排序结果等）
- 降维模型：`fit(X)` / `transform(X)`
- 随机种子：所有随机性一律使用 `np.random.RandomState(42)`，不使用全局随机状态

## 数据集

使用官方公开数据集，下载后缓存至 `data/`，缓存命中即跳过下载：

- UCI Iris（`data/iris/`）
- MNIST（`data/mnist/`，ossci 镜像）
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
