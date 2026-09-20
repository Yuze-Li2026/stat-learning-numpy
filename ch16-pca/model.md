# 第16章 主成分分析（PCA）

对应《统计学习方法》(第2版) 第16章。PCA 是最常用的降维方法：把样本投影到方差最大的 $k$ 个正交方向上，在损失信息最少的前提下压缩维度。

## 1. 总体主成分（书16.1）

设 $x$ 的协方差矩阵为 $\Sigma$，其第 $k$ 个主成分是

$$y_k = a_k^T x \tag{16.1}$$

其中 $a_k$ 为 $\Sigma$ 的第 $k$ 大特征值对应的单位特征向量（书定理16.1）。主成分方差即对应特征值 $\mathrm{var}(y_k) = \lambda_k$，且各主成分互不相关。

## 2. 样本主成分（书16.2）

用样本协方差矩阵（书式16.25）$S = \frac{1}{n-1}\sum_i (x_i-\bar x)(x_i-\bar x)^T$ 替代 $\Sigma$，对其做特征分解，取前 $k$ 个最大特征值对应的特征向量组成投影矩阵 $A$（书算法16.2）。总体主成分的载荷满足方差最大化的等价性（书16.2 推导）。

## 3. 代码接口

- `PCA(n_components)`：`fit(X, y=None)`/`transform(X)`/`inverse_transform(Z)`/`fit_transform(X)`；属性 `components_`（主方向）、`explained_variance_`、`explained_variance_ratio_`、`mean_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`（特征分解本身确定性）。

## 4. 数据集与实验

- Iris（4 维标准化）：各主成分解释方差比例 [0.7277, 0.2303, 0.0368, 0.0052]，**前两主成分累计解释 95.8%** 方差（与经典结果一致）；二维投影散点中三类清晰可分；重构均方误差随维度增加单调下降。

## 5. 图

- `fig/pca_iris_2d.png`：前两主成分投影散点。
- `fig/pca_explained_variance.png`：方差解释率条形 + 累计曲线。
- `fig/pca_reconstruction.png`：重构误差随维度变化。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第16章.
