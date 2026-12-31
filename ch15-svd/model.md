# 第15章 奇异值分解（SVD）

对应《统计学习方法》(第2版) 第15章。奇异值分解是矩阵因子分解方法：任意 $m\times n$ 实矩阵 $A$ 可分解为

$$A = U \Sigma V^T \tag{15.1}$$

其中 $U$（$m\times m$）与 $V$（$n\times n$）正交，$\Sigma$ 为对角元 $\sigma_1 \ge \dots \ge \sigma_p \ge 0$ 的矩形对角矩阵。

## 1. 性质（书15.1.3）

- $\sigma_i^2$ 是 $A^TA$ 与 $AA^T$ 的特征值；
- $A$ 的秩等于非零奇异值个数；
- $\|A\|_F^2 = \sum_i \sigma_i^2$，$\|A\|_2 = \sigma_1$。

## 2. 紧奇异值分解与截断奇异值分解（书15.2）

- 紧 SVD：$A = U_r \Sigma_r V_r^T$，只保留正奇异值（书式15.6）；
- 截断 SVD：只保留前 $k$ 个奇异值（书式15.8），是秩 $k$ 意义下的最优近似：
  $$\|A - A_k\|_F = \min_{\mathrm{rank}(B)\le k}\|A-B\|_F = \sqrt{\sigma_{k+1}^2+\dots+\sigma_p^2}$$

## 3. 计算（书15.4 思想）

本实现采用交替乘 $A$ 和 $A^T$ 的正交子空间迭代（QR 正交化），不显式构造 Gram 矩阵。先按最大元素绝对值进行尺度归一化。随后用 NumPy SVD 求投影矩阵 $B=AQ$ 的薄分解 $B=U\Sigma W^T$，令 $V=QW$。在较小搜索子空间内用 SVD 可保证左右向量的正交性（零奇异值子空间的基不唯一），并避免除以极小奇异值。截断近似的精度取决于搜索子空间与迭代收敛；满维时可直接分解投影矩阵。本代码是透明的 NumPy 子空间算法示例，不是完全自行实现底层 SVD 内核。

## 4. 代码接口

- `SVD(n_iter, tol)`（tol 为相邻搜索子空间投影残差阈值，0 表示不提前停止）：`fit(X, k=None, y=None)`（截断 SVD）、`reconstruct(k=None)`（低秩重构）；属性 `U_/S_/Vt_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)` 初始化子空间。

## 5. 数据集与实验

- **书例15.1**：$A=\begin{smallmatrix}1&1\\2&2\\0&0\end{smallmatrix}$，得 $\sigma_1=\sqrt{10}$，$V^T=\begin{smallmatrix}0.7071&0.7071\\0.7071&-0.7071\end{smallmatrix}$，$u_1=(1/\sqrt5)(1,2,0)^T$，奇异向量的符号及零空间的基可以不同；检验奇异值、正交性和重构残差。
- 图像压缩：scikit-image 官方 astronaut 图（缓存 `data/skimage/astronaut.png`，降采样 128×128 灰度）：若同精度存储 $U_k,\sigma_k,V_k^T$ 且不计元数据，则原矩阵与因子标量数之比为 $mn/[k(m+n+1)]$。128×128 时 k=5 约 12.75:1，k=120 约 0.531:1（存储量增至约 1.88 倍，**不是压缩**）。实际字节存储比与重构误差是不同指标；示例只比较标量数和相对 Frobenius 残差。

## 6. 图

- `fig/svd_compression_grid.png`：不同 k 的重构图像网格。
- `fig/svd_singular_values.png`：奇异值对数衰减 + 重构误差曲线。
- `fig/svd_recon_error.png`：重构误差随 k 变化。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第15章.
