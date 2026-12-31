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

本实现用**子空间迭代（幂法推广）+ Rayleigh-Ritz 精确化**求 $A^TA$ 前 $k$ 大特征对：随机子空间 $Q$ 反复乘 $A^TA$ 并 QR 正交化，收敛后在子空间内对角化得特征值 $\lambda_i = \sigma_i^2$；再取 $S=\sqrt{\lambda}$，$V$ 为右奇异向量，$U = AV S^{-1}$。

## 4. 代码接口

- `SVD(n_iter, tol)`：`fit(X, k=None, y=None)`（截断 SVD）、`reconstruct(k=None)`（低秩重构）；属性 `U_/S_/Vt_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)` 初始化子空间。

## 5. 数据集与实验

- **书例15.1**：$A=\begin{smallmatrix}1&1\\2&2\\0&0\end{smallmatrix}$，得 $\sigma_1=\sqrt{10}$，$V^T=\begin{smallmatrix}0.7071&0.7071\\0.7071&-0.7071\end{smallmatrix}$，$u_1=(1/\sqrt5)(1,2,0)^T$，与书中一致；与 `np.linalg.svd` 对照奇异值误差 $8.88\times10^{-16}$。
- 图像压缩：scikit-image 官方 astronaut 图（缓存 `data/skimage/astronaut.png`，降采样 128×128 灰度）：自实现 SVD 与 `np.linalg.svd` 奇异值最大误差 $1.48\times10^{-6}$；k=120 时压缩比约 50:1，重构误差仅 0.2%。

## 6. 图

- `fig/svd_compression_grid.png`：不同 k 的重构图像网格。
- `fig/svd_singular_values.png`：奇异值对数衰减 + 重构误差曲线。
- `fig/svd_recon_error.png`：重构误差随 k 变化。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第15章.
