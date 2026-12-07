# 第10章 隐马尔可夫模型（HMM）

对应《统计学习方法》(第2版) 第10章。HMM 是描述含有隐状态序列与观测序列的生成模型：$\lambda = (A, B, \pi)$（书10.1），包含两个基本假设（齐次马尔可夫性、观测独立性），有三个基本问题：概率计算、学习、预测。

## 1. 概率计算：前向-后向算法（书10.3）

前向概率（书式10.15-10.17，算法10.1）：

$$\alpha_t(i) = P(o_1,\dots,o_t, i_t=q_i|\lambda), \qquad \alpha_{t+1}(i) = \left[\sum_j \alpha_t(j) a_{ji}\right] b_i(o_{t+1})$$

后向概率（书式10.20-10.22）：$\beta_t(i) = \sum_j a_{ij} b_j(o_{t+1}) \beta_{t+1}(j)$。

$P(O|\lambda) = \sum_i \alpha_T(i) = \sum_i \pi_i b_i(o_1) \beta_1(i)$。本实现采用缩放版（每步归一化 α/β）避免下溢。

## 2. 学习：Baum-Welch（书10.4）

EM 算法：E 步计算 $\gamma_t(i)$（书式10.29/10.30）与 $\xi_t(i,j)$（书式10.31），M 步更新（书式10.32-10.34）：

$$a_{ij} = \frac{\sum_t \xi_t(i,j)}{\sum_t \gamma_t(i)}, \quad b_j(k) = \frac{\sum_{t:o_t=k}\gamma_t(j)}{\sum_t \gamma_t(j)}, \quad \pi_i = \gamma_1(i)$$

支持多观测序列（书10.4.2）。

## 3. 预测：维特比算法（书10.5，算法10.2）

$$\delta_{t+1}(i) = \max_j [\delta_t(j) a_{ji}] b_i(o_{t+1}) \tag{10.43}$$

回溯得到最优路径 $i^*$（书式10.42）。

## 4. 代码接口

- `HMM(A, B, pi)`：`forward(O)`（缩放，返回 P、α̂、缩放因子 c）/`backward(O, c)`/`forward_raw`/`backward_raw`（未缩放，用于与书对照）/`viterbi(O)`/`fit(O_list, n_iter, tol)`（Baum-Welch）/`predict(O)`（Viterbi 路径）。
- `sample_from(A, B, pi, T, rng)`：按模型采样观测序列。
- 长序列的原始概率可能下溢，此时仍可用 `sum(log(c))` 得到对数似然，Viterbi 也仍能在对数域确定最优路径。

## 5. 实验：《统计学习方法》例10.2/10.3 精确复现

3 状态 2 观测模型：$A=\begin{smallmatrix}0.5&0.2&0.3\\0.3&0.5&0.2\\0.2&0.3&0.5\end{smallmatrix}$，$B=\begin{smallmatrix}0.5&0.5\\0.4&0.6\\0.7&0.3\end{smallmatrix}$，$\pi=(0.2,0.4,0.4)$，$O=(红,白,红)$：

- 前向：$\alpha_1=(0.1,0.16,0.28)$，$\alpha_2=(0.077,0.1104,0.0606)$，$\alpha_3=(0.04187,0.03551,0.05284)$，**P(O|λ)=0.13022** 与书完全一致。
- 后向：$\beta_2=(0.54,0.49,0.57)$，$\beta_1=(0.2451,0.2622,0.2277)$ 与书一致。
- 维特比：最优路径 $i^*=(3,3,3)$，$P^*=0.0147$ 与书一致。
- Baum-Welch：以书例10.1 盒球模型模拟 30 条序列学习，对数似然 -412.1 → -397.2 单调上升。

## 6. 图

- `fig/hmm_forward.png`：前向/后向概率。
- `fig/hmm_viterbi.png`：δ 值网格与最优路径。
- `fig/hmm_baumwelch.png`：Baum-Welch 对数似然收敛。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第10章.
