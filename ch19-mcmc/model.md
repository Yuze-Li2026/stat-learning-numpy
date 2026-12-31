# 第19章 马尔可夫链蒙特卡罗法（MCMC）

对应《统计学习方法》(第2版) 第19章。MCMC 通过构造以目标分布为平稳分布的马尔可夫链，用链上的样本来近似计算期望。

## 1. 马尔可夫链与平稳分布（书19.1）

不可约、非周期、正常返的马尔可夫链存在唯一平稳分布 $\pi$（书定理19.1），且样本均值依概率收敛到期望（遍历定理，书定理19.2）：

$$\hat f_n = \frac{1}{n}\sum_{t=1}^{n} f(x_t) \to \mathbb{E}_\pi[f]$$

## 2. Metropolis-Hastings 算法（书19.2，算法19.1）

提议分布 $q(x, x')$，接受率（书式19.21）：

$$\alpha(x, x') = \min\left\{1, \frac{p(x')q(x',x)}{p(x)q(x,x')}\right\}$$

当提议核对称（如高斯随机游走 $q(x,x')=N(x,\sigma^2)$）时退化为 $\min\{1, p(x')/p(x)\}$。接受-拒绝的细致平衡条件保证 $p$ 为平稳分布。本代码只实现固定标准差的对称高斯随机游走，不支持任意非对称提议；后者必须保留完整的 Hastings 比。要求初始状态对数密度有限；对 NaN、正/负无穷或非有限的提议状态一律拒绝，避免非法状态被错误接受。零概率支撑外的对数密度为负无穷，也应拒绝。

## 3. 单分量 Gibbs 采样（书19.3，算法19.2）

逐维从满条件分布 $p(x_j | x_{-j})$ 采样。对二维相关高斯 $\Sigma=\begin{smallmatrix}1&\rho\\\rho&1\end{smallmatrix}$：

$$x_1|x_2 \sim N(\rho x_2, 1-\rho^2), \qquad x_2|x_1 \sim N(\rho x_1, 1-\rho^2)$$

## 4. 代码接口

- `MetropolisHastings(proposal_std)`：`fit(target_logpdf, init)`/`sample(n, burn_in, thin)`/`predict(...)`（=sample，贴近统一接口）；属性 `accept_rate_`。
- `GibbsSampler()`：`fit(cond_samplers, init)`/`sample(n, burn_in, thin)`/`predict(...)`。
- 随机种子：`sample` 内使用 `np.random.RandomState(42)`。
- 接口说明：MCMC 为采样任务而非分类/聚类，`predict` 语义为“产生 n 个样本”。

## 5. 实验

- 书例19.1（MH 采样一维标准正态，$\sigma=1$，burn-in 1000，样本 5000）：样本均值 -0.0084（理论 0）、方差 1.0300（理论 1），接受率 0.718。
- Gibbs 采样二维相关高斯（ρ=0.8）：样本协方差 $\begin{smallmatrix}0.950&0.751\\0.751&0.952\end{smallmatrix}$，与理论 $\begin{smallmatrix}1&0.8\\0.8&1\end{smallmatrix}$ 接近；散点落在理论等高线内。

## 6. 图

- `fig/mh_trace.png`：采样轨迹；`fig/mh_hist.png`：直方图 vs 理论密度；
- `fig/mh_autocorr.png`：自相关函数；`fig/gibbs_scatter.png`：Gibbs 散点与等高线。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第19章.


W. K. Hastings, [Monte Carlo sampling methods using Markov chains and their applications](https://doi.org/10.1093/biomet/57.1.97), Biometrika 57(1), 1970.
