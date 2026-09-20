# 第9章 EM 算法

对应《统计学习方法》(第2版) 第9章。EM 算法是含有隐变量的概率模型参数的极大似然估计方法，通过迭代执行 E 步（求期望）与 M 步（极大化）直至收敛。

## 1. EM 算法（书9.1，算法9.1）

对数似然的 Jensen 下界（书式9.4）：

$$L(\theta) \ge B(\theta, \theta^{(i)}) = \sum_z P(z|Y,\theta^{(i)})\log\frac{P(Y,z|\theta)}{P(z|Y,\theta^{(i)})}$$

- **E 步**：计算 Q 函数（书式9.5）$Q(\theta,\theta^{(i)}) = \mathbb{E}_z[\log P(Y,z|\theta) | Y, \theta^{(i)}]$
- **M 步**：$\theta^{(i+1)} = \arg\max_\theta Q(\theta,\theta^{(i)})$

EM 每次迭代不降低观测数据的对数似然（单调性），收敛到局部极大。

## 2. 三硬币模型（书例9.1）

观测 $y \in \{0,1\}$，隐变量 $z$（硬币 A 掷出的结果）：

- E 步：$\mu_i = P(z=1|y_i,\theta)$（书式9.5/9.6）
- M 步：$\pi = \frac{1}{n}\sum\mu_i$，$p = \frac{\sum \mu_i y_i}{\sum \mu_i}$，$q = \frac{\sum (1-\mu_i) y_i}{\sum (1-\mu_i)}$（书式9.7-9.9）

实验：观测序列 `1,1,0,1,0,0,1,0,1,1`，初值 $\pi=p=q=0.5$，一次迭代即收敛到 $\pi=0.5, p=0.6, q=0.6$，与书中一致。

## 3. 高斯混合模型 GMM（书9.2.2）

- E 步：响应度 $\gamma_{ik} = \frac{\alpha_k \phi(y_i|\theta_k)}{\sum_j \alpha_j \phi(y_i|\theta_j)}$（书式9.25/9.26）
- M 步：$\hat\alpha_k = N_k/N$，$\hat\mu_k = \frac{\sum \gamma_{ik} y_i}{N_k}$，$\hat\sigma_k^2 = \frac{\sum \gamma_{ik}(y_i-\hat\mu_k)^2}{N_k}$（书式9.27-9.29）

## 4. 代码接口

- `ThreeCoinEM(pi0, p0, q0, n_iter, tol)`：`fit(Y)`；属性 `pi_/p_/q_`、`history_`（迭代轨迹）。
- `GaussianMixture(n_components, n_iter, tol, reg)`：`fit(X, y=None)`/`predict(X)`（硬聚类）/`predict_proba(X)`；属性 `means_/covs_/weights_/loglik_history_`。初始化用 `RandomState(42)` 随机选样本为均值。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 5. 数据集与实验

- 书例9.1：三硬币模型，收敛值 $\pi=0.5, p=0.6, q=0.6$ ✓。
- Iris（前两特征，K=3 GMM）：对数似然单调上升收敛至 -1.481，簇与真实类别对齐纯度 0.693（两特征下类别重叠所致）。

## 6. 图

- `fig/em_three_coins.png`：π/p/q 迭代轨迹。
- `fig/em_gmm_iris.png`：GMM 聚类散点 + 高斯分量椭圆。
- `fig/em_loglik.png`：对数似然单调收敛。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第9章.
