# 第6章 逻辑斯谛回归与最大熵模型

对应《统计学习方法》(第2版) 第6章。二者都是对数线性模型：逻辑斯谛回归以条件概率 $P(Y|X)$ 建模并用极大似然估计；最大熵模型在给定特征期望约束下选择熵最大的分布，两者在特定特征下等价。

## 1. 二项逻辑斯谛回归（书6.1.2）

$$P(Y=1|x) = \frac{\exp(w \cdot x + b)}{1 + \exp(w \cdot x + b)} \tag{6.5}$$

对数几率（logit）是输入的线性函数（书式6.6）。参数估计用极大似然（书式6.7/6.8），梯度与海森矩阵（书6.1.3）：

$$\nabla L = \frac{1}{N} X^T (p - y), \qquad H = \frac{1}{N} X^T S X,\ S_{ii} = p_i(1-p_i)$$

- 梯度下降：$w \leftarrow w - \eta \nabla L$
- 牛顿法：$w \leftarrow w - H^{-1} \nabla L$（二次收敛，迭代次数远少于 GD）

## 2. 多项逻辑斯谛回归（书6.1.4）

softmax：$P(Y=k|x) = \exp(w_k \cdot x) / \sum_j \exp(w_j \cdot x)$，梯度下降求解。

## 3. 最大熵模型（书6.2）

最大熵原理：在满足约束 $\mathbb{E}_{P}[f_i] = \mathbb{E}_{\tilde P}[f_i]$ 的模型中选熵最大者（书定义6.1）。条件分布形式（书式6.22/6.23）：

$$P_w(y|x) = \frac{\exp\left(\sum_i w_i f_i(x,y)\right)}{Z_w(x)} \tag{6.22}$$

学习（书6.3）：梯度（书式6.32）$\partial L/\partial w_i = \mathbb{E}_{\tilde P}[f_i] - \mathbb{E}_P[f_i]$。

- **改进迭代尺度算法 IIS（书6.3.1 算法6.1）**：对每个特征求解
  $$\sum_{x,y}\tilde P(x)P_w(y|x) f_i(x,y)\exp(\delta_i f^{\#}(x,y)) = \mathbb{E}_{\tilde P}[f_i] \tag{6.34}$$
  再 $w_i \leftarrow w_i + \delta_i$（式6.35）。要求特征非负（0/1 指示特征），用二分法求根。
- **拟牛顿法 BFGS/L-BFGS（书6.3.2）**：用梯度 + 近似海森逆矩阵；本实现为自实现 L-BFGS（two-loop recursion + Armijo 回溯线搜索）。

## 4. 代码接口

- `LogisticRegression(solver="gd"|"newton", eta, max_iter, tol, multi=False)`：`fit(X,y)`/`predict(X)`/`predict_proba(X)`，`loglik_history_` 记录收敛。建议特征标准化。
- `MaxEnt(solver="bfgs"|"iis", tol, max_iter)`：`fit(X, y, features=None)`（features 为特征函数列表，默认模板 $f(x,y)=x_j I(y=c)$）/`predict(X)`/`predict_proba(X)`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 5. 数据集与实验

- Iris（versicolor vs virginica，前两特征标准化，70/30）：牛顿法与梯度下降均 0.700；**最大熵（L-BFGS）0.700 与逻辑斯谛回归一致**（验证 6.2 节二者等价性）。
- Iris 三分类 softmax：测试准确率 0.880。
- 书表5.1 贷款数据（0/1 指示特征 $I(x_j=v, y=c)$）：IIS 训练准确率 1.000，对数似然单调收敛。
- 书例6.2（约束 $P(A)+P(B)=3/10$ 的最大熵分布）：由 $2e^w/(2e^w+3)=0.3$ 得 $e^w=9/14$，$P(A)=P(B)=3/20=0.15$，$P(C)=P(D)=P(E)=7/30\approx0.2333$，与书中结果一致。

## 6. 图

- `fig/logreg_boundary.png`：牛顿法决策边界与概率等高线。
- `fig/logreg_convergence.png`：牛顿法 vs 梯度下降收敛对比。
- `fig/logreg_softmax_iris.png`：多项模型决策区域。
- `fig/maxent_iris.png`：最大熵与逻辑斯谛回归边界对比。
- `fig/maxent_iis.png`：IIS 对数似然收敛曲线。
- `fig/maxent_book.png`：书例6.2 最大熵分布。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第6章.
