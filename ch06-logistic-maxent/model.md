# 第6章 逻辑斯谛回归与最大熵模型

对应《统计学习方法》(第2版) 第6章。二者都是对数线性模型：逻辑斯谛回归以条件概率 $P(Y|X)$ 建模并用极大似然估计；最大熵模型在给定特征期望约束下选择熵最大的分布，两者在特定特征下等价。

## 1. 二项逻辑斯谛回归（书6.1.2）

$$P(Y=1|x) = \frac{\exp(w \cdot x + b)}{1 + \exp(w \cdot x + b)} \tag{6.5}$$

对数几率（logit）是输入的线性函数（书式6.6）。参数估计用极大似然，等价于最小化平均负对数似然 $L$（含偏置的增广设计矩阵 $X$），其梯度与海森矩阵（书6.1.3）：

$$\nabla L = \frac{1}{N} X^T (p - y), \qquad H = \frac{1}{N} X^T S X,\ S_{ii} = p_i(1-p_i)$$

- 梯度下降：$w \leftarrow w - \eta \nabla L$
- 牛顿法：$w \leftarrow w - H^{-1} \nabla L$（局部二次收敛需满足相应正则条件；无全局保证）

## 2. 多项逻辑斯谛回归（书6.1.4）

softmax：$P(Y=k|x) = \exp(w_k \cdot x) / \sum_j \exp(w_j \cdot x)$，梯度下降求解。

## 3. 最大熵模型（书6.2）

最大熵原理：在满足约束 $\mathbb{E}_{P}[f_i] = \mathbb{E}_{\tilde P}[f_i]$ 的模型中选熵最大者（书定义6.1）。条件分布形式（书式6.22/6.23）：

$$P_w(y|x) = \frac{\exp\left(\sum_i w_i f_i(x,y)\right)}{Z_w(x)} \tag{6.22}$$

学习（书6.3）：梯度（书式6.32）$\partial L/\partial w_i = \mathbb{E}_{\tilde P}[f_i] - \mathbb{E}_P[f_i]$。

- **改进迭代尺度算法 IIS（书6.3.1 算法6.1）**：对每个特征求解
  $$\sum_{x,y}\tilde P(x)P_w(y|x) f_i(x,y)\exp(\delta_i f^{\#}(x,y)) = \mathbb{E}_{\tilde P}[f_i] \tag{6.34}$$
  再 $w_i \leftarrow w_i + \delta_i$（式6.35）。要求非负特征。该实现按对数域计算期望，动态扩展二分区间，并以所有特征经验期望与模型期望的最大差值不超过 tol 作为停止准则。若特征处处为零，则可跳过；若经验期望为零但特征在某些候选类别上为正，有限参数一般不能使模型期望严格为零。这里将其降至 tol 量级并继续检查所有特征的约束，避免无意义地固定权重。max_iter 是上限，iis_converged_ 指示是否满足停止条件，不保证存在有限的精确最优参数。
- **拟牛顿法 BFGS/L-BFGS（书6.3.2）**：用负对数似然的曲率估计逆海森矩阵，通过双循环递推和 Armijo 回溯线搜索更新参数。

## 4. 代码接口

- `LogisticRegression(solver="gd"|"newton", eta, max_iter, tol, multi=False)`：`fit(X,y)`/`predict(X)`/`predict_proba(X)`，`loglik_history_` 记录收敛。建议特征标准化。
- `MaxEnt(solver="bfgs"|"iis", tol, max_iter)`：`fit(X, y, features=None)`（features 为特征函数列表，默认模板 $f(x,y)=x_j I(y=c)$）/`predict(X)`/`predict_proba(X)`。
- 两个求解器均从零参数确定性开始。

## 5. 数据集与实验

- Iris（versicolor vs virginica，前两特征标准化，70/30）：牛顿法与梯度下降均 0.700；**最大熵（L-BFGS）0.700 与逻辑斯谛回归一致**（验证 6.2 节二者等价性）。
- Iris 三分类 softmax：测试准确率 0.880。
- 书表5.1 贷款数据（0/1 指示特征 $I(x_j=v, y=c)$）：固定种子示例训练准确率 1.000，但 300 次迭代后没有满足期望误差阈值（iis_converged_ 为 False）。训练准确率不能代替优化收敛判据。
- 书例6.2（约束 $P(A)+P(B)=3/10$ 的最大熵分布）：由 $2e^w/(2e^w+3)=0.3$ 得 $e^w=9/14$，$P(A)=P(B)=3/20=0.15$，$P(C)=P(D)=P(E)=7/30\approx0.2333$，与书中结果一致。

## 6. 图

- `fig/logreg_boundary.png`：牛顿法决策边界与概率等高线。
- `fig/logreg_convergence.png`：牛顿法 vs 梯度下降收敛对比。
- `fig/logreg_softmax_iris.png`：多项模型决策区域。
- `fig/maxent_iris.png`：最大熵与逻辑斯谛回归边界对比。
- `fig/maxent_iis.png`：IIS 训练对数似然随迭代变化。
- `fig/maxent_book.png`：书例6.2 最大熵分布。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第6章.


A. Berger, S. Della Pietra, V. Della Pietra, [A Maximum Entropy Approach to Natural Language Processing](https://aclanthology.org/J96-1002/), Computational Linguistics 22(1), 1996.
