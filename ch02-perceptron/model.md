# 第2章 感知机（Perceptron）

对应《统计学习方法》(第2版) 第2章。感知机是二类分类的线性模型，属于判别模型，是神经网络与支持向量机的基础。

## 1. 模型

输入空间 $\mathcal{X} \subseteq \mathbb{R}^n$，输出空间 $\mathcal{Y} = \{+1, -1\}$：

$$f(x) = \mathrm{sign}(w \cdot x + b) \tag{2.1}$$

$w$ 为权值向量，$b$ 为偏置；$\mathrm{sign}$ 为符号函数。超平面 $w \cdot x + b = 0$ 将空间分为正、负两类。

## 2. 学习策略：损失函数

假设数据集线性可分（书定义2.2）。损失函数取**负函数间隔的正部之和**（几何距离还需除以 $\|w\|$，且 $w\ne 0$）：

$$L(w, b) = -\sum_{i \in M} y_i\,(w \cdot x_i + b) \tag{2.4}$$

其中 $M=\{i:y_i(w\cdot x_i+b)\le 0\}$ 为非正函数间隔的样本下标集合（零间隔项的损失为零）。等价写法为 $L(w,b)=\sum_i\max(0,-y_i(w\cdot x_i+b))$。每个样本损失连续、凸；负间隔时梯度为 $-y_i(x_i,1)$，正间隔时梯度为零。在零间隔处通常不可导，可以选择次梯度 $-y_i(x_i,1)$。训练时按 $y_i(w\cdot x_i+b)\le 0$ 更新，包括边界上的点；预测时约定零分为正类。

## 3. 学习算法

### 3.1 原始形式（书算法2.1）

任取误分类点 $(x_i, y_i)$，采用上述次梯度更新：

$$w \leftarrow w + \eta\, y_i x_i \tag{2.6}$$
$$b \leftarrow b + \eta\, y_i \tag{2.7}$$

### 3.2 对偶形式（书算法2.2）

将 $w,b$ 表示为实例的线性组合：

$$w = \sum_{i=1}^{N} \alpha_i y_i x_i \tag{2.10}$$
$$b = \sum_{i=1}^{N} \alpha_i y_i \tag{2.11}$$

误分类条件用 Gram 矩阵（$G = [x_i \cdot x_j]_{N\times N}$，书式2.13）判断：

$$y_i\left(\sum_{j=1}^{N}\alpha_j y_j x_j \cdot x_i + b\right) \le 0 \tag{2.12}$$

更新：$\alpha_i \leftarrow \alpha_i + \eta$，$b \leftarrow b + \eta y_i$。对偶形式以样本内积计算，便于引入核技巧。

## 4. 收敛性：Novikoff 定理（书定理2.1）

将偏置并入增广向量 $\tilde{x}_i=(x_i,1)$ 和参数 $\theta=(w,b)$。设初始参数为零、固定正步长、$\|\tilde{x}_i\|\le R$，且存在单位增广参数 $u$ 使 $y_i u^T\tilde{x}_i\ge\gamma>0$ 对所有样本成立，则更新次数 $k$ 满足

$$k \le \left(\frac{R}{\gamma}\right)^2$$

这是累计更新次数的界，不意味着每轮更新次数单调递减。在线性不可分数据上不保证收敛，达到 max_iter 也不代表已找到分离超平面。解通常不唯一，依赖遍历顺序。

## 5. 代码接口

- `Perceptron(eta=1.0, max_iter=1000)`：原始形式。`fit(X, y, shuffle=True)`（`shuffle=False` 按自然顺序遍历，用于复现书中例2.1）、`predict(X)` 返回 $\{+1,-1\}$；`errors_` 记录每轮在线更新次数（非轮末误分类数），零分预测为 +1。
- `DualPerceptron(eta=1.0, max_iter=1000)`：对偶形式，接口相同。
- 随机性：`fit` 内部使用 `np.random.RandomState(42)` 打乱样本。

## 6. 数据集与实验

- 数据：UCI Iris（`data/iris/iris.data`，缓存于 `common.datasets.load_iris()`），取 setosa vs versicolor 前两个特征（线性可分）。
- 结果：原始/对偶形式训练准确率均 **1.000**；两形式学到的 $w$ 差异范数 `2.085e-12`（数值等价）。
- 书例2.1 复现：$x_1=(3,3), x_2=(4,3)\ (y=+1)$；$x_3=(1,1)\ (y=-1)$。以 $\eta=1$ 顺序遍历得 $w=(1,1),\ b=-3$，与书中结果一致。

## 7. 图

- `fig/perceptron_decision_boundary.png`：原始/对偶形式决策边界。
- `fig/perceptron_errors.png`：每轮在线更新次数。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第2章。

[Stanford CS229: Online Learning, perceptron mistake bound](https://cs229.stanford.edu/notes2020spring/cs229-notes6.pdf)。
