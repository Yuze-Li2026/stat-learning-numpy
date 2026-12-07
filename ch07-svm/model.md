# 第7章 支持向量机（SVM）

对应《统计学习方法》(第2版) 第7章。SVM 通过最大间隔分离超平面分类，利用核技巧处理非线性问题，用 SMO 算法求解对偶问题。

## 1. 线性可分 SVM（书7.1）

函数间隔（书式7.3）与几何间隔（书式7.8）：

$$\hat\gamma_i = y_i(w\cdot x_i + b), \qquad \gamma_i = \frac{\hat\gamma_i}{\|w\|}$$

最大化几何间隔（书式7.9-7.14）转化为凸二次规划：

$$\min_{w,b} \frac{1}{2}\|w\|^2 \quad \text{s.t.}\ y_i(w\cdot x_i + b) \ge 1 \tag{7.14}$$

## 2. 对偶问题（书7.3）

$$\min_\alpha \frac{1}{2}\sum_i\sum_j \alpha_i\alpha_j y_i y_j (x_i\cdot x_j) - \sum_i \alpha_i \tag{7.18}$$

$$\text{s.t.}\ \sum_i \alpha_i y_i = 0, \quad \alpha_i \ge 0$$

支持向量为 $\alpha_i > 0$ 的样本；$w = \sum \alpha_i y_i x_i$（书式7.25）。

## 3. 软间隔（书7.2）

引入松弛变量 $\xi_i$ 与惩罚参数 $C$（书式7.32-7.34）：允许部分样本不满足间隔约束，对偶问题约束变为 $0 \le \alpha_i \le C$（书式7.95）。

## 4. 核技巧（书7.3.2）

用核函数替换内积（书式7.55），高斯核（书式7.56）：

$$K(x,z) = \exp\left(-\frac{\|x-z\|^2}{2\sigma^2}\right) = \exp(-\gamma\|x-z\|^2)$$

## 5. SMO 算法（书7.4）

每次优化两个变量 $\alpha_i, \alpha_j$（书7.4.1）：解析解 $\alpha_j^{new} = \alpha_j + y_j(E_i-E_j)/\eta$（书式7.106，$\eta$ 见式7.107），按 $[L,H]$ 剪辑（书式7.108），$\alpha_i^{new}$ 由式7.109 得；阈值 $b$ 按式7.115/7.116 更新。外循环用 KKT 条件（式7.111-7.113）与 $|E_i-E_j|$ 最大启发式选点。

首选配对无法更新时，按误差差值继续尝试其他样本。若配对方向的曲率为零，则按对偶目标的斜率选择可行区间的端点。

## 6. 代码接口

`SVM(C=1.0, kernel="linear"|"rbf", gamma=1.0, tol=1e-3, max_passes=10, max_iter=1000)`

- `fit(X, y)`（y∈{+1,-1}）/`predict(X)`/`decision_function(X)`；
- 属性：`support_vectors_`、`alpha_`、`b_`、`w_`（线性核）。
- 连续 `max_passes` 轮无更新或扫描满 `max_iter` 轮时停止。预测分数恰好为零时返回 +1。

## 7. 数据集与实验

- 书例7.1：三点数据集，SMO 解出 $w=(0.5,0.5)$、$b=-2$、支持向量 $x_1=(3,3), x_3=(1,1)$，与书中完全一致。
- Iris（versicolor vs virginica，前两特征，70/30）：线性核与 RBF 核（γ=0.5）测试准确率均 0.767。

## 8. 图

- `fig/svm_book_example.png`：例7.1 最大间隔超平面与支持向量。
- `fig/svm_iris_linear.png` / `fig/svm_iris_rbf.png`：两种核的决策边界、间隔与支持向量。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第7章.
