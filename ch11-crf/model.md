# 第11章 条件随机场（CRF）

对应《统计学习方法》(第2版) 第11章。条件随机场是给定输入 $X$ 条件下输出 $Y$ 的条件概率分布模型，其输出变量构成马尔可夫随机场；线性链 CRF 是标注问题的主流判别模型（书11.2）。

## 1. 参数化形式（书11.2.2）

$$P(y|x) = \frac{1}{Z(x)}\exp\left(\sum_{i,k}\lambda_k t_k(y_{i-1},y_i,x,i) + \sum_{i,l}\mu_l s_l(y_i,x,i)\right) \tag{11.10}$$

$t_k$ 为转移特征（边），$s_l$ 为状态特征（结点）。简化形式（书式11.22）：

$$P_w(y|x) = \frac{\exp(w\cdot F(y,x))}{Z_w(x)}, \qquad Z_w(x) = \sum_y \exp(w\cdot F(y,x)) \tag{11.23}$$

## 2. 概率计算：前向-后向（书11.3）

引入 start/stop 状态后，$Z(x) = \alpha_n^\top \mathbf{1}$；前向向量（书式11.28/11.29）、后向向量（书式11.30/11.31），边缘概率（书式11.27）

$$P(Y_{i-1}=a, Y_i=b|x) = \alpha_{i-1}(a) M_i(a,b) \beta_i(b) / Z(x)$$

## 3. 学习（书11.4）

对数似然（书式11.32）$L(w) = \sum_{x,y}\tilde P(x,y)\log P_w(y|x)$，梯度（书式11.33/11.34）：

$$\frac{\partial L}{\partial w_k} = \sum_{x,y}\tilde P(x,y)\sum_i f_k(y_{i-1},y_i,x,i) - \sum_x \tilde P(x)\sum_y P_w(y|x)\sum_i f_k(y_{i-1},y_i,x,i)$$

学习算法：改进迭代尺度 IIS（书算法11.1）或拟牛顿法 BFGS（书算法11.2）。本实现用**自实现 L-BFGS**（two-loop recursion + Armijo 回溯线搜索，含曲率退化与方向保护）。

## 4. 预测：维特比（书11.5，算法11.3）

$$\delta_{t}(b) = \max_a [\delta_{t-1}(a) + w\cdot F_t(a,b,x)] \tag{11.40}$$

回溯得最优标注序列（书式11.42）。

## 5. 代码接口

- `LinearChainCRF(tol, max_iter, memory)`：
  - `fit(X_list, y_list, features)`：features 为特征函数列表，签名 `f(prev, cur, x, i) -> float`（i 从 1 起，prev 可为 start=L）；
  - `predict(X_list)`：维特比标注；`log_prob(x, y)`/`logZ(x)`：概率计算；
  - 属性 `w_`、`loglik_history_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 6. 实验

- **书例11.1 复现**：2 标签 3 位置 CRF，5 个转移特征 + 4 个状态特征（权值 1, 0.5, 1, 1, 0.2, 1, 0.5, 0.8, 0.5）。势矩阵（对数势）：
  - $M_1(x)=\begin{smallmatrix}1.5&0\\-\infty&-\infty\end{smallmatrix}$，$M_2(x)=\begin{smallmatrix}1.8&1.0\\2.3&0\end{smallmatrix}$，$M_3(x)=\begin{smallmatrix}0.8&1.5\\1.8&0.7\end{smallmatrix}$
  - 前向-后向得 $Z(x)=355.05$，与矩阵乘积 $e^{4.1}+e^{4.8}+e^{4.3}+e^{3.2}+e^{3.1}+e^{3.8}+e^{1.8}+e^{0.7}$ 完全一致；8 条路径的条件概率和为 1，最可能路径 $y=(1,1,2)$（P=0.3422）。
- 小型序列标注任务（8 条序列，转移+状态特征模板）：L-BFGS 训练对数似然 -62.4 → -41.7 单调上升，测试标注准确率 0.800。

## 7. 图

- `fig/crf_book_example.png`：例11.1 势矩阵热图与 8 条路径条件概率。
- `fig/crf_training.png`：CRF 学习对数似然收敛曲线。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第11章.
