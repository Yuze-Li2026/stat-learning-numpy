# 第8章 提升方法：AdaBoost

对应《统计学习方法》(第2版) 第8章。提升方法将弱学习器组合成强学习器；AdaBoost 是前向分步加法模型在指数损失下的特例。

## 1. 前向分步加法模型（书8.1.2）

$$f(x) = \sum_{m=1}^{M} \beta_m b(x;\gamma_m) \tag{8.4}$$

每步极小化损失：$(\beta_m,\gamma_m) = \arg\min \sum_i L(y_i, f_{m-1}(x_i) + \beta b(x_i;\gamma))$（书式8.5）。当损失为指数损失 $L(y,f) = \exp(-y f(x))$ 时，前向分步算法等价于 AdaBoost（书定理8.2）。

## 2. AdaBoost（书算法8.1）

1. 初始化权值分布 $D_1 = (1/N,\dots,1/N)$；
2. 第 m 轮：在 $D_m$ 下学习弱分类器 $G_m$，加权误差率（书式8.1）
   $$e_m = \sum_{i} D_m(i) I(G_m(x_i)\neq y_i)$$
   系数（书式8.2）$\alpha_m = \frac{1}{2}\ln\frac{1-e_m}{e_m}$，更新分布（书式8.3-8.5）
   $$D_{m+1}(i) = \frac{D_m(i)\exp(-\alpha_m y_i G_m(x_i))}{Z_m}$$
3. 最终分类器（书式8.7）$f(x) = \sum_m \alpha_m G_m(x)$，$G(x) = \mathrm{sign}(f(x))$。

## 3. 训练误差界（书8.2.2）

$$\frac{1}{N}\sum_i I(G(x_i)\neq y_i) \le \exp\left(-2\sum_m \gamma_m^2\right), \quad \gamma_m = \frac{1}{2} - e_m \tag{8.11}$$

误差随轮数指数下降。

## 4. 代码接口

- `DecisionStump.fit(X, y, D)`：加权分布下搜索最优（特征, 阈值, 极性）；平局优先 +1 极性、较大阈值。
- `AdaBoost(n_estimators=50)`：`fit(X,y)`（y∈{+1,-1}）/`predict(X)`/`decision_function(X)`/`staged_predict(X)`；训练误差为 0 时提前停止；属性 `alphas_`、`estimators_`、`errs_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 5. 数据集与实验

- 书例8.1（表8.1，10 个一维样本）完整复现：三轮加权误差 $e=[0.3, 0.2143, 0.1818]$、系数 $\alpha=[0.4236, 0.6496, 0.7520]$ 与书中完全一致；**三轮后训练误差为 0**（书中结论一致）。注：前两轮阈值在等误差平局下与书互换（v=2.5 与 v=8.5 加权误差相同），不影响算法正确性。
- Iris（setosa vs versicolor，前两特征，70/30）：AdaBoost 5 轮训练误差归零，测试准确率 0.933。

## 6. 图

- `fig/adaboost_book_example.png`：例8.1 三轮弱分类器与最终组合分类器。
- `fig/adaboost_error_curve.png`：训练/测试误差随轮数下降。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第8章.
