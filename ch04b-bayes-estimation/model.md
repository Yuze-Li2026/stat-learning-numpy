# 第4章 朴素贝叶斯法的贝叶斯估计（Bayesian Estimation）

对应《统计学习方法》(第2版) 第4章 4.2.2 节。

## 1. 动机

极大似然估计（书式4.8）在训练集中出现频率为 0 的取值上会给出概率 0，使后验概率整体归零，严重影响分类。贝叶斯估计通过在频数上加平滑项解决该问题（书4.2.2 节，期望风险最小化推导）。

## 2. 公式

$$P_\lambda(X^{(j)}=v \mid Y=c_k) = \frac{\sum_i I(x_i^{(j)}=v, y_i=c_k) + \lambda}{\sum_i I(y_i=c_k) + S_j \lambda} \tag{4.10}$$

$$P_\lambda(Y=c_k) = \frac{\sum_i I(y_i=c_k) + \lambda}{N + K\lambda} \tag{4.11}$$

其中 $S_j$ 为特征 $X^{(j)}$ 的取值个数，$K$ 为类别数，$\lambda \ge 0$。$\lambda=0$ 退化为极大似然估计；$\lambda=1$ 即拉普拉斯平滑。

## 3. 代码接口

`BayesNaiveBayes(lam=1.0)`

- `fit(X, y)`：按式(4.10)(4.11) 估计；`predict(X)`、`predict_proba(X)`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 4. 实验：《统计学习方法》例4.2 复现

数据同表4.1（15 样本），对 $x=(2,S)$、$\lambda=1$：

- $P(Y{=}{+}1)P(X|Y{=}{+}1) = \frac{10}{17}\cdot\frac{4}{12}\cdot\frac{2}{12} = \frac{80}{2448} = 0.032680$
- $P(Y{=}{-}1)P(X|Y{=}{-}1) = \frac{7}{17}\cdot\frac{3}{9}\cdot\frac{4}{9} = \frac{84}{1377} = 0.061002$

预测仍为 $y=-1$，与书中结论一致（平滑只改变概率值，不改变本例的判别结果）。demo 同时打印 $\lambda=0$ 时的 $1/45$ 与 $1/15$ 对照。

## 5. 图

- `fig/bayes_estimation_lambda.png`：$\lambda=0, 0.5, 1, 2$ 下关键条件概率估计对比。
- `fig/bayes_estimation_book.png`：例4.2 中 $\lambda=0$ 与 $\lambda=1$ 的后验概率对比。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第4章 4.2.2 节.
