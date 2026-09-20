# 第4章 朴素贝叶斯法（Naive Bayes）

对应《统计学习方法》(第2版) 第4章 4.1-4.2（朴素贝叶斯部分）。朴素贝叶斯是基于贝叶斯定理与特征**条件独立假设**的分类方法，属于生成模型。

## 1. 基本方法

设输入 $x \in \mathcal{X}$，输出 $y \in \{c_1, \dots, c_K\}$。由贝叶斯定理：

$$P(Y=c_k \mid X=x) = \frac{P(Y=c_k)\,P(X=x \mid Y=c_k)}{P(X=x)} \tag{4.1}$$

在**条件独立性假设**（书式4.2）下：

$$P(X=x \mid Y=c_k) = \prod_{j=1}^{n} P(X^{(j)} = x^{(j)} \mid Y=c_k)$$

后验概率最大化（期望风险最小化）给出分类器（书式4.3/4.4）：

$$y = \arg\max_{c_k} P(Y=c_k) \prod_j P(X^{(j)} = x^{(j)} \mid Y=c_k) \tag{4.3}$$

## 2. 参数估计（极大似然）

先验概率与条件概率的极大似然估计（书式4.8）：

$$P(Y=c_k) = \frac{\sum_i I(y_i=c_k)}{N} \tag{4.8}$$

- 连续特征：$P(X^{(j)}=x \mid Y=c_k)$ 用每类每特征的高斯分布 $\mathcal{N}(\mu_{kj}, \sigma_{kj}^2)$ 近似；
- 离散特征：$P(X^{(j)}=v \mid Y=c_k)$ 用频率估计（出现 0 概率时用拉普拉斯平滑，见 ch04b）。

## 3. 代码接口

`NaiveBayes(likelihood="gaussian"|"multinomial", alpha=0.0)`

- `fit(X, y)`：估计先验与条件概率；`predict(X)`、`predict_proba(X)`（log-softmax 归一化）。
- `alpha=0` 为极大似然；`alpha>0` 为贝叶斯估计（与 ch04b 对应）。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 4. 数据集与实验

- Iris（`data/iris/iris.data`）前两特征，高斯朴素贝叶斯：100 训练 / 50 测试（seed 42），**测试准确率 0.780**。
- 《统计学习方法》例4.1（表4.1，15 样本 S/M/L 数据）：对 $x=(2,S)$，
  - $P(Y{=}{-}1)P(X|Y{=}{-}1) = 6/15 \cdot 2/6 \cdot 3/6 = 1/15 = 0.06667$
  - $P(Y{=}{+}1)P(X|Y{=}{+}1) = 9/15 \cdot 3/9 \cdot 1/9 = 1/45 = 0.02222$
  - 预测 $y = -1$，与书中结论一致。

## 5. 图

- `fig/nb_iris_confusion.png`：Iris 测试集混淆矩阵。
- `fig/nb_book_example.png`：例4.1 后验概率对比。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第4章.
