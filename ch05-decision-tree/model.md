# 第5章 决策树（ID3 / C4.5 / CART）

对应《统计学习方法》(第2版) 第5章。决策树是 if-then 规则的集合，可解释性强；学习包括特征选择、树的生成与剪枝三个步骤。

## 1. 特征选择

### 1.1 信息增益（ID3，书5.2.2）

熵（书式5.5）与条件熵（书式5.7）：

$$H(D) = -\sum_{k=1}^{K} \frac{|C_k|}{|D|} \log_2 \frac{|C_k|}{|D|} \tag{5.5}$$

$$H(D|A) = \sum_{i=1}^{n} \frac{|D_i|}{|D|} H(D_i) \tag{5.7}$$

信息增益（书式5.6）：$g(D,A) = H(D) - H(D|A)$。增益大的特征分类能力强，但有偏向取值较多特征的缺点。

### 1.2 信息增益比（C4.5，书5.2.3）

$$g_R(D,A) = \frac{g(D,A)}{H_A(D)}, \quad H_A(D) = -\sum_{i=1}^{n} \frac{|D_i|}{|D|} \log_2 \frac{|D_i|}{|D|} \tag{5.10}$$

C4.5 的启发式（书算法5.3）：从信息增益高于平均水平的特征中选择增益比最大者。

### 1.3 基尼指数（CART，书5.5.1）

$$\mathrm{Gini}(D) = 1 - \sum_{k=1}^{K} p_k^2 \tag{5.23}$$

$$\mathrm{Gini}(D,A) = \frac{|D_1|}{|D|}\mathrm{Gini}(D_1) + \frac{|D_2|}{|D|}\mathrm{Gini}(D_2) \tag{5.24}$$

CART 为二叉树：对连续特征取“$x^{(j)} \le s$”切分，对离散特征取“$x^{(j)}=v$”切分，选基尼指数最小的切分（书算法5.6）。

## 2. CART 回归树（书5.5.3）

平方误差最小（书式5.21）：

$$\min_{j,s}\left[ \min_{c_1}\sum_{x_i\in R_1}(y_i-c_1)^2 + \min_{c_2}\sum_{x_i\in R_2}(y_i-c_2)^2 \right] \tag{5.21}$$

最优输出即区域均值 $c_m = \mathrm{mean}(y_i \mid x_i \in R_m)$（书算法5.7）。

## 3. 剪枝（书5.2.3/5.5.4 简述）

树的剪枝通过极小化“损失函数 $C_\alpha(T) = C(T) + \alpha|T|$”（书式5.14，$|T|$ 为叶结点数）实现，权衡拟合与复杂度；本实现以 `max_depth`/`min_samples_split` 作为预剪枝控制。

## 4. 代码接口

- `ID3Tree(max_depth, min_samples_split, eps)` / `C45Tree(...)`：离散特征；`fit(X,y)`/`predict(X)`，`_info_gain` 可直接计算书式5.6。
- `CARTClassifier(max_depth, min_samples_split, categorical)`：`categorical` 指定每特征是否离散。
- `CARTRegressor(max_depth, min_samples_split)`：叶结点输出均值。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`。

## 5. 数据集与实验

- 书表5.1（贷款数据，内嵌）：信息增益 0.083/0.324/0.420/0.363，与书中完全一致；ID3、C4.5、CART 三棵树训练准确率均 1.000。注：书中打印的 A2（有工作）增益比 0.232 与其增益 0.324 不一致（$0.324/H_{A2}(D)=0.324/0.918=0.352$），本实现按公式得到 0.352，判定为书中笔误；根结点选择结果与书一致（有自己的房子）。
- Iris（前两特征）：CART 决策区域，测试准确率 0.600（两特征下 versicolor/virginica 高度重叠，符合轴平行划分预期）。
- 书例5.2 回归树：切分点 $s=6.5$，$c_1=6.24$，$c_2=8.91$，与书中结果完全一致。

## 6. 图

- `fig/tree_loan_id3.png` / `fig/tree_loan_c45.png` / `fig/tree_loan_cart.png`：三种树的树形图。
- `fig/tree_gain_compare.png`：信息增益与增益比对比。
- `fig/tree_iris_cart.png`：Iris CART 决策区域。
- `fig/tree_regression.png`：书例5.2 回归树拟合。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第5章.
