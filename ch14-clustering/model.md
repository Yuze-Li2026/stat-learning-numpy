# 第14章 聚类方法

对应《统计学习方法》(第2版) 第14章。聚类是无监督学习：把样本划分到若干簇，使簇内相似度高、簇间相似度低。

## 1. 基本概念（书14.1）

- 相似度/距离：闵可夫斯基距离（书式14.1）、马氏距离（书式14.2）、余弦相似度等；
- 类或簇（书14.1.2 定义）；
- 类与类之间的距离（书14.1.3）：最短距离（单连接，书式14.3）、最长距离、中心距离、平均距离（书式14.4）。

## 2. 层次聚类 AGNES（书14.2，算法14.1）

自底向上：初始每个样本为一簇，每步合并**类平均距离最小**的两簇，直至一簇；可截断得到任意簇数。demo 以聚类树（dendrogram）展示合并过程。

## 3. k 均值聚类（书14.3，算法14.2）

最小化平方距离和（书式14.5/14.6）：交替执行“按最近质心分配簇”与“质心取簇内均值”。初始化用 k-means++（D² 加权采样）。DBSCAN 密度聚类作为扩展实现。

## 4. 代码接口

- `KMeans(n_clusters, n_iter, tol)`：`fit(X, y=None)`/`predict(X)`；属性 `cluster_centers_`、`labels_`、`inertia_history_`。
- `Agnes()`：`fit(X, y=None)`/`predict(X=None, n_clusters=2)`（截断标签）；属性 `merge_history_`（合并历史，供画树状图）。
- `Dbscan(eps, min_samples)`：`fit(X, y=None)`/`predict(X)`；噪声标为 -1。
- KMeans 使用 `np.random.RandomState(42)` 初始化。若某一簇没有分配到样本，则保留其上轮质心。

## 5. 数据集与实验

- Iris（前两特征）：KMeans（K=3）与真实类别对齐纯度 0.813；AGNES 3 簇截断纯度 0.740。
- 双半环数据（numpy 生成）：KMeans 无法分离两环，DBSCAN（eps=0.18）按密度正确分开——演示密度聚类的优势。

## 6. 图

- `fig/kmeans_iris.png`：KMeans 聚类与损失收敛。
- `fig/agnes_dendrogram.png`：AGNES 聚类树状图。
- `fig/kmeans_moons.png`：KMeans vs DBSCAN 对比。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第14章.
