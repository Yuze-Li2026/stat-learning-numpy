# 第21章 PageRank 算法

对应《统计学习方法》(第2版) 第21章。PageRank 是网页排序的经典算法：把网络看作有向图上的随机游走，PageRank 即平稳分布。

## 1. 随机游走模型（书21.1）

从页面 $i$ 沿出边等概率转移到邻接页面，转移矩阵 $M$（书21.3）：

$$m_{ij} = \begin{cases} 1/l_i, & i \to j \\ 0, & \text{否则} \end{cases} \qquad (l_i \text{ 为 } i \text{ 的出度})$$

## 2. PageRank 定义（书21.2）

引入阻尼因子 $d$（以概率 $d$ 沿出边转移，以概率 $1-d$ 均匀随机跳转，书定义21.2）：

$$R = d M^T R + \frac{1-d}{n}\mathbf{1} \tag{21.23}$$

$R$ 满足平稳分布方程，且各分量之和为 1。通常取 $d=0.85$。

## 3. 幂法计算（书21.4，算法21.1）

任取初始向量 $R_0$（一般取均匀分布 $1/n$，书21.2 假设），迭代

$$R_{t+1} = d M^T R_t + \frac{1-d}{n}\mathbf{1}$$

直至收敛；幂法对大型稀疏转移矩阵尤其高效。

## 4. 代码接口

- `PageRank(damping=0.85, tol, max_iter)`：`fit(adjacency, y=None)`/`predict()`（返回 PageRank 向量）；属性 `ranks_`、`M_`（随机转移矩阵）、`residual_history_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)`（幂迭代本身确定性）。

## 5. 数据集与实验

- 4 结点有向图（书例21.1 同型：1→2, 1→3, 2→4, 3→2, 4→3，d=0.85）：$R_1 = (0.0375, 0.3562, 0.3562, 0.25)$，收敛 PageRank $(0.0375, 0.3264, 0.3211, 0.3149)$，和为 1。
- Zachary 空手道俱乐部网络（Newman network data 官方数据集，缓存 `data/karate/karate.zip`，34 节点 78 边）：**top-5 节点 = (34, 1, 33, 3, 2)**，与经典 PageRank 结果一致；幂迭代残差指数收敛。

## 6. 图

- `fig/pagerank_karate.png`：网络图（节点大小∝PageRank，top5 标注）。
- `fig/pagerank_ranking.png`：top-10 排名条形图。
- `fig/pagerank_convergence.png`：幂迭代残差收敛曲线。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第21章.
