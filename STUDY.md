# 学习与验证

本库由 AI 辅助维护，面向自学而非官方教学材料，也不代表维护者已掌握全部算法。原始教材为李航《统计学习方法》第2版（清华大学出版社，2019）；只将自写推导与代码作为辅助材料。遇到冲突回查原书。

## 先修与顺序

1. 线性代数、微积分、概率：矩阵乘法、正交投影、梯度与条件概率。先修不足时回到 [线性代数知识库](https://github.com/Yuze-Li2026/linear-algebra-map)。
2. 监督学习：感知机、kNN、朴素贝叶斯、决策树；再学逻辑回归、SVM、Boosting。
3. 隐变量与序列：EM、HMM、CRF。先区分似然、后验和条件概率。
4. 无监督：聚类、SVD、PCA、LSA、PLSA；区分目标函数和训练评价。
5. 采样与图：MCMC、LDA、PageRank。检查平稳分布和收敛前提。

每章先读教材，闭卷写出模型、损失与算法，再手算三到五个样本，最后运行示例及回归测试；测试通过仅证明指定断言通过，不代表理论证明或个人学习完成。

## 第一轮自测（先作答，再核对）

- 感知机：为什么零间隔处不可导？为什么每轮更新次数不保证单调？在两条相同输入却标签相反的数据上是否可保证收敛？
- kNN：在查询点与多个训练点同距时如何规定平局？尝试与暴力距离排序比较。
- SVM：写出对偶变量盒约束、等式约束和 KKT 条件；再读已有回归用例。
- HMM：为什么一段足够长的序列概率乘积会下溢？解释 scaled forward 与对数似然。
- PCA/ SVD：对中心化矩阵解释右奇异向量与协方差矩阵特征向量的关系。

核对入口：第 2 章说明与 tests/test_regressions.py（感知机、kNN、SVM、HMM 等断言）；PCA 与 SVD 两章对照。对每个问题记录自己推导的失败点，而非只背结论。

## 可复现执行

    python -m pip install -r requirements.txt
    python -W error::RuntimeWarning -m unittest discover -s tests -v
    python run_demos.py --list
    python run_demos.py ch02-perceptron --output-dir ./study-output

训练集可视化不是独立测试集评估；随机种子、版本、数据切分均需在汇报实验时注明。依赖清单当前为最低版本约束，不是完整锁文件。
