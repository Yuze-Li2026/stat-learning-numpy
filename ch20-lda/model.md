# 第20章 潜在狄利克雷分配（LDA）

对应《统计学习方法》(第2版) 第20章。LDA 是文本集合的话题生成模型：每篇文档是话题的混合，每个话题是词的分布，先验均为 Dirichlet 分布。

## 1. 生成模型（书20.1）

$$\theta_d \sim \mathrm{Dir}(\alpha), \quad \varphi_k \sim \mathrm{Dir}(\beta), \quad z_{dn} \sim \mathrm{Mult}(\theta_d), \quad w_{dn} \sim \mathrm{Mult}(\varphi_{z_{dn}})$$

文档-词共现概率（书式20.10）：

$$P(w, z|\alpha,\beta) = P(w|z,\beta)P(z|\alpha)$$

## 2. collapsed Gibbs 采样（书20.3）

利用 Dirichlet-多项式的共轭性积分掉 $\theta, \varphi$，只对话题 $z$ 采样（书式20.24 思想）：

$$P(z_{dn}=k | z_{-dn}, w, \alpha, \beta) \propto \frac{n_{k,w_{dn}}+\beta}{n_k + V\beta}\cdot(n_{d,k}+\alpha)$$

采样收敛后用贝叶斯估计（书式20.25/20.26）：

$$\hat\theta_{dk} = \frac{n_{d,k}+\alpha}{\sum_k n_{d,k} + K\alpha}, \qquad \hat\varphi_{kw} = \frac{n_{k,w}+\beta}{\sum_w n_{k,w} + V\beta}$$

书中另介绍的变分 EM（书20.2）在文档中说明。

## 3. 代码接口

- `LDA(n_topics, alpha, beta, n_iter)`：`fit(corpus, y=None)`（corpus 为文档-词下标列表）/`transform()`（返回文档-主题分布 θ）；属性 `topic_word_`（φ）、`doc_topic_`（θ）、`perplexity_history_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)` 初始化主题分配。

## 4. 数据集与实验

- 与第 17 章共用确定性合成语料（54 篇 × 36 个词），不含任何真实邮件或其他文本；词表在本语料构造。
- LDA（K=3，α=0.5，β=0.1，90 轮 Gibbs）。训练困惑度用于观察采样过程，可能波动，不是独立测试集指标。主题编号可置换。固定种子示例输出训练困惑度约 35.4 → 21.4（首末值）。

## 5. 图

- `fig/lda_top_topics.png`：每主题 top-10 词。
- `fig/lda_doc_topics.png`：文档-主题分布单纯形散点（按合成主主题着色）。
- `fig/lda_perplexity.png`：训练困惑度随迭代变化。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第20章.
