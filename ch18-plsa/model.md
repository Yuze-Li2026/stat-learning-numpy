# 第18章 概率潜在语义分析（PLSA）

对应《统计学习方法》(第2版) 第18章。PLSA 是含隐变量（话题）的概率生成模型：每个文档按 $P(z|d)$ 选择话题，每个话题按 $P(w|z)$ 生成词。

## 1. 生成模型与共现模型（书18.1）

$$P(d,w) = P(d)P(w|d), \qquad P(w|d) = \sum_z P(w|z)P(z|d)$$

参数为话题-词分布 $P(w|z)$ 与文档-话题分布 $P(z|d)$。

## 2. EM 算法学习（书18.2）

对数似然 $L = \sum_d\sum_w n(d,w)\log\sum_z P(z|d)P(w|z)$。

- **E 步**：隐变量后验
  $$P(z|d,w) = \frac{P(z|d)P(w|z)}{\sum_{z'} P(z'|d)P(w|z')}$$
- **M 步**：用加权计数更新
  $$P(w|z) \propto \sum_d n(d,w)P(z|d,w), \qquad P(z|d) \propto \sum_w n(d,w)P(z|d,w)$$

EM 单调增大对数似然。

## 3. 代码接口

- `PLSA(n_topics, n_iter, tol)`：`fit(X, y=None)`（X 为文档-词频矩阵）/`transform(X=None)`（返回 $P(z|d)$）；属性 `topic_word_`（$P(w|z)$）、`doc_topic_`（$P(z|d)$）、`loglik_history_`。
- 随机种子：`fit` 内使用 `np.random.RandomState(42)` 初始化参数。

## 4. 实验：合成语料（4 主题 × 10 词 × 9 文档）

每篇文档由主主题（0.75）与相邻次主题（0.25）混合生成。EM 学习后：

- 对数似然 -6867.8 → -5127.6 单调收敛；
- 文档-话题分布准确恢复双主题结构：文档 0-2 → {主题0,1}（0.86/0.14），文档 3-5 → {主题1,2}（0.75/0.25），文档 6-8 → {主题2,3}（0.57/0.43），主题编号可置换；
- $P(w|z)$ 热图显示每个话题集中在其专属词簇上。

## 5. 图

- `fig/plsa_topic_words.png`：$P(w|z)$ 热图。
- `fig/plsa_doc_topics.png`：文档-话题分布堆叠条形图。
- `fig/plsa_loglik.png`：对数似然收敛曲线。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第18章.
