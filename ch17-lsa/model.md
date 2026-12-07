# 第17章 潜在语义分析（LSA）

对应《统计学习方法》(第2版) 第17章。LSA 是话题分析的基础方法：把文档表示为词项的向量（向量空间模型），对文档-词项矩阵做截断奇异值分解，在低维“潜在语义空间”中表示文档与词项，实现降维、去噪与语义检索。

## 1. 向量空间模型与词频统计

- 文档-词项矩阵 $X$：$x_{ij}$ 为词 $w_j$ 在文档 $d_i$ 中的出现次数；
- TF-IDF 加权：$\mathrm{TF\text{-}IDF}(w,d) = \mathrm{tf}(w,d)\cdot\mathrm{idf}(w)$，
  $$\mathrm{idf}(w) = \log\frac{N+1}{\mathrm{df}(w)+1} + 1$$
  抑制常见词、突出区分词。

## 2. 截断 SVD 与潜在语义空间（书17.1）

$$X \approx U_k \Sigma_k V_k^T$$

- 文档 $d_i$ 在潜在语义空间的表示为 $U_k\Sigma_k$ 的第 $i$ 行；
- 查询向量 $q$ 投影后与各文档做**余弦相似度**排序（书式17.x 检索）。
- 说明：SVD 算法的自实现见 ch15-svd，本章直接调用 `np.linalg.svd`（重点在 LSA 流程）。

## 3. 代码接口

- `LSA(n_topics, weighting="tf"|"tfidf")`：`fit(docs)`/`transform(docs=None)`（潜在语义表示）/`query(text, topn)`（余弦相似度检索）；属性 `X_`（词频矩阵）、`U_/S_/Vt_`、`vocab_`。
- `tokenize(text)`：简易英文分词（小写、正则取词、去停用词）。
- TF-IDF 的逆文档频率在 `fit` 时计算并保存为 `idf_`，训练外文档和查询统一复用这组权重。

## 4. 数据集与实验

- 20 Newsgroups 官方数据集（缓存 `data/20news/20news-bydate.tar.gz`，tar 流式抽取 comp.graphics / rec.autos / sci.space 三类 train 各 120 篇，共 360 篇）。
- 词表 11564 词；前 3 个奇异值 [759.5, 538.9, 412.5]；
- 文档前两潜在维投影按类别呈现聚类趋势；查询 “car engine wheel drive motor vehicle” 的 top-8 相似文档以航天/汽车/图形类为主（“engine/drive/motor” 与航天文档高频共现，符合 LSA 语义聚合特性）。

## 5. 图

- `fig/lsa_singular_values.png`：奇异值衰减。
- `fig/lsa_doc_embedding.png`：文档潜在语义空间散点（按类别着色）。
- `fig/lsa_query_similarity.png`：查询 top-8 相似文档条形图。

## 参考

李航. 统计学习方法（第2版）. 清华大学出版社, 2019. 第17章.
