# -*- coding: utf-8 -*-
"""第17章 潜在语义分析 demo：20 Newsgroups 子集（缓存 data/20news/）。"""
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from common.datasets import download_and_cache   # noqa: E402
from model import LSA                            # noqa: E402

TAR_URL = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
CLASSES = ["comp.graphics", "rec.autos", "sci.space"]
CN_NAMES = ["计算机图形", "汽车", "航天"]


def load_20news_subset(per_class=120):
    """下载（缓存 data/20news/）并从 tar 包抽取 3 类 train 文档。"""
    path = download_and_cache(TAR_URL, "20news/20news-bydate.tar.gz", timeout=300)
    picked = defaultdict(list)
    docs, labels = [], []
    with tarfile.open(str(path), "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if len(parts) < 3 or parts[0] != "20news-bydate-train":
                continue
            if parts[1] in CLASSES and len(picked[parts[1]]) < per_class:
                picked[parts[1]].append(m.name)
                docs.append(tf.extractfile(m).read().decode("latin1", "ignore"))
                labels.append(CLASSES.index(parts[1]))
    print("加载文档数:", len(docs))
    return docs, np.array(labels)


def main():
    os.makedirs("fig", exist_ok=True)
    docs, labels = load_20news_subset()

    # ---- LSA：3 个潜在语义主题 ----
    lsa = LSA(n_topics=3, weighting="tfidf").fit(docs)
    Z = lsa.transform()
    print("词表大小=%d，文档数=%d" % (len(lsa.vocab_), len(docs)))
    print("前 3 个奇异值:", np.round(lsa.S_, 1))

    # ---- 奇异值衰减 ----
    S_full = np.linalg.svd(lsa.X_, compute_uv=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(np.arange(1, len(S_full) + 1), S_full, "b-")
    ax.axvline(3, color="r", ls="--", label="截断 k=3")
    ax.set_xlabel("奇异值序号")
    ax.set_ylabel("奇异值（对数）")
    ax.legend()
    ax.set_title("词频矩阵奇异值衰减")
    fig.savefig("fig/lsa_singular_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 文档在潜在语义空间的散点 ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = ["#ff9999", "#99ff99", "#9999ff"]
    for c, cn in zip(range(3), CN_NAMES):
        ax.scatter(Z[labels == c, 0], Z[labels == c, 1], s=14,
                   c=colors[c], label=cn, alpha=0.8)
    ax.set_xlabel("潜在语义维 1")
    ax.set_ylabel("潜在语义维 2")
    ax.legend()
    ax.set_title("文档在 LSA 空间的前两维投影（按类别着色）")
    fig.savefig("fig/lsa_doc_embedding.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 查询检索 ----
    query_text = "car engine wheel drive motor vehicle"
    hits = lsa.query(query_text, topn=8)
    hit_labels = [labels[i] for i, _ in hits]
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["#%d(%s)" % (i, CN_NAMES[labels[i]]) for i, _ in hits]
    sims = [s for _, s in hits]
    ax.bar(range(len(hits)), sims, color=[colors[labels[i]] for i, _ in hits])
    ax.set_xticks(range(len(hits)))
    ax.set_xticklabels(names, rotation=30, fontsize=8)
    ax.set_ylabel("余弦相似度")
    ax.set_title("查询“%s”的 top-8 相似文档（按类别着色）" % query_text)
    fig.savefig("fig/lsa_query_similarity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("查询 top-8 文档的类别:", [CN_NAMES[c] for c in hit_labels])


if __name__ == "__main__":
    main()
