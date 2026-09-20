# -*- coding: utf-8 -*-
"""第20章 LDA demo：20 Newsgroups 子集（缓存 data/20news/）上的 collapsed Gibbs。"""
import os
import re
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
from model import LDA                            # noqa: E402

TAR_URL = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
CLASSES = ["comp.graphics", "rec.autos", "sci.space"]
CN_NAMES = ["计算机图形", "汽车", "航天"]
STOP = set(("the a an and or of to in for on with is are was were be been it "
            "its this that these those as at by from i you he she we they but "
            "not have has had do does did").split())


def load_20news(per_class=60, vocab_size=500):
    path = download_and_cache(TAR_URL, "20news/20news-bydate.tar.gz", timeout=300)
    docs, labels = [], []
    picked = defaultdict(int)
    with tarfile.open(str(path), "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if len(parts) < 3 or parts[0] != "20news-bydate-train":
                continue
            if parts[1] in CLASSES and picked[parts[1]] < per_class:
                picked[parts[1]] += 1
                text = tf.extractfile(m).read().decode("latin1", "ignore")
                body = text.split("\n\n", 1)[1] if "\n\n" in text else text  # 去邮件头
                docs.append([w for w in re.findall(r"[a-z]+", body.lower())
                             if len(w) > 2 and w not in STOP])
                labels.append(CLASSES.index(parts[1]))
    freq = defaultdict(int)
    for d in docs:
        for w in d:
            freq[w] += 1
    vocab = [w for w, _ in sorted(freq.items(), key=lambda kv: -kv[1])
             ][:vocab_size]
    wid = {w: i for i, w in enumerate(vocab)}
    corpus, labs = [], []
    for d, c in zip(docs, labels):            # 过滤去头后为空的文档
        cd = [wid[w] for w in d if w in wid]
        if cd:
            corpus.append(cd)
            labs.append(c)
    return corpus, np.array(labs), vocab


def main():
    os.makedirs("fig", exist_ok=True)
    corpus, labels, vocab = load_20news()
    print("文档数=%d，词表=%d" % (len(corpus), len(vocab)))

    # ---- LDA collapsed Gibbs ----
    lda = LDA(n_topics=3, alpha=0.5, beta=0.1, n_iter=150).fit(corpus)
    print("LDA：困惑度 %.1f -> %.1f" % (lda.perplexity_history_[0],
                                        lda.perplexity_history_[-1]))
    for k in range(3):
        top = np.argsort(lda.topic_word_[k])[::-1][:10]
        print("主题 %d 的 top-10 词: %s"
              % (k, ", ".join(vocab[i] for i in top)))

    # ---- 每主题 top-10 词条形图 ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for k, ax in enumerate(axes):
        top = np.argsort(lda.topic_word_[k])[::-1][:10]
        words = [vocab[i] for i in top]
        vals = lda.topic_word_[k][top]
        ax.barh(range(10)[::-1], vals, color="#7eb6d9")
        ax.set_yticks(range(10)[::-1])
        ax.set_yticklabels(words, fontsize=9)
        ax.set_title("主题 %d" % k)
    fig.suptitle("LDA 学习到的主题-词分布 top-10")
    fig.savefig("fig/lda_top_topics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 文档-主题分布（单纯形散点，按真实类别着色） ----
    theta = lda.doc_topic_
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = ["#ff9999", "#99ff99", "#9999ff"]
    for c, cn in zip(range(3), CN_NAMES):
        ax.scatter(theta[labels == c, 0], theta[labels == c, 1], s=16,
                   c=colors[c], label=cn, alpha=0.8)
    ax.plot([0, 1], [1, 0], "k-", lw=0.5)      # 单纯形边界
    ax.plot([0, 0], [0, 1], "k-", lw=0.5)
    ax.plot([1, 0], [0, 0], "k-", lw=0.5)
    ax.set_xlabel("P(z1|d)")
    ax.set_ylabel("P(z2|d)")
    ax.legend()
    ax.set_title("文档-主题分布单纯形散点（按真实类别着色）")
    fig.savefig("fig/lda_doc_topics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 困惑度曲线 ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lda.perplexity_history_)
    ax.set_xlabel("Gibbs 迭代次数")
    ax.set_ylabel("困惑度")
    ax.set_title("LDA 困惑度随迭代下降")
    fig.savefig("fig/lda_perplexity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
