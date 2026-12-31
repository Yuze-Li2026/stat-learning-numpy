# -*- coding: utf-8 -*-
"""第20章 LDA demo：确定性合成语料（无需网络）上的 collapsed Gibbs。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import numpy as np

from common.plotting import figure_dir, plt  # noqa: E402

from common.synthetic import synthetic_documents, CN_NAMES  # noqa: E402
from model import LDA                            # noqa: E402

def load_corpus():
    docs, labels = synthetic_documents()
    vocab = sorted({word for doc in docs for word in doc.split()})
    wid = {word: i for i, word in enumerate(vocab)}
    corpus = [[wid[word] for word in doc.split()] for doc in docs]
    return corpus, labels, vocab


def main():
    fig_dir = figure_dir(__file__)
    corpus, labels, vocab = load_corpus()
    print("文档数=%d，词表=%d" % (len(corpus), len(vocab)))

    # ---- LDA collapsed Gibbs ----
    lda = LDA(n_topics=3, alpha=0.5, beta=0.1, n_iter=90).fit(corpus)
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
    fig.savefig(str(fig_dir / "lda_top_topics.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 文档-主题分布（单纯形散点，按合成主主题着色） ----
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
    ax.set_title("文档-主题分布单纯形散点（按合成主主题着色）")
    fig.savefig(str(fig_dir / "lda_doc_topics.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 困惑度曲线 ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lda.perplexity_history_)
    ax.set_xlabel("Gibbs 迭代次数")
    ax.set_ylabel("困惑度")
    ax.set_title("LDA 训练困惑度随 Gibbs 迭代变化")
    fig.savefig(str(fig_dir / "lda_perplexity.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
