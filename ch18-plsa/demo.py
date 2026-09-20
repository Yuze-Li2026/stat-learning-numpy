# -*- coding: utf-8 -*-
"""第18章 概率潜在语义分析 demo：合成语料（4 主题 × 9 文档）EM 学习。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from model import PLSA   # noqa: E402

TOPIC_WORDS = [
    ["market", "stock", "bank", "price", "trade", "money", "invest", "rate",
     "fund", "profit"],
    ["game", "player", "team", "score", "win", "match", "ball", "coach",
     "league", "goal"],
    ["science", "research", "study", "lab", "theory", "data", "model",
     "result", "paper", "method"],
    ["movie", "film", "actor", "scene", "director", "story", "screen",
     "role", "cast", "review"],
]
WORDS = [w for ws in TOPIC_WORDS for w in ws]
WID = {w: i for i, w in enumerate(WORDS)}


def gen_corpus():
    """9 篇文档：每篇由主主题 + 次主题混合生成（RandomState(42)）。"""
    rng = np.random.RandomState(42)
    # 每篇文档的主题分布：主主题 0.75，次主题 0.25
    pairs = [(0, 1), (0, 1), (0, 1), (1, 2), (1, 2), (1, 2), (2, 3), (2, 3), (2, 3)]
    X = np.zeros((9, len(WORDS)))
    for d, (tp, ts) in enumerate(pairs):
        for t, wgt in ((tp, 0.75), (ts, 0.25)):
            counts = rng.multinomial(int(200 * wgt),
                                     np.ones(10) / 10.0)
            for k, c in enumerate(counts):
                X[d, WID[TOPIC_WORDS[t][k]]] += c
    return X


def main():
    os.makedirs("fig", exist_ok=True)
    X = gen_corpus()

    # ---- PLSA EM 学习 ----
    plsa = PLSA(n_topics=4, n_iter=300).fit(X)
    theta = plsa.doc_topic_
    print("PLSA：对数似然 %.1f -> %.1f" % (plsa.loglik_history_[0],
                                           plsa.loglik_history_[-1]))
    print("文档-主题分布 P(z|d)：")
    print(np.round(theta, 3))
    print("（期望结构：文档0-2→{主题0,1}、文档3-5→{主题1,2}、文档6-8→{主题2,3} "
          "的双主题混合，主题编号可置换，混合比例接近 0.75/0.25）")

    # ---- P(w|z) 热图 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(plsa.topic_word_, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(WORDS)))
    ax.set_xticklabels(WORDS, rotation=45, fontsize=7)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["主题 %d" % k for k in range(4)])
    fig.colorbar(im)
    ax.set_title("PLSA 学习的 P(w|z) 热图（4 主题）")
    fig.savefig("fig/plsa_topic_words.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 文档-主题分布堆叠条形图 ----
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(9)
    colors = ["#ff9999", "#99ff99", "#9999ff", "#ffcc66"]
    for k in range(4):
        ax.bar(range(9), theta[:, k], bottom=bottom, color=colors[k],
               label="主题 %d" % k)
        bottom += theta[:, k]
    ax.set_xticks(range(9))
    ax.set_xticklabels(["d%d" % i for i in range(9)])
    ax.set_ylabel("P(z|d)")
    ax.legend(fontsize=8)
    ax.set_title("文档-主题分布 P(z|d)")
    fig.savefig("fig/plsa_doc_topics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 对数似然收敛 ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(plsa.loglik_history_)
    ax.set_xlabel("EM 迭代次数")
    ax.set_ylabel("对数似然")
    ax.set_title("PLSA EM 对数似然单调收敛")
    fig.savefig("fig/plsa_loglik.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
