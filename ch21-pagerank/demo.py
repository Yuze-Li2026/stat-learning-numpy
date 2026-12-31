# -*- coding: utf-8 -*-
"""第21章 PageRank demo：4 结点示例（书例21.1 同型）+ 原创合成网络。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import numpy as np
from matplotlib.ticker import LogFormatter

from common.plotting import figure_dir, plt  # noqa: E402

from common.synthetic import synthetic_network   # noqa: E402
from model import PageRank                       # noqa: E402


def main():
    fig_dir = figure_dir(__file__)

    # ---- 4 结点有向图（书例21.1 同型：1→2,1→3,2→4,3→2,4→3）----
    A4 = np.array([[0, 1, 1, 0],
                   [0, 0, 0, 1],
                   [0, 1, 0, 0],
                   [0, 0, 1, 0]], dtype=float)
    pr4 = PageRank(damping=0.85).fit(A4)
    print("4 结点示例：R1 =", np.round(pr4.M_.T @ (np.ones(4) / 4) * 0.85 + 0.15 / 4, 4))
    print("  收敛 PageRank =", np.round(pr4.ranks_, 4), "（和为 %.6f）"
          % pr4.ranks_.sum())

    # ---- 原创合成网络：12 节点环 + 两个中心节点，无真实个人数据 ----
    A = synthetic_network()
    n = len(A)
    node_ids = list(range(n))
    pr = PageRank(damping=0.85).fit(A)
    top5 = np.argsort(pr.ranks_)[::-1][:5]
    print("合成网络：节点数=%d，边数=%d" % (n, int(A.sum() / 2)))
    print("  top-5 节点:", [(node_ids[i], round(float(pr.ranks_[i]), 4)) for i in top5])

    # ---- 网络图（圆环布局，节点大小∝PageRank）----
    theta = 2.0 * np.pi * np.arange(n) / float(n)
    pos = np.c_[np.cos(theta), np.sin(theta)]
    fig, ax = plt.subplots(figsize=(7, 7))
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] > 0:
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                        color="gray", lw=0.5, alpha=0.5)
    sizes = 30 + 900 * pr.ranks_ / pr.ranks_.max()
    ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=pr.ranks_, cmap="YlOrRd",
               zorder=3, edgecolors="black", linewidths=0.5)
    for i in top5:
        ax.text(pos[i, 0] * 1.08, pos[i, 1] * 1.08, str(node_ids[i]), fontsize=10,
                fontweight="bold", color="tab:red")
    ax.axis("off")
    ax.set_title("合成网络：节点大小正比于 PageRank（top5 红色标注）")
    fig.savefig(str(fig_dir / "pagerank_synthetic.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- top10 排名条形图 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    top10 = np.argsort(pr.ranks_)[::-1][:10]
    ax.bar(range(10), pr.ranks_[top10], color="tab:orange")
    ax.set_xticks(range(10))
    ax.set_xticklabels([str(node_ids[i]) for i in top10])
    ax.set_xlabel("节点")
    ax.set_ylabel("PageRank")
    ax.set_title("合成网络 top-10 PageRank")
    fig.savefig(str(fig_dir / "pagerank_ranking.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 收敛曲线 ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(pr.residual_history_, "o-", ms=3)
    ax.yaxis.set_major_formatter(LogFormatter())
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("残差（L1）")
    ax.set_title("PageRank 幂迭代收敛")
    fig.savefig(str(fig_dir / "pagerank_convergence.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
