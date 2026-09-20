# -*- coding: utf-8 -*-
"""第4章 朴素贝叶斯 demo：Iris 高斯朴素贝叶斯 + 《统计学习方法》例4.1 复现。"""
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

from common.datasets import load_iris    # noqa: E402
from model import NaiveBayes             # noqa: E402


def book_table_4_1():
    """《统计学习方法》表4.1（例4.1）训练数据。X2: S=0, M=1, L=2。"""
    x1 = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    x2 = [0, 1, 1, 0, 0, 0, 1, 1, 2, 2, 2, 1, 1, 2, 2]   # S,M,M,S,S,S,M,M,L,L,L,M,M,L,L
    y = [-1, -1, 1, 1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1]
    return np.c_[x1, x2], np.array(y)


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 1) Iris：高斯朴素贝叶斯 ----
    X, y, names = load_iris()
    X = X[:, :2]
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    Xtr, ytr = X[idx[:100]], y[idx[:100]]
    Xte, yte = X[idx[100:]], y[idx[100:]]
    nb = NaiveBayes(likelihood="gaussian").fit(Xtr, ytr)
    pred = nb.predict(Xte)
    acc = float(np.mean(pred == yte))
    print("Iris 高斯朴素贝叶斯（前两特征）测试准确率=%.3f" % acc)

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(names); ax.set_yticklabels(names)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("高斯朴素贝叶斯混淆矩阵（acc=%.3f）" % acc)
    fig.colorbar(im)
    fig.savefig("fig/nb_iris_confusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2) 《统计学习方法》例4.1（表4.1）复现 ----
    Xb, yb = book_table_4_1()
    nb2 = NaiveBayes(likelihood="multinomial", alpha=0.0).fit(Xb, yb)
    x = np.array([[2, 0]])                      # x = (2, S)^T
    logp = nb2._log_proba(x)[0]
    probs = np.exp(logp)                        # 类别顺序 nb2.classes_ = [-1, +1]
    print("例4.1: 未归一化联合概率 P(Y=-1)P(X|Y=-1)=%.5f(=1/15), "
          "P(Y=+1)P(X|Y=+1)=%.5f(=1/45)" % (probs[0], probs[1]))
    print("例4.1: 预测 y =", nb2.predict(x)[0], "（书中结果：y=-1）")

    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["Y=-1", "Y=+1"]
    vals = probs / probs.sum()
    bars = ax.bar(labels, vals, color=["tab:red", "tab:blue"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.4f" % v, ha="center", va="bottom")
    ax.set_ylabel("后验概率 P(Y|X=(2,S))")
    ax.set_title("书例4.1：X=(2,S) 的后验概率对比")
    fig.savefig("fig/nb_book_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
