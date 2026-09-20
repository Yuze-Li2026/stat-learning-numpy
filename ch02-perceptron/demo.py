# -*- coding: utf-8 -*-
"""第2章 感知机 demo：Iris 二分类 + 《统计学习方法》例2.1 复现。"""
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

from common.datasets import load_iris          # noqa: E402
from model import Perceptron, DualPerceptron   # noqa: E402


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 数据：Iris setosa vs versicolor，前两个特征（线性可分）----
    X, y, _ = load_iris()
    mask = y != 2
    X2 = X[mask, :2]
    y2 = np.where(y[mask] == 0, 1.0, -1.0)

    # ---- 决策边界：原始形式 vs 对偶形式 ----
    prim = Perceptron(eta=1.0).fit(X2, y2)
    dual = DualPerceptron(eta=1.0).fit(X2, y2)
    models = [("原始形式", prim), ("对偶形式", dual)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, m) in zip(axes, models):
        acc = float(np.mean(m.predict(X2) == y2))
        ax.scatter(X2[y2 == 1, 0], X2[y2 == 1, 1], c="tab:red", marker="o", s=18, label="setosa (+1)")
        ax.scatter(X2[y2 == -1, 0], X2[y2 == -1, 1], c="tab:blue", marker="x", s=22, label="versicolor (-1)")
        x0 = np.array([X2[:, 0].min() - 0.2, X2[:, 0].max() + 0.2])
        if abs(m.w[1]) > 1e-12:
            x1 = -(m.w[0] * x0 + m.b) / m.w[1]      # w·x + b = 0
            ax.plot(x0, x1, "k--", lw=1.5, label="w·x+b=0")
        ax.set_xlabel("花萼长度 (cm)")
        ax.set_ylabel("花萼宽度 (cm)")
        ax.set_title("%s，训练准确率=%.3f" % (name, acc))
        ax.legend(fontsize=8)
    fig.suptitle("感知机：Iris setosa vs versicolor（前两特征）")
    fig.savefig("fig/perceptron_decision_boundary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 误分类点数随迭代下降 ----
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, m in models:
        ax.plot(m.errors_, "-o", ms=3, label=name)
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("误分类点数")
    ax.set_title("随机梯度下降：误分类点数单调收敛到 0")
    ax.legend()
    fig.savefig("fig/perceptron_errors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 《统计学习方法》例2.1 复现 ----
    Xb = np.array([[3.0, 3.0], [4.0, 3.0], [1.0, 1.0]])
    yb = np.array([1.0, 1.0, -1.0])
    pb = Perceptron(eta=1.0).fit(Xb, yb, shuffle=False)   # 顺序遍历，复现书中解
    print("书例2.1: w =", pb.w, " b =", pb.b, "（书中解：w=(1,1), b=-3）")
    print("书例2.1 预测:", pb.predict(Xb), "（期望 [1 1 -1]）")
    print("Iris 训练准确率  原始形式=%.3f  对偶形式=%.3f" % (
        float(np.mean(prim.predict(X2) == y2)),
        float(np.mean(dual.predict(X2) == y2))))
    print("原始/对偶 w 差异范数: %.3e" % float(np.linalg.norm(prim.w - dual.w)))


if __name__ == "__main__":
    main()
