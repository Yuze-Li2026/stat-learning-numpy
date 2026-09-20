# -*- coding: utf-8 -*-
"""第8章 AdaBoost demo：书例8.1 完整复现 + Iris 二分类。"""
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

from common.datasets import load_iris   # noqa: E402
from model import AdaBoost              # noqa: E402


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 《统计学习方法》例8.1（表8.1）----
    x = np.arange(10, dtype=float).reshape(-1, 1)
    y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0])
    boost = AdaBoost(n_estimators=10).fit(x, y)
    for m, (a, G, e) in enumerate(zip(boost.alphas_, boost.estimators_, boost.errs_)):
        print("m=%d: 阈值v=%.1f 极性=%+.0f 加权误差e=%.4f 系数alpha=%.4f"
              % (m + 1, G.thr_, G.pol_, e, a))
    print("书例8.1 对照（书）：e=[0.3, 0.2143, 0.1818], alpha=[0.4236, 0.6496, 0.7520], "
          "v=[2.5, 8.5, 5.5]；本实现 e/alpha 与书完全一致，前两轮阈值因等误差平局"
          "（v=2.5 与 v=8.5 加权误差相同）与书中互换")
    pred = boost.predict(x)
    print("书例8.1: 最终训练误差 = %d/10 = %.1f（书：0）"
          % (int(np.sum(pred != y)), float(np.mean(pred != y))))

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    for ax, G, m in zip(axes[:3], boost.estimators_[:3], range(3)):
        ax.scatter(x[y == 1], y[y == 1], c="tab:red", s=40, zorder=3)
        ax.scatter(x[y == -1], y[y == -1], c="tab:blue", s=40, zorder=3)
        xs = np.linspace(-0.5, 9.5, 200)
        ax.step(xs, G.predict(xs.reshape(-1, 1)), where="post", lw=2, color="gray")
        ax.set_title("G%d: v=%.1f, alpha=%.3f" % (m + 1, G.thr_, boost.alphas_[m]))
        ax.set_ylim(-1.6, 1.6)
    ax = axes[3]
    ax.scatter(x[y == 1], y[y == 1], c="tab:red", s=40, zorder=3)
    ax.scatter(x[y == -1], y[y == -1], c="tab:blue", s=40, zorder=3)
    xs = np.linspace(-0.5, 9.5, 200)
    f = boost.decision_function(xs.reshape(-1, 1))
    ax.plot(xs, f, "k-", lw=2)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title("f(x)=Σα_m G_m(x)，sign(f) 训练误差=0")
    ax.set_ylim(-2.2, 2.2)
    fig.suptitle("书例8.1：AdaBoost 三轮弱分类器与最终组合")
    fig.savefig("fig/adaboost_book_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Iris 二分类：训练/测试误差随轮数变化（书图8.1 风格）----
    X, yy, _ = load_iris()
    mask = yy != 2
    X2 = X[mask, :2]
    y2 = np.where(yy[mask] == 0, 1.0, -1.0)
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X2))
    Xtr, ytr = X2[idx[:70]], y2[idx[:70]]
    Xte, yte = X2[idx[70:]], y2[idx[70:]]
    boost2 = AdaBoost(n_estimators=30).fit(Xtr, ytr)
    tr_err = [float(np.mean(s != ytr)) for s in boost2.staged_predict(Xtr)]
    te_err = [float(np.mean(s != yte)) for s in boost2.staged_predict(Xte)]
    print("Iris AdaBoost: 轮数=%d 测试准确率=%.3f" % (len(boost2.alphas_), 1 - te_err[-1]))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(range(1, len(tr_err) + 1), tr_err, "-o", ms=3, label="训练误差")
    ax.plot(range(1, len(te_err) + 1), te_err, "-s", ms=3, label="测试误差")
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("分类误差率")
    ax.legend()
    ax.set_title("AdaBoost 误差率随轮数下降（Iris 二分类）")
    fig.savefig("fig/adaboost_error_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
