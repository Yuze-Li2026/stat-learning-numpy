# -*- coding: utf-8 -*-
"""第10章 隐马尔可夫模型 demo：书例10.2/10.3 复现 + Baum-Welch 参数估计。"""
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

from model import HMM, sample_from   # noqa: E402


def book_model():
    """《统计学习方法》例10.2/10.3 的 3 状态 2 观测模型（红=0, 白=1）。"""
    A = np.array([[0.5, 0.2, 0.3],
                  [0.3, 0.5, 0.2],
                  [0.2, 0.3, 0.5]])
    B = np.array([[0.5, 0.5],
                  [0.4, 0.6],
                  [0.7, 0.3]])
    pi = np.array([0.2, 0.4, 0.4])
    return HMM(A, B, pi)


def main():
    os.makedirs("fig", exist_ok=True)
    h = book_model()
    O = np.array([0, 1, 0])                     # O = (红, 白, 红)

    # ---- 例10.2：前向/后向算法 ----
    P, alpha_hat, c = h.forward(O)
    a = h.forward_raw(O)
    b = h.backward_raw(O)
    print("例10.2: P(O|lambda)=%.5f（书: 0.13022）" % P)
    print("  alpha1 =", np.round(a[0], 4), "（书: 0.1, 0.16, 0.28）")
    print("  alpha2 =", np.round(a[1], 4), "（书: 0.077, 0.1104, 0.0606）")
    print("  alpha3 =", np.round(a[2], 5), "（书: 0.04187, 0.03551, 0.05284）")
    print("  beta2  =", np.round(b[1], 4), "（书: 0.54, 0.49, 0.57）")
    print("  beta1  =", np.round(b[0], 4), "（书: 0.2451, 0.2622, 0.2277）")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mat, tt in zip(axes, (a, b), ("前向概率 alpha_t(i)", "后向概率 beta_t(i)")):
        for i in range(3):
            ax.plot(range(1, 4), mat[:, i], "-o", ms=4, label="i=%d" % (i + 1))
        ax.set_xlabel("t")
        ax.set_ylabel("概率")
        ax.set_title(tt)
        ax.legend()
    fig.suptitle("书例10.2：O=(红,白,红)")
    fig.savefig("fig/hmm_forward.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 例10.3：维特比算法 ----
    path, Pv = h.viterbi(O)
    print("例10.3: 最优路径 i* =", [i + 1 for i in path],
          " P* = %.4f（书: (3,3,3), P*=0.0147）" % Pv)

    T = len(O)
    delta = np.zeros((T, 3))
    delta[0] = h.pi * h.B[:, O[0]]
    psi = np.zeros((T, 3), dtype=int)
    for t in range(1, T):
        s = delta[t - 1, :, None] * h.A
        psi[t] = np.argmax(s, axis=0)
        delta[t] = np.max(s, axis=0) * h.B[:, O[t]]

    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(delta, cmap="Blues")
    for t in range(T):
        for i in range(3):
            ax.text(i, t, "%.4f" % delta[t, i], ha="center", va="center", fontsize=9)
    for t in range(T):
        ax.add_patch(plt.Rectangle((path[t] - 0.5, t - 0.5), 1, 1,
                                   fill=False, edgecolor="red", lw=2.5))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["状态1", "状态2", "状态3"])
    ax.set_yticks(range(T))
    ax.set_yticklabels(["t=%d" % (t + 1) for t in range(T)])
    ax.set_title("维特比：delta 值网格与最优路径 i*=(3,3,3)")
    fig.savefig("fig/hmm_viterbi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Baum-Welch（书10.4）：盒球模型（书例10.1）参数恢复 ----
    A0 = np.array([[0.0, 1.0, 0.0, 0.0],
                   [0.4, 0.0, 0.6, 0.0],
                   [0.0, 0.4, 0.0, 0.6],
                   [0.0, 0.0, 0.5, 0.5]])
    B0 = np.array([[0.5, 0.5], [0.3, 0.7], [0.6, 0.4], [0.8, 0.2]])
    pi0 = np.array([0.25, 0.25, 0.25, 0.25])
    true = HMM(A0, B0, pi0)
    rng = np.random.RandomState(42)
    O_list = [sample_from(A0, B0, pi0, 20, rng) for _ in range(30)]
    # 随机初始化（RandomState(42)）后 Baum-Welch
    rng2 = np.random.RandomState(42)
    A_i = rng2.rand(4, 4) + 0.2
    A_i /= A_i.sum(axis=1, keepdims=True)
    B_i = rng2.rand(4, 2) + 0.2
    B_i /= B_i.sum(axis=1, keepdims=True)
    pi_i = np.ones(4) / 4
    hmm = HMM(A_i, B_i, pi_i)
    hmm.fit(O_list, n_iter=60)
    print("Baum-Welch：训练对数似然 %.1f -> %.1f（单调上升）"
          % (hmm.loglik_history_[0], hmm.loglik_history_[-1]))
    print("  ||A_hat - A|| = %.3f, ||B_hat - B|| = %.3f"
          % (np.linalg.norm(hmm.A - A0), np.linalg.norm(hmm.B - B0)))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(hmm.loglik_history_)
    ax.set_xlabel("Baum-Welch 迭代次数")
    ax.set_ylabel("对数似然")
    ax.set_title("Baum-Welch 学习：对数似然单调上升")
    fig.savefig("fig/hmm_baumwelch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
