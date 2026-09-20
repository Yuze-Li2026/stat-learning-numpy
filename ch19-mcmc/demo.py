# -*- coding: utf-8 -*-
"""第19章 MCMC demo：MH 采样一维标准正态（书例19.1）+ Gibbs 采样二维高斯。"""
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

from model import MetropolisHastings, GibbsSampler   # noqa: E402


def autocorr(x, max_lag=200):
    """自相关函数（无偏估计），返回前 max_lag 个滞后。"""
    x = np.asarray(x)
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    return (ac / ac[0])[:max_lag]


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 《统计学习方法》例19.1：MH 采样一维标准正态 ----
    mh = MetropolisHastings(proposal_std=1.0)
    mh.fit(lambda x: -0.5 * x[0] ** 2 - 0.5 * np.log(2.0 * np.pi), init=[0.0])
    samples = mh.sample(n=5000, burn_in=1000)
    print("书例19.1（MH，一维标准正态）：样本均值=%.4f（理论0），方差=%.4f（理论1），"
          "接受率=%.3f" % (samples.mean(), samples.var(), mh.accept_rate_))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(samples[:800], lw=0.8)
    ax.axhline(0, color="r", ls="--", label="理论均值 0")
    ax.set_xlabel("样本序号")
    ax.set_ylabel("x")
    ax.legend()
    ax.set_title("MH 采样轨迹（一维标准正态）")
    fig.savefig("fig/mh_trace.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(samples, bins=50, density=True, alpha=0.7, label="MH 样本直方图")
    xs = np.linspace(-4, 4, 200)
    ax.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), "r-", lw=2,
            label="理论密度 N(0,1)")
    ax.legend()
    ax.set_title("样本直方图 vs 理论密度")
    fig.savefig("fig/mh_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    lags = np.arange(200)
    ax.plot(lags, autocorr(samples[:, 0]), lw=1)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("滞后")
    ax.set_ylabel("自相关")
    ax.set_title("MH 样本自相关函数")
    fig.savefig("fig/mh_autocorr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Gibbs 采样二维相关高斯（书19.3） ----
    rho = 0.8
    gs = GibbsSampler()
    gs.fit([lambda x, rng: float(rng.normal(rho * x[1], np.sqrt(1 - rho ** 2))),
            lambda x, rng: float(rng.normal(rho * x[0], np.sqrt(1 - rho ** 2)))],
           init=[0.0, 0.0])
    s2 = gs.sample(n=5000, burn_in=1000)
    cov_est = np.cov(s2.T)
    print("Gibbs（二维相关高斯 rho=%.1f）：样本协方差=[[%.3f, %.3f],[%.3f, %.3f]]，"
          "理论=[[1, %.1f],[%.1f, 1]]"
          % (rho, cov_est[0, 0], cov_est[0, 1], cov_est[1, 0], cov_est[1, 1],
             rho, rho))

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(s2[::10, 0], s2[::10, 1], s=4, alpha=0.4)
    xs = np.linspace(-3.5, 3.5, 200)
    g0, g1 = np.meshgrid(xs, xs)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    inv = np.linalg.inv(cov)
    q = inv[0, 0] * g0 ** 2 + 2 * inv[0, 1] * g0 * g1 + inv[1, 1] * g1 ** 2
    ax.contour(g0, g1, q, levels=[1, 4, 9], colors="r", linewidths=1.5)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Gibbs 采样散点与理论等高线（rho=%.1f）" % rho)
    fig.savefig("fig/gibbs_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
