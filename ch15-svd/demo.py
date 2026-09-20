# -*- coding: utf-8 -*-
"""第15章 奇异值分解 demo：书例15.1 + astronaut 图像压缩。"""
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

from common.datasets import download_and_cache   # noqa: E402
from model import SVD                            # noqa: E402


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 《统计学习方法》例15.1 ----
    A = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]])
    svd = SVD(n_iter=300).fit(A, k=2)
    print("书例15.1: A = [[1,1],[2,2],[0,0]]")
    print("  奇异值 S =", np.round(svd.S_, 4), "（书: sqrt(10), 0）")
    print("  U =")
    print(np.round(svd.U_, 4))
    print("  V^T =")
    print(np.round(svd.Vt_, 4), "（书: [[0.7071,0.7071],[0.7071,-0.7071]]）")
    u_ref = np.array([[1.0, 2.0, 0.0]]) / np.sqrt(5.0)
    print("  与 np.linalg.svd 对照：S 误差=%.2e，重构误差=%.2e"
          % (float(np.abs(np.linalg.svd(A, full_matrices=True)[1][:2]
                         - svd.S_).max()),
             float(np.linalg.norm(svd.reconstruct(2) - A))))

    # ---- 图像压缩：astronaut（scikit-image 官方示例图，缓存 data/skimage/）----
    astro_urls = [
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/"
        "skimage/data/astronaut.png",
        "https://gitlab.com/scikit-image/data/-/raw/master/astronaut.png",
    ]
    path = None
    for url in astro_urls:
        try:
            path = download_and_cache(url, "skimage/astronaut.png")
            break
        except Exception:
            continue
    if path is None:
        raise RuntimeError("astronaut.png 下载失败")
    img = plt.imread(str(path))
    gray = img.mean(axis=2)[::4, ::4]          # 灰度化 + 降采样到 128×128
    m, n = gray.shape
    k_full = 120
    svd_img = SVD(n_iter=150).fit(gray, k=k_full)
    s_full = np.linalg.svd(gray, compute_uv=False)
    print("图像 128×128：自实现 SVD 与 np.linalg.svd 奇异值最大误差=%.2e"
          % float(np.max(np.abs(svd_img.S_ - s_full[:k_full]))))

    ks = [5, 20, 50, 100, 120]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("原图 (128x128)")
    axes[0, 0].axis("off")
    errs = []
    for ax, k in zip(axes.ravel()[1:], ks):
        rec = svd_img.reconstruct(k)
        err = float(np.linalg.norm(rec - gray) / np.linalg.norm(gray))
        errs.append(err)
        ratio = (m * n) / float(k * (m + n + 1))
        ax.imshow(rec, cmap="gray")
        ax.set_title("k=%d（压缩比~%.0f:1，误差 %.1e）" % (k, ratio, err))
        ax.axis("off")
    fig.savefig("fig/svd_compression_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.semilogy(np.arange(1, len(s_full) + 1), s_full, "b-", label="np.linalg.svd")
    ax.semilogy(np.arange(1, k_full + 1), svd_img.S_, "r--", lw=1.5,
                label="幂法（前 %d）" % k_full)
    ax.set_xlabel("奇异值序号")
    ax.set_ylabel("奇异值（对数）")
    ax.legend()
    ax.set_title("奇异值对数衰减")
    ax = axes[1]
    ax.plot(ks, errs, "o-")
    ax.set_xlabel("截断阶数 k")
    ax.set_ylabel("相对重构误差")
    ax.set_title("截断 SVD 重构误差随 k 变化")
    fig.savefig("fig/svd_singular_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(ks, errs, "o-")
    ax.set_xlabel("截断阶数 k")
    ax.set_ylabel("相对重构误差")
    ax.set_title("重构误差曲线")
    fig.savefig("fig/svd_recon_error.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
