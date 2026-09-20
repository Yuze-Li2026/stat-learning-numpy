# -*- coding: utf-8 -*-
"""通用数据集下载与缓存工具。

约定：
- 所有下载数据缓存到 ROOT/data/<数据集>/ 下；
- 缓存命中（文件已存在）则不重复下载；
- 仅使用标准库 urllib，不依赖 requests/sklearn。

注意：本模块只允许“追加”新函数，禁止修改已有函数（多章 demo 共用）。
"""
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def data_path(rel):
    """返回 ROOT/data/<rel> 的路径，并确保父目录存在。"""
    p = DATA_DIR / rel
    if not p.parent.exists():
        p.parent.mkdir(parents=True)
    return p


def download_and_cache(url, rel, force=False, timeout=120, headers=None):
    """下载 url 到 data/<rel>；已缓存则直接返回本地路径。"""
    dest = data_path(rel)
    if dest.exists() and not force:
        return dest
    tmp = Path(str(dest) + ".part")
    print("[download] %s -> %s" % (url, dest))
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp, \
            open(str(tmp), "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(str(tmp), str(dest))
    return dest


IRIS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"


def load_iris():
    """UCI Iris：返回 (X(150,4), y(150,), 类别名)。缓存 data/iris/iris.data。"""
    path = download_and_cache(IRIS_URL, "iris/iris.data")
    names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    xs, ys = [], []
    with open(str(path), "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            xs.append([float(v) for v in parts[:4]])
            ys.append(names.index(parts[4]))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=int), \
        [n[5:] for n in names]
