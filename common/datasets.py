# -*- coding: utf-8 -*-
"""通用数据集下载与缓存工具。

约定：
- 所有下载数据缓存到 ROOT/data/<数据集>/ 下；
- 缓存命中（文件已存在）则不重复下载；
- 仅使用标准库 urllib，不依赖 requests/sklearn。
"""
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def data_path(rel):
    """返回 ROOT/data/<rel> 的路径，并确保父目录存在。"""
    p = DATA_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def download_and_cache(url, rel, force=False, timeout=120, headers=None):
    """下载 url 到 data/<rel>；已缓存则直接返回本地路径。"""
    dest = data_path(rel)
    if dest.exists() and not force:
        return dest
    print("[download] %s -> %s" % (url, dest))
    req = urllib.request.Request(url, headers=headers or {})
    with tempfile.NamedTemporaryFile(dir=str(dest.parent), prefix=dest.name + ".",
                                     suffix=".part", delete=False) as tmp:
        tmp_path = tmp.name
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                shutil.copyfileobj(resp, tmp)
                size = resp.headers.get("Content-Length")
                if size is not None and tmp.tell() != int(size):
                    raise IOError("数据集下载不完整：%s" % url)
            tmp.close()
            if force or not dest.exists():
                try:
                    os.replace(tmp_path, str(dest))
                except PermissionError:
                    # Windows 上另一进程可能已完成下载并打开了缓存。
                    if force or not dest.is_file():
                        raise
        finally:
            tmp.close()
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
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
