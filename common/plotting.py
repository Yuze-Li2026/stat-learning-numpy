"""各章示例共用的无界面绘图设置。"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
    "WenQuanYi Zen Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def figure_dir(script):
    """返回本章的图片目录。批量运行时可指定统一的输出根目录。"""
    chapter = Path(script).resolve().parent
    output_root = os.environ.get("STAT_LEARNING_FIG_DIR")
    directory = Path(output_root) / chapter.name if output_root else chapter / "fig"
    directory.mkdir(parents=True, exist_ok=True)
    return directory
