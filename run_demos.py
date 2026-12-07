"""从任意工作目录运行本项目的章节示例。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    demos = {path.parent.name: path for path in sorted(root.glob("ch*/demo.py"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapters", nargs="*", metavar="CHAPTER",
                        help="章节目录名，省略时运行全部示例")
    parser.add_argument("--list", action="store_true", help="列出可用章节")
    parser.add_argument("--output-dir", type=Path, metavar="PATH",
                        help="把图片写入 PATH/CHAPTER，默认写入各章的 fig 目录")
    args = parser.parse_args()
    if args.list:
        print("\n".join(demos))
        return 0

    chapters = args.chapters or demos
    unknown = [chapter for chapter in chapters if chapter not in demos]
    if unknown:
        parser.error("未知章节：%s。可使用 --list 查看可用章节。" % ", ".join(unknown))

    env = os.environ.copy()
    if args.output_dir is not None:
        env["STAT_LEARNING_FIG_DIR"] = str(args.output_dir.resolve())
    failed = []
    for chapter in chapters:
        print("\n=== %s ===" % chapter, flush=True)
        result = subprocess.run([sys.executable, str(demos[chapter])], env=env)
        if result.returncode:
            failed.append("%s (%d)" % (chapter, result.returncode))

    print("\n成功 %d/%d 个示例。" % (len(chapters) - len(failed), len(chapters)))
    if failed:
        print("运行失败：%s" % ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
