#!/usr/bin/env python
"""交互式框选档位 ROI（多档灰度实时反馈），输出可回填 phase_gate_roi.json 的 dots 配置。

针对 bean_set / volume_set 这类「多档位 + 固定亮斑/笔画」的判定：打开多张不同档位的图，
手动拖拽框选 ROI，松开时立即打印该 ROI 在每一档图下的灰度均值，方便边框边确认 margin。

用法::

    cd $RT && DISPLAY=:0 $PY pick_dots_roi.py \
        --images /path/top_bean1.jpg /path/top_bean2.jpg /path/top_bean3.jpg \
        --names bean1 bean2 bean3

操作（在弹出窗口里）：
    鼠标拖拽框选 ROI → 松开打印「ROI 坐标 + 各图灰度均值」
    按 r  把当前框记录到列表
    按 q  结束并打印全部 ROI 的 JSON（dots 形式，thr 先给占位 25，需自行回填）
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="交互式框选档位 ROI，输出 dots 配置")
    ap.add_argument("--images", nargs="+", required=True, help="多张不同档位的图（按档位顺序）")
    ap.add_argument("--names", nargs="+", default=None, help="每张图的标签（默认 img1/img2/...）")
    ap.add_argument("--base", type=int, default=0, help="作为框选基准显示的图索引（默认 0=第一张）")
    args = ap.parse_args(argv)

    try:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector
    except Exception as exc:  # noqa: BLE001
        print(f"需要 matplotlib + 图形界面（DISPLAY=:0）：{exc}", file=sys.stderr)
        return 4

    imgs = [np.asarray(Image.open(p).convert("L")).astype(float) for p in args.images]
    names = args.names or [f"img{i + 1}" for i in range(len(imgs))]
    if len(names) != len(imgs):
        print("--names 数量须与 --images 一致", file=sys.stderr)
        return 4
    if not (0 <= args.base < len(imgs)):
        print(f"--base 越界（应 0~{len(imgs) - 1}）", file=sys.stderr)
        return 4

    picked: list[list[int]] = []
    last: dict = {}

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(imgs[args.base], cmap="gray")
    ax.set_title(f"base={names[args.base]}  drag to pick ROI (press r=record, q=quit)")

    def onselect(e1, e2):
        x0, x1 = sorted((int(e1.xdata), int(e2.xdata)))
        y0, y1 = sorted((int(e1.ydata), int(e2.ydata)))
        last["roi"] = (x0, y0, x1, y1)
        means = [round(float(g[y0:y1, x0:x1].mean()), 1) for g in imgs]
        cells = "  ".join(f"{n}={m}" for n, m in zip(names, means))
        print(f"ROI=({x0},{y0},{x1},{y1})  means: {cells}")

    rs = RectangleSelector(
        ax,
        onselect,
        useblit=True,
        interactive=True,
        props={"edgecolor": "lime", "linewidth": 2, "fill": False},
    )

    def onkey(event):
        if event.key == "r":
            if "roi" in last:
                picked.append(list(last["roi"]))
                print(f"已记录 {last['roi']}（共 {len(picked)} 个）")
            else:
                print("尚未框选 ROI")
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", onkey)
    plt.show()

    print("\n===== 已记录 ROI（dots 形式，thr 请自行回填） =====")
    dots = {f"dot{i + 1}": {"roi": roi, "thr": 25} for i, roi in enumerate(picked)}
    for name, cfg in dots.items():
        print(f"  {name}: {cfg}")
    print(json.dumps({"dots": dots}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
