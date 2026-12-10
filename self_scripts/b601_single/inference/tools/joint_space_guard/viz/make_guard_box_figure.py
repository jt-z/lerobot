#!/usr/bin/env python3
"""画出当前生效的笛卡尔护栏长方体（palm keep-in box）。

输出：figs/13_guard_box.png
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)
sys.path.insert(0, HERE)

from analyze_cartesian_space import fk_batch, load_chain  # noqa: E402
from build_workspace_viz import (  # noqa: E402
    CART_GUARD_BOX,
    TASK_COLOR,
    TASK_INDEX_TO_ID,
    TASK_NAME,
    TASK_ORDER,
    load_sorted,
)


def box_edges(lo, hi):
    c = np.array([
        [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
    ])
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
    faces = [
        [c[0], c[1], c[2], c[3]], [c[4], c[5], c[6], c[7]],
        [c[0], c[1], c[5], c[4]], [c[3], c[2], c[6], c[7]],
        [c[1], c[2], c[6], c[5]], [c[0], c[3], c[7], c[4]],
    ]
    return c, e, faces


def pick_one_per_task(episodes):
    out = {}
    for tid in TASK_ORDER:
        cand = [e for e in episodes if e["taskId"] == tid]
        if cand:
            lens = np.array([e["len"] for e in cand])
            out[tid] = cand[int(np.argsort(lens)[len(cand) // 2])]
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    dataset = "/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510"
    urdf = "/home/jt/dev/miniforge3/envs/lerobot_b601/lib/python3.12/site-packages/00-arm-rs_asm-v3/urdf/00-arm-rs_asm-v3.urdf"
    states, ep_idx, _frame, task_idx = load_sorted(dataset)
    chain = load_chain(urdf)
    palm = fk_batch(np.deg2rad(-states[:, :6]), chain)[:, :3, 3]

    box = np.asarray(CART_GUARD_BOX, dtype=float)
    lo = box[[0, 2, 4]]
    hi = box[[1, 3, 5]]
    corners, edges, faces = box_edges(lo, hi)

    # episodes / reps
    episodes = []
    for ep in np.unique(ep_idx):
        m = ep_idx == ep
        start = int(np.flatnonzero(m)[0])
        tid = TASK_INDEX_TO_ID[int(task_idx[m][0])]
        episodes.append({"ep": int(ep), "taskId": tid, "start": start, "len": int(m.sum())})
    reps = pick_one_per_task(episodes)

    frame_task = np.zeros(len(palm), dtype=int)
    for e in episodes:
        frame_task[e["start"]: e["start"] + e["len"]] = TASK_ORDER.index(e["taskId"])

    outside = ((palm < lo) | (palm > hi)).any(axis=1)
    print(f"guard box lo={lo} hi={hi}  dims={hi-lo}")
    print(f"frames outside: {int(outside.sum())} / {len(palm)}")

    colors = [TASK_COLOR[t] for t in TASK_ORDER]
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1.0], hspace=0.18, wspace=0.18)
    ax3 = fig.add_subplot(gs[0, :], projection="3d")
    ax_xy = fig.add_subplot(gs[1, 0])
    ax_xz = fig.add_subplot(gs[1, 1])
    ax_yz = fig.add_subplot(gs[1, 2])

    # ---------- 3D ----------
    for ti, tid in enumerate(TASK_ORDER):
        idx = np.flatnonzero(frame_task == ti)
        if len(idx) > 6000:
            idx = rng.choice(idx, 6000, replace=False)
        ax3.scatter(palm[idx, 0], palm[idx, 1], palm[idx, 2], s=1.1, alpha=0.12, color=colors[ti])
        e = reps.get(tid)
        if e:
            sl = slice(e["start"], e["start"] + e["len"])
            ax3.plot(palm[sl, 0], palm[sl, 1], palm[sl, 2], color=colors[ti], lw=1.0, alpha=0.9)

    ax3.add_collection3d(Poly3DCollection(faces, facecolor="#E45756", alpha=0.045, edgecolor="none"))
    for a, b in edges:
        ax3.plot(*zip(corners[a], corners[b]), color="#C92A2A", lw=1.8, alpha=0.95)

    ax3.text(lo[0] - 0.015, lo[1] - 0.02, lo[2] - 0.02, f"({lo[0]:.2f},{lo[1]:.2f},{lo[2]:.2f})", fontsize=8, color="#C92A2A")
    ax3.text(hi[0] + 0.005, hi[1] + 0.005, hi[2] + 0.005, f"({hi[0]:.2f},{hi[1]:.2f},{hi[2]:.2f})", fontsize=8, color="#C92A2A")

    ax3.set_xlim(-0.02, 0.66)
    ax3.set_ylim(-0.19, 0.59)
    ax3.set_zlim(0.0, 0.52)
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("y (m)")
    ax3.set_zlabel("z (m)")
    ax3.set_box_aspect((0.68, 0.78, 0.52))
    ax3.view_init(elev=23, azim=-60)
    ax3.grid(alpha=0.18)
    ax3.set_title(
        f"护栏长方体（palm keep-in）：x[{lo[0]:.2f},{hi[0]:.2f}]  y[{lo[1]:.2f},{hi[1]:.2f}]  z[{lo[2]:.2f},{hi[2]:.2f}] m\n"
        f"尺寸 {hi[0]-lo[0]:.2f} × {hi[1]-lo[1]:.2f} × {hi[2]-lo[2]:.2f} m   ·   数据集越界 {int(outside.sum())}/{len(palm)} 帧",
        fontsize=11,
    )

    # ---------- projections ----------
    planes = [
        (ax_xy, 0, 1, "x (m)", "y (m)", "XY"),
        (ax_xz, 0, 2, "x (m)", "z (m)", "XZ"),
        (ax_yz, 1, 2, "y (m)", "z (m)", "YZ"),
    ]
    for ax, i, k, xl, yl, name in planes:
        for ti, tid in enumerate(TASK_ORDER):
            idx = np.flatnonzero(frame_task == ti)
            if len(idx) > 6000:
                idx = rng.choice(idx, 6000, replace=False)
            ax.scatter(palm[idx, i], palm[idx, k], s=0.9, alpha=0.10, color=colors[ti])
            e = reps.get(tid)
            if e:
                sl = slice(e["start"], e["start"] + e["len"])
                ax.plot(palm[sl, i], palm[sl, k], color=colors[ti], lw=0.8, alpha=0.85)
        ax.add_patch(
            Rectangle((lo[i], lo[k]), hi[i] - lo[i], hi[k] - lo[k],
                      fill=True, facecolor="#E45756", alpha=0.06, edgecolor="#C92A2A", lw=1.8)
        )
        ax.set_xlim(lo[i] - 0.07, hi[i] + 0.07)
        ax.set_ylim(lo[k] - 0.07, hi[k] + 0.07)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.20)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{name} 投影", fontsize=10)
        ax.text(0.02, 0.97, f"{hi[i]-lo[i]:.2f} m", transform=ax.transAxes,
                va="top", ha="left", fontsize=8, color="#C92A2A")
        ax.text(0.02, 0.90, f"{hi[k]-lo[k]:.2f} m", transform=ax.transAxes,
                va="top", ha="left", fontsize=8, color="#C92A2A")

    handles = [Line2D([], [], color=colors[i], lw=3, label=f"{tid} {TASK_NAME[tid]}")
               for i, tid in enumerate(TASK_ORDER)]
    handles.append(Line2D([], [], color="#C92A2A", lw=2, label="guard box"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("B601 笛卡尔护栏长方体（palm，URDF base frame）", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))

    out = os.path.join(TOOL_DIR, "figs", "13_guard_box.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
