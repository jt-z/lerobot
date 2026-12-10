#!/usr/bin/env python3
"""生成静态 3D 总览图 + 双视角 3D 动画 GIF。

输出：
  11_3d_overview.png   左：笛卡尔工作空间 + 示教轨迹 + 机械臂姿态；右：关节空间 PCA
  12_3d_animation.gif  左：机械臂/末端轨迹；右：关节空间 PCA 轨迹（同一 episode 同步）
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)
sys.path.insert(0, HERE)

from analyze_cartesian_space import CHAIN, load_chain  # noqa: E402
from build_workspace_viz import (  # noqa: E402
    CART_GUARD_BOX,
    TASK_COLOR,
    TASK_NAME,
    TASK_ORDER,
    load_sorted,
    pca_basis,
)


def fk_chain_positions(q_deg: np.ndarray, chain: dict) -> np.ndarray:
    """返回 base + joint1..6 + gripper_end 的位置 (8,3)，单位米。"""
    q = -np.deg2rad(np.asarray(q_deg[:6], dtype=float))
    m = np.eye(4)
    pts = [np.zeros(3)]
    qi = 0
    for name in CHAIN:
        typ, xyz, rpy, axis = chain[name]
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        r = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        o = np.eye(4)
        o[:3, :3] = r
        o[:3, 3] = xyz
        m = m @ o
        if typ != "fixed":
            a = axis / np.linalg.norm(axis)
            k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            rot = np.eye(4)
            rot[:3, :3] = np.eye(3) + math.sin(q[qi]) * k + (1 - math.cos(q[qi])) * (k @ k)
            m = m @ rot
            qi += 1
        pts.append(m[:3, 3].copy())
    return np.array(pts)


def box_edges(lo, hi):
    corners = np.array(
        [
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ]
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    return corners, edges


def pick_episodes(episodes):
    """每个子任务选一个长度居中的 episode，便于展示。"""
    out = {}
    for tid in TASK_ORDER:
        cand = [e for e in episodes if e["taskId"] == tid]
        if not cand:
            continue
        lens = np.array([e["len"] for e in cand])
        order = np.argsort(lens)
        out[tid] = cand[int(order[len(order) // 2])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out-dir", default=os.path.join(TOOL_DIR, "figs"))
    ap.add_argument("--gif-episode", type=int, default=-1, help="指定 episode_index；-1 自动选 B1 中位数")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    os.makedirs(args.out_dir, exist_ok=True)
    states, ep_idx, frame_idx, task_idx = load_sorted(args.dataset)
    chain = load_chain(args.urdf)

    q = states[:, :7]
    # 末端位置：复用 FK（只算末尾矩阵）
    from analyze_cartesian_space import fk_batch
    palm = fk_batch(np.deg2rad(-q[:, :6]), chain)[:, :3, 3]

    mean, std, basis, explained, cum3 = pca_basis(q)
    pc = ((q - mean) / np.std(q, axis=0)) @ basis.T

    # 重建 episodes（与 build_workspace_viz 一致）
    from build_workspace_viz import TASK_INDEX_TO_ID
    episodes = []
    for ep in np.unique(ep_idx):
        m = ep_idx == ep
        start = int(np.flatnonzero(m)[0])
        tid = TASK_INDEX_TO_ID[int(task_idx[m][0])]
        episodes.append({"ep": int(ep), "taskId": tid, "start": start, "len": int(m.sum())})
    episodes.sort(key=lambda e: e["ep"])
    reps = pick_episodes(episodes)

    task_id_to_num = {t: i for i, t in enumerate(TASK_ORDER)}
    frame_task = np.zeros(len(q), dtype=int)
    for e in episodes:
        frame_task[e["start"]: e["start"] + e["len"]] = task_id_to_num[e["taskId"]]

    colors = [TASK_COLOR[t] for t in TASK_ORDER]

    # ---------------- overview ----------------
    fig = plt.figure(figsize=(18, 8.6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    rng = np.random.default_rng(0)
    for ti, tid in enumerate(TASK_ORDER):
        idx = np.flatnonzero(frame_task == ti)
        if len(idx) > 4000:
            idx = rng.choice(idx, 4000, replace=False)
        ax1.scatter(palm[idx, 0], palm[idx, 1], palm[idx, 2], s=1.2, alpha=0.12, color=colors[ti])
        ax2.scatter(pc[idx, 0], pc[idx, 1], pc[idx, 2], s=1.2, alpha=0.12, color=colors[ti])
        e = reps.get(tid)
        if e:
            sl = slice(e["start"], e["start"] + e["len"])
            ax1.plot(palm[sl, 0], palm[sl, 1], palm[sl, 2], color=colors[ti], lw=1.1, alpha=0.95)
            ax2.plot(pc[sl, 0], pc[sl, 1], pc[sl, 2], color=colors[ti], lw=1.1, alpha=0.95)

    # 全局包络盒
    box = np.asarray(CART_GUARD_BOX, dtype=float)
    lo = box[[0, 2, 4]]
    hi = box[[1, 3, 5]]
    corners, edges = box_edges(lo, hi)
    for a, b in edges:
        ax1.plot(*zip(corners[a], corners[b]), color="#4f6a8f", lw=0.8, alpha=0.55)

    # 在笛卡尔图里叠加一个任务的三个机械臂姿态
    show = reps.get("C3") or reps.get("C1") or reps.get("B1") or next(iter(reps.values()))
    for frac, alpha in [(0.15, 0.95), (0.50, 0.80), (0.85, 0.65)]:
        fi = show["start"] + int((show["len"] - 1) * frac)
        pts = fk_chain_positions(states[fi, :6], chain)
        ax1.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#2f5597", lw=2.2, alpha=alpha)
        ax1.scatter(pts[1:-1, 0], pts[1:-1, 1], pts[1:-1, 2], s=14, color="#e67700", alpha=alpha, depthshade=False)
        ax1.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], s=30, color="#c92a2a", alpha=alpha, depthshade=False)

    for ax in (ax1, ax2):
        ax.set_box_aspect((np.ptp(palm[:, 0]), np.ptp(palm[:, 1]), np.ptp(palm[:, 2])))
        ax.grid(alpha=0.20)
        ax.view_init(elev=24, azim=-58)
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")
    ax1.set_title("笛卡尔空间：末端点云 + 示教轨迹 + 机械臂姿态", fontsize=11)
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")
    ax2.set_title(f"关节空间 PCA：PC1-3 解释 {cum3:.1f}% 方差", fontsize=11)
    ax2.set_box_aspect((np.ptp(pc[:, 0]), np.ptp(pc[:, 1]), np.ptp(pc[:, 2])))

    handles = [Line2D([], [], color=colors[i], lw=3, label=f"{tid} {TASK_NAME[tid]}")
               for i, tid in enumerate(TASK_ORDER)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("B601 Coffee · 关节空间 / 末端轨迹 / 机械臂姿态", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out1 = os.path.join(args.out_dir, "11_3d_overview.png")
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print("saved", out1)

    # ---------------- animation ----------------
    if args.gif_episode >= 0:
        show = next(e for e in episodes if e["ep"] == args.gif_episode)
    else:
        show = reps.get("C3") or reps.get("C1") or reps.get("B1") or max(episodes, key=lambda e: e["len"])
    start, length = show["start"], show["len"]
    step = max(1, length // 120)
    frames = list(range(0, length, step))
    print(f"GIF episode #{show['ep']} task={show['taskId']} len={length} frames={len(frames)}")

    fig2 = plt.figure(figsize=(14, 6.8))
    axA = fig2.add_subplot(1, 2, 1, projection="3d")
    axB = fig2.add_subplot(1, 2, 2, projection="3d")

    for ti, tid in enumerate(TASK_ORDER):
        idx = np.flatnonzero(frame_task == ti)
        if len(idx) > 2500:
            idx = rng.choice(idx, 2500, replace=False)
        axA.scatter(palm[idx, 0], palm[idx, 1], palm[idx, 2], s=1.0, alpha=0.16, color=colors[ti])
        axB.scatter(pc[idx, 0], pc[idx, 1], pc[idx, 2], s=1.0, alpha=0.16, color=colors[ti])
    for a, b in edges:
        axA.plot(*zip(corners[a], corners[b]), color="#4f6a8f", lw=0.7, alpha=0.45)

    axA.set_box_aspect((np.ptp(palm[:, 0]), np.ptp(palm[:, 1]), np.ptp(palm[:, 2])))
    axB.set_box_aspect((np.ptp(pc[:, 0]), np.ptp(pc[:, 1]), np.ptp(pc[:, 2])))
    for ax in (axA, axB):
        ax.grid(alpha=0.20)
        ax.view_init(elev=24, azim=-58)
    axA.set_xlabel("x (m)"); axA.set_ylabel("y (m)"); axA.set_zlabel("z (m)")
    axA.set_title("笛卡尔：机械臂 + 末端轨迹")
    axB.set_xlabel("PC1"); axB.set_ylabel("PC2"); axB.set_zlabel("PC3")
    axB.set_title("关节空间 PCA 轨迹")

    link_lines = [axA.plot([], [], [], color="#2f5597", lw=2.4)[0] for _ in range(7)]
    joint_scat = axA.scatter([], [], [], s=20, color="#e67700", depthshade=False)
    ee_scat = axA.scatter([], [], [], s=48, color="#c92a2a", depthshade=False)
    trailA = axA.plot([], [], [], color="#d9480f", lw=2.0)[0]
    trailB = axB.plot([], [], [], color="#d9480f", lw=2.0)[0]
    markerB = axB.scatter([], [], [], s=48, color="#c92a2a", depthshade=False)

    sl_palm = palm[start:start + length]
    axA.auto_scale_xyz(sl_palm[:, 0], sl_palm[:, 1], sl_palm[:, 2])
    axA.set_xlim(np.percentile(palm[:, 0], [0.05, 99.95]))
    axA.set_ylim(np.percentile(palm[:, 1], [0.05, 99.95]))
    axA.set_zlim(0, np.percentile(palm[:, 2], 99.95))
    sl_pc = pc[start:start + length]
    axB.set_xlim(np.percentile(pc[:, 0], [0.05, 99.95]))
    axB.set_ylim(np.percentile(pc[:, 1], [0.05, 99.95]))
    axB.set_zlim(np.percentile(pc[:, 2], [0.05, 99.95]))

    title = fig2.suptitle("", fontsize=11)

    def update(k):
        fi = frames[k]
        gi = start + fi
        pts = fk_chain_positions(states[gi, :6], chain)
        for li in range(7):
            link_lines[li].set_data_3d(
                [pts[li, 0], pts[li + 1, 0]], [pts[li, 1], pts[li + 1, 1]], [pts[li, 2], pts[li + 1, 2]]
            )
        joint_scat._offsets3d = (pts[1:-1, 0], pts[1:-1, 1], pts[1:-1, 2])
        ee_scat._offsets3d = ([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]])
        trailA.set_data_3d(sl_palm[:fi + 1, 0], sl_palm[:fi + 1, 1], sl_palm[:fi + 1, 2])
        trailB.set_data_3d(sl_pc[:fi + 1, 0], sl_pc[:fi + 1, 1], sl_pc[:fi + 1, 2])
        markerB._offsets3d = ([sl_pc[fi, 0]], [sl_pc[fi, 1]], [sl_pc[fi, 2]])
        title.set_text(
            f"#{show['ep']} {show['taskId']} {TASK_NAME[show['taskId']]}  frame {fi}/{length - 1}  "
            f"EE=({pts[-1,0]:.3f},{pts[-1,1]:.3f},{pts[-1,2]:.3f})m"
        )
        return link_lines + [joint_scat, ee_scat, trailA, trailB, markerB, title]

    anim = FuncAnimation(fig2, update, frames=len(frames), interval=1000 / 15, blit=False)
    out2 = os.path.join(args.out_dir, "12_3d_animation.gif")
    anim.save(out2, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig2)
    print("saved", out2, f"{os.path.getsize(out2)/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
