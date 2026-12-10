#!/usr/bin/env python3
"""用 B601-RS URDF 对数据集做正运动学，统计夹爪末端笛卡尔空间分布。

坐标/角度约定：
  * 数据集 observation.state / action 是 policy 坐标（度）；
  * 驱动 send_action 会乘 joint_directions（当前全 -1.0）得到电机坐标，
    URDF 的 q 与电机坐标一致，所以这里取 q = -state(deg) 转弧度；
  * 输出位置在 URDF base_link 坐标系（米），不是世界坐标。

用法：
  python analyze_cartesian_space.py \
      --dataset /home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510 \
      --urdf /path/to/00-arm-rs_asm-v3.urdf \
      --out-dir ./figs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

from analyze_joint_space import TASK_SHORT, TASK_TO_AGENT_ID, load_dataset

CHAIN = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "j_gripper_end"]
# juliet: gripper_end 坐标系下两指根部中点（两指 x 均为 -0.041939）
GRASP_CENTER_IN_PALM = np.array([-0.041939, 0.0, 0.0, 1.0])
MARGIN_M = 0.02


def _rpy_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _origin_mat(xyz, rpy) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rpy_mat(*rpy)
    m[:3, 3] = xyz
    return m


def load_chain(urdf_path: str) -> dict:
    root = ET.parse(urdf_path).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(x) for x in o.get("xyz").split()], float) if o is not None and o.get("xyz") else np.zeros(3)
        rpy = np.array([float(x) for x in o.get("rpy").split()], float) if o is not None and o.get("rpy") else np.zeros(3)
        ax = j.find("axis")
        axis = np.array([float(x) for x in ax.get("xyz").split()], float) if ax is not None and ax.get("xyz") else np.zeros(3)
        joints[j.get("name")] = (j.get("type"), xyz, rpy, axis)
    return joints


def _rodrigues_batch(axis: np.ndarray, q: np.ndarray) -> np.ndarray:
    """axis (3,) + q (N,) -> R (N,3,3)，绕固定单位轴旋转。"""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    k2 = k @ k
    return np.eye(3)[None] + np.sin(q)[:, None, None] * k[None] + (1 - np.cos(q))[:, None, None] * k2[None]


def fk_batch(q: np.ndarray, joints: dict) -> np.ndarray:
    """q (N,6) 弧度 -> gripper_end 位姿 (N,4,4)。"""
    n = len(q)
    m = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    qi = 0
    for name in CHAIN:
        typ, xyz, rpy, axis = joints[name]
        m = m @ _origin_mat(xyz, rpy)[None]
        if typ != "fixed":
            r = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
            r[:, :3, :3] = _rodrigues_batch(axis, q[:, qi])
            m = m @ r
            qi += 1
    return m


def ee_stats(p: np.ndarray, z_axis: np.ndarray, tasks: np.ndarray) -> dict:
    out = {}
    names = ["x", "y", "z"]
    for i, n in enumerate(names):
        v = p[:, i]
        lo, hi = np.percentile(v, [0.1, 99.9])
        out[n] = {
            "data_p0.1_p99.9": [round(float(lo), 4), round(float(hi), 4)],
            "soft_box": [round(float(lo - MARGIN_M), 4), round(float(hi + MARGIN_M), 4)],
            "min_max": [round(float(v.min()), 4), round(float(v.max()), 4)],
            "span_m": round(float(hi - lo), 4),
        }
    angle = np.degrees(np.arccos(np.clip(z_axis[:, 2], -1, 1)))
    out["approach_angle_deg"] = {
        "p0.1_p99.9": [round(float(np.percentile(angle, 0.1)), 2), round(float(np.percentile(angle, 99.9)), 2)],
        "p99": round(float(np.percentile(angle, 99)), 2),
        "max": round(float(angle.max()), 2),
    }
    dist = np.linalg.norm(p, axis=1)
    out["distance_from_base_m"] = {
        "p0.1_p99.9": [round(float(np.percentile(dist, 0.1)), 4), round(float(np.percentile(dist, 99.9)), 4)],
        "max": round(float(dist.max()), 4),
    }
    per_task = {}
    for t in np.unique(tasks):
        m = tasks == t
        entry = {"frames": int(m.sum())}
        for i, n in enumerate(names):
            v = p[m, i]
            lo, hi = np.percentile(v, [0.1, 99.9])
            entry[n] = {
                "data_p0.1_p99.9": [round(float(lo), 4), round(float(hi), 4)],
                "soft_box": [round(float(lo - MARGIN_M), 4), round(float(hi + MARGIN_M), 4)],
            }
        ang = np.degrees(np.arccos(np.clip(z_axis[m, 2], -1, 1)))
        entry["approach_angle_p99_deg"] = round(float(np.percentile(ang, 99)), 2)
        per_task[TASK_TO_AGENT_ID.get(int(t), f"task{int(t)}")] = entry
    out["per_task"] = per_task
    return out


def speed_stats(p: np.ndarray, episodes: np.ndarray, tasks: np.ndarray) -> dict:
    parts, labels = [], []
    for ep in np.unique(episodes):
        m = episodes == ep
        q = p[m]
        if len(q) > 1:
            parts.append(np.linalg.norm(np.diff(q, axis=0), axis=1))
            labels.append(tasks[m][0])
    d = np.concatenate(parts)
    out = {
        "step_m_per_frame": {
            "p50": round(float(np.percentile(d, 50)), 5),
            "p99": round(float(np.percentile(d, 99)), 5),
            "p99.9": round(float(np.percentile(d, 99.9)), 5),
            "max": round(float(d.max()), 5),
        },
        "speed_m_per_s_at_30fps": {
            "p99": round(float(np.percentile(d, 99) * 30), 3),
            "p99.9": round(float(np.percentile(d, 99.9) * 30), 3),
            "max": round(float(d.max() * 30), 3),
            "suggested_limit": 0.45,
        },
    }
    per_task = {}
    for t in np.unique(tasks):
        sub = []
        for ep in np.unique(episodes[tasks == t]):
            m = (episodes == ep) & (tasks == t)
            q = p[m]
            if len(q) > 1:
                sub.append(np.linalg.norm(np.diff(q, axis=0), axis=1) * 30)
        if not sub:
            continue
        s = np.concatenate(sub)
        per_task[TASK_TO_AGENT_ID.get(int(t), f"task{int(t)}")] = {
            "p99_m_per_s": round(float(np.percentile(s, 99)), 3),
            "p99.9_m_per_s": round(float(np.percentile(s, 99.9)), 3),
            "max_m_per_s": round(float(s.max()), 3),
        }
    out["per_task"] = per_task
    return out


def plot_workspace_3d(p: np.ndarray, tasks: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    for t in np.unique(tasks):
        idx = np.flatnonzero(tasks == t)
        if len(idx) > 5000:
            idx = rng.choice(idx, 5000, replace=False)
        ax.scatter(p[idx, 0], p[idx, 1], p[idx, 2], s=1.5, alpha=0.25, color=colors[int(t) % 6],
                   label=TASK_SHORT.get(int(t), str(t)))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("Gripper end (palm) workspace, URDF base frame")
    ax.legend(markerscale=6, fontsize=8, loc="upper left")
    try:
        ax.set_box_aspect((np.ptp(p[:, 0]), np.ptp(p[:, 1]), np.ptp(p[:, 2])))
    except Exception:
        pass
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_projections(p: np.ndarray, tasks: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    planes = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (i, k, ni, nk) in zip(axes, planes):
        for t in np.unique(tasks):
            idx = np.flatnonzero(tasks == t)
            if len(idx) > 5000:
                idx = rng.choice(idx, 5000, replace=False)
            ax.scatter(p[idx, i], p[idx, k], s=2, alpha=0.25, color=colors[int(t) % 6])
        ax.set_xlabel(f"{ni} (m)")
        ax.set_ylabel(f"{nk} (m)")
        ax.set_title(f"{ni}-{nk} plane")
        ax.grid(alpha=0.25)
        ax.axis("equal")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=colors[int(t) % 6], label=TASK_SHORT.get(int(t), str(t)))
        for t in np.unique(tasks)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Gripper end workspace projections (URDF base frame)", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_hist(p: np.ndarray, z_axis: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angle = np.degrees(np.arccos(np.clip(z_axis[:, 2], -1, 1)))
    dist = np.linalg.norm(p, axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    items = [
        (p[:, 0], "x (m)", "x"),
        (p[:, 1], "y (m)", "y"),
        (p[:, 2], "z (m)", "z"),
        (dist, "distance from base (m)", "distance"),
        (angle, "tool approach angle from vertical (deg)", "approach angle"),
        (z_axis[:, 2], "tool z-axis dot world z", "tool z"),
    ]
    for ax, (v, label, title) in zip(axes.flat, items):
        ax.hist(v, bins=100, color="#4C78A8", alpha=0.85)
        if title in ("x", "y", "z", "distance"):
            lo, hi = np.percentile(v, [0.1, 99.9])
        elif title == "approach angle":
            lo, hi = np.percentile(v, [0.1, 99.9])
        else:
            lo, hi = np.percentile(v, [0.1, 99.9])
        ax.axvline(lo, color="#E45756", ls="--", lw=1.1, label=f"P0.1 {lo:.2f}")
        ax.axvline(hi, color="#E45756", ls="--", lw=1.1, label=f"P99.9 {hi:.2f}")
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_ylabel("frames")
        ax.legend(fontsize=7)
    fig.suptitle("Gripper end Cartesian statistics (257 episodes)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_task_ranges(p: np.ndarray, tasks: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    names = ["x", "y", "z"]
    for i, (ax, n) in enumerate(zip(axes, names)):
        for row, t in enumerate(np.unique(tasks)):
            v = p[tasks == t, i]
            lo, hi = np.percentile(v, [0.1, 99.9])
            ax.plot([lo, hi], [row, row], color="#4C78A8", lw=5, solid_capstyle="butt")
            ax.text(hi + 0.005, row, f"{hi:.2f}", va="center", fontsize=7)
        ax.set_yticks(range(len(np.unique(tasks))),
                      [TASK_SHORT.get(int(t), str(t)) for t in np.unique(tasks)], fontsize=8)
        ax.set_title(f"{n} range (P0.1~P99.9)")
        ax.set_xlabel(f"{n} (m)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Per-subtask Cartesian envelope", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "figs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _actions, states, episodes, tasks = load_dataset(args.dataset)
    joints = load_chain(args.urdf)

    # policy 坐标 -> 电机坐标 -> URDF 弧度
    q = np.deg2rad(-states[:, :6])
    m = fk_batch(q, joints)
    palm = m[:, :3, 3]
    grasp = (m[:, :3, :3] @ GRASP_CENTER_IN_PALM[:3]) + m[:, :3, 3]
    z_axis = m[:, :3, 2]

    data = {
        "dataset": os.path.abspath(args.dataset),
        "urdf": os.path.abspath(args.urdf),
        "frame": "URDF base_link, meters; q = -observation.state (policy deg) -> motor rad",
        "palm": ee_stats(palm, z_axis, tasks),
        "grasp_center": ee_stats(grasp, z_axis, tasks),
        "cartesian_speed": speed_stats(grasp, episodes, tasks),
        "note": "palm=gripper_end 原点；grasp_center=两指根部中点（palm 沿 -x 4.19cm）",
    }
    with open(os.path.join(args.out_dir, "ee_workspace_suggestion.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)

    print("=== gripper_end (palm) ===")
    for n in ("x", "y", "z"):
        e = data["palm"][n]
        print(f"  {n}: data={e['data_p0.1_p99.9']} soft={e['soft_box']} span={e['span_m']}m")
    print("  approach angle:", data["palm"]["approach_angle_deg"])
    print("  distance:", data["palm"]["distance_from_base_m"])
    print("=== grasp center ===")
    for n in ("x", "y", "z"):
        e = data["grasp_center"][n]
        print(f"  {n}: data={e['data_p0.1_p99.9']}")
    print("=== cartesian speed ===", data["cartesian_speed"]["step_m_per_frame"],
          data["cartesian_speed"]["speed_m_per_s_at_30fps"])
    print("=== per-task (palm) ===")
    for tid, e in data["palm"]["per_task"].items():
        print(f"  {tid}: x{e['x']['soft_box']} y{e['y']['soft_box']} z{e['z']['soft_box']} "
              f"approach_p99={e['approach_angle_p99_deg']}")

    plot_workspace_3d(palm, tasks, os.path.join(args.out_dir, "06_ee_workspace_3d.png"))
    plot_projections(palm, tasks, os.path.join(args.out_dir, "07_ee_projections.png"))
    plot_hist(palm, z_axis, os.path.join(args.out_dir, "08_ee_hist.png"))
    plot_task_ranges(palm, tasks, os.path.join(args.out_dir, "09_ee_task_ranges.png"))

    # 速度直方图
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parts = []
    for ep in np.unique(episodes):
        sel = episodes == ep
        pp = grasp[sel]
        if len(pp) > 1:
            parts.append(np.linalg.norm(np.diff(pp, axis=0), axis=1))
    d = np.concatenate(parts)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(d, bins=120, color="#54A24B", alpha=0.85)
    for p, c, label in [(99, "#E45756", "P99"), (99.9, "#B279A2", "P99.9")]:
        ax.axvline(np.percentile(d, p), color=c, ls="--", lw=1.2, label=f"{label} {np.percentile(d, p):.4f} m")
    ax.set_title("Gripper-end Cartesian step per frame (grasp center)")
    ax.set_xlabel("|p[t]-p[t-1]| (m/frame @30Hz)")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "10_ee_speed.png"), dpi=130)
    plt.close(fig)

    print(f"图与 JSON 已写入 {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
