#!/usr/bin/env python3
"""统计 B601 coffee-expo 数据集的关节空间分布，输出安全护栏候选阈值与分布图。

用法（需带 pandas/pyarrow/matplotlib 的环境）：
  python analyze_joint_space.py \
      --dataset /home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510 \
      --out-dir ./figs

坐标约定：全部使用数据集 action 的 policy 坐标（度）。运行时
robot.send_action 会先乘 joint_directions（当前全为 -1.0）再裁硬件 joint_limits，
因此硬件限位在 policy 坐标下是 joint_limits 取负并交换上下界。
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]

# 运行时 joint_directions 全为 -1.0；硬件限位（电机坐标）→ policy 坐标
JOINT_DIRECTIONS = {j: -1.0 for j in JOINTS}
HARD_LIMITS_MOTOR = {
    "shoulder_pan": (-145.0, 145.0),
    "shoulder_lift": (0.0, 170.0),
    "elbow_flex": (0.0, 200.0),
    "wrist_flex": (-80.0, 90.0),
    "wrist_yaw": (-90.0, 90.0),
    "wrist_roll": (-130.0, 130.0),
    "gripper": (0.0, 270.0),
}

TASK_SHORT = {
    0: "0 place area2",
    1: "1 pick empty",
    2: "2 hot water",
    3: "3 place area1",
    4: "4 americano",
    5: "5 place area3",
}
# 数据集 task_index → coffee agent 子任务 ID（按 prompt 逐字对应）
TASK_TO_AGENT_ID = {
    1: "A1",  # pick empty cup -> drip tray
    2: "B1",  # hot water
    4: "B2",  # americano
    3: "C1",  # cup -> area1
    0: "C2",  # cup -> area2
    5: "C3",  # cup -> area3
}


def hard_limits_policy() -> dict[str, tuple[float, float]]:
    out = {}
    for j in JOINTS:
        lo, hi = HARD_LIMITS_MOTOR[j]
        d = JOINT_DIRECTIONS[j]
        a, b = lo * d, hi * d
        out[j] = (min(a, b), max(a, b))
    return out


def load_dataset(root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
    if not files:
        raise SystemExit(f"没有找到 parquet: {root}")
    actions, states, episodes, tasks = [], [], [], []
    for f in files:
        df = pd.read_parquet(f, columns=["action", "observation.state", "episode_index", "task_index"])
        actions.append(np.stack(df["action"].values))
        states.append(np.stack(df["observation.state"].values))
        episodes.append(df["episode_index"].values)
        tasks.append(df["task_index"].values)
    return (
        np.concatenate(actions).astype(np.float64),
        np.concatenate(states).astype(np.float64),
        np.concatenate(episodes),
        np.concatenate(tasks),
    )


def step_deltas(actions: np.ndarray, episodes: np.ndarray) -> np.ndarray:
    parts = []
    for ep in np.unique(episodes):
        q = actions[episodes == ep]
        if len(q) > 1:
            parts.append(np.abs(np.diff(q, axis=0)))
    return np.concatenate(parts)


def _one_envelope(q, dq, hard_j):
    lo, hi = np.percentile(q, [0.1, 99.9])
    span = hi - lo
    margin = max(2.0, 0.05 * span)
    soft_lo = max(hard_j[0], lo - margin)
    soft_hi = min(hard_j[1], hi + margin)
    step = max(2.0, 1.2 * np.percentile(dq, 99.9), np.percentile(dq, 99.99))
    return {
        "data_p0.1_p99.9": [round(float(lo), 2), round(float(hi), 2)],
        "soft_corridor": [round(float(soft_lo), 2), round(float(soft_hi), 2)],
        "margin_deg": round(float(margin), 2),
        "data_span_deg": round(float(span), 2),
        "step_limit_deg_per_frame": round(float(step), 3),
        "step_p99.9": round(float(np.percentile(dq, 99.9)), 3),
        "step_max": round(float(dq.max()), 3),
    }


def build_thresholds(
    actions: np.ndarray, deltas: np.ndarray, tasks: np.ndarray, episodes: np.ndarray
) -> dict:
    hard = hard_limits_policy()
    env = {}
    for i, j in enumerate(JOINTS):
        e = _one_envelope(actions[:, i], deltas[:, i], hard[j])
        step = e["step_limit_deg_per_frame"]
        if j == "gripper":
            step = max(20.0, step)
        e.update(
            {
                "hard_policy": [round(hard[j][0], 2), round(hard[j][1], 2)],
                "step_limit_deg_per_frame": round(float(step), 3),
                "step_limit_deg_per_s": round(float(step * 30.0), 1),
            }
        )
        env[j] = e

    # 每个子任务单独一套包络（agent 运行时知道当前 A1/B1/...，可选更紧的护栏）
    per_task = {}
    for t in np.unique(tasks):
        q = actions[tasks == t]
        dq = step_deltas(q, episodes[tasks == t])
        per_task[TASK_TO_AGENT_ID.get(int(t), f"task{int(t)}")] = {
            j: _one_envelope(q[:, i], dq[:, i], hard[j]) for i, j in enumerate(JOINTS)
        }
    return {"global": env, "per_task": per_task}


def plot_hist(actions: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hard = hard_limits_policy()
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, j in enumerate(JOINTS):
        ax = axes.flat[i]
        v = actions[:, i]
        ax.hist(v, bins=120, color="#4C78A8", alpha=0.85)
        lo, hi = np.percentile(v, [0.1, 99.9])
        ax.axvline(lo, color="#E45756", ls="--", lw=1.2, label=f"P0.1 {lo:.1f}")
        ax.axvline(hi, color="#E45756", ls="--", lw=1.2, label=f"P99.9 {hi:.1f}")
        hv = hard[j]
        ax.axvline(hv[0], color="black", ls=":", lw=1.0, label=f"hard {hv[0]:.0f}")
        ax.axvline(hv[1], color="black", ls=":", lw=1.0, label=f"hard {hv[1]:.0f}")
        ax.set_title(j, fontsize=11)
        ax.set_xlabel("action (deg, policy frame)")
        ax.set_ylabel("frames")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Joint action distribution (257 episodes, 219616 frames)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_pairs(actions: np.ndarray, tasks: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [
        (0, 1, "shoulder_pan", "shoulder_lift"),
        (1, 2, "shoulder_lift", "elbow_flex"),
        (1, 3, "shoulder_lift", "wrist_flex"),
        (3, 4, "wrist_flex", "wrist_yaw"),
        (4, 5, "wrist_yaw", "wrist_roll"),
        (0, 2, "shoulder_pan", "elbow_flex"),
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (i, k, ni, nk) in zip(axes.flat, pairs):
        for t in np.unique(tasks):
            m = tasks == t
            idx = np.flatnonzero(m)
            if len(idx) > 4000:
                idx = rng.choice(idx, 4000, replace=False)
            ax.scatter(actions[idx, i], actions[idx, k], s=2, alpha=0.25, color=colors[int(t) % 6])
        ax.set_xlabel(f"{ni} (deg)")
        ax.set_ylabel(f"{nk} (deg)")
        ax.set_title(f"{ni} vs {nk}")
        ax.grid(alpha=0.25)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=colors[int(t) % 6], label=TASK_SHORT.get(int(t), str(t)))
        for t in np.unique(tasks)
    ]
    fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Joint-space projections colored by subtask", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_velocity(deltas: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, j in enumerate(JOINTS):
        ax = axes.flat[i]
        v = deltas[:, i]
        ax.hist(v, bins=np.linspace(0, max(0.5, np.percentile(v, 99.99)), 100),
                color="#54A24B", alpha=0.85)
        p = np.percentile(v, [99.9, 99.99])
        ax.axvline(p[0], color="#E45756", ls="--", lw=1.2, label=f"P99.9 {p[0]:.2f}")
        ax.axvline(p[1], color="#B279A2", ls="--", lw=1.0, label=f"P99.99 {p[1]:.2f}")
        ax.set_title(j, fontsize=11)
        ax.set_xlabel("|action[t]-action[t-1]| (deg/frame @30Hz)")
        ax.set_ylabel("count")
        ax.legend(fontsize=7)
    fig.suptitle("Per-frame action step distribution (episode-local deltas)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_corr(actions: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = np.corrcoef(actions.T)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(c, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(JOINTS)), JOINTS, rotation=45, ha="right")
    ax.set_yticks(range(len(JOINTS)), JOINTS)
    for i in range(len(JOINTS)):
        for k in range(len(JOINTS)):
            ax.text(k, i, f"{c[i, k]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c[i, k]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Joint action correlation")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_task_ranges(actions: np.ndarray, tasks: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, j in enumerate(JOINTS):
        ax = axes.flat[i]
        for row, t in enumerate(np.unique(tasks)):
            v = actions[tasks == t, i]
            lo, hi = np.percentile(v, [0.1, 99.9])
            ax.plot([lo, hi], [row, row], color="#4C78A8", lw=4, solid_capstyle="butt")
            ax.plot([v.min(), v.max()], [row, row], color="#4C78A8", lw=1, alpha=0.6)
            ax.text(hi, row, f" {hi:.0f}", va="center", fontsize=7)
        ax.set_yticks(range(len(np.unique(tasks))),
                      [TASK_SHORT.get(int(t), str(t)) for t in np.unique(tasks)], fontsize=8)
        ax.set_title(j, fontsize=11)
        ax.set_xlabel("action (deg)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Per-subtask demonstrated envelope (bar=P0.1~P99.9, line=min~max)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "figs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    actions, _states, episodes, tasks = load_dataset(args.dataset)
    deltas = step_deltas(actions, episodes)
    thresholds = build_thresholds(actions, deltas, tasks, episodes)
    env = thresholds["global"]

    print(f"frames={len(actions)} episodes={len(np.unique(episodes))} tasks={len(np.unique(tasks))}")
    print(f"{'joint':16s}{'soft_corridor':>24s}{'hard_policy':>22s}{'step/frame':>12s}{'step/s':>9s}")
    for j in JOINTS:
        e = env[j]
        print(
            f"{j:16s}[{e['soft_corridor'][0]:8.2f},{e['soft_corridor'][1]:8.2f}]"
            f"[{e['hard_policy'][0]:8.1f},{e['hard_policy'][1]:8.1f}]"
            f"{e['step_limit_deg_per_frame']:12.2f}{e['step_limit_deg_per_s']:9.0f}"
        )

    print("\nPer-subtask soft corridor:")
    print(f"{'task':6s}" + "".join(f"{j[:10]:>22s}" for j in JOINTS))
    for tid, e in thresholds["per_task"].items():
        cells = []
        for j in JOINTS:
            lo, hi = e[j]["soft_corridor"]
            cells.append(f"[{lo:7.1f},{hi:7.1f}]")
        print(f"{tid:6s}" + "".join(cells))

    with open(os.path.join(args.out_dir, "guardrail_suggestion.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": os.path.abspath(args.dataset),
                "frames": int(len(actions)),
                "episodes": int(len(np.unique(episodes))),
                "frame": "action_policy_deg",
                "joint_directions": JOINT_DIRECTIONS,
                "joints": env,
                "per_task": thresholds["per_task"],
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    plot_hist(actions, os.path.join(args.out_dir, "01_joint_hist.png"))
    plot_pairs(actions, tasks, os.path.join(args.out_dir, "02_joint_pairs.png"))
    plot_velocity(deltas, os.path.join(args.out_dir, "03_velocity_hist.png"))
    plot_corr(actions, os.path.join(args.out_dir, "04_correlation.png"))
    plot_task_ranges(actions, tasks, os.path.join(args.out_dir, "05_task_ranges.png"))
    print(f"图与阈值已写入 {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
