#!/usr/bin/env python3
"""生成自包含的 3D 可视化 HTML：笛卡尔工作空间 + 关节空间 PCA + 机械臂动画。

用法：
  python build_workspace_viz.py \
      --dataset /home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510 \
      --urdf /path/to/00-arm-rs_asm-v3.urdf \
      --out workspace_3d.html
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)

from analyze_cartesian_space import CHAIN, fk_batch, load_chain  # noqa: E402

# 与常驻 agent 的护栏保持同一组参数；失败时回退到同一默认值
try:
    _AGENT_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "..", "lerobot", "new_auto_coffee"))
    sys.path.insert(0, _AGENT_DIR)
    from cartesian_guard import DEFAULT_BOX as CART_GUARD_BOX  # noqa: E402
except Exception:  # noqa: BLE001
    CART_GUARD_BOX = (0.04, 0.60, -0.14, 0.53, 0.02, 0.47)

TASK_ORDER = ["A1", "B1", "B2", "C1", "C2", "C3"]
TASK_NAME = {
    "A1": "取空杯",
    "B1": "热水",
    "B2": "美式",
    "C1": "放区1",
    "C2": "放区2",
    "C3": "放区3",
}
TASK_COLOR = {
    "A1": "#4C78A8",
    "B1": "#F58518",
    "B2": "#54A24B",
    "C1": "#E45756",
    "C2": "#72B7B2",
    "C3": "#B279A2",
}
# 数据集 task_index -> agent 子任务 ID（与 coffee_task_table.sh 的 prompt 对应）
TASK_INDEX_TO_ID = {1: "A1", 2: "B1", 4: "B2", 3: "C1", 0: "C2", 5: "C3"}


def load_sorted(root: str):
    files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
    if not files:
        raise SystemExit(f"没有找到 parquet: {root}")
    frames = []
    for f in files:
        frames.append(
            pd.read_parquet(
                f,
                columns=["observation.state", "episode_index", "frame_index", "task_index", "index"],
            )
        )
    df = pd.concat(frames, ignore_index=True).sort_values("index").reset_index(drop=True)
    states = np.stack(df["observation.state"].values).astype(np.float64)
    return (
        states,
        df["episode_index"].to_numpy(),
        df["frame_index"].to_numpy(),
        df["task_index"].to_numpy(),
    )


def pca_basis(q: np.ndarray):
    mean = q.mean(axis=0)
    std = q.std(axis=0)
    std[std < 1e-9] = 1.0
    x = (q - mean) / std
    cov = x.T @ x / len(x)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    basis = v[:, :3].T.copy()
    # 固定符号：每行绝对值最大的载荷为正，保证每次生成朝向一致
    for i in range(3):
        j = int(np.argmax(np.abs(basis[i])))
        if basis[i, j] < 0:
            basis[i] *= -1
    explained = (w[:3] / w.sum() * 100).tolist()
    return mean, std, basis, explained, float(w[:3].sum() / w.sum() * 100)


def b64_i16(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<i2").tobytes()).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "workspace_3d.html"))
    ap.add_argument("--stride", type=int, default=3, help="按帧抽样，3 表示 10fps；越小越流畅但文件越大")
    args = ap.parse_args()
    stride = max(1, int(args.stride))

    states, episodes, _frame_index, task_index = load_sorted(args.dataset)
    joints_full = states[:, :7].astype(np.float64)

    # ---- episodes：按 stride 抽样，并把抽样后的帧压成连续数组 ----
    keep: list[int] = []
    ep_list = []
    for ep in np.unique(episodes):
        idx = np.flatnonzero(episodes == ep)
        if len(idx) == 0:
            continue
        idx = idx[::stride]
        task_id = TASK_INDEX_TO_ID[int(task_index[idx[0]])]
        ep_list.append(
            {
                "ep": int(ep),
                "task": TASK_ORDER.index(task_id),
                "taskId": task_id,
                "name": TASK_NAME[task_id],
                "start": len(keep),
                "len": int(len(idx)),
            }
        )
        keep.extend(int(v) for v in idx)
    ep_list.sort(key=lambda e: e["ep"])

    joints = joints_full[np.asarray(keep, dtype=int)]
    n = len(joints)
    chain = load_chain(args.urdf)
    palm = fk_batch(np.deg2rad(-joints[:, :6]), chain)[:, :3, 3]

    # ---- PCA ----
    mean, std, basis, explained, cum3 = pca_basis(joints)

    # ---- URDF metadata for JS FK ----
    urdf_meta = []
    for name in CHAIN:
        typ, xyz, rpy, axis = chain[name]
        urdf_meta.append(
            {
                "name": name,
                "type": typ,
                "xyz": [round(float(v), 7) for v in xyz],
                "rpy": [round(float(v), 7) for v in rpy],
                "axis": [round(float(v), 7) for v in axis],
            }
        )

    # ---- global envelope box ----
    box = np.asarray(CART_GUARD_BOX, dtype=float)
    lo = box[[0, 2, 4]]
    hi = box[[1, 3, 5]]

    tasks = []
    for tid in TASK_ORDER:
        tasks.append(
            {
                "id": tid,
                "name": TASK_NAME[tid],
                "color": TASK_COLOR[tid],
                "count": int(sum(e["len"] for e in ep_list if e["taskId"] == tid)),
            }
        )

    meta = {
        "n_frames": n,
        "fps": 30.0 / stride,
        "stride": stride,
        "dataset": os.path.abspath(args.dataset),
        "urdf": os.path.abspath(args.urdf),
        "frame": "URDF base_link, meters; q = -observation.state(policy deg) -> motor rad",
        "tasks": tasks,
        "episodes": ep_list,
        "pca": {
            "mean": [round(float(v), 4) for v in mean],
            "std": [round(float(v), 4) for v in std],
            "basis": [[round(float(v), 6) for v in row] for row in basis],
            "explained_pct": [round(v, 2) for v in explained],
            "cum3_pct": round(cum3, 2),
        },
        "urdf_chain": urdf_meta,
        "cart_box": {
            "min": [round(float(v), 4) for v in lo],
            "max": [round(float(v), 4) for v in hi],
        },
        "note": "palm=gripper_end 原点；grasp_center 还需沿工具轴前移 4.19cm",
    }

    joints_i16 = np.round(joints * 100).astype("<i2")
    ee_i16 = np.round(palm * 1000).astype("<i2")
    b64 = {"joints": b64_i16(joints_i16), "ee": b64_i16(ee_i16)}

    template_path = os.path.join(HERE, "template.html")
    vendor_three = os.path.join(HERE, "vendor", "three.min.js")
    vendor_orbit = os.path.join(HERE, "vendor", "OrbitControls.js")
    html = open(template_path, encoding="utf-8").read()
    html = html.replace("__META_JSON__", json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    html = html.replace("__B64_JSON__", json.dumps(b64, separators=(",", ":")))
    html = html.replace("<!--THREE_JS-->", "<script>\n" + open(vendor_three, encoding="utf-8").read() + "\n</script>")
    html = html.replace("<!--ORBIT_JS-->", "<script>\n" + open(vendor_orbit, encoding="utf-8").read() + "\n</script>")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"frames={n} episodes={len(ep_list)} stride={stride} fps={30.0/stride:.1f}")
    print(f"PCA explained: {[round(v, 2) for v in explained]}%  cum3={cum3:.2f}%")
    print(f"cart box min={np.round(lo, 3).tolist()} max={np.round(hi, 3).tolist()}")
    print(f"written: {args.out} ({os.path.getsize(args.out) / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
