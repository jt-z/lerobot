#!/usr/bin/env python3
"""把 B601 从臂摆到某个任务的「真实首帧位姿」（关节空间线性 ramp，不用 IK）。

为什么这么做：pi05 的策略是闭环，但**起手姿态必须在训练分布内**。这批 touch 数据的起始位姿
跨集极差 43.6°，随手一摆很容易落到分布外；这里直接用该任务某条真实 episode 的首帧关节角，
偏差只有 1–3°。

安全约束（都不可绕过，除非显式 --force）：
  - 单关节变化 > 30° 拒执行（防手抖输入一个离谱位姿）
  - 夹爪按最短弧走（0/360 环绕）

⚠️ 跨进程接管不可靠：本脚本断开后手臂虽然保持上电，但下一个进程 connect() 时
   configure() 会 bus.disable_all() 再 enable_all()，手臂若不在零位会直接掉下来。
   正式流程用 prime_entry.py（同一进程内 connect → ramp → 策略），本脚本留给
   单独摆位、排查、--dry-run 看计划。

用法：
  # 直接给 7 个角度
  python prime_to_task_pose.py --pose "-4.86,-44.65,-57.50,17.64,-10.85,-1.01,-0.11"
  # 按任务文本从 pose 表查
  python prime_to_task_pose.py --task "Use the gripper tip to select Lungo on the coffee machine panel."
  # 只看计划不动手
  python prime_to_task_pose.py --task "..." --dry-run
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_POSES = HERE / "task_start_poses.tsv"


def parse_poses(path: Path):
    rows = {}
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            text = parts[-1]
            pose = [float(x) for x in parts[2:9]]
            rows[text] = dict(task_index=int(parts[0]), episode=int(parts[1]), pose=pose)
    return rows


def build_robot(can_port: str, with_cams: bool):
    from lerobot_robot_seeed_b601.config_seeed_b601_rs_follower import SeeedB601RSFollowerConfig
    from lerobot.robots import make_robot_from_config

    cams = {}
    if with_cams:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        paths = {
            "hand": "/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2609010-video-index0",
            "front": "/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2608006-video-index0",
            "top": "/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2610057-video-index0",
        }
        cams = {n: OpenCVCameraConfig(index_or_path=p, width=640, height=480, fps=30, fourcc="MJPG")
                for n, p in paths.items()}
    cfg = SeeedB601RSFollowerConfig(port=can_port, can_adapter="socketcan", id="follower",
                                    cameras=cams, joint_directions={j: -1.0 for j in
                                        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                         "wrist_yaw", "wrist_roll", "gripper"]},
                                    gravity_compensation=True)
    return make_robot_from_config(cfg)


def joint_names(robot):
    names = [k[:-4] for k in robot.action_features if k.endswith(".pos")]
    return names if len(names) == 7 else ["shoulder_pan", "shoulder_lift", "elbow_flex",
                                          "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]


def state_vec(obs, names):
    return np.asarray([float(obs[f"{n}.pos"]) for n in names], dtype=np.float32)


def ramp_to_pose(robot, target, *, steps: int, fps: float, max_delta: float, force: bool) -> int:
    """把已连接的 robot 从当前姿态插值到 target（策略坐标系，度）。

    返回 0 = 到位；2 = 被单关节限幅拦下（没动臂）。
    推理进程内的接管（prime_entry.py）也走这一份，避免两处逻辑不一致。
    """
    names = joint_names(robot)
    s0 = state_vec(robot.get_observation(), names)
    delta = target - s0
    delta[-1] = ((target[-1] - s0[-1] + 180.0) % 360.0) - 180.0      # 夹爪最短弧
    print("当前关节角  : " + " ".join(f"{v:7.2f}" for v in s0))
    print("需要的变化  : " + " ".join(f"{v:7.2f}" for v in delta))
    if np.abs(delta).max() > max_delta and not force:
        print(f"❌ 单关节要动 {np.abs(delta).max():.1f}° > {max_delta}°，拒绝执行（确认无误加 --force）")
        return 2

    for k in range(1, steps + 1):
        s = s0 + delta * (k / steps)
        # get_observation 与 send_action 都乘同一份 joint_directions，s 已是驱动输入坐标，
        # 不能再取反（取反会被 joint_limits 裁到 0，手臂会折向零位）。
        robot.send_action({f"{n}.pos": float(s[i]) for i, n in enumerate(names)})
        time.sleep(1.0 / fps)
    time.sleep(0.5)

    s1 = state_vec(robot.get_observation(), names)
    res = np.abs(target - s1)
    print("到位关节角  : " + " ".join(f"{v:7.2f}" for v in s1))
    print(f"残差(最大)  : {res.max():.2f}°（逐关节 " + " ".join(f"{v:.1f}" for v in res) + "）")
    if res.max() > 5.0:
        print("⚠️ 残差偏大：可能在限位/被挡，或关节方向不一致——请人看一眼再跑推理")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=None, help="逗号分隔的 7 个关节角（度）")
    ap.add_argument("--task", default=None, help="任务文本（从 pose 表里查）")
    ap.add_argument("--poses-file", type=Path, default=DEFAULT_POSES)
    ap.add_argument("--port", default="can0")
    ap.add_argument("--steps", type=int, default=90, help="插值步数（30fps 下 90 步 ≈ 3 s）")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--max-delta", type=float, default=30.0, help="单关节最大允许变化（度）")
    ap.add_argument("--force", action="store_true", help="忽略单关节 30° 限制")
    ap.add_argument("--no-hold", action="store_true", help="断开时松扭矩/回零（默认保持上电不动）")
    ap.add_argument("--with-cams", action="store_true", help="连接时同时打开三路相机（默认不开）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不连机器人")
    args = ap.parse_args()

    if args.pose:
        target = np.asarray([float(x) for x in args.pose.split(",")], dtype=np.float32)
        src = "命令行 --pose"
    elif args.task:
        rows = parse_poses(args.poses_file)
        hit = rows.get(args.task)
        if not hit:
            print(f"❌ pose 表里没有这条任务文本：{args.task}\n   表：{args.poses_file}")
            return 3
        target = np.asarray(hit["pose"], dtype=np.float32)
        src = f"任务文本 → episode {hit['episode']}（task_index {hit['task_index']}）"
    else:
        print("❌ 需要 --pose 或 --task")
        return 3
    if target.shape != (7,):
        print(f"❌ 需要 7 个关节角，收到 {target.shape[0]} 个")
        return 3

    print(f"目标位姿来源: {src}")
    print("目标关节角  : " + " ".join(f"{v:7.2f}" for v in target))
    if args.dry_run:
        print("--dry-run：不连接机器人")
        return 0

    robot = build_robot(args.port, args.with_cams)
    robot.connect()
    try:
        rc = ramp_to_pose(robot, target, steps=args.steps, fps=args.fps,
                          max_delta=args.max_delta, force=args.force)
        if rc != 0:
            return rc

        if args.no_hold:
            print("--no-hold：断开将回零并松扭矩")
        else:
            # 保持上电：不回零、不松扭矩。注意跨进程接管并不可靠——推理进程 connect() 时
            # configure() 会 bus.disable_all() 再 enable_all()，手臂若不在零位会当场掉下来。
            # 正式流程请用 prime_entry.py（同一进程内 connect → ramp → 策略），
            # 本脚本保留给单独摆位/排查用。
            robot._skip_safe_zero_on_disconnect = True
            try:
                robot.config.disable_torque_on_disconnect = False
            except Exception:
                pass
            print("保持上电：断开后手臂停在目标姿态（不回零/不松扭矩）")
        return 0
    finally:
        try:
            robot.disconnect()
        except Exception as e:
            print(f"⚠️ disconnect 时报错：{e}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
