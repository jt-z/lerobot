#!/usr/bin/env python
"""推理进程内的「摆位 → 交给策略」入口（pi05_lite.py 的替代品，多一步 ramp）。

为什么不能像以前那样先单独跑 prime_to_task_pose.py 再起推理：
  lerobot-rollout 的 robot.connect() 里 configure() 的顺序是
      1) bus.disable_all()                      ← 全部电机失能
      2) 逐个 ensure_mode(MIT / FORCE_POS)（9 次重试）
      3) bus.enable_all()
  手臂停在零位时这段失能窗口无所谓，但摆到任务起点（离零位 40~62°）后再进这一步，
  电机一失能手臂就直接掉下来，后面的策略等于从地面姿态起步。
  所以摆位必须发生在**同一个进程、同一条 CAN 总线**上，且要在 connect() 之后。

本脚本作为 run_pi05_coffee_touch.sh 的 ENTRY_WRAPPER 使用：命令行参数与 lerobot-rollout
完全一致，只在 build_rollout_context() 返回后（机器人已连接、策略尚未跑）插一次 ramp。

环境变量：
  PRIME_TASK        任务文本，从 PRIME_POSES_FILE 里查首帧位姿
  PRIME_POSE        或直接给 7 个逗号分隔的关节角（优先于 PRIME_TASK）
  PRIME_POSES_FILE  task_start_poses.tsv（默认同目录）
  PRIME_STEPS       插值步数（默认 90 ≈ 3s @30fps）
  PRIME_FPS         默认 30
  PRIME_MAX_DELTA   单关节最大允许变化（默认 90°；零位到各任务起点约 40~62°）
  PRIME_FORCE=1     忽略上面的限幅
  LITE_LOAD=1       同 lx/tools/pi05_lite.py，构建期跳过 lm_head（12GB 卡必需）

不设 PRIME_TASK / PRIME_POSE 时本脚本行为与 pi05_lite.py 完全一致。

开了 PI05_ATTN_VIZ=1 时还会额外装载 self_scripts/tools/pi05_attn_viz.py，
把「动作 expert 对文本/图像 token 的注意力」实时画到 Rerun（可选落 MP4），
只在本就该算注意力权重的 eager 路径上取一次引用，不增加前向，默认关闭零开销。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]


def _load_lite():
    """把 lx/tools/pi05_lite.py 当模块加载，复用它的 lm_head 跳过与分段计时。"""
    path = REPO_ROOT / "lx" / "tools" / "pi05_lite.py"
    if not path.exists():
        print(f"⚠️  找不到 {path}，按原生加载（12GB 卡可能 OOM）", flush=True)
        return None
    spec = importlib.util.spec_from_file_location("_pi05_lite_entry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_GUARD = None
_VIZ = None


def _install_attn_viz() -> None:
    """按需装载 pi05 注意力可视化（PI05_ATTN_VIZ=1），失败只提示、不影响推理。"""
    global _VIZ
    if os.environ.get("PI05_ATTN_VIZ", "0") != "1":
        return
    path = REPO_ROOT / "self_scripts" / "tools" / "pi05_attn_viz.py"
    if not path.exists():
        print(f"⚠️  找不到注意力可视化 {path}，跳过", flush=True)
        return
    try:
        spec = importlib.util.spec_from_file_location("_pi05_attn_viz", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if mod.install():
            _VIZ = mod
    except Exception as exc:
        print(f"⚠️  装载注意力可视化失败（推理继续）：{exc!r}", flush=True)


def _install_action_guard() -> None:
    """send_action 前的动作范围校验（只告警，不裁剪）。ACTION_GUARD=0 关闭。"""
    global _GUARD
    path = REPO_ROOT / "self_scripts" / "tools" / "action_range_guard.py"
    if not path.exists():
        print(f"⚠️  找不到动作范围校验 {path}，跳过", flush=True)
        return
    spec = importlib.util.spec_from_file_location("_b601_action_range_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install()
    _GUARD = mod


def _release_joint_limits(ctx) -> None:
    """B601_NO_JOINT_CLIP=1：放开 6 个臂关节的 send_action 限位裁剪（在 connect 之后）。"""
    if _GUARD is None or os.environ.get("B601_NO_JOINT_CLIP", "0") != "1":
        return
    _GUARD.release_limits(ctx.hardware.robot_wrapper.inner)


def _target_pose():
    """返回 (target, 来源说明)；没有配置时返回 (None, None)。"""
    pose_env = os.environ.get("PRIME_POSE", "").strip()
    if pose_env:
        vals = [x for x in pose_env.replace(" ", "").split(",") if x]
        target = np.asarray([float(x) for x in vals], dtype=np.float32)
        if target.shape != (7,):
            raise SystemExit(f"❌ PRIME_POSE 需要 7 个关节角，收到 {target.shape[0]} 个")
        return target, "环境变量 PRIME_POSE"

    task = os.environ.get("PRIME_TASK", "")
    if not task:
        return None, None

    import prime_to_task_pose as p2p   # 同目录，复用它的位姿表解析

    poses = Path(os.environ.get("PRIME_POSES_FILE") or (HERE / "task_start_poses.tsv"))
    rows = p2p.parse_poses(poses)
    hit = rows.get(task)
    if not hit:
        raise SystemExit(f"❌ 位姿表里没有这条任务文本：{task}\n   表：{poses}")
    return (np.asarray(hit["pose"], dtype=np.float32),
            f"任务文本 → episode {hit['episode']}（task_index {hit['task_index']}）")


def _prime_after_connect(ctx) -> None:
    target, src = _target_pose()
    if target is None:
        return

    from prime_to_task_pose import ramp_to_pose

    steps = int(os.environ.get("PRIME_STEPS", "90"))
    fps = float(os.environ.get("PRIME_FPS", "30"))
    max_delta = float(os.environ.get("PRIME_MAX_DELTA", "90"))
    force = os.environ.get("PRIME_FORCE", "0") == "1"

    robot = ctx.hardware.robot_wrapper.inner
    print("", flush=True)
    print("── 推理进程内摆位（connect 之后，策略启动之前）──", flush=True)
    print(f"目标位姿来源: {src}", flush=True)
    print("目标关节角  : " + " ".join(f"{v:7.2f}" for v in target), flush=True)
    rc = ramp_to_pose(robot, target, steps=steps, fps=fps, max_delta=max_delta, force=force)
    if rc != 0:
        raise SystemExit("❌ 摆位失败，未开始推理")
    print("✅ 已在起点姿态，交给 pi05 接管（同一进程/同一条 CAN，无失能窗口）", flush=True)


def _install_hook() -> None:
    """包一层 build_rollout_context：返回前把臂摆到位。"""
    import lerobot.scripts.lerobot_rollout as rollout_mod

    orig = rollout_mod.build_rollout_context
    if getattr(orig, "_b601_prime_hooked", False):
        return

    def patched(cfg, shutdown_event, *args, **kwargs):
        ctx = orig(cfg, shutdown_event, *args, **kwargs)
        _release_joint_limits(ctx)
        _prime_after_connect(ctx)
        return ctx

    patched._b601_prime_hooked = True
    rollout_mod.build_rollout_context = patched


def main() -> None:
    # 参数与 lerobot-rollout 完全一致，先把 argv 留给它
    lite = _load_lite()
    if lite is not None:
        if os.environ.get("LITE_LOAD", "1") == "1":
            lite._install_lite_load()
        lite._install_timing()

    _install_action_guard()
    _install_hook()
    _install_attn_viz()

    from lerobot.scripts.lerobot_rollout import main as rollout_main

    sys.argv[0] = "lerobot-rollout"
    try:
        rollout_main()
    finally:
        if _VIZ is not None:
            _VIZ.shutdown()


if __name__ == "__main__":
    main()
