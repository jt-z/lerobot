#!/usr/bin/env python
"""send_action 之前的动作范围校验（只告警，不裁剪、不改动作）。

为什么需要：
  seeed_b601_rs_follower.send_action 会先把目标角乘 joint_directions，再按 joint_limits
  静默裁掉超限部分（日志只有 logger.debug("Clipped ...")，默认级别看不到）。
  策略一旦输出越界角度，臂就顶在限位上不动，现象像"模型走偏"，但日志里什么都没留。

本模块在 ThreadSafeRobot.send_action 之前插一层检查：
  - 把传入的目标角（策略坐标，未乘 joint_directions）换算后与该关节的限位比较，
    限位也用同一个 joint_directions 换算到策略坐标，方向为负时上下界互换；
  - 越界按关节限频告警（首次必告警，之后每 ACTION_GUARD_EVERY 次一条）；
  - 退出时打印一次汇总（共多少 tick、多少 tick 越界、哪些关节）。

release_limits()：按 B601_NO_JOINT_CLIP=1 把 6 个臂关节的限位临时放大到几乎不裁剪。
  - 只放开 shoulder_pan / shoulder_lift / elbow_flex / wrist_flex / wrist_yaw / wrist_roll；
  - 夹爪不动：send_action 的裁剪之外，观测里还用 gripper 的 joint_limits 把读数从
    0↔360 折回（seeed_b601_follower.py 的 get_observation），放大它会污染 observation.state；
  - 原限位会先存进 _state["nominal"]，校验仍按原限位报警，便于知道"本来会被裁多少"。

用法：在 ENTRY_WRAPPER 里 import 后调用 install()（prime_entry.py 已接好）。

环境变量：
  ACTION_GUARD=0           关闭校验（默认 1 开启）
  ACTION_GUARD_EVERY=N     同一关节每 N 次越界再提示一次（默认 30）
  B601_NO_JOINT_CLIP=1     放开 6 个臂关节的 send_action 限位裁剪（默认 0 = 保持原样）
"""
from __future__ import annotations

import atexit
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _joint(key: str) -> str:
    """'shoulder_pan.pos' -> 'shoulder_pan'。"""
    key = str(key)
    return key[:-4] if key.endswith(".pos") else key


def _float_map(obj) -> dict[str, float]:
    """dict / 张量 -> {关节: 度}；解析不了返回空 dict。"""
    if obj is None:
        return {}
    out: dict[str, float] = {}
    if hasattr(obj, "items"):
        for key, val in obj.items():
            try:
                out[_joint(key)] = float(val)
            except (TypeError, ValueError):
                continue
        return out
    try:
        flat = obj.reshape(-1).tolist()
    except Exception:
        return {}
    return {f"a{i}": float(v) for i, v in enumerate(flat)}


def _policy_limits(robot) -> dict[str, tuple[float, float]]:
    """joint_limits 从电机坐标换算到策略坐标（与 send_action 乘的 joint_directions 同口径）。"""
    cfg = getattr(getattr(robot, "inner", robot), "config", None)
    return _policy_limits_from(getattr(cfg, "joint_limits", None) or {},
                               getattr(cfg, "joint_directions", None) or {})


def _policy_limits_from(limits: dict, directions: dict | None = None) -> dict[str, tuple[float, float]]:
    """同上，但直接给限位表（release_limits 之后校验用的是快照）。"""
    out: dict[str, tuple[float, float]] = {}
    for joint, bounds in (limits or {}).items():
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            continue
        d = (directions or {}).get(joint, 1.0) or 1.0
        a, b = lo / d, hi / d
        out[joint] = (min(a, b), max(a, b))
    return out


def release_limits(robot, wide: float = 1e6) -> list[str]:
    """把 6 个臂关节的限位放大到 ±wide，使 send_action 不再裁剪（夹爪保持原样）。

    原限位先存进 _state["nominal"]，校验仍按原限位告警，所以日志里能看到
    "本来会被裁多少"。必须在 robot.connect()（内部 configure 设限位）之后调用。
    """
    cfg = getattr(getattr(robot, "inner", robot), "config", None)
    limits = getattr(cfg, "joint_limits", None)
    if not limits:
        print("[action_guard] ⚠️  读不到 joint_limits，未放开裁剪", file=sys.stderr, flush=True)
        return []

    if not _state["nominal"]:
        # 先记下"策略坐标"下的原限位（含 joint_directions 的符号翻转），校验仍按它报警
        _state["nominal"] = _policy_limits(robot)

    released = []
    for joint in RELEASE_JOINTS:
        if joint in limits:
            limits[joint] = (-abs(wide), abs(wide))
            released.append(joint)
    _state["released"] = released
    print(
        "[action_guard] ⚠️  B601_NO_JOINT_CLIP=1：已放开 "
        + "/".join(released)
        + " 的 send_action 限位裁剪（夹爪仍按原限位）；"
        + "校验仍按原限位报警",
        flush=True,
    )
    return released



_state = {
    "installed": False,
    "ticks": 0,
    "bad_ticks": 0,
    "per_joint": {},      # joint -> 越界次数
    "warned_joints": set(),
    "no_limits": False,
    "nominal": {},        # 放开前的原始限位（电机坐标），校验仍按它报警
    "released": [],
}

# 只放开 6 个臂关节；夹爪的限位在观测里还要用来折 0↔360，不能动
RELEASE_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)


def _every() -> int:
    try:
        return max(1, int(os.environ.get("ACTION_GUARD_EVERY", "30")))
    except ValueError:
        return 30


def _check(robot, action) -> None:
    """逐关节比较目标角与策略坐标限位；越界只告警。"""
    if _state["no_limits"]:
        return
    limits = _state["nominal"] or _policy_limits(robot)
    if not limits:
        _state["no_limits"] = True
        print("[action_guard] ⚠️  读不到 robot.config.joint_limits，本次不校验", file=sys.stderr, flush=True)
        return

    goals = _float_map(action)
    if not goals:
        return

    _state["ticks"] += 1
    bad = False
    for joint, value in goals.items():
        bounds = limits.get(joint)
        if bounds is None:
            continue
        lo, hi = bounds
        if lo - 1e-6 <= value <= hi + 1e-6:
            continue
        bad = True
        count = _state["per_joint"].get(joint, 0) + 1
        _state["per_joint"][joint] = count
        if joint not in _state["warned_joints"] or count % _every() == 0:
            _state["warned_joints"].add(joint)
            over = f"低于下限 {lo - value:.1f}°" if value < lo else f"高于上限 {value - hi:.1f}°"
            hint = "限位裁剪已放开，该值会直接下发" if _state["released"] else "会被 send_action 静默裁到边界"
            print(
                f"[action_guard] ⚠️  动作超限：{joint}={value:.2f}° "
                f"不在策略坐标允许范围 [{lo:.1f}, {hi:.1f}]（{over}），{hint}"
                f"（本关节第 {count} 次）",
                file=sys.stderr,
                flush=True,
            )
    if bad:
        _state["bad_ticks"] += 1


def _summary() -> None:
    if not _state["installed"] or _state["ticks"] == 0:
        return
    if _state["bad_ticks"] == 0:
        print(
            f"[action_guard] 汇总：{_state['ticks']} tick 全部在关节限位内，无裁剪风险",
            flush=True,
        )
        return
    detail = ", ".join(f"{j}×{c}" for j, c in sorted(_state["per_joint"].items()))
    tail = (
        "这些 tick 的越界分量会直接下发到电机（限位裁剪已放开）"
        if _state["released"]
        else "这些 tick 的越界分量被 send_action 裁到限位"
    )
    print(
        f"[action_guard] 汇总：{_state['ticks']} tick 中 {_state['bad_ticks']} tick 越界"
        f"（关节: {detail}），{tail}",
        flush=True,
    )


def install() -> bool:
    """给 ThreadSafeRobot.send_action 套一层范围校验；重复调用只装一次。"""
    if _state["installed"]:
        return True
    if os.environ.get("ACTION_GUARD", "1") == "0":
        print("[action_guard] ACTION_GUARD=0，跳过动作范围校验", flush=True)
        return False

    from lerobot.rollout.robot_wrapper import ThreadSafeRobot

    original = ThreadSafeRobot.send_action
    if getattr(original, "_b601_action_guard", False):
        _state["installed"] = True
        return True

    def send_action(self, action):
        try:
            _check(self, action)
        except Exception as exc:  # 校验失败绝不能影响推理
            if not _state["no_limits"]:
                _state["no_limits"] = True
                print(f"[action_guard] ⚠️  校验降级（不影响推理）：{exc}", file=sys.stderr, flush=True)
        return original(self, action)

    send_action._b601_action_guard = True
    ThreadSafeRobot.send_action = send_action
    _state["installed"] = True
    atexit.register(_summary)
    print("[action_guard] 已启用：send_action 前动作范围校验（只告警，不裁剪动作）", flush=True)
    return True


def main() -> None:  # 便于单独自检：python action_range_guard.py
    class _Cfg:
        joint_limits = {"shoulder_lift": (-0.0, 170.0), "gripper": (-0.0, 270.0)}
        joint_directions = {"shoulder_lift": -1.0, "gripper": -1.0}

    class _Robot:
        config = _Cfg()

    class _Wrapper:
        inner = _Robot()

    print("策略坐标限位:", _policy_limits(_Wrapper()))
    _check(_Wrapper(), {"shoulder_lift.pos": -51.0, "gripper.pos": -3.0})   # 正常
    _check(_Wrapper(), {"shoulder_lift.pos": 12.0, "gripper.pos": -300.0})  # 越界
    _summary()


if __name__ == "__main__":
    main()
