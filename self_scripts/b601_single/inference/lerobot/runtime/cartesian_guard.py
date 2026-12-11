#!/usr/bin/env python3
"""最简笛卡尔护栏：末端 palm 必须落在全局 xyz 长方体包络内。

设计取舍（按当前需求刻意保持最简单）：
  * 只用 palm（gripper_end 原点），不检查 tip/grasp；
  * 只用全局包络，不区分 A1/B1/B2/C1/C2/C3；
  * 不做 IK，越界时保持上一帧实测姿态，让上层 timeout 收尾；
  * 默认 hold 模式，可切 shadow 只记录、不干预。

坐标/角度约定与驱动一致：
  * 数据集/action 里的关节角是 policy 坐标（度）；
  * 驱动 send_action 会乘 joint_directions（当前全 -1.0）得到电机坐标；
  * URDF 的 q 与电机坐标一致，所以 FK 用 q = -policy_deg。

环境变量：
  B601_CART_GUARD=off|shadow|hold   默认 hold
  B601_CART_BOX="xmin,xmax,ymin,ymax,zmin,zmax"
  B601_CART_HOLD_TICKS=15           连续越界多少 tick 后标记 tripped（仍继续 hold）
  B601_URDF_PATH=/path/to/urdf      缺省用 lambda 包内的 URDF

用法（自检）：
  python cartesian_guard.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("coffee_agent.cartesian_guard")

# 顺序必须与 SeeedB601RSFollowerConfig.motor_can_ids 一致
MOTOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]
CHAIN = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "j_gripper_end"]
DEFAULT_BOX = (0.04, 0.60, -0.14, 0.53, 0.02, 0.47)  # palm 数据包络 + 2cm
ZERO_POSE_PALM = np.array([0.300, 0.000, 0.218])      # URDF 全零位，用于自检


def _rpy_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_rot(axis: np.ndarray, q: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * (k @ k)


def _default_urdf_path() -> str:
    env = os.environ.get("B601_URDF_PATH", "")
    if env:
        return env
    try:
        import lerobot_robot_seeed_b601

        return str(
            Path(lerobot_robot_seeed_b601.__file__).resolve().parents[1]
            / "00-arm-rs_asm-v3"
            / "urdf"
            / "00-arm-rs_asm-v3.urdf"
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "找不到 B601 URDF：请设置 B601_URDF_PATH，或确认 lerobot_robot_seeed_b601 已安装"
        ) from exc


class CartesianGuard:
    """包装 robot.send_action，在动作下发前做 palm 长方体检查。"""

    def __init__(
        self,
        robot: Any | None,
        *,
        urdf_path: str | None = None,
        box: tuple[float, float, float, float, float, float] = DEFAULT_BOX,
        mode: str = "hold",
        hold_ticks: int = 15,
        csv_path: str | Path | None = None,
    ) -> None:
        self.robot = robot
        self.mode = mode.strip().lower()
        if self.mode not in ("off", "shadow", "hold"):
            raise ValueError(f"未知 B601_CART_GUARD 模式：{mode}")
        self.box_lo = np.array([box[0], box[2], box[4]], dtype=float)
        self.box_hi = np.array([box[1], box[3], box[5]], dtype=float)
        if np.any(self.box_lo >= self.box_hi):
            raise ValueError(f"笛卡尔盒子非法：{box}")
        self.hold_ticks = max(int(hold_ticks), 1)

        self._lock = threading.Lock()
        self._active = 0
        self._last_state_pos: dict[str, float] | None = None
        self._last_state_q: np.ndarray | None = None
        self._last_safe_action: dict[str, Any] | None = None
        self._hold_count = 0
        self._tripped = False
        self._last_warn = 0.0

        self._orig_send = None
        self._orig_obs = None
        self._csv = None
        self._csv_writer = None

        self._chain = self._load_chain(urdf_path or _default_urdf_path())
        if csv_path is not None:
            path = Path(csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists() or path.stat().st_size == 0
            self._csv = path.open("a", encoding="utf-8", newline="", buffering=1)
            self._csv_writer = csv.writer(self._csv)
            if new:
                self._csv_writer.writerow(
                    ["time", "mode", "palm_x", "palm_y", "palm_z", "violation_mm", "axis", "hold_count", "action"]
                )

    # ---------------------------------------------------------------- URDF FK
    @staticmethod
    def _load_chain(urdf_path: str):
        root = ET.parse(urdf_path).getroot()
        raw = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = (
                np.array([float(v) for v in o.get("xyz").split()], dtype=float)
                if o is not None and o.get("xyz")
                else np.zeros(3)
            )
            rpy = (
                np.array([float(v) for v in o.get("rpy").split()], dtype=float)
                if o is not None and o.get("rpy")
                else np.zeros(3)
            )
            ax = j.find("axis")
            axis = (
                np.array([float(v) for v in ax.get("xyz").split()], dtype=float)
                if ax is not None and ax.get("xyz")
                else np.zeros(3)
            )
            raw[j.get("name")] = (j.get("type"), xyz, rpy, axis)

        chain = []
        for name in CHAIN:
            typ, xyz, rpy, axis = raw[name]
            origin = np.eye(4)
            origin[:3, :3] = _rpy_mat(*rpy)
            origin[:3, 3] = xyz
            norm = float(np.linalg.norm(axis))
            unit_axis = axis / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            chain.append((name, typ, origin, unit_axis))
        return chain

    def fk_palm(self, q_policy_deg: np.ndarray) -> np.ndarray:
        """输入 6 个 policy 关节角（度），输出 palm (x,y,z)，单位米。"""
        q = -np.deg2rad(np.asarray(q_policy_deg[:6], dtype=float))
        m = np.eye(4)
        qi = 0
        for _name, typ, origin, axis in self._chain:
            m = m @ origin
            if typ != "fixed":
                rot = np.eye(4)
                rot[:3, :3] = _axis_rot(axis, q[qi])
                m = m @ rot
                qi += 1
        return m[:3, 3].copy()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _extract_q(data: dict[str, Any]) -> np.ndarray | None:
        vals = []
        for name in MOTOR_NAMES[:6]:
            v = data.get(f"{name}.pos", data.get(name))
            if v is None:
                return None
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                return None
        return np.array(vals, dtype=float)

    def _violation(self, p: np.ndarray) -> tuple[float, str, float]:
        out = np.maximum(self.box_lo - p, 0.0) + np.maximum(p - self.box_hi, 0.0)
        total = float(out.sum())
        axis = "xyz"[int(np.argmax(out))]
        return total, axis, float(out.max())

    def _hold_action(self) -> dict[str, float] | None:
        with self._lock:
            if self._last_state_pos:
                return dict(self._last_state_pos)
            if self._last_safe_action:
                return dict(self._last_safe_action)
        return None

    def _log_violation(self, p: np.ndarray, v: float, axis: str, depth: float, action: str) -> None:
        now = time.monotonic()
        if now - self._last_warn >= 0.5:
            log.warning(
                "cart_guard[%s]: palm=(%.3f,%.3f,%.3f) 越界 %.1fmm (轴 %s) hold=%d/%d action=%s",
                self.mode, p[0], p[1], p[2], depth * 1000.0, axis,
                self._hold_count, self.hold_ticks, action,
            )
            self._last_warn = now
        if self._csv_writer is not None:
            self._csv_writer.writerow(
                [f"{time.time():.3f}", self.mode, f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}",
                 f"{v * 1000.0:.2f}", axis, self._hold_count, action]
            )

    # ---------------------------------------------------------------- runtime
    def _get_observation(self, *args, **kwargs):
        obs = self._orig_obs(*args, **kwargs)
        if isinstance(obs, dict):
            q = self._extract_q(obs)
            if q is not None:
                with self._lock:
                    self._last_state_q = q
                    self._last_state_pos = {
                        k: float(v) for k, v in obs.items() if k.endswith(".pos")
                    }
        return obs

    def _send_action(self, *args, **kwargs):
        if self._active == 0 or self.mode == "off":
            return self._orig_send(*args, **kwargs)

        action = args[0] if args else kwargs.get("action")
        if not isinstance(action, dict):
            return self._orig_send(*args, **kwargs)

        q = self._extract_q(action)
        if q is None:
            return self._orig_send(*args, **kwargs)

        try:
            p = self.fk_palm(q)
            v, axis, depth = self._violation(p)
        except Exception:  # noqa: BLE001 - 护栏计算失败不能拖垮 agent
            log.exception("cart_guard: FK 计算失败，放行本帧")
            return self._orig_send(*args, **kwargs)

        if v <= 0.0:
            with self._lock:
                self._last_safe_action = dict(action)
                self._hold_count = 0
                self._tripped = False
            return self._orig_send(*args, **kwargs)

        # 已经在盒外时，允许“越界量变小”的恢复动作，避免卡死
        q_state = self._last_state_q
        if q_state is not None:
            v_state, _, _ = self._violation(self.fk_palm(q_state))
            if v_state > 0.0 and v < v_state:
                with self._lock:
                    self._hold_count = 0
                self._log_violation(p, v, axis, depth, "allow_recovery")
                return self._orig_send(*args, **kwargs)

        if self.mode == "shadow":
            self._log_violation(p, v, axis, depth, "shadow_pass")
            return self._orig_send(*args, **kwargs)

        # hold 模式：保持上一帧实测姿态
        hold = self._hold_action()
        if hold is None:
            return self._orig_send(*args, **kwargs)

        self._hold_count += 1
        self._log_violation(p, v, axis, depth, "hold")
        if self._hold_count == self.hold_ticks:
            self._tripped = True
            log.error(
                "cart_guard: 连续 %d tick 越界，已标记 tripped；继续保持，等待上层 timeout 收尾",
                self.hold_ticks,
            )
        return self._orig_send(hold)

    def install(self) -> "CartesianGuard":
        if self.robot is None:
            raise RuntimeError("install() 需要 robot 实例")
        self._orig_send = self.robot.send_action
        self._orig_obs = self.robot.get_observation
        self.robot.send_action = self._send_action
        self.robot.get_observation = self._get_observation
        return self

    @contextmanager
    def active(self):
        """只在这个上下文内执行检查；归零/teardown 不受影响。"""
        self._active += 1
        try:
            yield
        finally:
            self._active -= 1

    def close(self) -> None:
        if self._csv is not None:
            self._csv.close()
            self._csv = None

    @property
    def tripped(self) -> bool:
        return self._tripped


def install_cartesian_guard(
    robot: Any,
    *,
    urdf_path: str | None = None,
    csv_path: str | Path | None = None,
) -> CartesianGuard:
    """按环境变量创建并安装护栏。"""
    mode = os.environ.get("B601_CART_GUARD", "hold")
    raw_box = os.environ.get(
        "B601_CART_BOX",
        ",".join(str(v) for v in DEFAULT_BOX),
    )
    vals = tuple(float(v) for v in raw_box.split(","))
    if len(vals) != 6:
        raise ValueError(f"B601_CART_BOX 需要 6 个数，当前：{raw_box!r}")
    hold_ticks = int(os.environ.get("B601_CART_HOLD_TICKS", "15"))
    guard = CartesianGuard(
        robot,
        urdf_path=urdf_path,
        box=vals,  # type: ignore[arg-type]
        mode=mode,
        hold_ticks=hold_ticks,
        csv_path=csv_path,
    )
    guard.install()
    log.info(
        "cart_guard 已启用：mode=%s box=x[%.3f,%.3f] y[%.3f,%.3f] z[%.3f,%.3f] urdf=%s",
        guard.mode, guard.box_lo[0], guard.box_hi[0], guard.box_lo[1], guard.box_hi[1],
        guard.box_lo[2], guard.box_hi[2], urdf_path or _default_urdf_path(),
    )
    return guard


def _self_test() -> None:
    guard = CartesianGuard(None, mode="off")
    p = guard.fk_palm(np.zeros(6))
    err = float(np.linalg.norm(p - ZERO_POSE_PALM))
    print(f"zero pose palm = {np.round(p, 4)}  expected {ZERO_POSE_PALM}  err={err*1000:.1f}mm")
    if err > 0.01:
        raise SystemExit("FK 自检失败：零位 palm 偏差 > 10mm")
    inside = np.array([0.30, 0.20, 0.20])
    outside = np.array([0.70, 0.20, 0.20])
    print("box:", guard.box_lo, guard.box_hi)
    print("inside violation:", guard._violation(inside))
    print("outside violation:", guard._violation(outside))
    if guard._violation(inside)[0] != 0.0 or guard._violation(outside)[0] <= 0.0:
        raise SystemExit("盒子自检失败")
    print("cartesian_guard self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.self_test:
        _self_test()
    else:
        ap.print_help()
