#!/usr/bin/env python
"""咖啡子任务常驻推理 agent：机械臂 + 三路相机 + ACT/pi0.5 权重常驻。

为什么要有它：每个子任务单独起 `lerobot-rollout` 要 14–16s（导入 6–7s、相机 5s、
CAN 1–2s、权重 0.6–2s）。本进程把这些一次性做好，`run_subtask.sh` 只发一条 unix socket
指令，省掉重复启动开销。

设计要点：

* **不是每帧 RPC**。控制环仍在 agent 内用 lerobot 的 ``BaseStrategy`` 跑，时序与现有
  脚本完全一致；socket 只负责「开始/停止/查询」。
* 机械臂与相机由本进程独占。交给 rollout 的是 :class:`_PersistentRobotProxy`，
  ``connect/disconnect`` 不真正执行，其余属性透传，避免每个子任务结束时关掉相机和 CAN。
* 策略按 ``(type, path)`` 缓存：ACT 每个任务一份、pi0.5 一份，首次使用时加载，之后常驻显存。
* 每个子任务仍新建 context / processor / inference engine，并在退出时平滑归零。

协议（NDJSON，一行一个 JSON）：

请求::

    {"op":"health"}
    {"op":"status"}
    {"op":"run","task":"A1","policy":"act","timeout":40,"prompt":"...","ckpt":"/path/to/pretrained_model"}
    {"op":"switch","task":"A1","policy":"pi05","timeout":40,"prompt":"...","ckpt":"/path/to/model"}
    {"op":"switch","task":"A1","policy":"replay","timeout":40,"dataset":"/path/to/dataset","episode":12}
    {"op":"zero"}
    {"op":"stop","reason":"ok|operator_fail|timeout|aborted"}
    {"op":"cup_gate","frames":5,"interval":0.2}
    {"op":"phase_gate","phase":"drink_selected","frames":5,"interval":0.2,"params":{"drink":"espresso"}}
    {"op":"place_gate","area":2,"frames":5,"interval":0.2,"extra_run_s":10}
    {"op":"shutdown"}

响应::

    {"event":"health","ok":true,"busy":false,"loaded":[...],"pid":123,"uptime_s":1.2}
    {"event":"status","busy":true,"task":"A1","policy":"act","run_id":3}
    {"event":"accepted","task":"A1","policy":"act","run_id":1}
    {"event":"switching","from":"act","to":"pi05","task":"A1"}
    {"event":"zeroing","task":"A1"}
    {"event":"zeroed","task":"A1","already":false}
    {"event":"cup_gate","ok":true,"yes":5,"n":5,"need":3,"votes":[1,1,1,1,1],"latency_ms":320}
    {"event":"phase_gate","ok":true,"phase":"drink_selected","yes":5,"n":5,"need":3,"votes":[1,1,1,1,1],"latency_ms":320}
    {"event":"place_gate","ok":true,"area":2,"cup_ok":true}
    {"event":"log","line":"..."}
    {"event":"done","task":"A1","result":"ok","exit_code":0,"elapsed_s":40.0,"trigger":"natural","run_id":1}
    {"event":"error","error":"busy|bad_request|internal","message":"..."}

``cup_gate`` 复用常驻的 front 相机抓末 N 帧，按 P2 + tight ROI 多数投票判定
「空杯是否已放在托盘上」，不占用机械臂、不需要独立进程。

``phase_gate`` 是 ``cup_gate`` 的泛化：按 phase_gate.PHASES 里的阶段配置
（相机 / ROI / prompt / 阈值）对任意阶段做末 N 帧多数投票，供 order_fsm 逐阶段判定。

``switch`` 会先以 ``stop(switch)`` 结束当前会话并等待归零，再在同一机械臂/相机上
启动新策略；旧会话的 ``done`` 被抑制。``zero`` 只停并归零，不启动新策略。

结果映射：ok→0、operator_fail→2、timeout→3、error→4、aborted→130。

用法::

    bash run_coffee_agent.sh                     # 真机常驻
    bash run_coffee_agent.sh --self-test         # 不碰硬件，验证协议
    python coffee_agent.py --socket /tmp/a.sock --self-test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import traceback
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

EXIT_CODES = {
    "ok": 0,
    "operator_fail": 2,
    "timeout": 3,
    "error": 4,
    "aborted": 130,
    "place_done": 0,
    "switch": 0,
    "zero": 0,
}
STOP_REASONS = ("ok", "operator_fail", "timeout", "aborted")
# 停止原因 → 状态文件里的 trigger（与 subtask_supervisor.py 保持一致）
TRIGGER_OF = {
    "ok": "key_0",
    "operator_fail": "key_1",
    "timeout": "timeout",
    "aborted": "signal",
    "switch": "handover",
    "zero": "zero",
    "place_done": "place_gate",
}

# 与 self_scripts/b601_single/inference/lerobot/_common.sh 完全一致（全 -1.0）
JOINT_DIRECTIONS = {
    "shoulder_pan": -1.0,
    "shoulder_lift": -1.0,
    "elbow_flex": -1.0,
    "wrist_flex": -1.0,
    "wrist_yaw": -1.0,
    "wrist_roll": -1.0,
    "gripper": -1.0,
}

# 标准零位来源：该数据集 ep0 首帧 observation.state（可用 B601_HOME_DATASET 覆盖）
DEFAULT_HOME_DATASET = str(
    Path.home() / "dev" / "lerobot" / "lx" / "b601_pi05_coffee_full_order_20261208_100802"
)

# pi0.5 相机名映射（与 run_pi05_coffee_expo.sh 一致）
PI05_RENAME_MAP = {
    "observation.images.front": "observation.images.base_0_rgb",
    "observation.images.hand": "observation.images.left_wrist_0_rgb",
    "observation.images.top": "observation.images.right_wrist_0_rgb",
}

log = logging.getLogger("coffee_agent")


# ---------------------------------------------------------------------------
# 机械臂代理
# ---------------------------------------------------------------------------


class _PersistentRobotProxy:
    """把常驻机械臂交给 rollout，但屏蔽 connect/disconnect。

    rollout 的每个子任务结束都会 ``robot.disconnect()``；如果透传，相机会被关掉、
    CAN 会被释放，下一个子任务又得重连。这里只拦这两个方法，其余全部透传。
    """

    def __init__(self, robot: Any) -> None:
        self._robot = robot
        self.connect_calls = 0
        self.disconnect_calls = 0

    # --- 被拦截的两个生命周期方法 ---
    def connect(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.connect_calls += 1
        return None

    def disconnect(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.disconnect_calls += 1
        return None

    # --- 其余全部透传 ---
    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    @property
    def is_connected(self) -> bool:
        return bool(self._robot.is_connected)


# ---------------------------------------------------------------------------
# 单次 run 的会话状态
# ---------------------------------------------------------------------------


@dataclass
class _Session:
    task: str
    policy: str
    run_id: int = 0
    dataset: str = ""
    episode: int = 0
    stop_event: threading.Event = field(default_factory=threading.Event)
    reason: str | None = None
    conn: Any = None
    wlock: threading.Lock = field(default_factory=threading.Lock)
    suppress_done: bool = False

    @property
    def trigger(self) -> str:
        return TRIGGER_OF.get(self.reason or "", "natural")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CoffeeAgent:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.socket_path = Path(args.socket).expanduser()
        self.log_file = Path(args.log_file).expanduser() if args.log_file else None
        self.device = args.device
        self.display_data = bool(args.display_data)
        self.self_test = bool(args.self_test)

        self.started_at = time.monotonic()
        self._shutdown = threading.Event()
        self._lock = threading.Lock()
        self._session: _Session | None = None
        self._run_thread: threading.Thread | None = None
        self._handover = False
        self._handover_thread: threading.Thread | None = None
        self._run_seq = 0
        self._home_position: dict | None = None   # A1 起点（操作员确认的零位），全体子任务共用的归零目标

        self._policy_lock = threading.Lock()
        self._policy_load_lock = threading.Lock()
        self._policies: dict[tuple[str, str], Any] = {}
        self._orig_load_policy = None
        self._preload_specs = _parse_preload(args.preload)

        # 阶段视觉判定：懒加载，首次 cup_gate / phase_gate 调用才占显存
        self._cup_gate: Any = None
        self._cup_gate_lock = threading.Lock()

        self.robot = None
        self.robot_cfg = None
        self._robot_proxy: _PersistentRobotProxy | None = None
        self._cart_guard = None
        self._visualization_ready = False
        self._server: socket.socket | None = None

    # ------------------------------------------------------------------ 日志

    def _setup_logging(self) -> None:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(self.log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            log.addHandler(fh)
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        log.addHandler(sh)
        log.propagate = False

    def _log(self, msg: str) -> None:
        log.info(msg)

    # ------------------------------------------------------------ 硬件/策略初始化

    def _init_hardware(self) -> None:
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot.robots import make_robot_from_config
        from lerobot.utils.import_utils import register_third_party_plugins
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig

        register_third_party_plugins()

        cameras = {}
        for name in ("hand", "front", "top"):
            dev = os.environ.get(f"B601_AGENT_CAM_{name.upper()}", "")
            if not dev:
                raise SystemExit(
                    f"❌ 缺少相机设备 B601_AGENT_CAM_{name.upper()}；"
                    "请用 run_coffee_agent.sh 启动（它会从 _common.sh 取设备路径）"
                )
            if not Path(dev).exists():
                raise SystemExit(f"❌ 相机不存在：{dev}（B601_AGENT_CAM_{name.upper()}）")
            rot = int(os.environ.get(f"B601_AGENT_CAM_{name.upper()}_ROTATION", "0"))
            cameras[name] = OpenCVCameraConfig(
                index_or_path=Path(dev), fps=30, width=640, height=480, fourcc="MJPG",
                rotation=rot,
            )

        port = os.environ.get("B601_FOLLOWER_PORT", "can0")
        robot_id = os.environ.get("FOLLOWER_ID", "follower")
        self.robot_cfg = SeeedB601RSFollowerConfig(
            port=port,
            id=robot_id,
            can_adapter="socketcan",
            cameras=cameras,
            joint_directions=dict(JOINT_DIRECTIONS),
            gravity_compensation=True,
        )
        log.info("连接机械臂 %s（id=%s，相机 hand/front/top）...", port, robot_id)
        self.robot = make_robot_from_config(self.robot_cfg)
        self.robot.connect()
        self._robot_proxy = _PersistentRobotProxy(self.robot)
        log.info("机械臂与相机已常驻：%s", self.robot)

        # 最简笛卡尔护栏：palm 必须留在数据包络的长方体内
        try:
            try:
                from .cartesian_guard import install_cartesian_guard
            except ImportError:
                from cartesian_guard import install_cartesian_guard

            self._cart_guard = install_cartesian_guard(
                self.robot,
                urdf_path=getattr(self.robot_cfg, "gravity_urdf_path", None),
                csv_path=(self.log_file.with_name("cartesian_guard.csv") if self.log_file else None),
            )
        except Exception:  # noqa: BLE001 - 护栏初始化失败不应阻止 agent 启动
            log.exception("笛卡尔护栏初始化失败，本次运行不启用")

    def _init_pi05_lite(self) -> None:
        """pi0.5 需要 lite 包装器（跳过 lm_head，12GB 卡才能装下）。"""
        if os.environ.get("LITE_LOAD", "1") != "1":
            log.info("LITE_LOAD=0：pi0.5 使用原生 from_pretrained")
            return
        lite_dir = Path(self.args.repo_root) / "lx" / "tools"
        if str(lite_dir) not in sys.path:
            sys.path.insert(0, str(lite_dir))
        try:
            import pi05_lite  # type: ignore

            pi05_lite._install_lite_load()
            pi05_lite._install_timing()
            log.info("已装载 pi05 lite 包装器（%s）", lite_dir / "pi05_lite.py")
        except Exception as exc:  # noqa: BLE001 - 缺 pi05 依赖时只影响 pi05
            log.warning("pi05 lite 包装器装载失败：%s", exc)

    def _install_rollout_patches(self) -> None:
        from lerobot.rollout import context as rollout_context

        self._orig_load_policy = rollout_context._load_pretrained_policy
        proxy = self._robot_proxy

        def _make_robot(_cfg):
            return proxy

        agent = self

        def _cached_load(policy_config):
            return agent._get_or_load_policy(policy_config)

        rollout_context.make_robot_from_config = _make_robot
        rollout_context._load_pretrained_policy = _cached_load
        log.info("已接管 rollout 的机器人与策略加载（机械臂/权重常驻）")

    # ------------------------------------------------------------------ 策略

    @staticmethod
    def _policy_key(policy_config: Any) -> tuple[str, str]:
        return (str(getattr(policy_config, "type", "?")), str(policy_config.pretrained_path))

    @staticmethod
    def _sync_policy_config(policy: Any, policy_config: Any) -> None:
        """缓存命中时把本次 run 的关键字段同步到常驻 policy 上。"""
        for attr in ("n_action_steps",):
            if hasattr(policy_config, attr) and hasattr(getattr(policy, "config", None), attr):
                setattr(policy.config, attr, getattr(policy_config, attr))

    def _get_or_load_policy(self, policy_config: Any) -> Any:
        key = self._policy_key(policy_config)
        with self._policy_lock:
            cached = self._policies.get(key)
        if cached is not None:
            self._sync_policy_config(cached, policy_config)
            return cached
        with self._policy_load_lock:
            with self._policy_lock:
                cached = self._policies.get(key)
            if cached is not None:
                self._sync_policy_config(cached, policy_config)
                return cached
            started = time.monotonic()
            policy = self._orig_load_policy(policy_config)
            with self._policy_lock:
                self._policies[key] = policy
            log.info("策略已常驻显存：%s %s（加载 %.1fs）", key[0], key[1], time.monotonic() - started)
            return policy

    @staticmethod
    def _build_policy_config(policy_type: str, path: str) -> Any:
        from lerobot.configs import PreTrainedConfig

        if policy_type == "act":
            overrides = ["--n_action_steps=100"]
        elif policy_type == "pi05":
            overrides = [
                "--use_peft=false",
                "--dtype=bfloat16",
                "--num_inference_steps=10",
            ]
        else:
            raise ValueError(f"未知策略类型：{policy_type}")
        cfg = PreTrainedConfig.from_pretrained(path, cli_overrides=overrides)
        cfg.pretrained_path = path
        return cfg

    @staticmethod
    def _infer_rename_map(ckpt: str) -> dict[str, str]:
        """按权重 config.json 的相机键决定是否套 expo 相机改名。

        mix* 权重期望 front/hand/top（rename_map 为空）；旧 expo/250ep 权重期望
        base_0_rgb/left_wrist_0_rgb/right_wrist_0_rgb，需要把机器人 front/hand/top 改名。
        读不到配置时保守沿用 expo 映射（旧默认行为）。
        """
        try:
            cfg = json.loads((Path(ckpt) / "config.json").read_text(encoding="utf-8"))
            imgs = {
                k.rsplit(".", 1)[-1]
                for k in cfg.get("input_features", {})
                if k.startswith("observation.images.")
            }
        except (OSError, ValueError, TypeError):
            return dict(PI05_RENAME_MAP)
        if imgs == {"front", "hand", "top"}:
            return {}
        return dict(PI05_RENAME_MAP)

    def _preload(self) -> None:
        for policy_type, path in self._preload_specs:
            try:
                if not (Path(path) / "config.json").is_file():
                    log.warning("预加载跳过（缺少 config.json）：%s", path)
                    continue
                self._get_or_load_policy(self._build_policy_config(policy_type, path))
            except Exception:  # noqa: BLE001 - 预加载失败不影响后续按需加载
                log.exception("预加载失败：%s %s", policy_type, path)

    def _loaded_models(self) -> list[str]:
        with self._policy_lock:
            return [f"{t}:{p}" for t, p in self._policies]

    # ------------------------------------------------------------------ 协议发送

    @staticmethod
    def _send(conn: socket.socket, wlock: threading.Lock, payload: dict) -> bool:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            with wlock:
                conn.sendall(line.encode("utf-8"))
            return True
        except OSError:
            return False

    def _session_send(self, sess: _Session, payload: dict) -> None:
        if sess.conn is None:
            return
        if not self._send(sess.conn, sess.wlock, payload):
            log.debug("会话已断开，丢弃事件：%s", payload.get("event"))

    # ------------------------------------------------------------------ 状态查询

    def _health_payload(self) -> dict:
        with self._lock:
            busy = self._session is not None
            task = self._session.task if self._session else None
        gate = self._cup_gate
        phases = list(getattr(gate, "phases", {}).keys()) if gate is not None else []
        return {
            "event": "health",
            "ok": True,
            "busy": busy,
            "task": task,
            "loaded": self._loaded_models(),
            "self_test": self.self_test,
            "cup_gate": {
                "enabled": os.environ.get("B601_CUP_GATE", "1") != "0",
                "loaded": bool(gate is not None and getattr(gate, "loaded", False)),
                "model": str(getattr(gate, "model_path", "")) if gate is not None else "",
            },
            "phase_gate": {
                "loaded": bool(gate is not None and getattr(gate, "loaded", False)),
                "phases": phases,
            },
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - self.started_at, 2),
            "socket": str(self.socket_path),
        }

    # ------------------------------------------------------------------ 停止

    def _request_stop(self, reason: str) -> bool:
        with self._lock:
            sess = self._session
            if sess is None:
                return False
            if sess.reason is not None:
                return False
            sess.reason = reason
            sess.stop_event.set()
        log.info("收到停止请求：%s", reason)
        return True

    # ------------------------------------------------------------------ run

    def _validate_run(self, req: dict) -> tuple[str, str, float, str, str, str, int]:
        task = str(req.get("task", "")).strip()
        policy = str(req.get("policy", "")).strip().lower()
        prompt = str(req.get("prompt", "")).strip()
        ckpt = str(req.get("ckpt", "")).strip()
        dataset = str(req.get("dataset", "")).strip()
        try:
            timeout = float(req.get("timeout", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timeout 非法：{req.get('timeout')!r}") from exc
        try:
            episode = int(req.get("episode", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"episode 非法：{req.get('episode')!r}") from exc

        if not task:
            raise ValueError("缺少 task")
        if policy not in ("act", "pi05", "replay"):
            raise ValueError(f"policy 必须是 act / pi05 / replay，收到 {policy!r}")
        if timeout <= 0:
            raise ValueError(f"timeout 必须为正数，收到 {timeout}")

        if policy == "replay":
            if not self.self_test:
                if not dataset:
                    raise ValueError("replay 缺少 dataset（数据集根目录）")
                if not (Path(dataset) / "meta/info.json").is_file():
                    raise ValueError(f"数据集缺少 meta/info.json：{dataset}")
                if episode < 0:
                    raise ValueError(f"episode 必须 >= 0，收到 {episode}")
            return task, policy, timeout, "", "", dataset, episode

        # act / pi05：走策略推理
        if not ckpt:
            raise ValueError("缺少 ckpt")
        if not self.self_test:
            # 自检只验协议，不要求权重落盘
            if not (Path(ckpt) / "config.json").is_file():
                raise ValueError(f"权重目录缺少 config.json：{ckpt}")
            if not (Path(ckpt) / "model.safetensors").is_file():
                raise ValueError(f"权重目录缺少 model.safetensors：{ckpt}")
        if not prompt:
            raise ValueError("缺少 prompt（必须与训练数据集任务文本逐字一致）")
        return task, policy, timeout, prompt, ckpt, "", 0

    def _start_run(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        try:
            task, policy, timeout, prompt, ckpt, dataset, episode = self._validate_run(req)
        except ValueError as exc:
            self._send(conn, wlock, {"event": "error", "error": "bad_request", "message": str(exc)})
            return

        with self._lock:
            handover = self._handover
            busy = handover or self._session is not None
            if not busy:
                self._run_seq += 1
                sess = _Session(
                    task=task,
                    policy=policy,
                    run_id=self._run_seq,
                    dataset=dataset,
                    episode=episode,
                    conn=conn,
                    wlock=wlock,
                )
                self._session = sess

        if busy:
            self._send(
                conn,
                wlock,
                {
                    "event": "error",
                    "error": "busy",
                    "message": "正在切换策略，请稍后" if handover else "已有子任务在跑，先发 stop 或等它结束",
                },
            )
            return

        # 先回 accepted，再起 worker：避免极短自检里 done 抢在 accepted 前面
        self._session_send(
            sess, {"event": "accepted", "task": task, "policy": policy, "run_id": sess.run_id}
        )
        watch = req.get("watch")
        with self._lock:
            self._run_thread = threading.Thread(
                target=self._run_worker,
                args=(sess, timeout, prompt, ckpt, dataset, episode, watch),
                name=f"run-{task}",
                daemon=True,
            )
            self._run_thread.start()

    def _run_worker(
        self,
        sess: _Session,
        timeout: float,
        prompt: str,
        ckpt: str,
        dataset: str,
        episode: int,
        watch: dict | None = None,
    ) -> None:
        started = time.monotonic()
        result = "error"
        detail = ""
        try:
            if self.self_test:
                self._execute_selftest(sess, timeout)
            elif sess.policy == "replay":
                self._execute_replay(sess, timeout, dataset, episode)
            else:
                self._execute_run(sess, timeout, prompt, ckpt, watch)
            if sess.reason is not None:
                result = sess.reason
            else:
                # 没有 stop 请求：ACT/pi0.5 跑满 duration = 超时；replay 放完 = 成功
                result = "ok" if sess.policy == "replay" else "timeout"
        except Exception as exc:  # noqa: BLE001 - 任何异常都映射成后端错误
            result = "error"
            detail = f"{type(exc).__name__}: {exc}"
            log.error("子任务异常：%s\n%s", detail, traceback.format_exc())
        finally:
            elapsed = time.monotonic() - started
            exit_code = EXIT_CODES[result]
            payload = {
                "event": "done",
                "task": sess.task,
                "policy": sess.policy,
                "run_id": sess.run_id,
                "result": result,
                "exit_code": exit_code,
                "elapsed_s": round(elapsed, 2),
                "timeout_s": timeout,
                "trigger": sess.trigger,
            }
            if detail:
                payload["detail"] = detail
            log.info(
                "子任务结束：%s result=%s rc=%d elapsed=%.1fs trigger=%s",
                sess.task,
                result,
                exit_code,
                elapsed,
                sess.trigger,
            )
            with self._lock:
                suppress = sess.suppress_done
                self._session = None
                self._run_thread = None
            if not suppress:
                self._session_send(sess, payload)

    def _execute_selftest(self, sess: _Session, timeout: float) -> None:
        """不碰硬件/权重：模拟一段可被 stop 打断的执行。"""
        limit = min(max(timeout, 0.05), 2.0)
        log.info("[self-test] 模拟执行 %s（上限 %.2fs）", sess.task, limit)
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            if sess.stop_event.wait(0.05):
                break

    @staticmethod
    def _load_home_position() -> dict | None:
        """从标准零位数据集 ep0 首帧 observation.state 读取关节零位（动作坐标系，度）。"""
        dataset = Path(os.environ.get("B601_HOME_DATASET", DEFAULT_HOME_DATASET)).expanduser()
        info_path = dataset / "meta" / "info.json"
        if not info_path.is_file():
            log.warning("标准零位数据集缺少 meta/info.json：%s", dataset)
            return None
        try:
            import pyarrow.compute as pc
            import pyarrow.parquet as pq

            info = json.loads(info_path.read_text(encoding="utf-8"))
            names = info["features"]["observation.state"]["names"]
            state = None
            for path in sorted((dataset / "data").rglob("*.parquet")):
                table = pq.read_table(
                    path, columns=["episode_index", "frame_index", "observation.state"]
                )
                hit = table.filter(
                    pc.and_(
                        pc.equal(table["episode_index"], 0),
                        pc.equal(table["frame_index"], 0),
                    )
                )
                if hit.num_rows:
                    state = hit["observation.state"][0].as_py()
                    break
            if state is None or len(state) != len(names):
                log.warning("标准零位读取失败：%s 中找不到 ep0 首帧或维度不符", dataset)
                return None
            home = {str(name): float(value) for name, value in zip(names, state)}
            log.info(
                "已从数据集加载标准零位（%s ep0 首帧）：%s",
                dataset,
                " ".join(f"{k[:-4]}={v:.2f}" for k, v in home.items()),
            )
            return home
        except Exception:  # noqa: BLE001 - 数据集异常时退回旧逻辑
            log.exception("加载标准零位失败：%s", dataset)
            return None

    def _get_home_position(self) -> dict | None:
        if self._home_position is None:
            self._home_position = self._load_home_position()
        return self._home_position

    def _bind_home_position(self, task: str, ctx: Any) -> None:
        """每段 teardown 都回到数据集 ep0 首帧定义的标准零位，避免链式漂移。"""
        home = self._get_home_position()
        if home is not None:
            ctx.hardware.initial_position = dict(home)
            return
        # 数据集不可用时退回旧逻辑：仅 A1 起点记录
        initial = getattr(ctx.hardware, "initial_position", None)
        if task == "A1" and initial:
            self._home_position = dict(initial)
            log.info("标准零位不可用，退化记录 A1 起点（%d 个关节）", len(self._home_position))

    def _prime_to_task_pose(self, prompt: str) -> None:
        """把机械臂摆到该任务在训练集里的「真实首帧位姿」（关节空间线性 ramp）。

        pi0.5 是闭环策略，但起手姿态必须在训练分布内；触屏四阶段（选饮品/调杯量/调豆量/按开始）
        的首帧离零位有 40~65°，从零位直接推理会落到分布外。摆位必须和推理在同一进程、同一条 CAN，
        因此放在 build_rollout_context 之后、strategy.run 之前（这里在 strategy.setup 后调用）。

        环境变量：
          B601_PRIME=0            关闭摆位（默认开启）
          B601_PRIME_POSES_FILE   位姿表路径（默认 g4_2026-12_new_data/task_start_poses_coffee_mix5ds.tsv）
          B601_PRIME_STEPS        插值步数（默认 90 ≈ 3s @30fps）
          B601_PRIME_FPS          默认 30
          B601_PRIME_MAX_DELTA    单关节最大允许变化（默认 90°）
          B601_PRIME_FORCE=1      忽略单关节限幅
        """
        if os.environ.get("B601_PRIME", "1") != "1" or not prompt:
            return
        poses_file = os.environ.get("B601_PRIME_POSES_FILE") or str(
            Path(__file__).resolve().parent.parent
            / "g4_2026-12_new_data"
            / "task_start_poses_coffee_mix5ds.tsv"
        )
        if not Path(poses_file).exists():
            log.info("跳过摆位：位姿表不存在 %s", poses_file)
            return
        try:
            from prime_to_task_pose import parse_poses, ramp_to_pose
        except Exception as exc:  # noqa: BLE001 - 摆位模块缺失时降级为不摆位
            log.warning("摆位模块不可用，跳过摆位：%r", exc)
            return
        try:
            hit = parse_poses(Path(poses_file)).get(prompt)
        except Exception as exc:  # noqa: BLE001 - 位姿表解析失败时降级为不摆位
            log.warning("位姿表解析失败，跳过摆位：%r", exc)
            return
        if not hit:
            log.info("跳过摆位：位姿表里没有任务文本 %r", prompt)
            return
        target = np.asarray(hit["pose"], dtype=np.float32)
        log.info("摆位到任务首帧（task_index=%d, episode=%d）", hit["task_index"], hit["episode"])
        rc = ramp_to_pose(
            self.robot,
            target,
            steps=int(os.environ.get("B601_PRIME_STEPS", "90")),
            fps=float(os.environ.get("B601_PRIME_FPS", "30")),
            max_delta=float(os.environ.get("B601_PRIME_MAX_DELTA", "90")),
            force=os.environ.get("B601_PRIME_FORCE", "0") == "1",
        )
        if rc != 0:
            raise RuntimeError(f"摆位被单关节限幅拦下（rc={rc}），中止本段推理")

    def _execute_run(self, sess: _Session, timeout: float, prompt: str, ckpt: str,
                     watch: dict | None = None) -> None:
        from lerobot.rollout import RolloutConfig, build_rollout_context, create_strategy
        from lerobot.rollout.configs import BaseStrategyConfig
        from lerobot.rollout.inference import SyncInferenceConfig

        policy_config = self._build_policy_config(sess.policy, ckpt)
        if sess.policy == "act":
            inference = SyncInferenceConfig(seam_max_step_deg=3.0, seam_jump_threshold_deg=12.0)
            rename_map: dict[str, str] = {}
        else:
            inference = SyncInferenceConfig()
            rename_map = self._infer_rename_map(ckpt)

        cfg = RolloutConfig(
            robot=self.robot_cfg,
            policy=policy_config,
            strategy=BaseStrategyConfig(),
            inference=inference,
            fps=30.0,
            duration=timeout,
            task=prompt,
            display_data=self.display_data,
            display_compressed_images=False,
            play_sounds=False,
            device=self.device,
            rename_map=rename_map,
            return_to_initial_position=False,  # 归零改由 agent 侧闭环归零完成
        )

        log.info(
            "开始 %s（policy=%s, ckpt=%s, timeout=%.0fs）",
            sess.task,
            sess.policy,
            ckpt,
            timeout,
        )
        ctx = build_rollout_context(cfg, sess.stop_event)
        self._bind_home_position(sess.task, ctx)
        strategy = create_strategy(cfg.strategy)
        # 放置类任务：并发 watcher 轮询「夹爪松爪 + 杯子在目标区」，命中则终止子任务
        watch_stop = threading.Event()
        watcher = None
        if watch and watch.get("type") == "place_gate":
            watcher = threading.Thread(
                target=self._place_watch_worker,
                args=(sess, watch, watch_stop),
                name=f"watch-{sess.task}",
                daemon=True,
            )
            watcher.start()
        try:
            strategy.setup(ctx)
            self._prime_to_task_pose(prompt)
            with (self._cart_guard.active() if self._cart_guard else nullcontext()):
                strategy.run(ctx)
        finally:
            watch_stop.set()
            if watcher is not None:
                watcher.join(timeout=2.0)
            # setup 失败也要 teardown：停掉 inference engine，再做闭环归零
            try:
                strategy.teardown(ctx)
            finally:
                home = self._home_position or getattr(ctx.hardware, "initial_position", None)
                residual = self._smooth_home(home) if home else None
                log.info(
                    "子任务收尾完成（归零目标：%s，最大残差：%s）",
                    "数据集标准零位" if self._home_position else "本段起点",
                    f"{residual:.2f}°" if residual is not None else "跳过",
                )

    def _execute_replay(
        self, sess: _Session, timeout: float, dataset_root: str, episode: int
    ) -> None:
        """重放数据集 episode（等价 06_replay_rerun.py，但复用常驻机械臂/相机）。

        与策略推理无关：按数据集 fps 逐帧下发录制的 action，不加载权重。
        """
        from lerobot.datasets import LeRobotDataset
        from lerobot.processor import make_default_robot_action_processor
        from lerobot.utils.constants import ACTION
        from lerobot.utils.cycle_timer import CycleTimer
        from lerobot.utils.visualization_utils import log_visualization_data

        repo_id = f"local/{Path(dataset_root).name}"
        dataset = LeRobotDataset(repo_id, root=dataset_root, episodes=[episode])
        actions = dataset.select_columns(ACTION)
        action_names = list(dataset.features[ACTION]["names"])
        processor = make_default_robot_action_processor()
        fps = float(dataset.fps)
        total = len(actions)
        log.info(
            "replay 开始：%s episode=%d（%d 帧 @ %.0fHz，上限 %.0fs）",
            dataset_root,
            episode,
            total,
            fps,
            timeout,
        )

        initial = {k: v for k, v in self.robot.get_observation().items() if k.endswith(".pos")}
        home = dict(self._get_home_position() or initial)
        log.info("replay 归零目标：%s", "数据集标准零位" if self._home_position else "replay 起点")
        timer = CycleTimer(fps, records_data=False)
        deadline = time.monotonic() + timeout
        try:
            with (self._cart_guard.active() if self._cart_guard else nullcontext()):
                idx = 0
                while idx < total:
                    if sess.stop_event.is_set():
                        log.info("replay 收到停止请求 @ frame %d", idx)
                        break
                    if time.monotonic() >= deadline:
                        sess.reason = "timeout"
                        log.info("replay 达到 %.0fs 上限 @ frame %d", timeout, idx)
                        break
                    timer.tick()
                    row = actions[idx][ACTION]
                    action = {name: row[i] for i, name in enumerate(action_names)}
                    obs = self.robot.get_observation()
                    self.robot.send_action(processor((action, obs)))
                    if self.display_data:
                        log_visualization_data(
                            "rerun", observation=obs, action=action, compress_images=False
                        )
                    idx += 1
                    timer.wait()
        finally:
            timer.log_run_summary()
            self._smooth_home(home)

    def _smooth_home(
        self,
        target: dict,
        duration_s: float = 3.0,
        fps: int = 50,
        tol_deg: float = 1.0,
        settle_timeout_s: float = 3.0,
        hold_s: float = 0.5,
    ) -> float | None:
        """慢速插值到目标位姿，再闭环收敛 + 保持，返回最终最大残差（度）。"""
        if not target:
            return None
        from lerobot.utils.robot_utils import precise_sleep

        def _obs_positions() -> dict:
            return {k: float(v) for k, v in self.robot.get_observation().items() if k in target}

        try:
            current = _obs_positions()
            steps = max(int(duration_s * fps), 1)
            for step in range(1, steps + 1):
                t = step / steps
                self.robot.send_action({k: current[k] * (1 - t) + target[k] * t for k in current})
                precise_sleep(1 / fps)

            # 闭环收敛：持续下发目标，直到残差进入容差或超时
            deadline = time.monotonic() + settle_timeout_s
            while True:
                self.robot.send_action({k: target[k] for k in current})
                pos = _obs_positions()
                residual = max(abs(target[k] - pos[k]) for k in target)
                if residual <= tol_deg or time.monotonic() >= deadline:
                    break
                precise_sleep(0.1)

            # 保持一小段时间，确保机械臂停稳后再交给下一段
            for _ in range(max(int(hold_s * 20), 1)):
                self.robot.send_action({k: target[k] for k in current})
                precise_sleep(1 / 20)
        except Exception:  # noqa: BLE001 - 归零失败也不能让 agent 退出
            log.exception("归零失败")
            return None

        final = _obs_positions()
        residual = max(abs(target[k] - final[k]) for k in target)
        log.info(
            "归零完成：最大残差 %.2f°（%s）",
            residual,
            "达标" if residual <= tol_deg else "超过容差，可能被挡/限位",
        )
        return residual

    # ------------------------------------------------------------------ 热切换

    def _status_payload(self) -> dict:
        with self._lock:
            sess = self._session
            return {
                "event": "status",
                "ok": True,
                "busy": sess is not None,
                "handover": self._handover,
                "task": sess.task if sess else None,
                "policy": sess.policy if sess else None,
                "run_id": sess.run_id if sess else 0,
                "loaded": self._loaded_models(),
                "pid": os.getpid(),
            }

    def _start_switch(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        """停当前会话（含 3s 归零），再在同一机械臂/相机上起新策略。"""
        try:
            task, policy, timeout, prompt, ckpt, dataset, episode = self._validate_run(req)
        except ValueError as exc:
            self._send(
                conn, wlock, {"event": "error", "error": "bad_request", "message": str(exc)}
            )
            return

        with self._lock:
            if self._handover:
                self._send(
                    conn,
                    wlock,
                    {"event": "error", "error": "busy", "message": "已有一次切换在进行"},
                )
                return
            old = self._session
            old_thread = self._run_thread
            from_policy = old.policy if old else None
            self._handover = True

        log.info("热切换请求：%s → %s（task=%s）", from_policy, policy, task)
        self._send(
            conn,
            wlock,
            {"event": "switching", "from": from_policy, "to": policy, "task": task},
        )

        def worker() -> None:
            try:
                if old is not None:
                    with self._lock:
                        old.suppress_done = True
                        if old.reason is None:
                            old.reason = "switch"
                            old.stop_event.set()
                    if old_thread is not None:
                        old_thread.join(timeout=60.0)
                    if old_thread is not None and old_thread.is_alive():
                        self._send(
                            conn,
                            wlock,
                            {
                                "event": "error",
                                "error": "internal",
                                "message": "上一段 60s 内未完成归零，取消切换",
                            },
                        )
                        return

                with self._lock:
                    if self._session is not None:
                        self._send(
                            conn,
                            wlock,
                            {"event": "error", "error": "busy", "message": "切换窗口被占用"},
                        )
                        return
                    self._run_seq += 1
                    sess = _Session(
                        task=task,
                        policy=policy,
                        run_id=self._run_seq,
                        dataset=dataset,
                        episode=episode,
                        conn=conn,
                        wlock=wlock,
                    )
                    self._session = sess

                log.info("热切换生效：%s（run_id=%d）", policy, sess.run_id)
                self._session_send(
                    sess,
                    {
                        "event": "accepted",
                        "task": task,
                        "policy": policy,
                        "run_id": sess.run_id,
                        "switched": True,
                    },
                )
                with self._lock:
                    self._run_thread = threading.Thread(
                        target=self._run_worker,
                        args=(sess, timeout, prompt, ckpt, dataset, episode),
                        name=f"run-{task}-{sess.run_id}",
                        daemon=True,
                    )
                    self._run_thread.start()
            finally:
                with self._lock:
                    self._handover = False

        self._handover_thread = threading.Thread(
            target=worker, name="handover", daemon=True
        )
        self._handover_thread.start()

    def _ensure_zero(self) -> None:
        """主动把机械臂平滑带回标准零位（abort 兜底，不依赖 teardown）。"""
        home = self._get_home_position()
        if not home:
            log.warning("尚无标准零位（标准零位数据集不可用），无法主动归零")
            return
        self._smooth_home(home, duration_s=4.0)

    def _start_zero(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        """只停当前会话并等待归零，不启动新策略。"""
        with self._lock:
            if self._handover:
                self._send(
                    conn,
                    wlock,
                    {"event": "error", "error": "busy", "message": "已有一次切换在进行"},
                )
                return
            old = self._session
            old_thread = self._run_thread
            self._handover = True

        if old is None:
            log.info("归零请求：无活动会话，主动平滑归零")
            self._send(conn, wlock, {"event": "zeroing", "task": "idle"})

            def worker_idle() -> None:
                try:
                    self._ensure_zero()
                    self._send(conn, wlock, {"event": "zeroed", "task": "idle", "already": True})
                finally:
                    with self._lock:
                        self._handover = False

            self._handover_thread = threading.Thread(target=worker_idle, name="zero", daemon=True)
            self._handover_thread.start()
            return

        log.info("归零请求：停止 %s 并等待归零", old.policy)
        self._send(conn, wlock, {"event": "zeroing", "task": old.task})

        def worker() -> None:
            try:
                with self._lock:
                    old.suppress_done = True
                    if old.reason is None:
                        old.reason = "zero"
                        old.stop_event.set()
                if old_thread is not None:
                    old_thread.join(timeout=60.0)
                if old_thread is not None and old_thread.is_alive():
                    self._send(
                        conn,
                        wlock,
                        {"event": "error", "error": "internal", "message": "60s 内未完成归零"},
                    )
                    return
                self._ensure_zero()
                log.info("归零完成：%s", old.task)
                self._send(conn, wlock, {"event": "zeroed", "task": old.task, "already": False})
            finally:
                with self._lock:
                    self._handover = False

        self._handover_thread = threading.Thread(target=worker, name="zero", daemon=True)
        self._handover_thread.start()

    # ------------------------------------------------------------------ 连接处理

    def _handle_conn(self, conn: socket.socket) -> None:
        wlock = threading.Lock()
        log.info("客户端已连接")
        try:
            buf = b""
            while not self._shutdown.is_set():
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode("utf-8", "replace").strip()
                    if line:
                        self._handle_line(line, conn, wlock)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            log.info("客户端已断开")

    def _gate_ready(self, conn: socket.socket, wlock: threading.Lock, op: str) -> bool:
        """cup_gate / phase_gate 公共前置检查：非自检、机械臂就绪且不 busy。"""
        if self.self_test or self.robot is None:
            self._send(conn, wlock, {"event": "error", "error": "self_test",
                                     "message": f"self-test 模式没有相机，无法 {op}"})
            return False
        with self._lock:
            busy = self._session is not None or self._handover
        if busy:
            self._send(conn, wlock, {"event": "error", "error": "busy",
                                     "message": "子任务正在执行，结束后再判定"})
            return False
        return True

    @staticmethod
    def _parse_frames_interval(req: dict) -> tuple[int, float]:
        frames = max(1, min(int(req.get("frames", 5)), 15))
        interval = max(float(req.get("interval", 0.2)), 0.0)
        return frames, interval

    def _get_gate(self) -> Any:
        with self._cup_gate_lock:
            if self._cup_gate is None:
                import phase_gate as pg

                self._cup_gate = pg.PhaseGate(device=self.device)
                log.info("phase_gate 模型已加载：%s", self._cup_gate.model_path)
            return self._cup_gate

    def _capture_frames(self, camera: str, frames: int, interval: float) -> list[Any]:
        shots = []
        for i in range(frames):
            shots.append(self.robot.get_observation()[camera])
            if i + 1 < frames:
                time.sleep(interval)
        return shots

    def _handle_cup_gate(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        """阶段一判定：复用常驻 front 相机抓末 N 帧，按 P2 + tight ROI 投票。"""
        if not self._gate_ready(conn, wlock, "cup_gate"):
            return
        try:
            frames, interval = self._parse_frames_interval(req)
            gate = self._get_gate()
            shots = self._capture_frames("front", frames, interval)
            res = gate.evaluate(shots, phase="cup_on_tray")
        except Exception as exc:  # noqa: BLE001 - 取帧/显存错误都回给调用方
            log.error("cup_gate 失败：%s", exc, exc_info=True)
            self._send(conn, wlock, {"event": "error", "error": "internal",
                                     "message": f"{type(exc).__name__}: {exc}"})
            return

        log.info("cup_gate：ok=%s yes=%s/%s votes=%s",
                 res["ok"], res["yes"], res["n"], res["votes"])
        self._send(conn, wlock, {"event": "cup_gate", **res})

    def _handle_phase_gate(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        """通用阶段判定：按 phase_gate.PHASES[phase] 的相机/ROI/prompt 做末 N 帧投票。"""
        if not self._gate_ready(conn, wlock, "phase_gate"):
            return
        phase = str(req.get("phase", "")).strip()
        params = req.get("params") or {}
        if not isinstance(params, dict):
            self._send(conn, wlock, {"event": "error", "error": "bad_request",
                                     "message": "params 必须是 JSON 对象"})
            return
        try:
            frames, interval = self._parse_frames_interval(req)
            gate = self._get_gate()
            camera = str(gate.spec(phase).get("camera", "front"))
            shots = self._capture_frames(camera, frames, interval)
            res = gate.evaluate(shots, phase=phase, params=params)
        except ValueError as exc:
            self._send(conn, wlock, {"event": "error", "error": "bad_request", "message": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - 取帧/显存错误都回给调用方
            log.error("phase_gate 失败：%s", exc, exc_info=True)
            self._send(conn, wlock, {"event": "error", "error": "internal",
                                     "message": f"{type(exc).__name__}: {exc}"})
            return

        log.info("phase_gate[%s]：ok=%s yes=%s/%s votes=%s",
                 phase, res["ok"], res["yes"], res["n"], res["votes"])
        self._send(conn, wlock, {"event": "phase_gate", **res})

    def _handle_place_gate(self, req: dict, conn: socket.socket, wlock: threading.Lock) -> None:
        """放杯成功判定：top 相机 ROI 检测到杯子在目标区即命中（不依赖夹爪角度）。"""
        if not self._gate_ready(conn, wlock, "place_gate"):
            return
        try:
            area = int(req.get("area", 1))
            frames, interval = self._parse_frames_interval(req)
            chk = self._check_place(area, frames, interval)
        except ValueError as exc:
            self._send(conn, wlock, {"event": "error", "error": "bad_request", "message": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - 取帧/夹爪读取错误都回给调用方
            log.error("place_gate 失败：%s", exc, exc_info=True)
            self._send(conn, wlock, {"event": "error", "error": "internal",
                                     "message": f"{type(exc).__name__}: {exc}"})
            return

        log.info("place_gate[area=%d]：ok=%s cup_ok=%s", area, chk["ok"], chk["cup_ok"])
        self._send(conn, wlock, {"event": "place_gate", "area": area, **chk})

    def _check_place(self, area: int, frames: int, interval: float) -> dict:
        """top 相机 ROI 检测杯子在目标区，返回 {ok, cup_ok, gate}（不依赖夹爪角度）。"""
        gate = self._get_gate()
        shots = self._capture_frames("top", frames, interval)
        cup = gate.evaluate(shots, phase="area_placed", params={"area": area})
        cup_ok = bool(cup.get("ok"))
        return {
            "ok": cup_ok,
            "cup_ok": cup_ok,
            "gate": cup,
        }

    def _place_watch_worker(self, sess: _Session, watch: dict, watch_stop: threading.Event) -> None:
        """放置子任务的并发 watcher：先等 wait_s，再每 poll_s 检测一次，命中后再等 extra_run_s 后终止。"""
        area = int(watch.get("area", 1))
        wait_s = float(watch.get("wait_s", 5.0))
        poll_s = float(watch.get("poll_s", 1.0))
        frames = int(watch.get("frames", 5))
        interval = float(watch.get("interval", 0.2))
        extra_run_s = float(watch.get("extra_run_s", 10.0))
        log.info("place_gate watcher 启动：area=%d wait=%.1fs poll=%.1fs extra_run=%.1fs",
                 area, wait_s, poll_s, extra_run_s)
        time.sleep(wait_s)
        while not watch_stop.is_set() and not sess.stop_event.is_set():
            try:
                chk = self._check_place(area, frames, interval)
                if chk["ok"] and not watch_stop.is_set():
                    log.info("place_gate 命中：cup_ok=True，再让模型继续执行 %.1fs 后终止", extra_run_s)
                    time.sleep(extra_run_s)
                    if not watch_stop.is_set() and not sess.stop_event.is_set():
                        sess.reason = "place_done"
                        sess.stop_event.set()
                    return
            except Exception as exc:  # noqa: BLE001 - 单次检测失败忽略，下轮重试
                log.warning("place_gate watcher 单次检测失败（忽略）：%s", exc)
            time.sleep(poll_s)

    def _handle_line(self, line: str, conn: socket.socket, wlock: threading.Lock) -> None:
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("请求必须是 JSON 对象")
        except Exception as exc:  # noqa: BLE001
            self._send(conn, wlock, {"event": "error", "error": "bad_request", "message": str(exc)})
            return

        op = str(req.get("op", "")).strip()
        if op == "health":
            self._send(conn, wlock, self._health_payload())
        elif op == "status":
            self._send(conn, wlock, self._status_payload())
        elif op == "run":
            self._start_run(req, conn, wlock)
        elif op == "cup_gate":
            self._handle_cup_gate(req, conn, wlock)
        elif op == "phase_gate":
            self._handle_phase_gate(req, conn, wlock)
        elif op == "place_gate":
            self._handle_place_gate(req, conn, wlock)
        elif op == "switch":
            self._start_switch(req, conn, wlock)
        elif op == "zero":
            self._start_zero(req, conn, wlock)
        elif op == "stop":
            reason = str(req.get("reason", "")).strip()
            if reason not in STOP_REASONS:
                self._send(
                    conn,
                    wlock,
                    {
                        "event": "error",
                        "error": "bad_request",
                        "message": f"stop.reason 必须是 {'|'.join(STOP_REASONS)}，收到 {reason!r}",
                    },
                )
                return
            accepted = self._request_stop(reason)
            self._send(
                conn,
                wlock,
                {"event": "stop_ack", "reason": reason, "accepted": accepted},
            )
        elif op == "shutdown":
            self._request_stop("aborted")
            self._send(conn, wlock, {"event": "bye"})
            self._shutdown.set()
        else:
            self._send(
                conn,
                wlock,
                {"event": "error", "error": "bad_request", "message": f"未知 op：{op!r}"},
            )

    # ------------------------------------------------------------------ 服务主循环

    def _bind_socket(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            # 只在确实没人监听时清理，避免把另一个 agent 的 socket 删掉
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.socket_path))
            except OSError:
                self.socket_path.unlink()
            else:
                probe.close()
                raise SystemExit(f"❌ socket 已被占用：{self.socket_path}（已有 agent 在跑？）")
            finally:
                probe.close()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        srv.listen(8)
        srv.settimeout(0.5)
        self._server = srv
        log.info("监听 unix socket：%s", self.socket_path)

    def _on_signal(self, signum, _frame) -> None:
        log.info("收到信号 %s：结束当前子任务并退出", signal.Signals(signum).name)
        self._request_stop("aborted")
        self._shutdown.set()

    def serve(self) -> None:
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

        if self.display_data and not self.self_test:
            try:
                from lerobot.utils.visualization_utils import init_visualization

                init_visualization("rerun", session_name="coffee_agent")
                self._visualization_ready = True
            except Exception as exc:  # noqa: BLE001 - 可视化失败不影响推理
                log.warning("Rerun 初始化失败（继续无可视化）：%s", exc)

        if not self.self_test:
            self._init_pi05_lite()
            self._init_hardware()
            self._install_rollout_patches()
            if self._preload_specs:
                threading.Thread(target=self._preload, name="preload", daemon=True).start()

        self._bind_socket()
        assert self._server is not None
        log.info("coffee_agent 就绪（pid=%d, self_test=%s）", os.getpid(), self.self_test)

        try:
            while not self._shutdown.is_set():
                try:
                    conn, _ = self._server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        log.info("agent 退出中...")
        self._request_stop("aborted")
        thread = self._run_thread
        if thread is not None:
            thread.join(timeout=30.0)
        handover = self._handover_thread
        if handover is not None:
            handover.join(timeout=30.0)
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        try:
            if self.socket_path.exists():
                self.socket_path.unlink()
        except OSError:
            pass
        if self._visualization_ready:
            try:
                from lerobot.utils.visualization_utils import shutdown_visualization

                shutdown_visualization("rerun")
            except Exception:  # noqa: BLE001
                pass
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception:  # noqa: BLE001 - 退出阶段不抛
                log.exception("断开机械臂失败")
        log.info("agent 已退出")


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------


def _parse_preload(spec: str | None) -> list[tuple[str, str]]:
    """解析 ``--preload``：``type:path`` / ``type=path``，逗号分隔。"""
    if not spec:
        return []
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = ":" if ":" in item else ("=" if "=" in item else None)
        if sep is None:
            raise SystemExit(f"❌ --preload 格式应为 type:path，收到 {item!r}")
        ptype, path = item.split(sep, 1)
        ptype = ptype.strip().lower()
        if ptype not in ("act", "pi05"):
            raise SystemExit(f"❌ --preload 的策略类型只能是 act/pi05，收到 {ptype!r}")
        out.append((ptype, path.strip()))
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[4]  # .../dev/lerobot
    parser = argparse.ArgumentParser(description="咖啡子任务常驻推理 agent")
    parser.add_argument(
        "--socket",
        default=os.environ.get(
            "B601_AGENT_SOCKET",
            str(Path.home() / "dev/lerobot/self_scripts/_logs/coffee_agent.sock"),
        ),
        help="unix socket 路径",
    )
    parser.add_argument("--log-file", default="", help="agent 日志文件（空=只输出 stderr）")
    parser.add_argument(
        "--preload",
        default=os.environ.get("PRELOAD", ""),
        help="启动后异步预加载，逗号分隔的 type:path（如 pi05:/path,act:/path2）",
    )
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument(
        "--display-data",
        type=int,
        default=int(os.environ.get("DISPLAY_DATA", "1")),
        help="1=启用 Rerun 可视化（默认），0=关闭",
    )
    parser.add_argument("--self-test", action="store_true", help="不连硬件、不加载权重，仅验证协议")
    parser.add_argument("--repo-root", default=str(repo_root), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    agent = CoffeeAgent(args)
    agent._setup_logging()
    log.info(
        "启动参数：socket=%s log=%s device=%s self_test=%s preload=%s",
        agent.socket_path,
        agent.log_file or "<stderr>",
        agent.device,
        agent.self_test,
        args.preload or "<空>",
    )
    log.info("启动时间：%s", datetime.now().isoformat(timespec="seconds"))
    try:
        agent.serve()
    except SystemExit as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
