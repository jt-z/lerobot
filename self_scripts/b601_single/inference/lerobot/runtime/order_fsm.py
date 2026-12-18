#!/usr/bin/env python
"""咖啡订单状态机：外部订单 → 展开成子任务序列 → 逐段执行 + 逐段 ROI 检测。

流程（默认分步 touch + 逐步检测，每阶段可独立判定）：

    IDLE → PLACE_CUP → SELECT_DRINK → SET_VOLUME → SET_BEAN → PRESS_START
         → WAIT_BREW → PLACE_AREA → DONE
        （任意阶段检测失败 → 重试 retry 次 → 仍失败 → ABORT）

* 动作执行：把 ``run`` 指令发给常驻 coffee_agent.py（机械臂/相机/权重常驻）。
* 完成检测：动作结束后发 ``phase_gate``，由 phase_gate.PHASES 里的固定 ROI + prompt 判定。
* 任务文本与 b601_coffee_mix_5ds 训练集 meta/tasks.parquet 逐字一致（≤48 token）。

外部订单（Order，JSON）：

    {"drink":"espresso","volume":"small","bean":1,"area":1}
    drink:  espresso|lungo|americano|latte|hot_water
    volume: small|medium|large（hot_water 忽略）
    bean:   1|2|3（hot_water 忽略）
    area:   1|2|3

用法::

    python order_fsm.py --order '{"drink":"espresso","volume":"small","bean":1,"area":2}'
    python order_fsm.py --order-file /tmp/order.json --dry-run
    python order_fsm.py --order '{"drink":"americano","volume":"large","bean":3,"area":3}' --retry 1

单子任务（--subtask，阶段名或 touch 短名）::

    python order_fsm.py --subtask place_cup --dry-run
    python order_fsm.py --subtask select_drink --drink lungo --dry-run
    python order_fsm.py --subtask set_volume --volume large --dry-run
    python order_fsm.py --subtask vol_m --dry-run
    python order_fsm.py --subtask place_area --area 2 --dry-run
    python order_fsm.py --list-subtasks

退出码：0 全部通过 / 2 阶段检测失败 / 3 超时 / 4 环境/参数错误 / 130 中止。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

EXIT_OK, EXIT_FAIL, EXIT_TIMEOUT, EXIT_ERROR, EXIT_ABORT = 0, 2, 3, 4, 130

# 与 b601_coffee_mix_5ds 训练集 meta/tasks.parquet 逐字一致的任务文本
# 放杯阶段：用 full_order 数据集 task11（es_s1=Espresso/Small/bean1）的完整 prompt，
# 本阶段只需模型完成开头的放杯动作，后续 select/set/press 由各阶段分别执行。
PLACE_CUP_PROMPT = (
    "From the home pose, pick up the cup, place it on the coffee outlet. Use the "
    "gripper tip to select Espresso on the coffee machine panel, set the cup volume "
    "to Small, set the bean amount to level 1, press the Start button, then return "
    "to the home pose."
)
DRINK_PROMPTS = {
    "espresso": "Use the gripper tip to select Espresso on the coffee machine panel.",
    "lungo": "Use the gripper tip to select Lungo on the coffee machine panel.",
    "americano": "Use the gripper tip to select Americano on the coffee machine panel.",
    "latte": "Use the gripper tip to select Latte on the coffee machine panel.",
    "hot_water": "Use the gripper tip to select Hot Water on the coffee machine panel.",
}
VOLUME_PROMPTS = {
    "small": "Use the gripper tip to set the cup volume to Small on the coffee machine panel.",
    "medium": "Use the gripper tip to set the cup volume to Medium on the coffee machine panel.",
    "large": "Use the gripper tip to set the cup volume to Large on the coffee machine panel.",
}
BEAN_PROMPTS = {
    1: "Use the gripper tip to set the bean amount to level 1 on the coffee machine panel.",
    2: "Use the gripper tip to set the bean amount to level 2 on the coffee machine panel.",
    3: "Use the gripper tip to set the bean amount to level 3 on the coffee machine panel.",
}
START_PROMPT = "Use the gripper tip to press the Start button on the coffee machine panel."
# touch 细粒度原子技能（与 touch 数据集 meta/tasks.parquet 的 task_index 11/12 逐字一致）
PICK_CUP_PROMPT = "Use the gripper to pick up the coffee cup at the current position."
PLACE_DOWN_PROMPT = "Use the gripper to place the coffee cup down at the current position."
AREA_PROMPTS = {
    1: ("Pick up the filled cup from the silver drip tray under the coffee machine spout "
        "and place it in cup placement area 1. Return to the home pose."),
    2: ("Pick up the filled cup from the silver drip tray under the coffee machine spout "
        "and place it in cup placement area 2. Return to the home pose."),
    3: ("Pick up the filled cup from the silver drip tray under the coffee machine spout "
        "and place it in cup placement area 3. Return to the home pose."),
}

DRINKS = tuple(DRINK_PROMPTS)  # espresso/lungo/americano/latte
VOLUMES = tuple(VOLUME_PROMPTS)  # small/medium/large
BEANS = tuple(BEAN_PROMPTS)  # 1/2/3
AREAS = tuple(AREA_PROMPTS)  # 1/2/3

# 各饮品固定出液时长（秒）。start_pressed 触发后按此定时等待，即可视为出液完成。
BREW_DURATIONS = {
    "espresso": 20,
    "lungo": 21,
    "americano": 22,
    "latte": 23,
    "hot_water": 24,
}

# 各动作阶段单次推理时长（秒）：agent 跑满该时长报 timeout，FSM 视为正常跑完。
# 数值取自数据集内各任务时长均值分布；未列出的阶段沿用订单全局 timeout_s（--timeout）。
SUBTASK_TIMEOUTS = {
    "PLACE_CUP": 50.0,
    "SELECT_DRINK": 25.0,
    "SET_VOLUME": 35.0,
    "SET_BEAN": 35.0,
    "PRESS_START": 25.0,
    "PLACE_AREA": 45.0,
}

# 策略跑满 duration 时 agent 报 timeout，但对我们而言那是「正常跑完、等待检测」
_RUN_OK_RESULTS = ("ok", "timeout")


@dataclass
class Order:
    drink: str
    volume: str
    bean: int
    area: int
    order_id: str = ""
    retry: int = 2
    timeout_s: float = 40.0
    brew_wait_s: float = 0.0       # >0：覆盖默认出液时长；=0：按 BREW_DURATIONS 定时等待
    brew_timeout_s: float = 120.0
    place_wait_s: float = 5.0      # 放置检测：先等 5s 再开始轮询
    place_poll_s: float = 1.0      # 放置检测：每 1s 检测一次
    place_timeout_s: float = 30.0  # 放置检测：总超时
    place_extra_run_s: float = 5.0  # 检测到杯子后，再让模型继续执行 5s 再终止
    skip_volume_bean: bool = True   # True：整单跳过杯量/豆量阶段（动作+检测，默认跳过）

    def validate(self) -> None:
        if self.drink not in DRINKS:
            raise ValueError(f"drink 必须是 {'/'.join(DRINKS)}，收到 {self.drink!r}")
        if self.drink != "hot_water":
            if self.volume not in VOLUMES:
                raise ValueError(f"volume 必须是 {'/'.join(VOLUMES)}，收到 {self.volume!r}")
            if self.bean not in BEANS:
                raise ValueError(f"bean 必须是 {'/'.join(str(b) for b in BEANS)}，收到 {self.bean!r}")
        if self.area not in AREAS:
            raise ValueError(f"area 必须是 {'/'.join(str(a) for a in AREAS)}，收到 {self.area!r}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError(f"timeout_s 必须为正数，收到 {self.timeout_s!r}")
        if isinstance(self.retry, bool) or not isinstance(self.retry, int) or not 0 <= self.retry <= 10:
            raise ValueError(f"retry 必须是 0..10 的整数，收到 {self.retry!r}")
        for name in ("place_wait_s", "place_poll_s", "place_extra_run_s"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} 必须为非负有限数，收到 {v!r}")

    @staticmethod
    def from_dict(data: dict) -> "Order":
        try:
            bean = data.get("bean", 1)
            area = data.get("area", 1)
            if isinstance(bean, bool) or not isinstance(bean, int):
                raise ValueError(f"bean 必须是整数，收到 {bean!r}")
            if isinstance(area, bool) or not isinstance(area, int):
                raise ValueError(f"area 必须是整数，收到 {area!r}")
            _skip = data.get("skip_volume_bean", True)
            if isinstance(_skip, str):
                _skip = _skip.strip().lower() in ("1", "true", "yes", "on")
            if not isinstance(_skip, bool):
                raise ValueError(f"skip_volume_bean 必须是布尔，收到 {_skip!r}")
            order = Order(
                drink=str(data["drink"]).strip().lower(),
                volume=str(data.get("volume", "medium")).strip().lower(),
                bean=bean,
                area=area,
                order_id=str(data.get("order_id", "")).strip(),
                retry=int(data.get("retry", 2)),
                timeout_s=float(data.get("timeout_s", 40.0)),
                brew_wait_s=float(data.get("brew_wait_s", 0.0)),
                brew_timeout_s=float(data.get("brew_timeout_s", 120.0)),
                place_wait_s=float(data.get("place_wait_s", 5.0)),
                place_poll_s=float(data.get("place_poll_s", 1.0)),
                place_timeout_s=float(data.get("place_timeout_s", 30.0)),
                place_extra_run_s=float(data.get("place_extra_run_s", 5.0)),
                skip_volume_bean=_skip,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"订单字段非法：{exc}") from exc
        order.validate()
        return order


@dataclass
class Subtask:
    """单个子任务：动作生成（prompt）+ 状态检测（gate）的内聚描述。

    gate_mode 决定执行方式：
    * wait         —— 不动机器人，定时等待（WAIT_BREW）
    * sequential   —— 先跑完动作，再 phase_gate 检测（默认，多数面板阶段）
    * concurrent   —— 边跑边 watch 检测，命中后继续 extra_run_s 再停（PLACE_AREA）
    """

    name: str
    prompt: str | None
    gate: str | None
    gate_params: dict = field(default_factory=dict)
    gate_mode: str = "sequential"
    wait_s: float = 0.0


def build_subtasks(order: Order) -> list[Subtask]:
    """把订单展开成子任务序列（动作 + 检测 + 执行模式）。"""
    subtasks = [
        Subtask("PLACE_CUP", PLACE_CUP_PROMPT, "cup_on_tray", {}),
        Subtask("SELECT_DRINK", DRINK_PROMPTS[order.drink], "drink_selected", {"drink": order.drink}),
    ]
    if order.drink != "hot_water" and not order.skip_volume_bean:
        subtasks += [
            Subtask("SET_VOLUME", VOLUME_PROMPTS[order.volume], "volume_set", {"volume": order.volume}),
            Subtask("SET_BEAN", BEAN_PROMPTS[order.bean], "bean_set", {"bean": order.bean}),
        ]
    subtasks += [
        Subtask("PRESS_START", START_PROMPT, "start_pressed", {"drink": order.drink}),
        Subtask("WAIT_BREW", None, "brew_done", {}, gate_mode="wait",
                wait_s=order.brew_wait_s if order.brew_wait_s > 0 else BREW_DURATIONS.get(order.drink, 24)),
        Subtask("PLACE_AREA", AREA_PROMPTS[order.area], "area_placed", {"area": order.area},
                gate_mode="concurrent"),
    ]
    return subtasks


# touch 短名 → 饮品 / 杯量 / 豆量（与 run_pi05_coffee_touch.sh 的 IDS 对齐）
TOUCH_DRINK_OF = {
    "espresso": "espresso", "latte": "latte", "lungo": "lungo", "americano": "americano",
}
TOUCH_VOLUME_OF = {"vol_s": "small", "vol_m": "medium", "vol_l": "large"}
TOUCH_BEAN_OF = {"bean1": 1, "bean2": 2, "bean3": 3}


def build_single_subtask(
    name: str,
    *,
    drink: str = "espresso",
    volume: str = "medium",
    bean: int = 1,
    area: int = 1,
    brew_wait_s: float = 0.0,
) -> Subtask:
    """把一个子任务名（阶段名或 touch 短名）解析成单个 Subtask。

    阶段粒度（6 个动作阶段 + WAIT_BREW）：
        place_cup / select_drink / set_volume / set_bean / press_start
        / wait_brew / place_area
    touch 细粒度（13 个原子技能，短名来自 touch 数据集）：
        espresso latte lungo americano vol_s vol_m vol_l bean1 bean2 bean3
        start pick_cup place_down
    """
    key = name.strip().lower()

    # ---- touch 细粒度短名 ----
    if key in TOUCH_DRINK_OF:
        d = TOUCH_DRINK_OF[key]
        return Subtask("SELECT_DRINK", DRINK_PROMPTS[d], "drink_selected", {"drink": d})
    if key in TOUCH_VOLUME_OF:
        v = TOUCH_VOLUME_OF[key]
        return Subtask("SET_VOLUME", VOLUME_PROMPTS[v], "volume_set", {"volume": v})
    if key in TOUCH_BEAN_OF:
        b = TOUCH_BEAN_OF[key]
        return Subtask("SET_BEAN", BEAN_PROMPTS[b], "bean_set", {"bean": b})
    if key == "start":
        if drink not in DRINKS:
            raise ValueError(f"start 需要 --drink 为 {'/'.join(DRINKS)}，收到 {drink!r}")
        return Subtask("PRESS_START", START_PROMPT, "start_pressed", {"drink": drink})
    if key == "pick_cup":
        return Subtask("PICK_CUP", PICK_CUP_PROMPT, None, {})
    if key == "place_down":
        return Subtask("PLACE_DOWN", PLACE_DOWN_PROMPT, None, {})

    # ---- 阶段粒度 ----
    if key == "place_cup":
        return Subtask("PLACE_CUP", PLACE_CUP_PROMPT, "cup_on_tray", {})
    if key == "select_drink":
        if drink not in DRINKS:
            raise ValueError(f"select_drink 需要 --drink 为 {'/'.join(DRINKS)}，收到 {drink!r}")
        return Subtask("SELECT_DRINK", DRINK_PROMPTS[drink], "drink_selected", {"drink": drink})
    if key == "set_volume":
        if volume not in VOLUMES:
            raise ValueError(f"set_volume 需要 --volume 为 {'/'.join(VOLUMES)}，收到 {volume!r}")
        return Subtask("SET_VOLUME", VOLUME_PROMPTS[volume], "volume_set", {"volume": volume})
    if key == "set_bean":
        if bean not in BEANS:
            raise ValueError(f"set_bean 需要 --bean 为 {'/'.join(str(b) for b in BEANS)}，收到 {bean!r}")
        return Subtask("SET_BEAN", BEAN_PROMPTS[bean], "bean_set", {"bean": bean})
    if key == "press_start":
        if drink not in DRINKS:
            raise ValueError(f"press_start 需要 --drink 为 {'/'.join(DRINKS)}，收到 {drink!r}")
        return Subtask("PRESS_START", START_PROMPT, "start_pressed", {"drink": drink})
    if key == "wait_brew":
        wait = brew_wait_s if brew_wait_s > 0 else BREW_DURATIONS.get(drink, 24)
        return Subtask("WAIT_BREW", None, "brew_done", {}, gate_mode="wait", wait_s=wait)
    if key == "place_area":
        if area not in AREAS:
            raise ValueError(f"place_area 需要 --area 为 {'/'.join(str(a) for a in AREAS)}，收到 {area!r}")
        return Subtask("PLACE_AREA", AREA_PROMPTS[area], "area_placed", {"area": area},
                       gate_mode="concurrent")

    raise ValueError(f"未知子任务 {name!r}（阶段名或 touch 短名）")


# ---------------------------------------------------------------------------
# agent NDJSON 客户端
# ---------------------------------------------------------------------------


class AgentClient:
    """对 coffee_agent.py 发请求并等目标事件。每次事务用一条独立连接。"""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = os.path.expanduser(socket_path)

    def transact(self, payload: dict, stop_events: set[str], timeout: float) -> dict:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        try:
            s.connect(self.socket_path)
        except OSError as exc:
            raise RuntimeError(f"连不上 agent {self.socket_path}（{exc}）；先 bash run_coffee_agent.sh") from exc
        s.settimeout(0.5)
        try:
            s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            buf = b""
            deadline = time.monotonic() + timeout
            last_error: dict | None = None
            while time.monotonic() < deadline:
                try:
                    chunk = s.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise RuntimeError("agent 提前关闭连接")
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    msg = json.loads(line)
                    ev = msg.get("event")
                    if ev in stop_events:
                        return msg
                    if ev == "error":
                        last_error = msg
                        if msg.get("error") == "busy":
                            raise RuntimeError(f"agent busy：{msg.get('message', '')}")
            if last_error is not None:
                raise RuntimeError(f"agent 错误：{last_error.get('error')} {last_error.get('message', '')}")
            raise TimeoutError(f"等待 agent 事件 {stop_events} 超时（{timeout:.0f}s）")
        finally:
            s.close()


# ---------------------------------------------------------------------------
# 状态机
# ---------------------------------------------------------------------------


@dataclass
class FSMConfig:
    socket: str = os.environ.get(
        "B601_AGENT_SOCKET", "$HOME/dev/lerobot/self_scripts/_logs/coffee_agent.sock"
    )
    ckpt: str = os.environ.get("B601_ORDER_MODEL", "$HOME/pi05_bf16/coffee_mix5ds_12k")
    policy: str = os.environ.get("B601_ORDER_POLICY", "pi05")
    frames: int = int(os.environ.get("B601_PHASE_GATE_FRAMES", "5"))
    interval: float = 0.2

    def __post_init__(self) -> None:
        self.socket = os.path.expandvars(os.path.expanduser(self.socket))
        self.ckpt = os.path.expandvars(os.path.expanduser(self.ckpt))


class OrderFSM:
    """编排者：只做「展开订单 → 逐段 run → 逐段 phase_gate → 迁移/重试/中止」。"""

    def __init__(self, cfg: FSMConfig | None = None, dry_run: bool = False) -> None:
        self.cfg = cfg or FSMConfig()
        self.dry_run = dry_run
        self.client = None if dry_run else AgentClient(self.cfg.socket)
        self.state = "IDLE"
        self.stage_results: list[dict[str, Any]] = []

    def _log(self, msg: str) -> None:
        print(f"[fsm] {msg}", file=sys.stderr, flush=True)

    def _run_subtask(self, prompt: str, timeout: float, watch: dict | None = None) -> dict:
        payload: dict[str, Any] = {
            "op": "run",
            "task": "ORDER",
            "policy": self.cfg.policy,
            "timeout": timeout,
            "prompt": prompt,
            "ckpt": self.cfg.ckpt,
        }
        if watch:
            payload["watch"] = watch
        return self.client.transact(payload, {"done", "error"}, timeout=timeout + 60.0)

    def _phase_gate(self, phase: str, params: dict) -> dict:
        return self.client.transact(
            {
                "op": "phase_gate",
                "phase": phase,
                "frames": self.cfg.frames,
                "interval": self.cfg.interval,
                "params": params,
            },
            {"phase_gate", "error"},
            timeout=120.0,
        )

    def _request_zero(self) -> None:
        """向常驻 agent 发 zero 并等待归零完成，让机械臂回到零位。

        所有中止/失败路径（人为中止、阶段检测失败、超时、内部错误）都会调用，
        确保 agent 结束后机械臂停在零位，而不是停在最后动作位姿。
        """
        if self.client is None:
            self._log("归零请求被跳过：未连接常驻 agent")
            return
        try:
            self.client.transact({"op": "zero"}, {"zeroed"}, timeout=65.0)
        except Exception as exc:  # noqa: BLE001 - 归零尽力而为，失败不影响退出码
            self._log(f"归零请求失败（机械臂可能未回零位）：{exc!r}")

    def _abort(self, result: str, error: str, started: str) -> dict[str, Any]:
        """统一中止收尾：置 ABORT 状态、确保归零，再返回结果。"""
        self.state = "ABORT"
        self._request_zero()
        return self._finish(result, error, started)

    def _do_subtask(self, st: Subtask, order: Order) -> dict[str, Any]:
        """统一入口：按 gate_mode 分发到三种执行原语。"""
        if st.gate_mode == "wait":
            return self._exec_wait(st, order)
        if st.gate_mode == "concurrent":
            return self._exec_concurrent(st, order)
        return self._exec_sequential(st, order)

    def _exec_wait(self, st: Subtask, order: Order) -> dict[str, Any]:
        """不动机器人，按子任务 wait_s 定时等待萃取。"""
        self.state = st.name
        if self.dry_run:
            self._log(f"[dry-run] {st.name} 定时等待萃取 {st.wait_s}s（drink={order.drink}）")
            return {"name": st.name, "ok": True, "wait": st.wait_s, "note": "dry-run"}
        self._log(f"{st.name} 定时等待萃取 {st.wait_s}s（drink={order.drink}）...")
        time.sleep(st.wait_s)
        return {"name": st.name, "ok": True, "wait": st.wait_s}

    def _exec_sequential(self, st: Subtask, order: Order) -> dict[str, Any]:
        """先跑完动作，再 phase_gate 检测；失败重试 retry 次。"""
        last_fail = ""
        for attempt in range(order.retry + 1):
            self.state = st.name
            if self.dry_run:
                self._log(f"[dry-run] {st.name} 执行 prompt（attempt {attempt + 1}/{order.retry + 1}）")
                if st.gate:
                    self._log(f"[dry-run] {st.name} 检测 phase={st.gate} params={st.gate_params}")
                else:
                    self._log(f"[dry-run] {st.name} 无检测门（只跑动作）")
                return {"name": st.name, "ok": True, "attempts": 1, "note": "dry-run"}

            self._log(f"{st.name} 执行（attempt {attempt + 1}/{order.retry + 1}）...")
            timeout = SUBTASK_TIMEOUTS.get(st.name, order.timeout_s)
            done = self._run_subtask(st.prompt, timeout)
            result = done.get("result")
            if result == "aborted":
                return {"name": st.name, "ok": False, "aborted": True, "error": "人为中止"}
            if result not in _RUN_OK_RESULTS:
                last_fail = f"动作执行失败（result={result}, trigger={done.get('trigger')}）"
                self._log(f"  ✗ {last_fail}")
                continue

            if st.gate is None:
                return {"name": st.name, "ok": True, "attempts": attempt + 1, "done": done}

            gate = self._phase_gate(st.gate, st.gate_params)
            ok = gate.get("ok") is True
            self._log(f"  {st.gate}: {'PASS' if ok else 'FAIL'} "
                      f"yes={gate.get('yes')}/{gate.get('n')}")
            if ok:
                return {
                    "name": st.name, "ok": True, "attempts": attempt + 1,
                    "done": done, "gate": gate,
                }
            last_fail = f"检测未通过（{st.gate} yes={gate.get('yes')}/{gate.get('n')}）"

        return {"name": st.name, "ok": False, "attempts": order.retry + 1, "error": last_fail}

    def _exec_concurrent(self, st: Subtask, order: Order) -> dict[str, Any]:
        """放杯到区：run 时并发 watch place_gate（top ROI 检测到杯子即命中），再继续 extra_run_s 后终止。"""
        area = int(st.gate_params.get("area", order.area))
        watch = {
            "type": "place_gate",
            "area": area,
            "extra_run_s": order.place_extra_run_s,
            "wait_s": order.place_wait_s,
            "poll_s": order.place_poll_s,
            "frames": self.cfg.frames,
            "interval": self.cfg.interval,
        }
        last_fail = ""
        for attempt in range(order.retry + 1):
            self.state = st.name
            if self.dry_run:
                self._log(f"[dry-run] {st.name} 执行 prompt + 并发 watch place_gate "
                          f"(area={area}, 命中后继续 {order.place_extra_run_s}s)")
                return {"name": st.name, "ok": True, "attempts": 1, "note": "dry-run"}
            self._log(f"{st.name} 执行（attempt {attempt + 1}/{order.retry + 1}，并发检测放置完成）...")
            timeout = SUBTASK_TIMEOUTS.get(st.name, order.timeout_s)
            done = self._run_subtask(st.prompt, timeout, watch=watch)
            result = done.get("result")
            if result == "aborted":
                return {"name": st.name, "ok": False, "aborted": True, "error": "人为中止"}
            if result == "place_done":
                return {"name": st.name, "ok": True, "attempts": attempt + 1, "done": done}
            last_fail = f"放置未确认（result={result}, trigger={done.get('trigger')}）"
            self._log(f"  ✗ {last_fail}")
        return {"name": st.name, "ok": False, "attempts": order.retry + 1, "error": last_fail}

    def run(self, order: Order) -> dict[str, Any]:
        started = datetime.now().isoformat(timespec="seconds")
        self.state = "IDLE"
        self.stage_results = []
        self._log(f"订单 {order.order_id or '<无id>'} 开始：drink={order.drink} "
                  f"volume={order.volume} bean={order.bean} area={order.area}")
        try:
            order.validate()
            for st in build_subtasks(order):
                res = self._do_subtask(st, order)
                self.stage_results.append(res)
                if res.get("aborted"):
                    return self._abort("aborted", res.get("error", "人为中止"), started)
                if not res["ok"]:
                    return self._abort("fail", res.get("error", "阶段失败"), started)
            self.state = "DONE"
            return self._finish("ok", "", started)
        except KeyboardInterrupt:
            return self._abort("aborted", "人为中止", started)
        except TimeoutError as exc:
            return self._abort("timeout", str(exc), started)
        except RuntimeError as exc:
            return self._abort("error", str(exc), started)
        except ValueError as exc:
            return self._abort("error", str(exc), started)

    def run_single(self, st: Subtask, order: Order) -> dict[str, Any]:
        """只执行一个子任务（--subtask 模式），复用 _do_subtask 的执行与检测。"""
        started = datetime.now().isoformat(timespec="seconds")
        self.state = "IDLE"
        self.stage_results = []
        self._log(f"单子任务 {st.name}：gate={st.gate or '<无检测>'} mode={st.gate_mode}")
        try:
            res = self._do_subtask(st, order)
        except KeyboardInterrupt:
            return self._abort("aborted", "人为中止", started)
        except TimeoutError as exc:
            return self._abort("timeout", str(exc), started)
        except RuntimeError as exc:
            return self._abort("error", str(exc), started)
        self.stage_results.append(res)
        if res.get("aborted"):
            return self._abort("aborted", res.get("error", "人为中止"), started)
        if not res["ok"]:
            return self._abort("fail", res.get("error", "阶段失败"), started)
        self.state = "DONE"
        return self._finish("ok", "", started)

    def _finish(self, result: str, error: str, started: str) -> dict[str, Any]:
        return {
            "result": result,
            "state": self.state,
            "error": error,
            "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "stages": self.stage_results,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="咖啡订单状态机 / 单子任务执行器")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--order", default="", help="订单 JSON 字符串")
    src.add_argument("--order-file", default="", help="订单 JSON 文件路径")
    src.add_argument("--subtask", default="", help="单个子任务名（阶段名或 touch 短名）")
    p.add_argument("--drink", default="espresso", help="饮品：espresso/lungo/americano/latte/hot_water（select_drink/press_start/start 用）")
    p.add_argument("--volume", default="medium", help="杯量：small/medium/large（set_volume 用）")
    p.add_argument("--bean", type=int, default=1, help="豆量：1/2/3（set_bean 用）")
    p.add_argument("--area", type=int, default=1, help="放杯区：1/2/3（place_area 用）")
    p.add_argument("--list-subtasks", action="store_true", help="打印全部子任务名后退出")
    p.add_argument("--socket", default="", help="agent socket（默认 B601_AGENT_SOCKET）")
    p.add_argument("--ckpt", default="", help="pi05 权重（默认 B601_ORDER_MODEL）")
    p.add_argument("--policy", default=None, help="act/pi05（默认 B601_ORDER_POLICY）")
    p.add_argument("--retry", type=int, default=None, help="失败重试上限")
    p.add_argument("--timeout", type=float, default=None, help="子任务执行上限（秒，仅兜底；内置固定时长的阶段用 SUBTASK_TIMEOUTS）")
    p.add_argument("--brew-wait", type=float, default=None, help="萃取等待秒数（>0 覆盖默认时长，=0 用饮品默认时长）")
    p.add_argument("--with-volume-bean", action="store_true",
                   help="整单不跳过杯量/豆量阶段（默认跳过；四种咖啡也执行+检测）")
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不动机器人")
    p.add_argument("--status-file", default="", help="结果 JSON 落盘路径")
    p.add_argument("--json", action="store_true", help="只打印结果 JSON")
    return p.parse_args(argv)


def _load_order(args: argparse.Namespace) -> Order:
    if args.order_file:
        data = json.loads(Path(args.order_file).read_text(encoding="utf-8"))
    else:
        data = json.loads(args.order)
    order = Order.from_dict(data)
    if args.retry is not None:
        order.retry = args.retry
    if args.timeout is not None:
        order.timeout_s = args.timeout
    if args.brew_wait is not None:
        order.brew_wait_s = args.brew_wait
    if args.with_volume_bean:
        order.skip_volume_bean = False
    return order


def _single_order(args: argparse.Namespace) -> Order:
    """--subtask 模式下，用 CLI 参数合成一个只承载执行参数的 Order。"""
    order = Order(
        drink=args.drink,
        volume=args.volume,
        bean=args.bean,
        area=args.area,
        retry=args.retry if args.retry is not None else 2,
        timeout_s=args.timeout if args.timeout is not None else 40.0,
        brew_wait_s=args.brew_wait if args.brew_wait is not None else 0.0,
    )
    order.validate()
    return order


def _list_subtasks() -> None:
    stages = ["place_cup", "select_drink", "set_volume", "set_bean", "press_start",
              "wait_brew", "place_area"]
    touch = ["espresso", "latte", "lungo", "americano", "vol_s", "vol_m", "vol_l",
             "bean1", "bean2", "bean3", "start", "pick_cup", "place_down"]
    print("阶段粒度（6 动作 + 萃取等待）：")
    print("  " + " ".join(stages))
    print("touch 细粒度（13 原子技能）：")
    print("  " + " ".join(touch))


def _handle_sigterm(signum: int, _frame: Any) -> None:
    """SIGTERM 视同 Ctrl+C：走「置 ABORT → 发 zero 归零 → 130」路径。"""
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_subtasks:
        _list_subtasks()
        return EXIT_OK
    if not (args.order or args.order_file or args.subtask):
        print("❌ 需要 --order / --order-file / --subtask 之一（或 --list-subtasks）", file=sys.stderr)
        return EXIT_ERROR

    cfg = FSMConfig()
    if args.socket:
        cfg.socket = os.path.expanduser(args.socket)
    if args.ckpt:
        cfg.ckpt = os.path.expanduser(args.ckpt)
    if args.policy:
        cfg.policy = args.policy

    signal.signal(signal.SIGTERM, _handle_sigterm)
    fsm = OrderFSM(cfg, dry_run=args.dry_run)

    if args.subtask:
        try:
            st = build_single_subtask(
                args.subtask, drink=args.drink, volume=args.volume,
                bean=args.bean, area=args.area,
                brew_wait_s=args.brew_wait if args.brew_wait is not None else 0.0,
            )
            order = _single_order(args)
        except ValueError as exc:
            print(f"❌ 子任务非法：{exc}", file=sys.stderr)
            return EXIT_ERROR
        result = fsm.run_single(st, order)
    else:
        try:
            order = _load_order(args)
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            print(f"❌ 订单非法：{exc}", file=sys.stderr)
            return EXIT_ERROR
        result = fsm.run(order)

    if args.status_file:
        try:
            p = Path(args.status_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"⚠️ 状态文件写入失败：{exc}", file=sys.stderr)

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print("=" * 58)
        print(f"结果：{result['result']}  state={result['state']}")
        if result["error"]:
            print(f"原因：{result['error']}")
        for st in result["stages"]:
            mark = "✅" if st["ok"] else "❌"
            extra = f" attempts={st['attempts']}" if "attempts" in st else ""
            print(f"  {mark} {st['name']}{extra}")
        print("=" * 58)

    return {
        "ok": EXIT_OK,
        "fail": EXIT_FAIL,
        "timeout": EXIT_TIMEOUT,
        "error": EXIT_ERROR,
        "aborted": EXIT_ABORT,
    }.get(result["result"], EXIT_ERROR)


if __name__ == "__main__":
    sys.exit(main())
