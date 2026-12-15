#!/usr/bin/env python
"""咖啡订单状态机：外部订单 → 展开成子任务序列 → 逐段执行 + 逐段 ROI 检测。

流程（默认分步 touch + 逐步检测，每阶段可独立判定）：

    IDLE → PLACE_CUP → SELECT_DRINK → SET_VOLUME → SET_BEAN → PRESS_START
         → WAIT_BREW → PLACE_AREA → DONE
        （任意阶段检测失败 → 重试 retry 次 → 仍失败 → ABORT）

* 动作执行：把 ``run`` 指令发给常驻 coffee_agent.py（机械臂/相机/权重常驻）。
* 完成检测：动作结束后发 ``phase_gate``，由 phase_gate.PHASES 里的固定 ROI + prompt 判定。
* 任务文本与 b601_coffee_mix_4ds 训练集 meta/tasks.parquet 逐字一致（≤48 token）。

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

退出码：0 全部通过 / 2 阶段检测失败 / 3 超时 / 4 环境/参数错误 / 130 中止。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

EXIT_OK, EXIT_FAIL, EXIT_TIMEOUT, EXIT_ERROR, EXIT_ABORT = 0, 2, 3, 4, 130

# 与 b601_coffee_mix_4ds 训练集 meta/tasks.parquet 逐字一致的任务文本
PLACE_CUP_PROMPT = (
    "Pick up an empty paper cup from the cup dispenser and place it on the silver "
    "drip tray under the coffee machine spout. Return to the home pose."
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
    brew_wait_s: float = 0.0       # >0：定时等待萃取；=0：轮询 brew_done 检测
    brew_timeout_s: float = 120.0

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
        if self.timeout_s <= 0 or self.retry < 0:
            raise ValueError("timeout_s 必须为正数、retry 必须 >= 0")

    @staticmethod
    def from_dict(data: dict) -> "Order":
        try:
            order = Order(
                drink=str(data["drink"]).strip().lower(),
                volume=str(data.get("volume", "medium")).strip().lower(),
                bean=int(data.get("bean", 1)),
                area=int(data.get("area", 1)),
                order_id=str(data.get("order_id", "")).strip(),
                retry=int(data.get("retry", 2)),
                timeout_s=float(data.get("timeout_s", 40.0)),
                brew_wait_s=float(data.get("brew_wait_s", 0.0)),
                brew_timeout_s=float(data.get("brew_timeout_s", 120.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"订单字段非法：{exc}") from exc
        order.validate()
        return order


def build_stages(order: Order) -> list[dict[str, Any]]:
    """把订单展开成 (阶段名, prompt, 检测phase, 检测params, 是否纯等待)。"""
    if order.drink == "hot_water":
        return [
            {"name": "PLACE_CUP", "prompt": PLACE_CUP_PROMPT, "phase": "cup_on_tray", "params": {}},
            {"name": "SELECT_DRINK", "prompt": DRINK_PROMPTS["hot_water"], "phase": "drink_selected",
             "params": {"drink": "hot_water"}},
            {"name": "PRESS_START", "prompt": START_PROMPT, "phase": "start_pressed", "params": {}},
            {"name": "WAIT_BREW", "prompt": None, "phase": "brew_done", "params": {}, "wait": True},
            {"name": "PLACE_AREA", "prompt": AREA_PROMPTS[order.area], "phase": "area_placed",
             "params": {"area": order.area}},
        ]
    return [
        {"name": "PLACE_CUP", "prompt": PLACE_CUP_PROMPT, "phase": "cup_on_tray", "params": {}},
        {"name": "SELECT_DRINK", "prompt": DRINK_PROMPTS[order.drink], "phase": "drink_selected",
         "params": {"drink": order.drink}},
        {"name": "SET_VOLUME", "prompt": VOLUME_PROMPTS[order.volume], "phase": "volume_set",
         "params": {"volume": order.volume}},
        {"name": "SET_BEAN", "prompt": BEAN_PROMPTS[order.bean], "phase": "bean_set",
         "params": {"bean": order.bean}},
        {"name": "PRESS_START", "prompt": START_PROMPT, "phase": "start_pressed", "params": {}},
        {"name": "WAIT_BREW", "prompt": None, "phase": "brew_done", "params": {}, "wait": True},
        {"name": "PLACE_AREA", "prompt": AREA_PROMPTS[order.area], "phase": "area_placed",
         "params": {"area": order.area}},
    ]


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
    ckpt: str = os.environ.get("B601_ORDER_MODEL", "$HOME/pi05_bf16/coffee_mix4ds_12k")
    policy: str = os.environ.get("B601_ORDER_POLICY", "pi05")
    frames: int = int(os.environ.get("B601_PHASE_GATE_FRAMES", "5"))
    interval: float = 0.2

    def __post_init__(self) -> None:
        self.socket = os.path.expanduser(self.socket)
        self.ckpt = os.path.expanduser(self.ckpt)


class OrderFSM:
    """编排者：只做「展开订单 → 逐段 run → 逐段 phase_gate → 迁移/重试/中止」。"""

    def __init__(self, cfg: FSMConfig | None = None, dry_run: bool = False) -> None:
        self.cfg = cfg or FSMConfig()
        self.dry_run = dry_run
        self.client = None if dry_run else AgentClient(self.cfg.socket)
        self.state = "IDLE"
        self.stage_results: list[dict[str, Any]] = []

    def _log(self, msg: str) -> None:
        print(f"[fsm] {msg}", flush=True)

    def _run_subtask(self, prompt: str, timeout: float) -> dict:
        done = self.client.transact(
            {
                "op": "run",
                "task": "ORDER",
                "policy": self.cfg.policy,
                "timeout": timeout,
                "prompt": prompt,
                "ckpt": self.cfg.ckpt,
            },
            {"done", "error"},
            timeout=timeout + 60.0,
        )
        return done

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

    def _do_stage(self, stage: dict[str, Any], order: Order) -> dict[str, Any]:
        name, prompt = stage["name"], stage["prompt"]
        if prompt is None:  # WAIT_BREW：不动机器人，只等萃取
            return self._do_wait_brew(order)

        last_fail = ""
        for attempt in range(order.retry + 1):
            self.state = name
            if self.dry_run:
                self._log(f"[dry-run] {name} 执行 prompt（attempt {attempt + 1}/{order.retry + 1}）")
                self._log(f"[dry-run] {name} 检测 phase={stage['phase']} params={stage['params']}")
                return {"name": name, "ok": True, "attempts": 1, "note": "dry-run"}

            self._log(f"{name} 执行（attempt {attempt + 1}/{order.retry + 1}）...")
            done = self._run_subtask(prompt, order.timeout_s)
            result = done.get("result")
            if result not in _RUN_OK_RESULTS:
                last_fail = f"动作执行失败（result={result}, trigger={done.get('trigger')}）"
                self._log(f"  ✗ {last_fail}")
                continue

            gate = self._phase_gate(stage["phase"], stage["params"])
            ok = bool(gate.get("ok"))
            self._log(f"  {stage['phase']}: {'PASS' if ok else 'FAIL'} "
                      f"yes={gate.get('yes')}/{gate.get('n')}")
            if ok:
                return {
                    "name": name, "ok": True, "attempts": attempt + 1,
                    "done": done, "gate": gate,
                }
            last_fail = f"检测未通过（{stage['phase']} yes={gate.get('yes')}/{gate.get('n')}）"

        return {"name": name, "ok": False, "attempts": order.retry + 1, "error": last_fail}

    def _do_wait_brew(self, order: Order) -> dict[str, Any]:
        self.state = "WAIT_BREW"
        name = "WAIT_BREW"
        if self.dry_run:
            self._log(f"[dry-run] {name} 等待萃取（brew_wait_s={order.brew_wait_s}）")
            return {"name": name, "ok": True, "note": "dry-run"}
        if order.brew_wait_s > 0:
            self._log(f"{name} 定时等待萃取 {order.brew_wait_s}s ...")
            time.sleep(order.brew_wait_s)
            return {"name": name, "ok": True, "wait": order.brew_wait_s}
        self._log(f"{name} 轮询 brew_done 检测（上限 {order.brew_timeout_s}s）...")
        deadline = time.monotonic() + order.brew_timeout_s
        while time.monotonic() < deadline:
            gate = self._phase_gate("brew_done", {})
            if gate.get("ok"):
                return {"name": name, "ok": True, "gate": gate}
            time.sleep(2.0)
        return {"name": name, "ok": False, "error": "萃取完成检测超时"}

    def run(self, order: Order) -> dict[str, Any]:
        started = datetime.now().isoformat(timespec="seconds")
        self._log(f"订单 {order.order_id or '<无id>'} 开始：drink={order.drink} "
                  f"volume={order.volume} bean={order.bean} area={order.area}")
        try:
            order.validate()
            for stage in build_stages(order):
                res = self._do_stage(stage, order)
                self.stage_results.append(res)
                if not res["ok"]:
                    self.state = "ABORT"
                    return self._finish("fail", res.get("error", "阶段失败"), started)
            self.state = "DONE"
            return self._finish("ok", "", started)
        except ValueError as exc:
            self.state = "ABORT"
            return self._finish("error", str(exc), started)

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
    p = argparse.ArgumentParser(description="咖啡订单状态机")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--order", default="", help="订单 JSON 字符串")
    src.add_argument("--order-file", default="", help="订单 JSON 文件路径")
    p.add_argument("--socket", default="", help="agent socket（默认 B601_AGENT_SOCKET）")
    p.add_argument("--ckpt", default="", help="pi05 权重（默认 B601_ORDER_MODEL）")
    p.add_argument("--policy", default="pi05", help="act/pi05（默认 pi05）")
    p.add_argument("--retry", type=int, default=None, help="每阶段失败重试上限")
    p.add_argument("--timeout", type=float, default=None, help="单子任务执行上限（秒）")
    p.add_argument("--brew-wait", type=float, default=None, help="萃取等待秒数（>0 定时，=0 轮询检测）")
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
    return order


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        order = _load_order(args)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        print(f"❌ 订单非法：{exc}", file=sys.stderr)
        return EXIT_ERROR

    cfg = FSMConfig()
    if args.socket:
        cfg.socket = os.path.expanduser(args.socket)
    if args.ckpt:
        cfg.ckpt = os.path.expanduser(args.ckpt)
    if args.policy:
        cfg.policy = args.policy

    fsm = OrderFSM(cfg, dry_run=args.dry_run)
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
    }.get(result["result"], EXIT_ERROR)


if __name__ == "__main__":
    sys.exit(main())
