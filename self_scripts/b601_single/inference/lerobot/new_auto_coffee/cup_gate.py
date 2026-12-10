#!/usr/bin/env python
"""阶段一（A1）判定：空杯是否已经放在咖啡机银色托盘上。

方案（2026-12-03 离线验证：54 个 episode / 270 帧，空盘 0 误报）：

* 模型：SmolVLM2-500M-Video-Instruct（bf16，单帧约 0.3s / RTX 3060）
* 输入：front 相机固定 tight ROI (310, 355, 575, 480)，3x 双三次放大
* 提问：``Is there a cup resting on the drip tray? Answer yes or no.``（P2）
* 决策：末 N 帧（默认 5）多数投票，默认 >= 3 票 yes 视为放好

取帧方式（三选一）：

* ``--socket``：走常驻 coffee_agent 的 ``cup_gate`` op（推荐；agent 独占相机）
* ``--camera``：直接打开 front 相机（agent 未运行时 / ``--no-agent`` 回退）
* ``--images``：离线图片或目录（回归、排障）

退出码：0 = 通过；2 = 未通过；4 = 环境/模型/取帧错误。

用法::

    python cup_gate.py --socket ~/dev/lerobot/self_scripts/_logs/coffee_agent.sock
    python cup_gate.py --camera /dev/v4l/by-id/usb-...-video-index0 --frames 5
    python cup_gate.py --images /tmp/eval2/a1e0_last*.jpg
    python cup_gate.py --self-test --dataset /home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

# 与离线验证脚本一致：ROI 固定，不做自适应
ROI_TIGHT = (310, 355, 575, 480)
ROI_SCALE = 3
# P2：比 P1 更稳，橙光杯与贴边杯都能判对
PROMPT = "Is there a cup resting on the drip tray? Answer yes or no."
MODEL_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DEFAULT_DATASET = os.environ.get(
    "B601_COFFEE_DATASET", "/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510"
)
EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 2, 4


def resolve_model_path(explicit: str | None = None) -> Path:
    """按 ``--model`` → ``B601_CUP_GATE_MODEL`` → HF 缓存快照 的顺序找模型。"""
    candidates = [explicit, os.environ.get("B601_CUP_GATE_MODEL")]
    for c in candidates:
        if c:
            p = Path(c).expanduser()
            if (p / "config.json").is_file():
                return p
            raise RuntimeError(f"模型目录不可用（缺 config.json）：{p}")
    base = (
        Path.home()
        / ".cache/huggingface/hub"
        / f"models--{MODEL_REPO.replace('/', '--')}"
        / "snapshots"
    )
    if base.is_dir():
        snaps = sorted(p for p in base.iterdir() if (p / "config.json").is_file())
        if snaps:
            return snaps[-1]
    raise RuntimeError(
        "找不到 SmolVLM2-500M-Video-Instruct；"
        "用 B601_CUP_GATE_MODEL=/path/to/model 指定，"
        f"或先执行 huggingface-cli download {MODEL_REPO}"
    )


def to_pil(frame: Any):
    """把 torch CHW / numpy HWC / PIL 统一成 RGB PIL。"""
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    try:
        import numpy as np
        import torch
    except Exception:  # noqa: BLE001 - 只有非图片输入才会走到
        raise RuntimeError("需要 numpy/PIL/torch 才能转换图像")
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3):
            t = t.permute(1, 2, 0)
        if t.dtype != torch.uint8:
            t = (t.float().clamp(0, 1) * 255).to(torch.uint8)
        frame = t.numpy()
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (arr.clip(0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def make_roi(im):
    from PIL import Image

    crop = im.crop(ROI_TIGHT)
    return crop.resize((crop.width * ROI_SCALE, crop.height * ROI_SCALE), Image.BICUBIC)


def parse_yes_no(text: str) -> int:
    import re

    m = re.search(r"\b(yes|no)\b", text.strip().lower())
    if m:
        return 1 if m.group(1) == "yes" else 0
    return -1


class CupGate:
    """模型懒加载；同一实例可反复判定。"""

    def __init__(self, model_path: str | None = None, device: str = "cuda",
                 min_yes: int | None = None) -> None:
        self.model_path = resolve_model_path(model_path)
        self.device = device
        self.min_yes = min_yes
        self._proc = None
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dev = self.device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        self._proc = AutoProcessor.from_pretrained(str(self.model_path))
        self._model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_path), dtype=dtype, device_map=dev
        ).eval()
        self.device = dev

    def _ask(self, image) -> str:
        import torch

        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = self._proc.apply_chat_template(msgs, add_generation_prompt=True)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        inp = self._proc(text=text, images=[image], return_tensors="pt").to(self.device, dtype=dtype)
        with torch.inference_mode():
            out = self._model.generate(**inp, max_new_tokens=6, do_sample=False)
        return self._proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def evaluate(self, frames: list[Any]) -> dict:
        if not frames:
            raise ValueError("没有可判定的帧")
        self._load()
        n = len(frames)
        need = self.min_yes if self.min_yes is not None else n // 2 + 1
        votes, raws, lat = [], [], []
        for f in frames:
            t0 = time.monotonic()
            raw = self._ask(make_roi(to_pil(f)))
            lat.append((time.monotonic() - t0) * 1000)
            raws.append(raw.strip()[:40])
            votes.append(parse_yes_no(raw))
        yes = sum(v == 1 for v in votes)
        return {
            "ok": yes >= need,
            "yes": yes,
            "n": n,
            "need": need,
            "votes": votes,
            "answers": raws,
            "latency_ms": round(sum(lat) / len(lat), 1),
            "model": self.model_path.name,
            "roi": list(ROI_TIGHT),
            "prompt": PROMPT,
        }


# ---------------------------------------------------------------------------
# 取帧：agent / 直开相机 / 离线图片
# ---------------------------------------------------------------------------


def capture_from_agent(socket_path: str, frames: int, interval: float, timeout: float) -> dict:
    """请求常驻 agent 抓 frames 帧并判定；agent 内复用已打开的相机。"""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(socket_path)
    s.settimeout(0.5)
    try:
        req = {"op": "cup_gate", "frames": frames, "interval": interval}
        s.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        deadline = time.monotonic() + timeout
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
                if ev == "cup_gate":
                    return msg
                if ev == "error":
                    raise RuntimeError(f"agent 拒绝：{msg.get('error')} {msg.get('message', '')}")
                # log / accepted 等事件忽略
        raise TimeoutError(f"等待 agent 判定超时（{timeout:.0f}s）")
    finally:
        s.close()


def capture_from_camera(device: str, frames: int, interval: float) -> list[Any]:
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    if not Path(device).exists():
        raise FileNotFoundError(f"相机设备不存在：{device}")
    cam = OpenCVCamera(
        OpenCVCameraConfig(index_or_path=Path(device), fps=30, width=640, height=480, fourcc="MJPG")
    )
    cam.connect()
    try:
        for _ in range(5):  # 丢掉首帧与自动曝光收敛前的帧
            cam.async_read()
            time.sleep(0.05)
        shots = []
        for _ in range(frames):
            shots.append(cam.async_read())
            time.sleep(interval)
        return shots
    finally:
        cam.disconnect()


def load_images(paths: list[str]) -> list[Any]:
    from PIL import Image

    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.jpg")) + glob.glob(os.path.join(p, "*.png")))
        else:
            files.append(p)
    if not files:
        raise FileNotFoundError("没有找到图片")
    return [Image.open(f).convert("RGB") for f in files]


# ---------------------------------------------------------------------------
# 数据集自检（部署时用真实带标签帧回归）
# ---------------------------------------------------------------------------


def _episode_tasks(dataset_root: str) -> dict[int, str]:
    import pyarrow.parquet as pq

    out: dict[int, str] = {}
    pattern = os.path.join(dataset_root, "meta/episodes/**/*.parquet")
    for path in sorted(glob.glob(pattern, recursive=True)):
        table = pq.read_table(path, columns=["episode_index", "tasks"])
        for ep, tasks in zip(table.column("episode_index").to_pylist(),
                             table.column("tasks").to_pylist()):
            if tasks:
                out[int(ep)] = str(tasks[0])
    return out


def run_self_test(dataset_root: str, gate: CupGate, frames: int = 5) -> dict:
    """A1 末帧应判 1、A1 首帧应判 0、C 末帧应判 0，共 6 个 episode。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tasks = _episode_tasks(dataset_root)
    a1 = sorted(ep for ep, t in tasks.items() if "Pick up an empty paper cup" in t)[:3]
    c = sorted(ep for ep, t in tasks.items() if "Pick up the filled cup" in t)[:3]
    if len(a1) < 1 or len(c) < 1:
        raise SystemExit(f"❌ 数据集里找不到 A1/C 任务 episode：{dataset_root}")

    name = os.path.basename(dataset_root.rstrip("/"))
    cases = []
    for group, eps, kind, expect in (("A1", a1, "last", 1), ("A1", a1, "first", 0),
                                     ("C", c, "last", 0)):
        for ep in eps:
            ds = LeRobotDataset(f"local/{name}", root=dataset_root, episodes=[ep], tolerance_s=0.05)
            n = len(ds)
            idxs = list(range(n - frames, n)) if kind == "last" else list(range(frames))
            shots = [ds[i]["observation.images.front"] for i in idxs]
            res = gate.evaluate(shots)
            cases.append({
                "episode": ep, "kind": f"{group}_{kind}", "expect": expect,
                "yes": res["yes"], "n": res["n"], "ok": int(res["ok"]) == expect,
                "votes": res["votes"],
            })
            print(f"  {group}_{kind:5s} ep{ep:3d} yes={res['yes']}/{res['n']} "
                  f"expect={'yes' if expect else 'no'} -> {'PASS' if cases[-1]['ok'] else 'FAIL'}",
                  flush=True)
    passed = sum(c["ok"] for c in cases)
    return {"ok": passed == len(cases), "passed": passed, "total": len(cases), "cases": cases}


# ---------------------------------------------------------------------------
# 状态文件
# ---------------------------------------------------------------------------


def merge_status(status_file: str, payload: dict) -> None:
    if not status_file:
        return
    data: dict = {}
    try:
        with open(status_file, encoding="utf-8") as fh:
            existing = json.load(fh)
            if isinstance(existing, dict):
                data = existing
    except (OSError, json.JSONDecodeError):
        data = {}
    data["cup_gate"] = payload
    try:
        parent = os.path.dirname(status_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(status_file, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    except OSError as exc:
        print(f"[cup_gate] ⚠️ 状态文件写入失败：{exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="咖啡阶段一：杯子是否在托盘上")
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--socket", default="", help="常驻 agent 的 unix socket（推荐）")
    src.add_argument("--camera", default="", help="直接打开 front 相机设备路径")
    src.add_argument("--images", nargs="+", default=[], help="离线图片或目录")
    src.add_argument("--self-test", action="store_true", help="用数据集带标签帧做回归")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="自检用数据集根目录")
    p.add_argument("--model", default="", help="模型目录（默认 B601_CUP_GATE_MODEL / HF 缓存）")
    p.add_argument("--device", default=os.environ.get("B601_CUP_GATE_DEVICE", "cuda"))
    p.add_argument("--frames", type=int, default=int(os.environ.get("B601_CUP_GATE_FRAMES", "5")))
    p.add_argument("--interval", type=float, default=0.2, help="抓帧间隔（秒）")
    p.add_argument("--min-yes", type=int, default=None, help="至少几票 yes（默认多数）")
    p.add_argument("--timeout", type=float, default=120.0, help="等待 agent 的总超时（秒）")
    p.add_argument("--status-file", default="", help="把结果合并进该 JSON（子任务状态文件）")
    p.add_argument("--json", action="store_true", help="只打印 JSON")
    p.add_argument("--quiet", action="store_true", help="不打印，只用退出码")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not (args.socket or args.camera or args.images or args.self_test):
        print("❌ 需要 --socket / --camera / --images / --self-test 之一", file=sys.stderr)
        return EXIT_ERROR

    if args.self_test:
        try:
            gate = CupGate(args.model or None, args.device, args.min_yes)
            result = run_self_test(args.dataset, gate, args.frames)
        except Exception as exc:  # noqa: BLE001
            print(f"❌ 自检失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if args.json or args.quiet:
            if not args.quiet:
                print(json.dumps(result, ensure_ascii=False))
        else:
            print(f"[cup_gate] 自检 {result['passed']}/{result['total']} "
                  f"{'PASS' if result['ok'] else 'FAIL'}")
        return EXIT_OK if result["ok"] else EXIT_FAIL

    try:
        if args.socket:
            res = capture_from_agent(
                os.path.expanduser(args.socket), args.frames, args.interval, args.timeout
            )
            res = {k: v for k, v in res.items() if k != "event"}
            res["source"] = f"agent:{args.socket}"
        else:
            gate = CupGate(args.model or None, args.device, args.min_yes)
            shots = (capture_from_camera(args.camera, args.frames, args.interval)
                     if args.camera else load_images(args.images))
            res = gate.evaluate(shots)
            res["source"] = f"camera:{args.camera}" if args.camera else f"images:{len(shots)}"
    except Exception as exc:  # noqa: BLE001 - 取帧/模型错误统一 exit 4
        print(f"❌ 杯子判定失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR

    merge_status(args.status_file, res)
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    elif not args.quiet:
        print(f"[cup_gate] {'PASS' if res['ok'] else 'FAIL'} "
              f"yes={res['yes']}/{res['n']} (need {res['need']}) "
              f"votes={res['votes']} latency={res['latency_ms']}ms")
    return EXIT_OK if res["ok"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
