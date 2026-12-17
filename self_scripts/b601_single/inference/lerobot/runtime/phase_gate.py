#!/usr/bin/env python
"""多阶段视觉完成检测门：把 cup_gate 的单点判定泛化成「阶段注册表 + 通用引擎」。

背景（沿用 cup_gate.py 2026-12-03 离线验证的结论）：

* 模型：SmolVLM2-500M-Video-Instruct（bf16，单帧约 0.3s / RTX 3060）。
* 只裁固定 ROI，不送整幅画面（整幅画面 VLM 误报率极高）。
* 末 N 帧（默认 5）多数投票，默认 >= 半数+1 票 yes 视为通过。
* 每个阶段 = (camera, roi, prompt, frames, min_yes)，只换配置，同一套代码。

本文件只做「看画面判定完成与否」，不做机械臂动作编排；动作编排在 order_fsm.py。

阶段表（PHASES）：

* cup_on_tray     —— 空杯是否已放到托盘（front，vlm，ROI 已离线验证）
* drink_selected  —— 面板上是否选对了饮品（top，threshold，已标定）
* volume_set      —— 杯量档位是否正确（top，threshold，已标定）
* bean_set        —— 豆量档位是否正确（top，threshold，已标定）
* start_pressed   —— Start 是否已触发（top，threshold，latte 熄灭，dark_thr 待真机确认）
* brew_done       —— 萃取是否完成（固定时长等待，不走视觉）
* area_placed     —— 满杯是否落到区域 1/2/3（top，pixel 背景差分，背景图待真机重采）

PHASES 里的默认值仅作 fallback 占位；实际 ROI/阈值/模式以同目录 phase_gate_roi.json 为准。

ROI/prompt/阈值可用同目录 phase_gate_roi.json 覆盖；未覆盖的用 PHASES 默认值。

用法::

    python phase_gate.py --list-phases
    python phase_gate.py --phase cup_on_tray --camera /dev/v4l/by-id/... --frames 5
    python phase_gate.py --phase drink_selected --images /tmp/cal/*.jpg --params '{"drink":"espresso"}'
    python phase_gate.py --phase area_placed --socket ~/dev/lerobot/self_scripts/_logs/coffee_agent.sock --params '{"area":2}'

退出码：0 通过 / 2 未通过 / 4 环境错误。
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

# 复用 cup_gate.py 里已离线验证过的纯函数，不重复造轮子
from cup_gate import parse_yes_no, resolve_model_path, to_pil

ROI_SCALE = 3  # 与离线验证一致：ROI 3x 双三次放大后送 VLM
MODEL_ENV = "B601_PHASE_GATE_MODEL"  # 优先于 B601_CUP_GATE_MODEL
EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 2, 4

# ---------------------------------------------------------------------------
# 阶段注册表：每个阶段一行。roi=None 表示用整幅画面（仅作起步占位，现场务必标定）
# ---------------------------------------------------------------------------
PHASES: dict[str, dict[str, Any]] = {
    "cup_on_tray": {
        "camera": "front",
        "roi": (310, 355, 575, 480),   # ✅ 2026-12-03 离线验证：空盘 0 误报
        "prompt": "Is there a cup resting on the drip tray? Answer yes or no.",
        "calibrated": True,
    },
    "drink_selected": {
        "camera": "front",
        "roi": None,                    # ⏳ 待标定：咖啡机面板饮品选区
        "prompt": "Is the {drink} option selected on the coffee machine panel? Answer yes or no.",
        "calibrated": False,
    },
    "volume_set": {
        "camera": "front",
        "roi": None,                    # ⏳ 待标定：杯量档位显示区
        "prompt": "Is the cup volume set to {volume}? Answer yes or no.",
        "calibrated": False,
    },
    "bean_set": {
        "camera": "front",
        "roi": None,                    # ⏳ 待标定：豆量档位显示区
        "prompt": "Is the bean amount set to level {bean}? Answer yes or no.",
        "calibrated": False,
    },
    "start_pressed": {
        "camera": "front",
        "roi": None,                    # ⏳ 待标定：出液口 / Start 指示灯
        "prompt": "Has dispensing started (Start pressed or liquid flowing)? Answer yes or no.",
        "calibrated": False,
    },
    "brew_done": {
        "camera": "front",
        "roi": None,                    # 非视觉阶段：固定时长等待（order_fsm.BREW_DURATIONS），不走 phase_gate
        "prompt": None,
        "calibrated": True,
    },
    "area_placed": {
        "camera": "front",
        "roi": None,                    # ⏳ 待标定：三区在画面中的位置
        "prompt": "Is the cup placed in cup placement area {area}? Answer yes or no.",
        "calibrated": False,
    },
}

_PLACEHOLDER_FIELDS = ("drink", "volume", "bean", "area")


def _config_file() -> Path:
    return Path(__file__).resolve().with_name("phase_gate_roi.json")


def load_phases() -> dict[str, dict[str, Any]]:
    """PHASES 默认值 + 同目录 phase_gate_roi.json 的覆盖（存在才读）。"""
    phases = {k: dict(v) for k, v in PHASES.items()}
    cfg = _config_file()
    if cfg.is_file():
        try:
            overrides = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"读取 ROI 配置失败：{cfg}（{exc}）")
        if isinstance(overrides, dict):
            for name, ov in overrides.items():
                if name in phases and isinstance(ov, dict):
                    if isinstance(ov.get("roi"), list) and len(ov["roi"]) == 4:
                        ov = dict(ov)
                        ov["roi"] = tuple(ov["roi"])
                    phases[name].update(ov)
    return phases


def resolve_gate_model(explicit: str | None = None) -> Path:
    """按 --model → B601_PHASE_GATE_MODEL → cup_gate 默认（B601_CUP_GATE_MODEL/HF 缓存）。"""
    if explicit:
        return resolve_model_path(explicit)
    env = os.environ.get(MODEL_ENV)
    if env:
        return resolve_model_path(env)
    return resolve_model_path(None)


def crop_roi(im: Any, roi: tuple[int, int, int, int] | None, scale: int = ROI_SCALE):
    """roi 为 None 时返回整幅画面；否则裁剪并双三次放大。"""
    from PIL import Image

    rgb = to_pil(im)
    if roi is None:
        return rgb
    crop = rgb.crop(roi)
    return crop.resize((crop.width * scale, crop.height * scale), Image.BICUBIC)


# ---------------------------------------------------------------------------
# 模板相似度判定（不依赖 VLM）：裁 ROI → 灰度 → 与 pos/neg 模板算归一化互相关(NCC)
# ---------------------------------------------------------------------------


def _gray(im: Any):
    import numpy as np

    return np.asarray(to_pil(im).convert("L"), dtype=np.float32)


def _ncc(a, b) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float((a * a).sum() * (b * b).sum()) ** 0.5
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def template_compare(frame: Any, roi, pos_gray, neg_gray) -> tuple[str, float, float]:
    """裁 ROI 后与 pos/neg 模板算 NCC，返回更相似的那一类 (pos|neg) 及两个 NCC 值。"""
    f = _gray(frame)
    p, n = pos_gray, neg_gray
    if roi is not None:
        x0, y0, x1, y1 = roi
        f = f[y0:y1, x0:x1]
        p = p[y0:y1, x0:x1]
        n = n[y0:y1, x0:x1]
    sp = _ncc(f, p)
    sn = _ncc(f, n)
    return ("pos" if sp >= sn else "neg", sp, sn)


class PhaseGate:
    """模型懒加载；同一实例可对任意阶段反复判定。"""

    def __init__(self, model_path: str | None = None, device: str = "cuda") -> None:
        self.model_path = resolve_gate_model(model_path)
        self.device = device
        self.phases = load_phases()
        self._proc = None
        self._model = None
        self._bg_cache: dict[str, Any] = {}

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

    def _ask(self, image: Any, prompt: str) -> str:
        import torch

        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self._proc.apply_chat_template(msgs, add_generation_prompt=True)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        inp = self._proc(text=text, images=[image], return_tensors="pt").to(self.device, dtype=dtype)
        with torch.inference_mode():
            out = self._model.generate(**inp, max_new_tokens=6, do_sample=False)
        return self._proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def spec(self, phase: str) -> dict[str, Any]:
        if phase not in self.phases:
            raise ValueError(f"未知阶段：{phase!r}（可用：{', '.join(sorted(self.phases))}）")
        return self.phases[phase]

    def evaluate(
        self,
        frames: list[Any],
        phase: str = "cup_on_tray",
        params: dict[str, Any] | None = None,
        min_yes: int | None = None,
        prompt_override: str | None = None,
    ) -> dict:
        """对末 N 帧做多数投票判定。params 用于替换 prompt 里的 {drink}/{volume}/{bean}/{area}。"""
        if not frames:
            raise ValueError("没有可判定的帧")
        spec = self.spec(phase)
        if spec.get("mode") == "template":
            return self._evaluate_template(frames, phase, spec, min_yes, params or {})
        if spec.get("mode") == "threshold":
            return self._evaluate_threshold(frames, phase, spec, min_yes, params or {})
        if spec.get("mode") == "pixel":
            return self._evaluate_pixel(frames, phase, spec, min_yes, params or {})
        prompt = prompt_override or str(spec.get("prompt", "")).format_map(_SafeDict(params or {}))
        roi = spec.get("roi")
        areas = spec.get("areas")
        if areas:
            key = str((params or {}).get("area", "")).strip()
            if key not in areas:
                raise ValueError(f"阶段未标定区域 {key!r}（可用：{', '.join(sorted(areas))}）")
            roi = areas[key].get("roi", roi)
        self._load()
        n = len(frames)
        need = min_yes if min_yes is not None else int(spec.get("min_yes", n // 2 + 1))
        votes, raws, lat = [], [], []
        for f in frames:
            t0 = time.monotonic()
            raw = self._ask(crop_roi(f, roi), prompt)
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
            "phase": phase,
            "roi": list(roi) if roi else None,
            "prompt": prompt,
        }

    def _resolve_template(self, spec: dict, params: dict) -> tuple[Path, dict]:
        """解析模板模式的 (模板目录, ROI 映射)。

        支持两种形态：

        * 固定模板：``template_dir`` + ``rois``（ROI 名 → [x0,y0,x1,y1]）。
        * 多饮品：``drinks``（饮品名 → {indicator, template_dir}）+ ``start_button``。
          ``params["drink"]`` 决定用哪个饮品的指示灯 ROI 与模板，``start_button`` 共用。
        """
        if "drinks" in spec:
            drink = str((params or {}).get("drink", "")).strip().lower()
            drinks = spec["drinks"]
            if drink not in drinks:
                raise ValueError(
                    f"阶段未标定饮品 {drink!r}（可用：{', '.join(sorted(drinks))}）"
                )
            d = drinks[drink]
            rois = {f"{drink}_indicator": d.get("indicator")}
            if spec.get("start_button"):
                rois["start_button"] = spec["start_button"]
            return Path(d["template_dir"]), rois
        return Path(spec["template_dir"]), spec.get("rois") or {}

    def _template_state(self, spec: dict, params: dict):
        """懒加载模板 pos/neg 灰度图，返回 (rois 映射, pos, neg)。按模板目录缓存。"""
        from PIL import Image

        cache = getattr(self, "_tmpl_cache", None)
        if cache is None:
            cache = {}
            self._tmpl_cache = cache
        tdir, rois = self._resolve_template(spec, params)
        key = str(tdir)
        if key not in cache:
            pos = _gray(Image.open(tdir / "pos.jpg").convert("RGB"))
            neg = _gray(Image.open(tdir / "neg.jpg").convert("RGB"))
            cache[key] = (pos, neg)
        pos, neg = cache[key]
        return rois, pos, neg

    def _evaluate_template(self, frames, phase, spec, min_yes, params):
        """模板模式：每个 ROI 与 pos/neg 模板比 NCC，所有 ROI 都判 pos 才算该帧通过。"""
        rois, pos, neg = self._template_state(spec, params)
        n = len(frames)
        need = min_yes if min_yes is not None else int(spec.get("min_yes", n // 2 + 1))
        votes, detail = [], []
        for f in frames:
            per = {}
            for name, roi in rois.items():
                label, sp, sn = template_compare(f, roi, pos, neg)
                per[name] = {"label": label, "ncc_pos": round(sp, 4), "ncc_neg": round(sn, 4)}
            ok_frame = bool(per) and all(v["label"] == "pos" for v in per.values())
            votes.append(1 if ok_frame else 0)
            detail.append(per)
        yes = sum(votes)
        return {
            "ok": yes >= need,
            "yes": yes,
            "n": n,
            "need": need,
            "votes": votes,
            "answers": ["pos" if v else "neg" for v in votes],
            "latency_ms": 0.0,
            "model": "template",
            "phase": phase,
            "roi": {k: list(v) for k, v in rois.items()},
            "prompt": None,
            "detail": detail,
        }


    def _evaluate_threshold(self, frames, phase, spec, min_yes, params):
        """亮度阈值模式：每个 ROI 灰度均值超阈值判「亮」。

        两种形态：

        * 多饮品（drinks + start_button）：``params["drink"]`` 选饮品 →
          该饮品图标亮点 + 开始按钮。图标亮点区分「哪个饮品被选」，
          开始按钮区分「已选中 vs 待机菜单/熄屏」。
        * 多档位（dots + targets）：``params[params_key]`` 选目标档位 →
          每个 dot 的 (mean >= thr) 必须等于该档位对该 dot 的期望亮/灭。
        """
        if spec.get("targets"):
            return self._evaluate_targets(frames, phase, spec, min_yes, params)
        drink = str((params or {}).get("drink", "")).strip().lower()
        drinks = spec.get("drinks") or {}
        if drink not in drinks:
            raise ValueError(f"阶段未标定饮品 {drink!r}（可用：{', '.join(sorted(drinks))}）")
        d = drinks[drink]
        sb = spec.get("start_button") or {}
        dark_thr = spec.get("dark_thr", 8)
        # 需判「灭」的参考饮品：dark_ref 显式指定（默认看 latte）；
        # 若选中饮品本身占用了参考（如制作 latte），则退回判其余全部饮品
        dark_ref = spec.get("dark_ref")
        if dark_ref:
            refs = [r for r in dark_ref if r != drink]
            if not refs:
                refs = [k for k in drinks if k != drink]
        elif spec.get("exclusive"):
            refs = [k for k in drinks if k != drink]
        else:
            refs = []
        # 判定条件：(名称, ROI, 阈值, 类型)；类型 on=mean>=thr（必须亮），dark=mean<=thr（必须灭）
        conds = [(f"{drink}_indicator", d.get("indicator"), d.get("thr", 25), "on"),
                 ("start_button", sb.get("roi"), sb.get("thr", 15), "on")]
        for k in refs:
            conds.append((f"{k}_indicator", drinks[k].get("indicator"), dark_thr, "dark"))
        n = len(frames)
        need = min_yes if min_yes is not None else int(spec.get("min_yes", n // 2 + 1))
        votes, detail = [], []
        for f in frames:
            g = _gray(f)
            per = {}
            ok_frame = True
            for name, roi, thr, kind in conds:
                if not roi:
                    raise ValueError(f"饮品 {drink} 的 {name} ROI 未标定")
                x0, y0, x1, y1 = roi
                mean = float(g[y0:y1, x0:x1].mean())
                if kind == "dark":
                    ok = mean <= thr
                    per[name] = {"mean": round(mean, 1), "dark_thr": thr, "dark": bool(ok)}
                else:
                    ok = mean >= thr
                    per[name] = {"mean": round(mean, 1), "thr": thr, "lit": bool(ok)}
                ok_frame = ok_frame and ok
            votes.append(1 if ok_frame else 0)
            detail.append(per)
        yes = sum(votes)
        return {
            "ok": yes >= need,
            "yes": yes,
            "n": n,
            "need": need,
            "votes": votes,
            "answers": ["pos" if v else "neg" for v in votes],
            "latency_ms": 0.0,
            "model": "threshold",
            "phase": phase,
            "roi": {name: list(roi) for name, roi, _, _ in conds},
            "prompt": None,
            "detail": detail,
        }

    def _evaluate_targets(self, frames, phase, spec, min_yes, params):
        """dots + targets 形态：params[params_key] 选档位，各 dot 亮/灭须与期望一致。

        spec 形如::

            {
              "mode": "threshold",
              "params_key": "volume",
              "dots": {"dot1": {"roi": [x0,y0,x1,y1], "thr": 55}, ...},
              "targets": {"small": {"dot1": true, "dot2": false, ...}, ...},
            }

        帧通过 = 每个 dot 的 (mean >= thr) == targets[档位][dot]；末 N 帧多数投票。
        """
        key = str(spec.get("params_key", "volume"))
        target = str((params or {}).get(key, "")).strip().lower()
        targets = spec.get("targets") or {}
        if target not in targets:
            raise ValueError(f"阶段未标定档位 {target!r}（可用：{', '.join(sorted(targets))}）")
        expect = targets[target]
        dots = spec.get("dots") or {}
        n = len(frames)
        need = min_yes if min_yes is not None else int(spec.get("min_yes", n // 2 + 1))
        votes, detail = [], []
        for f in frames:
            g = _gray(f)
            per = {}
            for name, cfg in dots.items():
                roi = cfg.get("roi")
                if not roi:
                    raise ValueError(f"dot {name} 的 ROI 未标定")
                x0, y0, x1, y1 = roi
                thr = cfg.get("thr", 25)
                metric = cfg.get("metric", "mean")
                patch = g[y0:y1, x0:x1]
                val = float(patch.max()) if metric == "max" else float(patch.mean())
                lit = val >= thr
                per[name] = {
                    metric: round(val, 1),
                    "thr": thr,
                    "lit": bool(lit),
                    "expect": bool(expect.get(name)),
                }
            ok_frame = all(v["lit"] == v["expect"] for v in per.values())
            votes.append(1 if ok_frame else 0)
            detail.append(per)
        yes = sum(votes)
        return {
            "ok": yes >= need,
            "yes": yes,
            "n": n,
            "need": need,
            "votes": votes,
            "answers": ["pos" if v else "neg" for v in votes],
            "latency_ms": 0.0,
            "model": "threshold",
            "phase": phase,
            "roi": {k: list(c.get("roi")) for k, c in dots.items()},
            "prompt": None,
            "detail": detail,
            "target": target,
        }

    def _bg_diff_ratio(self, patch, cfg) -> float | None:
        """背景差分：返回 absdiff(gray, bg) 中 > diff_thr 的像素占比；未配置 bg 返回 None。"""
        import numpy as np

        bg_path = cfg.get("bg")
        if not bg_path:
            return None
        bg = self._bg_cache.get(bg_path)
        if bg is None:
            import cv2

            p = Path(bg_path)
            if not p.is_absolute():
                p = Path(__file__).resolve().parent / p
            bg = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if bg is None:
                raise ValueError(f"背景参考图读取失败：{p}")
            self._bg_cache[bg_path] = bg
        if bg.shape != patch.shape:
            raise ValueError(f"背景图尺寸 {bg.shape} 与 ROI 尺寸 {patch.shape} 不一致")
        diff = np.abs(patch.astype(np.float32) - bg.astype(np.float32))
        return float((diff > float(cfg.get("diff_thr", 25))).mean())

    def _evaluate_pixel(self, frames, phase, spec, min_yes, params):
        """像素分布统计模式：裁 ROI 后统计灰度 std / 亮暗像素占比，任一命中阈值即判「有杯」。

        spec 形如::

            {
              "mode": "pixel",
              "params_key": "area",
              "areas": {
                "1": {"roi": [x0,y0,x1,y1], "bg": "area1_empty.png",
                      "diff_thr": 25, "ratio_min": 0.05},
                "2": {"roi": [...], "std_min": 8.5, "bright_min": 0.16},
              },
            }

        帧通过 = 已配置的任一条件满足：

        * 背景差分：``bg`` 为空 ROI 灰度参考图路径，``diff_ratio >= ratio_min``
          （diff_ratio = absdiff(gray, bg) 中 > ``diff_thr`` 的像素占比）；
        * 像素统计：``std>=std_min`` / ``std<=std_max`` / ``bright_frac>=bright_min`` /
          ``dark_frac>=dark_min``。

        适合「纯色背景 vs 有物体」的强区分场景（放杯区域判定）。
        """
        key = str(spec.get("params_key", "area"))
        area = str((params or {}).get(key, "")).strip()
        areas = spec.get("areas") or {}
        if area not in areas:
            raise ValueError(f"阶段未标定区域 {area!r}（可用：{', '.join(sorted(areas))}）")
        cfg = areas[area]
        roi = cfg.get("roi")
        if not roi:
            raise ValueError(f"区域 {area} 的 ROI 未标定")
        n = len(frames)
        need = min_yes if min_yes is not None else int(spec.get("min_yes", n // 2 + 1))
        votes, detail = [], []
        for f in frames:
            g = _gray(f)
            x0, y0, x1, y1 = roi
            patch = g[y0:y1, x0:x1]
            std = float(patch.std())
            mean = float(patch.mean())
            bright_frac = float((patch > cfg.get("bright_thr", 180)).mean())
            dark_frac = float((patch < cfg.get("dark_thr", 80)).mean())
            diff_ratio = self._bg_diff_ratio(patch, cfg)
            hit = False
            if cfg.get("ratio_min") is not None and diff_ratio is not None:
                hit = hit or diff_ratio >= float(cfg["ratio_min"])
            if cfg.get("std_min") is not None:
                hit = hit or std >= float(cfg["std_min"])
            if cfg.get("std_max") is not None:
                hit = hit or std <= float(cfg["std_max"])
            if cfg.get("bright_min") is not None:
                hit = hit or bright_frac >= float(cfg["bright_min"])
            if cfg.get("dark_min") is not None:
                hit = hit or dark_frac >= float(cfg["dark_min"])
            votes.append(1 if hit else 0)
            detail.append({
                "mean": round(mean, 1), "std": round(std, 2),
                "bright_frac": round(bright_frac, 4), "dark_frac": round(dark_frac, 4),
                "diff_ratio": round(diff_ratio, 4) if diff_ratio is not None else None,
                "hit": bool(hit),
            })
        yes = sum(votes)
        return {
            "ok": yes >= need,
            "yes": yes,
            "n": n,
            "need": need,
            "votes": votes,
            "answers": ["pos" if v else "neg" for v in votes],
            "latency_ms": 0.0,
            "model": "pixel",
            "phase": phase,
            "roi": list(roi),
            "prompt": None,
            "detail": detail,
            "area": area,
        }


class _SafeDict(dict):
    """prompt 里出现未提供的占位符时保留原文，而不是抛 KeyError。"""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


# ---------------------------------------------------------------------------
# 取帧：agent / 直开相机 / 离线图片
# ---------------------------------------------------------------------------


def capture_from_agent(
    socket_path: str, phase: str, frames: int, interval: float, params: dict, timeout: float
) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(socket_path)
    s.settimeout(0.5)
    try:
        req = {"op": "phase_gate", "phase": phase, "frames": frames, "interval": interval}
        if params:
            req["params"] = params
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
                if ev == "phase_gate":
                    return msg
                if ev == "error":
                    raise RuntimeError(f"agent 拒绝：{msg.get('error')} {msg.get('message', '')}")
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
        for _ in range(5):  # 丢首帧与自动曝光收敛前帧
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
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="咖啡多阶段视觉完成检测门")
    p.add_argument("--phase", default="cup_on_tray", help="阶段名（默认 cup_on_tray）")
    p.add_argument("--list-phases", action="store_true", help="打印全部阶段配置后退出")
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--socket", default="", help="常驻 agent 的 unix socket（推荐）")
    src.add_argument("--camera", default="", help="直接打开相机设备路径")
    src.add_argument("--images", nargs="+", default=[], help="离线图片或目录")
    p.add_argument("--model", default="", help="模型目录（默认 B601_PHASE_GATE_MODEL / 缓存）")
    p.add_argument("--device", default=os.environ.get("B601_PHASE_GATE_DEVICE", "cuda"))
    p.add_argument("--frames", type=int, default=int(os.environ.get("B601_PHASE_GATE_FRAMES", "5")))
    p.add_argument("--interval", type=float, default=0.2, help="抓帧间隔（秒）")
    p.add_argument("--min-yes", type=int, default=None, help="至少几票 yes（默认多数）")
    p.add_argument("--params", default="{}", help="替换 prompt 占位符的 JSON，如 '{\"drink\":\"espresso\"}'")
    p.add_argument("--timeout", type=float, default=120.0, help="等待 agent 的总超时（秒）")
    p.add_argument("--json", action="store_true", help="只打印 JSON")
    p.add_argument("--quiet", action="store_true", help="不打印，只用退出码")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_phases:
        phases = load_phases()
        for name, spec in sorted(phases.items()):
            mark = "✅" if spec.get("calibrated") else "⏳"
            print(f"{mark} {name:16s} cam={spec.get('camera'):5s} roi={spec.get('roi')}")
            print(f"    prompt: {spec.get('prompt')}")
        return EXIT_OK

    if not (args.socket or args.camera or args.images):
        print("❌ 需要 --socket / --camera / --images 之一（或 --list-phases）", file=sys.stderr)
        return EXIT_ERROR

    try:
        params = json.loads(args.params) if args.params else {}
        if not isinstance(params, dict):
            raise ValueError("--params 必须是 JSON 对象")
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"❌ --params 非法：{exc}", file=sys.stderr)
        return EXIT_ERROR

    try:
        if args.socket:
            res = capture_from_agent(
                os.path.expanduser(args.socket), args.phase, args.frames,
                args.interval, params, args.timeout
            )
            res = {k: v for k, v in res.items() if k != "event"}
            res["source"] = f"agent:{args.socket}"
        else:
            gate = PhaseGate(args.model or None, args.device)
            shots = (capture_from_camera(args.camera, args.frames, args.interval)
                     if args.camera else load_images(args.images))
            res = gate.evaluate(shots, args.phase, params, args.min_yes)
            res["source"] = f"camera:{args.camera}" if args.camera else f"images:{len(shots)}"
    except Exception as exc:  # noqa: BLE001 - 取帧/模型错误统一 exit 4
        print(f"❌ 阶段判定失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    elif not args.quiet:
        print(f"[phase_gate:{res['phase']}] {'PASS' if res['ok'] else 'FAIL'} "
              f"yes={res['yes']}/{res['n']} (need {res['need']}) "
              f"votes={res['votes']} latency={res['latency_ms']}ms")
    return EXIT_OK if res["ok"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
