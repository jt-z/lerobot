#!/usr/bin/env python
"""ROI 标定工具：离线用正/负样本帧调每个阶段的 ROI、prompt、阈值。

思路（沿用 cup_gate 离线验证的方法）：对每个阶段准备两组图片——

* 正样本 POS：阶段确实已完成（如「已选对饮品」）。
* 负样本 NEG：阶段未完成 / 选错（如「没选 / 选了别的」）。

本工具逐图裁剪 ROI、让 SmolVLM2 判 yes/no，然后给出：

* POS 召回率（正样本里判 yes 的比例，理想 = 1.0）
* NEG 误报率（负样本里判 yes 的比例，理想 = 0.0）

达标标准：召回率 >= --min-recall 且 误报率 <= --max-fpr（默认 1.0 / 0.0，即零误报）。
达标后可用 --apply 把 ROI/prompt 回写到 phase_gate_roi.json。

用法::

    # 1) 看现有阶段配置
    python calibrate_roi.py --list

    # 2) 交互式在样本图上画 ROI（需要 matplotlib 和图形界面）
    python calibrate_roi.py --pick-roi /tmp/cal/pos_01.jpg

    # 3) 用候选 ROI 评估一个阶段
    python calibrate_roi.py --phase drink_selected --params '{"drink":"espresso"}' \
        --roi 60,30,600,260 \
        --pos '/tmp/cal/选对/*.jpg' --neg '/tmp/cal/选错/*.jpg'

    # 4) 调 prompt 措辞，直到召回=1.0 且误报=0.0
    python calibrate_roi.py --phase volume_set --params '{"volume":"small"}' \
        --roi 60,30,600,260 --prompt "Is the volume set to Small? Answer yes or no." \
        --pos '/tmp/cal/vol_small_ok/*.jpg' --neg '/tmp/cal/vol_small_bad/*.jpg'

    # 5) 达标后回写配置
    python calibrate_roi.py --phase volume_set --params '{"volume":"small"}' \
        --roi 60,30,600,260 --pos '.../*.jpg' --neg '.../*.jpg' --apply

    # 6) 顺手把每个样本的 ROI 裁剪图存出来肉眼核对
    python calibrate_roi.py --phase bean_set --params '{"bean":1}' --roi 60,30,600,260 \
        --pos '.../*.jpg' --neg '.../*.jpg' --crops-dir /tmp/cal/bean1_crops
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from phase_gate import PhaseGate, _config_file, load_phases

EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 1, 4


# ---------------------------------------------------------------------------
# 图片收集
# ---------------------------------------------------------------------------


def collect_images(paths: list[str]) -> list[str]:
    files: list[str] = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            files += sorted(
                glob.glob(os.path.join(p, "*.jpg"))
                + glob.glob(os.path.join(p, "*.jpeg"))
                + glob.glob(os.path.join(p, "*.png"))
            )
        else:
            files += sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p]
    if not files:
        raise FileNotFoundError(f"没有找到图片：{paths}")
    return files


def _load_one(path: str):
    from PIL import Image

    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------------------
# ROI 解析
# ---------------------------------------------------------------------------


def parse_roi(text: str, phase: str) -> tuple[int, int, int, int] | None:
    text = text.strip().lower()
    if text in ("", "auto"):
        return load_phases()[phase].get("roi")
    if text in ("full", "none", "null"):
        return None
    parts = text.replace(" ", ",").split(",")
    vals = [int(x) for x in parts if x.strip() != ""]
    if len(vals) != 4:
        raise ValueError(f"ROI 需要 4 个数 x0,y0,x1,y1，收到 {text!r}")
    x0, y0, x1, y1 = vals
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"ROI 非法（x0>=x1 或 y0>=y1）：{text!r}")
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


def judge(gate: PhaseGate, img, phase: str, params: dict, prompt: str) -> dict:
    t0 = time.monotonic()
    res = gate.evaluate([img], phase, params, min_yes=1, prompt_override=prompt)
    return {
        "yes": res["yes"] == 1,
        "raw": res["answers"][0],
        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
    }


def save_crop(img, roi: tuple | None, out_dir: Path, label: str, idx: int, yes: bool) -> None:
    from phase_gate import crop_roi

    out_dir.mkdir(parents=True, exist_ok=True)
    crop = crop_roi(img, roi)
    stem = f"{label}_{idx:03d}_{'yes' if yes else 'no'}"
    crop.save(out_dir / f"{stem}.jpg")


def run_eval(args: argparse.Namespace) -> int:
    pos = collect_images(args.pos)
    neg = collect_images(args.neg) if args.neg else []
    if not pos:
        print("❌ 至少需要一批正样本（--pos）", file=sys.stderr)
        return EXIT_ERROR

    try:
        params = json.loads(args.params) if args.params else {}
        roi = parse_roi(args.roi, args.phase)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"❌ 参数非法：{exc}", file=sys.stderr)
        return EXIT_ERROR

    gate = PhaseGate(args.model or None, args.device)
    prompt = args.prompt or str(gate.spec(args.phase).get("prompt", ""))
    crops_dir = Path(args.crops_dir) if args.crops_dir else None

    print(f"[cal] 阶段={args.phase}  模型={gate.model_path}")
    print(f"[cal] roi={roi}  prompt={prompt}")
    print(f"[cal] 正样本 {len(pos)} 张，负样本 {len(neg)} 张；开始判定...")
    if crops_dir:
        print(f"[cal] ROI 裁剪图将存到 {crops_dir}")

    def _run(label: str, files: list[str]) -> tuple[int, list[dict]]:
        yes_cnt, rows = 0, []
        for i, f in enumerate(files):
            r = judge(gate, _load_one(f), args.phase, params, prompt)
            if crops_dir:
                save_crop(_load_one(f), roi, crops_dir, label, i, r["yes"])
            rows.append({"label": label, "file": f, **r})
            if r["yes"]:
                yes_cnt += 1
            mark = "Y" if r["yes"] else "n"
            print(f"  [{mark}] {label} {os.path.basename(f):30s} {r['raw'][:40]}")
        return yes_cnt, rows

    pos_yes, pos_rows = _run("POS", pos)
    neg_yes, neg_rows = _run("NEG", neg)

    recall = pos_yes / len(pos)
    fpr = (neg_yes / len(neg)) if neg else 0.0
    passed = recall >= args.min_recall and fpr <= args.max_fpr

    report = {
        "phase": args.phase,
        "params": params,
        "roi": list(roi) if roi else None,
        "prompt": prompt,
        "n_pos": len(pos),
        "n_neg": len(neg),
        "pos_yes": pos_yes,
        "neg_yes": neg_yes,
        "recall": round(recall, 3),
        "fpr": round(fpr, 3),
        "passed": passed,
        "rows": pos_rows + neg_rows,
    }

    print("-" * 58)
    print(f"POS 召回率 = {pos_yes}/{len(pos)} = {recall:.3f}   （要求 >= {args.min_recall}）")
    print(f"NEG 误报率 = {neg_yes}/{len(neg)} = {fpr:.3f}   （要求 <= {args.max_fpr}）")
    print(f"结论：{'✅ 达标，可 --apply 回写' if passed else '❌ 未达标，继续调 ROI/prompt'}")
    print("-" * 58)

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[cal] 报告已写：{args.out}")

    if args.apply:
        if not passed:
            print("⚠️ 未达标，拒绝回写（用 --force 强制覆盖）", file=sys.stderr)
            if not args.force:
                return EXIT_FAIL
        apply_config(args.phase, roi, args.prompt, args.params, passed)

    return EXIT_OK if passed else EXIT_FAIL


def apply_config(phase: str, roi: tuple | None, prompt: str | None, params: str, passed: bool) -> None:
    cfg_path = _config_file()
    cfg: dict = {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    entry = cfg.setdefault(phase, {})
    entry["roi"] = list(roi) if roi else None
    if prompt:
        entry["prompt"] = prompt
    if passed:
        entry["calibrated"] = True
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[cal] 已回写 {cfg_path} → {phase}")


# ---------------------------------------------------------------------------
# 交互式画 ROI
# ---------------------------------------------------------------------------


def pick_roi(image_path: str) -> int:
    import numpy as np

    try:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector
    except Exception as exc:  # noqa: BLE001
        print(f"❌ 交互式选 ROI 需要 matplotlib + 图形界面：{exc}", file=sys.stderr)
        return EXIT_ERROR

    img = np.asarray(_load_one(image_path))
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(img)
    ax.set_title("拖拽画出 ROI，松手后打印坐标并退出")
    picked: dict = {}

    def onselect(e1, e2):
        x0, x1 = sorted((int(e1.xdata), int(e2.xdata)))
        y0, y1 = sorted((int(e1.ydata), int(e2.ydata)))
        picked["roi"] = (x0, y0, x1, y1)

    rs = RectangleSelector(ax, onselect, useblit=True, interactive=True,
                           props={"edgecolor": "lime", "linewidth": 2, "fill": False})
    plt.show()

    if "roi" not in picked:
        print("未选择 ROI", file=sys.stderr)
        return EXIT_ERROR
    x0, y0, x1, y1 = picked["roi"]
    print(f"ROI = {x0},{y0},{x1},{y1}  （{image_path}）")
    print(f"--roi {x0},{y0},{x1},{y1}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ROI 标定工具（离线正/负样本调 ROI+prompt+阈值）")
    p.add_argument("--phase", default="", help="阶段名（--pick-roi / --list 可省略）")
    p.add_argument("--list", action="store_true", help="打印全部阶段当前配置后退出")
    p.add_argument("--pick-roi", default="", help="交互式在指定图片上画 ROI 后退出")
    p.add_argument("--pos", nargs="+", default=[], help="正样本：目录 / glob / 文件，可多个")
    p.add_argument("--neg", nargs="+", default=[], help="负样本：目录 / glob / 文件，可多个")
    p.add_argument("--roi", default="auto", help="候选 ROI：x0,y0,x1,y1 或 auto(用现有配置)/full(整幅)")
    p.add_argument("--prompt", default="", help="覆盖 prompt（调措辞用）")
    p.add_argument("--params", default="{}", help="替换 prompt 占位符的 JSON，如 '{\"drink\":\"espresso\"}'")
    p.add_argument("--model", default="", help="模型目录（默认 B601_PHASE_GATE_MODEL / 缓存）")
    p.add_argument("--device", default=os.environ.get("B601_PHASE_GATE_DEVICE", "cuda"))
    p.add_argument("--min-recall", type=float, default=1.0, help="正样本召回率下限（默认 1.0）")
    p.add_argument("--max-fpr", type=float, default=0.0, help="负样本误报率上限（默认 0.0）")
    p.add_argument("--apply", action="store_true", help="达标后回写 phase_gate_roi.json")
    p.add_argument("--force", action="store_true", help="未达标也强制回写")
    p.add_argument("--crops-dir", default="", help="把每个样本的 ROI 裁剪图存到该目录")
    p.add_argument("--out", default="", help="评估报告 JSON 输出路径")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list:
        for name, spec in sorted(load_phases().items()):
            mark = "✅" if spec.get("calibrated") else "⏳"
            print(f"{mark} {name:16s} cam={spec.get('camera'):5s} roi={spec.get('roi')}")
            print(f"    prompt: {spec.get('prompt')}")
        return EXIT_OK
    if args.pick_roi:
        return pick_roi(args.pick_roi)
    if not args.phase:
        print("❌ 需要 --phase（或 --list / --pick-roi）", file=sys.stderr)
        return EXIT_ERROR
    return run_eval(args)


if __name__ == "__main__":
    sys.exit(main())
