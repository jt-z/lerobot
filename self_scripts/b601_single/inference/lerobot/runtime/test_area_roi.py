#!/usr/bin/env python
"""离线验证 area 1/2/3 ROI 判定。

从数据集 top 视角每 3s 抽一帧，跑 area_placed VLM 判定（夹爪角度不参与，这里只验视觉 ROI）。
不依赖网络：直接读 meta/episodes parquet + cv2 解码 top mp4。

用法::
    python test_area_roi.py --episodes "0,20,40" --cross-check     # 快速子集
    python test_area_roi.py --cross-check                          # 全部 60 集
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RUNTIME = Path(__file__).resolve().parent
sys.path.insert(0, str(RUNTIME))
from phase_gate import PhaseGate  # noqa: E402

BASE = Path("/home/jt/dev/lerobot/b601_place_cup_20261211_193145")
VIDEO_DIR = BASE / "videos" / "observation.images.top" / "chunk-000"
FPS = 30
STEP_S = 3.0


def area_of(task_text: str) -> int:
    if "area 1" in task_text:
        return 1
    if "area 2" in task_text:
        return 2
    if "area 3" in task_text:
        return 3
    return 0


def load_episodes() -> pd.DataFrame:
    rows = []
    for parquet in sorted((BASE / "meta" / "episodes" / "chunk-000").glob("*.parquet")):
        ep = pd.read_parquet(parquet)
        for _, r in ep.iterrows():
            task = r["tasks"][0] if isinstance(r["tasks"], (list, tuple)) else str(r["tasks"])
            rows.append({
                "episode": int(r["episode_index"]),
                "area": area_of(task),
                "fid": int(r["videos/observation.images.top/file_index"]),
                "t0": float(r["videos/observation.images.top/from_timestamp"]),
                "t1": float(r["videos/observation.images.top/to_timestamp"]),
            })
    return pd.DataFrame(rows).sort_values("episode")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="", help="逗号分隔的 episode 子集，空=全部")
    ap.add_argument("--cross-check", action="store_true", help="末帧对非目标区做误报检查")
    ap.add_argument("--out", default=str(RUNTIME.parents[2] / "deploy" / "cal" / "area_roi_report.json"))
    ap.add_argument("--crops-dir", default=str(RUNTIME.parents[2] / "deploy" / "cal" / "area_roi_verify"))
    args = ap.parse_args()

    df = load_episodes()
    if args.episodes:
        sel = {int(x) for x in args.episodes.split(",") if x.strip()}
        df = df[df["episode"].isin(sel)]

    crops_dir = Path(args.crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    gate = PhaseGate()
    results = []
    t_start = time.time()
    for fid, grp in df.groupby("fid"):
        mp4 = VIDEO_DIR / f"file-{fid:03d}.mp4"
        cap = cv2.VideoCapture(str(mp4))
        for _, row in grp.iterrows():
            area, t0, t1 = int(row["area"]), float(row["t0"]), float(row["t1"])
            ep = int(row["episode"])
            seq = []
            last_rgb = None
            last_t = None
            t = t0
            while t < t1 - 0.5:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = gate.evaluate([rgb], phase="area_placed", params={"area": area}, min_yes=1)
                seq.append({"t": round(t - t0, 1), "ok": bool(res["ok"])})
                last_rgb, last_t = rgb, t
                t += STEP_S

            cross = {}
            if args.cross_check and last_rgb is not None:
                for a in (1, 2, 3):
                    if a == area:
                        continue
                    r = gate.evaluate([last_rgb], phase="area_placed", params={"area": a}, min_yes=1)
                    cross[f"area{a}"] = bool(r["ok"])

            final_ok = seq[-1]["ok"] if seq else False
            peak_ok = any(x["ok"] for x in seq)
            results.append({"episode": ep, "area": area, "final_ok": final_ok,
                            "peak_ok": peak_ok, "seq": seq, "cross": cross})
            s = "".join("1" if x["ok"] else "0" for x in seq)
            cross_s = " ".join(f"{k}={int(v)}" for k, v in cross.items())
            print(f"ep{ep:2d} area{area}: {s}  final={'Y' if final_ok else 'N'}  "
                  f"peak={'Y' if peak_ok else 'N'}  {cross_s}", flush=True)

            # 每个 area 的首尾各一集：存末帧 + 首个判定为 Y 的帧（带 ROI 标注图）
            area_min = int(df[df["area"] == area]["episode"].min()) if area in set(df["area"]) else -1
            area_max = int(df[df["area"] == area]["episode"].max()) if area in set(df["area"]) else -1
            if last_rgb is not None and ep in (area_min, area_max):
                import PIL.Image as Image
                from PIL import ImageDraw
                spec = gate.spec("area_placed")
                roi = spec["areas"][str(area)]["roi"]
                x0, y0, x1, y1 = roi

                def _save(tag, rgb, ok_flag):
                    ann = rgb.copy()
                    color = (0, 255, 0) if ok_flag else (255, 0, 0)
                    ImageDraw.Draw(Image.fromarray(ann)).rectangle(
                        [x0, y0, x1, y1], outline=color, width=3)
                    Image.fromarray(ann).save(
                        crops_dir / f"ep{ep:02d}_area{area}_{tag}_{'Y' if ok_flag else 'N'}.jpg")

                _save("final", last_rgb, final_ok)
                if peak_ok:
                    for s in seq:
                        if s["ok"]:
                            cap2 = cv2.VideoCapture(str(mp4))
                            cap2.set(cv2.CAP_PROP_POS_MSEC, (t0 + s["t"]) * 1000)
                            ok2, f2 = cap2.read()
                            cap2.release()
                            if ok2:
                                _save("peak", cv2.cvtColor(f2, cv2.COLOR_BGR2RGB), True)
                            break
        cap.release()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    for a in (1, 2, 3):
        sub = [r for r in results if r["area"] == a]
        if not sub:
            continue
        final_yes = sum(1 for r in sub if r["final_ok"])
        peak_yes = sum(1 for r in sub if r["peak_ok"])
        print(f"area {a}: 末帧={final_yes}/{len(sub)}  过程至少亮一次={peak_yes}/{len(sub)}")
    if args.cross_check:
        fp = tot = 0
        for r in results:
            for v in r["cross"].values():
                tot += 1
                fp += 1 if v else 0
        print(f"非目标区误报: {fp}/{tot}（正确应=0）")
    print(f"耗时 {time.time() - t_start:.0f}s；报告 {out}；标注图 {crops_dir}")


if __name__ == "__main__":
    main()
