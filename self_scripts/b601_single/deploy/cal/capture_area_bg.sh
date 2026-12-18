#!/usr/bin/env bash
# 重采 area_placed 三区空 ROI 背景参考图（灰度 PNG）。
# 灰度转换用 phase_gate.to_pil(...).convert("L")，与运行时 phase_gate._gray 完全一致。
#
# 前置条件（务必满足，否则背景图含臂/含杯会导致后续误报/漏报）：
#   1) 机械臂已归零，夹爪不在三个 ROI 内
#   2) area1/2/3 三个 ROI 内没有杯子
#   3) 常驻 agent 已停止（它独占 top 相机；本脚本直接打开 top 相机）
#
# 用法：bash capture_area_bg.sh
set -euo pipefail

RT="/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime"
OUT="/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal/area_bg"
# top 相机（2610057, rotation=0，与 _common.sh / 常驻 agent 一致）
DEVICE="/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2610057-video-index0"

cd "$RT"
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python - "$OUT" "$DEVICE" <<'PY'
import sys, time
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from phase_gate import to_pil

# 与 phase_gate_roi.json 里 area_placed.areas.*.roi 一致
ROIS = {1: [90, 40, 220, 170], 2: [60, 200, 200, 330], 3: [100, 320, 250, 430]}
out = Path(sys.argv[1]); device = sys.argv[2]

cfg = OpenCVCameraConfig(index_or_path=Path(device), fps=30, width=640, height=480,
                         fourcc="MJPG", rotation=0)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(10):
    cam.async_read(); time.sleep(0.08)   # 丢首帧 + 等自动曝光收敛
frame = cam.async_read()
cam.disconnect()

out.mkdir(parents=True, exist_ok=True)
for area, (x0, y0, x1, y1) in ROIS.items():
    gray = to_pil(frame[y0:y1, x0:x1]).convert("L")   # 与 phase_gate._gray 完全一致
    gray.save(out / f"area{area}_empty.png")
    print("saved", out / f"area{area}_empty.png")
PY
