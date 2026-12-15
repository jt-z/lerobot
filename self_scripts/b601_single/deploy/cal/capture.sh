#!/usr/bin/env bash
# 抓 ROI 标定样本帧。
# 用法: bash capture.sh <阶段名> <pos|neg> [张数=30] [相机=front]
# 相机: front(2608006,180°) / top(2610057,0°) / hand(2609010,0°)
# 例:   bash capture.sh drink_selected pos 30 top
set -euo pipefail

PHASE="${1:?用法: capture.sh <阶段名> <pos|neg> [张数=30] [相机=front]}"
LABEL="${2:?需要 pos 或 neg}"
N="${3:-30}"
CAM="${4:-front}"

BASE="/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal"
RT="/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime"
OUT="$BASE/$PHASE/$LABEL"

case "$CAM" in
  front) SN=2608006; ROT=180 ;;
  top)   SN=2610057; ROT=0 ;;
  hand)  SN=2609010; ROT=0 ;;
  *) echo "未知相机: $CAM（可选 front/top/hand）" >&2; exit 1 ;;
esac
DEVICE="/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-$SN-video-index0"

cd "$RT"
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python - "$OUT" "$N" "$DEVICE" "$ROT" <<'PY'
import sys, time
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from phase_gate import to_pil

out = Path(sys.argv[1]); n = int(sys.argv[2]); device = sys.argv[3]; rot = int(sys.argv[4])
cfg = OpenCVCameraConfig(index_or_path=Path(device), fps=30, width=640, height=480,
                         fourcc="MJPG", rotation=rot)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(5):
    cam.async_read(); time.sleep(0.05)   # 丢首帧/自动曝光收敛
out.mkdir(parents=True, exist_ok=True)
for i in range(n):
    to_pil(cam.async_read()).save(out / f"{i:03d}.jpg")
    time.sleep(0.3)
cam.disconnect()
print(f"saved {n} -> {out}")
PY
