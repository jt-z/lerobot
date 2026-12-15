#!/usr/bin/env bash
# 抓单张标定图（丢首帧 + 自动曝光收敛后再拍）。
# 用法: bash capture_one.sh <输出.jpg> [相机=front]
# 相机: front(2608006,180°) / top(2610057,0°) / hand(2609010,0°)
set -euo pipefail

OUT="${1:?用法: capture_one.sh <输出.jpg> [相机=front]}"
CAM="${2:-front}"

BASE="/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal"
RT="/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime"

case "$CAM" in
  front) SN=2608006; ROT=180 ;;
  top)   SN=2610057; ROT=0 ;;
  hand)  SN=2609010; ROT=0 ;;
  *) echo "未知相机: $CAM（可选 front/top/hand）" >&2; exit 1 ;;
esac
DEVICE="/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-$SN-video-index0"

cd "$RT"
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python - "$OUT" "$DEVICE" "$ROT" <<'PY'
import sys, time
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from phase_gate import to_pil

out = Path(sys.argv[1]); device = sys.argv[2]; rot = int(sys.argv[3])
out.parent.mkdir(parents=True, exist_ok=True)
cfg = OpenCVCameraConfig(index_or_path=Path(device), fps=30, width=640, height=480,
                         fourcc="MJPG", rotation=rot)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(8):                     # 丢首帧 + 自动曝光收敛
    cam.async_read(); time.sleep(0.08)
to_pil(cam.async_read()).save(out)     # 拍一张
cam.disconnect()
print(f"saved -> {out}")
PY
