# 真机标定指南

> 离线标定已全部完成，本文件是**上真机后需要重新确认/采集**的清单与命令。
> 前提：已按 `../RUNBOOK.md` 第 0 节导出环境变量。

```bash
export PY=/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python
export RT=/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime
export CAL=/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal
```

## 一、必做：重采三区域空 ROI 背景图（背景差分）

背景差分要求「空 ROI 参考图」在**机械臂完全退出 ROI** 时采集。离线版背景图来自数据集，真机光照/布局可能不同，需重采。

用 top 相机抓一张空 ROI 图（机械臂归零、ROI 内无杯子无臂）：

```bash
cd $RT && $PY - <<'PY'
import time
from pathlib import Path
import cv2
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

ROIS = {1: [90, 40, 220, 170], 2: [60, 200, 200, 330], 3: [100, 320, 250, 430]}
OUT = Path("/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal/area_bg")
dev = Path("/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2610057-video-index0")  # top
cfg = OpenCVCameraConfig(index_or_path=dev, fps=30, width=640, height=480, fourcc="MJPG", rotation=0)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(8): cam.async_read(); time.sleep(0.05)   # 等自动曝光收敛
frame = cam.async_read()                                  # BGR
cam.disconnect()
OUT.mkdir(parents=True, exist_ok=True)
for area, (x0, y0, x1, y1) in ROIS.items():
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(OUT / f"area{area}_empty.png"), gray)
    print("saved", OUT / f"area{area}_empty.png")
PY
```

> 关键：抓图时**确保机械臂与杯子都不在三个 ROI 内**。若相机返回的是 RGB（而非 BGR），把 `cv2.COLOR_BGR2GRAY` 改为 `cv2.COLOR_RGB2GRAY`，保证与运行时灰度一致。

## 二、重标各阶段 ROI/阈值（若换机/换位）

通用命令（详见 `../RUNBOOK.md` 第 3 节）：

```bash
cd $RT
$PY phase_gate.py --list-phases          # ✅=已标定 ⏳=待标定
$PY calibrate_roi.py --phase drink_selected --params '{"drink":"espresso"}' \
    --roi 60,30,600,260 --pos "$CAL/drink_selected/pos/*.jpg" --neg "$CAL/drink_selected/neg/*.jpg"
```

达标标准：`POS 召回率 = 1.0 且 NEG 误报率 = 0.0`。达标后加 `--apply` 回写 `phase_gate_roi.json`。

## 三、真机确认 start_pressed 的 dark_thr

- 抓「就绪未开始(负) / 出液中(正)」两态 top 图。
- 看 latte 图标在出液中是否暗到 `< 7`；若真机暗态明显偏高/偏低，调 `phase_gate_roi.json` 里 `start_pressed.dark_thr`。

## 四、真机确认 area_placed 阈值

- 复采背景图后，用真实「空 / 有杯」帧各几张，确认 `diff_ratio` 的分布：
  - 空桌应 `0.00 ~ 0.03`，有杯应 `>= 0.08`；
  - 若余量不足，微调 `ratio_min`（默认 0.05）或 `diff_thr`（默认 25）。

## 五、整机联调

```bash
cd $RT && bash run_coffee_agent.sh
cd $RT && $PY order_fsm.py --order '{"drink":"espresso","volume":"small","bean":1,"area":2}'
```
