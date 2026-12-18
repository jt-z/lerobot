# B601 咖啡机 · ROI 标定与整机运行手册

> 适用主机：`kfzbox`（机器人本体：RTX 3060 + 三路相机 + 从臂 can0）。
> 本手册覆盖从「抓样本 → ROI 标定 → 起 agent → 状态机下单 → HTTP/GUI/语音」的完整命令。
> 所有命令都在**机器人本机 `kfzbox`** 上执行，不需要再 SSH（除非你另用台式机跑离线标定）。
>
> 📌 各阶段判定状态与专题（放杯背景差分、并发放杯检测、start_pressed/brew_done、真机标定）
> 见 `cal/README.md`（索引）及其下 `AREA_PLACED.md`、`PLACEMENT_WATCHER.md`、
> `START_PRESSED_AND_BREW.md`、`CALIBRATION.md`。

## 0. 环境约定（先复制这段到终端）

```bash
export PY=/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python          # 与训练同版本的 lerobot 0.6.2
export RT=/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime   # 阶段检测/状态机/标定脚本
export DEP=/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/deploy   # GUI / 交付脚本
export CAL=/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal                # 标定样本目录
```

关键路径与型号：

| 项 | 值 |
|---|---|
| 推理权重（动作） | `~/pi05_bf16/coffee_mix4ds_12k` |
| 检测模型（阶段判定） | `SmolVLM2-500M-Video-Instruct`，默认走 HF 缓存；指定用 `export B601_PHASE_GATE_MODEL=/path/to/model` |
| agent socket | `~/dev/lerobot/self_scripts/_logs/coffee_agent.sock` |
| 相机（kfzbox） | hand=`…2609010-video-index0`、front=`…2608006-video-index0`、top=`…2610057-video-index0` |
| **front 相机旋转** | 运行时 front 固定 **180°** 旋转（见 `_common.sh`），抓样本必须同样 180°，否则 ROI 对不上 |

---

## 1. 上机前自检（推荐）

```bash
bash $DEP/preflight.sh              # 快速体检（约 1~2 秒）
bash $DEP/preflight.sh --verify-sha # 额外校验 8.7GB 权重 sha256（约 10~15 秒）
```

退出码 `0` = 通过（有 WARN 也算通过），`1` = 有 FAIL 需先解决。

---

## 2. 抓样本帧（标定前提，先抓再标）

每个阶段要准备两组图：**pos（阶段已完成）** 和 **neg（阶段未完成/选错）**，各 ≥30 张。
目录结构约定：

```
deploy/cal/
  drink_selected/pos/*.jpg   drink_selected/neg/*.jpg
  volume_set/pos/*.jpg       volume_set/neg/*.jpg
  bean_set/pos/*.jpg         bean_set/neg/*.jpg
  start_pressed/pos/*.jpg    start_pressed/neg/*.jpg
  brew_done/pos/*.jpg        brew_done/neg/*.jpg
  area_placed/pos/*.jpg      area_placed/neg/*.jpg
```

用前端相机（带 180° 旋转，与运行时完全一致）抓 N 张到指定目录：

```bash
$PY - <<'PY'
import sys, time
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from phase_gate import to_pil   # 若不在 runtime 目录，先 cd $RT

# 用法: 抓前端相机 20 张到 $CAL/drink_selected/pos
out = Path(sys.argv[1]); n = int(sys.argv[2])
device = "/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2608006-video-index0"  # front
rotation = 180  # front 固定 180；抓 hand/top 改成 0 并换对应设备
cfg = OpenCVCameraConfig(index_or_path=Path(device), fps=30, width=640, height=480,
                         fourcc="MJPG", rotation=rotation)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(5): cam.async_read(); time.sleep(0.05)   # 丢首帧/自动曝光收敛
out.mkdir(parents=True, exist_ok=True)
for i in range(n):
    to_pil(cam.async_read()).save(out / f"{i:03d}.jpg")
    time.sleep(0.3)
cam.disconnect()
print("saved", n, "->", out)
PY
```

> 上面 heredoc 用 `cd $RT` 先切到 runtime 目录再跑，保证 `from phase_gate import to_pil` 能导入。
> 抓完把「对/错」分到 `pos`/`neg` 两个目录，即可进入标定。

---

## 3. ROI 标定（核心）

### 3.1 看阶段清单与当前配置

```bash
cd $RT
$PY phase_gate.py --list-phases     # ✅=已标定  ⏳=待标定
$PY calibrate_roi.py --list         # 同上，含 prompt
```

### 3.2 （可选）交互式画 ROI

需要图形界面；在机器人本机开显示，或把一张样本拷到台式机画，把坐标抄回来。

```bash
cd $RT
$PY calibrate_roi.py --pick-roi $CAL/drink_selected/pos/000.jpg
# 拖拽画框松手后打印: ROI = x0,y0,x1,y1
```

### 3.3 用候选 ROI + prompt 离线评估

```bash
cd $RT
$PY calibrate_roi.py --phase drink_selected --params '{"drink":"espresso"}' \
    --roi 60,30,600,260 \
    --pos "$CAL/drink_selected/pos/*.jpg" --neg "$CAL/drink_selected/neg/*.jpg"
```

输出两行关键指标，达标标准是「召回=1.0 且误报=0.0」：

```
POS 召回率 = 30/30 = 1.000   （要求 >= 1.0）
NEG 误报率 = 0/30 = 0.000   （要求 <= 0.0）
```

### 3.4 调 prompt 措辞（ROI 不变，只改问法）

```bash
cd $RT
$PY calibrate_roi.py --phase volume_set --params '{"volume":"small"}' \
    --roi 60,30,600,260 --prompt "Is the volume set to Small? Answer yes or no." \
    --pos "$CAL/volume_set/pos/*.jpg" --neg "$CAL/volume_set/neg/*.jpg"
```

### 3.5 存 ROI 裁剪图肉眼核对模型在看哪

```bash
cd $RT
$PY calibrate_roi.py --phase bean_set --params '{"bean":1}' --roi 60,30,600,260 \
    --pos "$CAL/bean_set/pos/*.jpg" --neg "$CAL/bean_set/neg/*.jpg" \
    --crops-dir "$CAL/bean_set_crops"
```

### 3.6 达标后回写配置

```bash
cd $RT
$PY calibrate_roi.py --phase volume_set --params '{"volume":"small"}' \
    --roi 60,30,600,260 \
    --pos "$CAL/volume_set/pos/*.jpg" --neg "$CAL/volume_set/neg/*.jpg" --apply
```

回写后 `phase_gate_roi.json` 里该阶段会变成 `calibrated: true`，`--list-phases` 显示 ✅。

### 3.7 逐个阶段参数速查

| 阶段 | --phase | --params 示例 |
|---|---|---|
| 空杯在托盘（已标定） | `cup_on_tray` | `'{}'` |
| 选对饮品 | `drink_selected` | `'{"drink":"espresso"}'` |
| 杯量档位 | `volume_set` | `'{"volume":"small"}'` |
| 豆量档位 | `bean_set` | `'{"bean":1}'` |
| 已触发 Start | `start_pressed` | `'{}'` |
| 萃取完成 | `brew_done` | `'{}'`（固定时长，见下） |
| 落到区域 | `area_placed` | `'{"area":1}'`（1/2/3） |

> `start_pressed` 已定 top 相机「latte 熄灭 <7」阈值判定（见 `cal/START_PRESSED_AND_BREW.md`）；
> `brew_done` 已改为固定时长等待（espresso20/lungo21/americano22/latte23/hot_water24s）；
> `area_placed` 已改为 **pixel 背景差分**（需真机重采空 ROI 背景图，见 `cal/AREA_PLACED.md` / `cal/CALIBRATION.md`），不走 VLM。

---

## 4. 跑状态机（动作 + 逐阶段检测）

### 4.1 起常驻 agent（机械臂 + 相机 + 权重常驻）

```bash
cd $RT
bash run_coffee_agent.sh                # 默认懒加载，用到才占显存
# bash run_coffee_agent.sh PRELOAD=all  # 启动即加载全部权重（约 8.2GB，先看 nvidia-smi）
```

### 4.2 dry-run（只打印计划，不动机器人）

```bash
cd $RT
$PY order_fsm.py --order '{"drink":"espresso","volume":"small","bean":1,"area":2}' --dry-run
$PY order_fsm.py --order '{"drink":"americano","volume":"large","bean":3,"area":3}' --dry-run --json
```

### 4.3 真机跑一单（命令行）

```bash
cd $RT
$PY order_fsm.py --order '{"drink":"espresso","volume":"small","bean":1,"area":2}' \
    --status-file /tmp/order_result.json
```

退出码：`0` 全通过 / `2` 阶段检测失败 / `3` 超时 / `4` 环境错误 / `130` 中止。

订单字段：`drink`=`espresso|lungo|americano|latte|hot_water`，`volume`=`small|medium|large`，`bean`=`1|2|3`，`area`=`1|2|3`（`hot_water` 忽略 volume/bean）。

---

## 5. HTTP 下单 / GUI / 语音

### 5.1 HTTP 收单接口

```bash
cd $RT
bash run_order_api.sh                      # 默认端口 8770
DRY_RUN=1 bash run_order_api.sh            # 联调：只打印计划不动机器人

# 另一终端下单
curl -X POST localhost:8770/order -H 'Content-Type: application/json' \
  -d '{"drink":"espresso","volume":"small","bean":1,"area":2}'
curl localhost:8770/order/<返回的order_id>   # 查单
curl localhost:8770/health                  # 查服务/队列
```

### 5.2 GUI 操作台

```bash
bash $DEP/start_gui.sh
```

### 5.3 语音点单（整杯全流程，走 mix4ds 权重）

```bash
bash $DEP/order.sh americano    # 整杯美式
bash $DEP/order.sh lungo        # 整杯长萃
bash $DEP/order.sh espresso     # 整杯浓缩
bash $DEP/order.sh --task-id 12 # 直接指定 TASK_ID(0~31)
```

> 说明：`order.sh` 是「单条整杯 prompt」的旧链路；本手册第 4/5.1 节的 `order_fsm.py` 是「分步 touch + 逐阶段 ROI 检测」的新链路。两者共存，客户交付前请确认最终走哪条。

---

## 6. 常用排错

| 现象 | 处理 |
|---|---|
| `连不上 agent ... sock` | 先 `bash $RT/run_coffee_agent.sh`，确认 socket 路径一致 |
| `agent busy` | 上一单还在执行，等它跑完或先 `Ctrl+C` 停掉 agent 重启 |
| `找不到 SmolVLM2-...` | `export B601_PHASE_GATE_MODEL=/path/to/model`（目录需含 config.json） |
| `stage 检测未通过` | 用第 3 节重新标定该阶段 ROI/prompt，看 `--crops-dir` 确认模型在看哪 |
| 相机抓图与运行时方向不一致 | front 固定 `rotation=180`；hand/top 用 0 |

---

## 7. 文件索引

| 文件 | 作用 |
|---|---|
| `runtime/phase_gate.py` | 多阶段 ROI 检测引擎 + `PHASES` 注册表 |
| `runtime/phase_gate_roi.json` | 各阶段 ROI/prompt/阈值（标定回写到这里） |
| `runtime/calibrate_roi.py` | ROI 标定工具（本手册第 3 节） |
| `runtime/order_fsm.py` | 订单状态机（任务展开 + 逐阶段检测） |
| `runtime/order_api.py` | HTTP/JSON 收单接口 |
| `runtime/run_order_api.sh` | 一键起 HTTP 接口 |
| `runtime/coffee_agent.py` | 常驻 agent（含 `phase_gate` op） |
| `deploy/preflight.sh` | 上机前自检 |
| `deploy/order.sh` / `coffee_gui.py` / `start_gui.sh` | 语音点单 / GUI |
