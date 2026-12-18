# 咖啡机 touch / full_order 补采方案（2026-12-11）

## 1. 目标

在现有两个主力数据集上补采，使任务分布更均衡，并新增抓杯、放杯和三个放置区域任务。

| 数据集 | 当前 | 补采后 |
|---|---:|---:|
| `lx/b601_pi05_coffee_touch_20261204_115026` | 208 集 / 11 任务 | 299 集 / 13 任务 |
| `lx/b601_pi05_coffee_full_order_20261208_100802` | 70 集 / 14 任务 | 85 集 / 17 任务 |

## 2. 当前基线

### touch

| 任务 | 集数 |
|---|---:|
| 选 Espresso | 61 |
| 选 Lungo | 60 |
| 选 Americano | 40 |
| 选 Latte | 1 |
| 按 Start | 10 |
| 豆量 level1 / level2 / level3 | 各 6 |
| 容量 Small / Medium / Large | 各 6 |

### full_order

14 种组合（Espresso 5 种、Lungo 5 种、Americano 4 种），每种 5 集，共 70 集。

## 3. touch 补采清单

| 任务 ID | 任务 | 当前 | 目标 | 需补 |
|---|---|---:|---:|---:|
| D_ESP | 选 Espresso | 61 | 71 | +10 |
| D_LON | 选 Lungo | 60 | 70 | +10 |
| D_AME | 选 Americano | 40 | 50 | +10 |
| START | 按 Start | 10 | 15 | +5 |
| G_1 | 豆量 level1 | 6 | 15 | +9 |
| G_2 | 豆量 level2 | 6 | 15 | +9 |
| G_3 | 豆量 level3 | 6 | 15 | +9 |
| V_S | 容量 Small | 6 | 15 | +9 |
| V_M | 容量 Medium | 6 | 15 | +9 |
| V_L | 容量 Large | 6 | 15 | +9 |
| CUP_PICK | 抓杯子 | 0 | 1 | +1 |
| CUP_PLACE | 放杯子 | 0 | 1 | +1 |
| **合计** | | **208** | **299** | **+91** |

说明：

- 原有 11 个任务的 prompt 与数据集 meta 已核对逐字一致，可以直接 `--resume` 续录；
- `CUP_PICK`、`CUP_PLACE` 是新增任务，脚本当前还不认识，需要先加入定义；
- `Latte` 仍只有 1 集，未纳入本次补采。

## 4. full_order 补采清单

在现有 14 个组合之外，新增三个放置区域任务，每个 5 集：

| 任务 ID | 任务 | 当前 | 目标 | 需补 |
|---|---|---:|---:|---:|
| C1 | 放置区 1 | 0 | 5 | +5 |
| C2 | 放置区 2 | 0 | 5 | +5 |
| C3 | 放置区 3 | 0 | 5 | +5 |
| **合计** | | **70** | **85** | **+15** |

任务数从 14 变为 17。

## 5. 任务描述

### 5.1 full_order 的 C1/C2/C3

不再逐字沿用 expo 原文，因为当前布局、起点和动作空间已经变化。使用：

```text
C1: From the home pose, pick up the cup and place it in cup placement area 1. Return to the home pose.
C2: From the home pose, pick up the cup and place it in cup placement area 2. Return to the home pose.
C3: From the home pose, pick up the cup and place it in cup placement area 3. Return to the home pose.
```

可按实际录制微调：

- 不是从零位出发：去掉 `From the home pose, ` 前缀；
- 结束后不回零位：去掉 `Return to the home pose.`；
- 三条只改区域编号，其余逐字一致。

### 5.2 touch 的抓杯/放杯

| 任务 ID | prompt | 起始状态 | 结束状态 |
|---|---|---|---|
| CUP_PICK | `Pick up an empty paper cup from the cup dispenser.` | 夹爪为空，位于取杯器前 | 夹爪夹住杯子 |
| CUP_PLACE | `Place the cup on the silver drip tray under the coffee machine spout.` | 夹爪已夹杯，位于托盘上方 | 杯子放到托盘上 |

说明：

- 各只采 1 集，不作为重点；
- 如果新布局中取杯器或托盘位置变化，按实际调整位置词；
- 录制、训练、推理三处 prompt 必须逐字一致。

## 6. 采集命令

### 6.1 已有任务（脚本可直接用）

先 dry-run 核对（不连硬件）：

```bash
cd /home/jt/dev/lerobot

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks D_ESP,D_LON,D_AME --episodes 10 --dry-run

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks G_1,G_2,G_3 --episodes 9 --dry-run

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks V_S,V_M,V_L --episodes 9 --dry-run

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --task START --episodes 5 --dry-run
```

实际采集：

```bash
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks D_ESP,D_LON,D_AME --episodes 10

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks G_1,G_2,G_3 --episodes 9

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks V_S,V_M,V_L --episodes 9

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --task START --episodes 5
```

### 6.2 新增任务（脚本更新后使用）

```bash
# touch：抓杯 / 放杯各 1 集
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --task CUP_PICK --episodes 1

bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --task CUP_PLACE --episodes 1

# full_order：C1/C2/C3 各 5 集
bash lx/record/03_record_coffee_full_order.sh \
  --resume b601_pi05_coffee_full_order_20261208_100802 \
  --tasks C1,C2,C3 --episodes 5
```

### 6.3 命令说明

- `DATA_ROOT` 默认是仓库下的 `lx/`，两个数据集都在 `lx/` 下，所以 `--resume` 只传数据集名；
- `--episodes` 会应用到本次选中的所有任务，因此只把需要补同样数量的任务放在同一条命令里；
- 脚本每采一个任务都会重启一次 `lerobot-record`，并自动加 `--resume=true --dataset.root=...`，因此可以续写同一数据集；
- 每条命令按 ENTER 进入准备，按 `n` 开始、`→` 保存、`r` 重录、`q` 退出；
- 采集前需要主从臂、三路相机、CAN 和校准文件就绪，脚本会自动检查。

## 7. 脚本改动清单（待实现）

### 7.1 `lx/record/02_record_coffee_touch_partial.sh`

- 在 `TASK_NAME`、`TASK_PROMPT`、`TASK_EPISODES` 中增加 `CUP_PICK`、`CUP_PLACE`，各 1 集；
- 在 `task_prep`、`task_flow` 中增加两个任务的准备提示和演示流程；
- 在结尾的按任务统计循环中加入两个新任务；
- 可选：增加 `--plan cup` 分组。

### 7.2 `lx/record/03_record_coffee_full_order.sh`

- 在 `TASK_NAME`、`TASK_PROMPT`、`TASK_EPISODES` 中增加 `C1`、`C2`、`C3`，各 5 集；
- 在 `task_prep`、`task_flow` 中增加放置区域任务的分支；
- 在结尾的按组合统计循环中加入三个新任务；
- 可选：增加 `--plan place` 分组。

### 7.3 推理侧（录完后）

- `run_pi05_coffee_touch.sh`：增加 `CUP_PICK`、`CUP_PLACE` 的 ID 和 prompt；
- full_order 对应推理脚本：增加 `C1`、`C2`、`C3` 的 ID 和 prompt；
- `task_start_poses.tsv`：补充 `C1`、`C2`、`C3` 的真实首帧位姿。

## 8. 采集后检查

```bash
cd /home/jt/dev/lerobot
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python - <<'PY'
import json
from lerobot.datasets.lerobot_dataset import LeRobotDataset

for rid in [
    "lx/b601_pi05_coffee_touch_20261204_115026",
    "lx/b601_pi05_coffee_full_order_20261208_100802",
]:
    ds = LeRobotDataset(rid)
    info = json.load(open(rid + "/meta/info.json"))
    print(rid, "episodes=", info["total_episodes"], "frames=", info["total_frames"], "tasks=", info["total_tasks"])
PY
```

重点确认：

- 每个任务的集数达到目标；
- `meta/info.json` 的 `total_episodes`、`total_frames`、`total_tasks` 正确；
- data parquet 行数与 `total_frames` 一致；
- 所有 episode 引用的视频文件存在；
- 新增 prompt 与脚本、推理配置逐字一致；
- `C1/C2/C3` 的首帧位姿已加入 `task_start_poses.tsv`。

## 9. 备注

- 本次不把 expo 中已有的 C1/C2/C3 数据混入 full_order，因为起点和 prompt 已经不同；
- 补采后饮品仍不均衡：Espresso 71、Lungo 70、Americano 50；如需三者接近，需要额外补 Americano；
- `Latte` 仍为 1 集，如需参与训练，建议至少补到 15 集（+14）。
