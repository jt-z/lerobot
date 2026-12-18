# 数据集盘点与清理记录（2026-12-11）

本文档记录当前 B601 数据集的分布、完整性校验结果、已执行的清理，以及后续仍可处理的对象。所有数字均来自 `meta/info.json`、`meta/episodes/*.parquet`、`data/**/*.parquet` 与 `videos/**/*.mp4` 的实际扫描。

## 1. 存储位置

| 位置 | 内容 | 说明 |
|---|---|---|
| `/home/jt/dev/lerobot` 根目录 | `b601_1`、`b601_2`、`b601_mixed`、`b601_americano_20261117_212428` | 早期单臂咖啡数据 |
| `/home/jt/dev/lerobot/lx` | `b601_pi05_coffee_full_order_*`、`b601_pi05_coffee_touch_*` | pi0.5 训练/推理用数据 |
| `/home/jt/b601_data` | expo 系列数据集 | 脚本默认引用此路径 |
| `/data/b601_data` | 与 `/home/jt/b601_data` 完全镜像 | 手动挂载的 NTFS 数据盘，无自动同步任务 |

镜像校验：两个目录的文件清单、文件大小、抽样 md5 一致（`meta`、data parquet、视频、PNG 均一致）。

## 2. 有效数据集

统一格式：`seeed_b601_rs_follower` 单臂，LeRobot v3.0，30fps，7 维关节 action/state，3 路 480×640 相机（front/hand/top）。

### 2.1 仓库内

| 数据集 | 集数 | 帧数 | 时长 | 任务数 | 大小 |
|---|---:|---:|---:|---:|---:|
| `b601_mixed` | 220 | 227,784 | 126.5 min | 4 | 4.2G |
| `b601_1` | 110 | 143,480 | 79.7 min | 1 | 2.7G |
| `b601_2` | 110 | 84,304 | 46.8 min | 3 | 1.6G |
| `b601_americano_20261117_212428` | 2 | 3,228 | 1.8 min | 1 | 66M |
| `lx/b601_pi05_coffee_full_order_20261208_100802` | 70 | 141,242 | 78.5 min | 14 | 2.5G |
| `lx/b601_pi05_coffee_touch_20261204_115026` | 208 | 58,874 | 32.7 min | 11 | 1.1G |

### 2.2 `/home/jt/b601_data`（`/data/b601_data` 同）

| 数据集 | 集数 | 帧数 | 时长 | 任务数 | 大小 |
|---|---:|---:|---:|---:|---:|
| `b601_pi05_coffee_expo_20261118_181510` | 257 | 219,616 | 122.0 min | 6 | 4.3G |
| `b601_pi05_coffee_expo_20261118_181510_old` | 181 | 159,424 | 88.6 min | 5 | 3.1G |
| `b601_20261117_193059` | 1 | 2,132 | 1.2 min | 1 | 46M |
| `b601_pi05_coffee_expo_20261202_154207` | 0（保留观察） | 0 | - | 0 | 96M |

按规范数据（不含 `_old` 与重复项）统计：约 **758 集 / 652,876 帧 / 6.05 小时**。

## 3. 任务分布

| 数据集 | 任务分布 |
|---|---|
| `b601_1` | 取杯→放托盘→按左侧第一个亮灯按钮→回零位：110 集 |
| `b601_2` | 放置区 1：40；放置区 2：40；放置区 3：30 |
| `b601_mixed` | `b601_1` 的 110 集 + `b601_2` 的 110 集（内容一致，仅 episode_index 偏移） |
| `...full_order` | 14 种组合 × 5 集：Espresso 5 种、Lungo 5 种、Americano 4 种；豆量 level1/2/3 组合数 4/5/5 |
| `...touch` | Espresso 61、Lungo 60、Americano 40、Start 10、容量 Small/Medium/Large 各 6、豆量 level1/2/3 各 6、**Latte 1** |
| `...expo_181510` | 放空杯 80、Americano 41、热水 40、放置区 1/2/3 分别 40/40/16 |
| `...expo_181510_old` | 放空杯 61、热水 30、Americano 30、放置区 1/2 各 30 |
| `b601_20261117_193059` | `b601_1` 同类按钮任务 1 集 |

分布问题：

- `...touch` 严重不均衡，Latte 仅 1 集，容量/豆量任务各 6 集；
- `...full_order` 中 Americano 只有 4 种组合，其余两种饮品各 5 种；
- `...expo_181510` 放置区 3 只有 16 集；
- 单集时长跨度大：`touch` 3.6–33.5s，`full_order` 43.7–97.1s，`b601_1` 28.2–68.0s。

## 4. 完整性校验

校验方法：

1. `meta/episodes/*.parquet` 的 `length` 总和与 `info.json` 的 `total_frames` 对比；
2. `data/**/*.parquet` 中按 `episode_index` 统计行数，逐集与 `length` 对比；
3. 根据 `videos/<camera>/chunk-xxx/file-xxx.mp4` 的引用检查视频文件是否存在；
4. 重复数据集按文件级 md5 对比。

结果：第 2 节列出的有效数据集全部通过，**data 行数 = total_frames，所有 episode 引用的视频均存在**。

重复关系确认：

- `b601_mixed` = `b601_1` + `b601_2`：length、task、`stats/action/mean`、`stats/observation.state/mean` 完全一致；
- `lx/_snap_20261209_1930` = `...full_order`：73 个文件逐个 md5 全部相同（该副本已于本次清理删除）。

## 5. 已执行的删除（2026-12-11）

### 第一批：仓库内无效目录（约 9MB）

| 路径 | 原因 |
|---|---|
| `b601_americano_20261118_134808`、`155920`、`161718`、`162029`、`163858` | 只有 `meta/info.json`，0 集 |
| `lx/_backup_fix_20261209_190345` | meta 声称 60 集/121,946 帧，实际仅 5 集 8,358 行、0 视频 |
| `_backup_b601_20261105_130447_state` | 仅 7 个 data parquet，无 meta，无法加载 |

### 第二批：重复项与未完成采集（约 47G）

| 路径 | 大小 | 原因 |
|---|---:|---|
| `lx/_snap_20261209_1930` | 2.5G | full_order 的逐字节副本，无引用 |
| 两份镜像下 `..._20261202_155453` | 9.7G / 9.8G | 0 集，只有 10 分钟 PNG 临时帧，无 action/state |
| 两份镜像下 `..._20261204_094156` | 13G / 13G | 0 集，只有 10 分钟 PNG 临时帧，无 action/state |
| 两份镜像下 `..._20261204_092352`、`092538`、`105819`、`105912`、`110005` | 各 12K / 4K | 纯空目录，只有 `info.json` |

磁盘变化：`/` 可用 102G → 127G（+25G），`/data` 可用 302G → 324G（+22G）。

## 6. 保留的异常项

`b601_pi05_coffee_expo_20261202_154207`（两份各 96M）保留观察：

- `total_episodes=0`，meta 未收尾；
- 但包含 15,814 行 action/state（episode 0）和 3 个已编码 tmp mp4（front 46M、hand 34M、top 18M）；
- 理论上可手工移动到 `videos/` 并补写 `meta/episodes` 恢复成 1 集，但属于未按任务结束的 10 分钟连续录制，训练价值低。

## 7. 仍可清理的候选

| 路径 | 大小 | 条件 |
|---|---:|---|
| `b601_pi05_coffee_expo_20261118_181510_old`（两份） | 3.1G ×2 | 已被 257 集新版取代，无脚本引用；与新版不是严格子集 |
| `b601_1` + `b601_2` | 4.3G | 与 `b601_mixed` 内容重复；删前需把 `lx/replay_task1_ep44.sh` 默认 `DATASET_ROOT` 改为 `b601_mixed`，并同步文档引用 |
| `/data/b601_data` 整份 | 30G | 与 `/home/jt/b601_data` 镜像；脚本只引用后者，确认不需要第二份备份后可删 |
| `..._154207`（两份） | 96M ×2 | 确认不需要手工恢复那 1 集后可删 |

## 8. 采集侧改进建议

1. **异常退出清理**：进程退出时若 `total_episodes==0`，删除整个数据集目录，避免留下只有 `info.json` 的空壳。
2. **PNG 临时帧回收**：在 `SIGINT/SIGTERM` 处理里对 `images/<camera>/episode-*` 做清理；当前只有 `save_episode()` 成功后才会 `shutil.rmtree`。
3. **meta 原子收尾**：异步保存队列在退出前必须排空并原子写入 `meta/episodes`、`meta/tasks`，避免出现“data/mp4 有了但 0 集”的中间态。
4. **相机帧数一致性检查**：编码前校验三路相机帧数，hand 相机曾出现 12,091 vs front/top 15,008 的丢帧，直接编码会产生错位视频。
5. **单集超时/自动停止**：对连续录制设置上限，避免 10 分钟不按停止键产生超长“废集”。
6. **录制结束校验**：保存后立即读取 `total_episodes`/`total_frames` 并打印，发现 0 集直接告警。

## 9. 快速复查命令

```bash
# 列出所有 LeRobot 数据集
find /home/jt/dev/lerobot /home/jt/b601_data -name info.json -path "*/meta/*" 2>/dev/null

# 统计单个数据集的集数/帧数/任务数
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python -c "
import json
p='/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510/meta/info.json'
d=json.load(open(p))
print(d['total_episodes'], d['total_frames'], d['total_tasks'])
"
```

## 10. 12 月采集数据与重复关系（2026-12-11 补充）

### 10.1 现存数据

| 数据集 | 采集/更新时间 | 集数 | 大小 |
|---|---|---:|---:|
| `lx/b601_pi05_coffee_touch_20261204_115026` | 12-04 创建，12-07 20:50 最后写入 | 208 | 1.1G |
| `lx/b601_pi05_coffee_full_order_20261208_100802` | 12-08 创建，12-09 19:28 最后写入 | 70 | 2.5G |
| `b601_pi05_coffee_expo_20261202_154207`（两份镜像） | 12-02 15:42 | 0 | 96M ×2 |

`b601_1`、`b601_2`、`b601_mixed`、`b601_americano_20261117`、`expo_181510` 及其 `_old` 均为 11 月数据。

### 10.2 12 月产生、本次已删除

| 路径 | 时间 | 原因 |
|---|---|---|
| `..._20261202_155453` | 12-02 | 0 集，PNG 临时帧 |
| `..._20261204_094156` | 12-04 | 0 集，PNG 临时帧 |
| `..._20261204_092352/092538/105819/105912/110005` | 12-04 | 空目录 |
| `lx/_snap_20261209_1930` | 12-09 | full_order 的逐字节副本 |
| `lx/_backup_fix_20261209_190345` | 12-09 | 仅 5 集 data、0 视频 |
| `lx/b601_pi05_coffee_touch_20261204_115026_old` | 12-07 | 80/82 集与 touch_new 完全重复（action/state 与视频 md5 均相同），仅 2 集 Americano 旧示教唯一 |

### 10.3 重复关系

| 对比 | 结论 |
|---|---|
| `touch_old` vs `touch_new` | **80/82 集完全重复**：长度、任务、action/state 均值一致，episode_index 0–81 原样保留；仅旧集 ep77、ep81（Americano）在新集中找不到对应 |
| `full_order` 内部 | 0 组重复（每种组合 5 集是不同示教） |
| `touch_new` 内部 | 0 组重复 |
| `expo_181510` 内部 | 0 组重复 |
| `full_order` vs `touch_new` | 0 集精确重复（前者是完整订单，后者是局部点按） |

结论：12 月数据中的唯一重复是 `touch_old`，其中 80 集已包含在 `touch_new`，删除只失去 2 集 Americano 旧示教。该目录已于 2026-12-11 删除。

## 11. touch 与 full_order 补采计划（2026-12-11 制定）

目标数据集：`lx/b601_pi05_coffee_touch_20261204_115026`（当前 208 集）。

### 11.1 touch 补采清单

目标数据集：`lx/b601_pi05_coffee_touch_20261204_115026`（当前 208 集）。

| 任务 | 当前 | 目标 | 需补 |
|---|---:|---:|---:|
| 按 Start | 10 | 15 | +5 |
| 豆量 level1 | 6 | 15 | +9 |
| 豆量 level2 | 6 | 15 | +9 |
| 豆量 level3 | 6 | 15 | +9 |
| 容量 Large | 6 | 15 | +9 |
| 容量 Medium | 6 | 15 | +9 |
| 容量 Small | 6 | 15 | +9 |
| 选 Espresso | 61 | 71 | +10 |
| 选 Lungo | 60 | 70 | +10 |
| 选 Americano | 40 | 50 | +10 |
| 抓杯子（子技能） | 0 | 1 | +1 |
| 放杯子（子技能） | 0 | 1 | +1 |
| **合计** | **208** | **299** | **+91** |

原计划的 C1/C2/C3 不再放入 touch，改为放入 full_order（见 11.3）。

### 11.2 touch 新增抓杯/放杯子技能

拆成两个独立子技能，各采 1 集，不作为重点：

| 任务 ID | prompt | 起始状态 | 结束状态 |
|---|---|---|---|
| CUP_PICK | `Pick up an empty paper cup from the cup dispenser.` | 夹爪为空，位于取杯器前 | 夹爪夹住杯子 |
| CUP_PLACE | `Place the cup on the silver drip tray under the coffee machine spout.` | 夹爪已夹住杯子，位于托盘上方 | 杯子放到托盘上 |

说明：

- 两条 prompt 都很短，远低于 48 token 上限；
- 如果新布局中取杯器或托盘位置变化，按实际试录调整位置词，但训练与推理必须逐字一致；
- 只采 1 集，主要用于让策略见过“抓杯”和“放杯”两个动作片段，不追求覆盖。

### 11.3 full_order 新增 C1/C2/C3

目标数据集：`lx/b601_pi05_coffee_full_order_20261208_100802`（当前 70 集、14 任务）。新增三个放置任务，每个 5 集，共 +15 集，任务数 14 → 17。

不再逐字沿用 expo 原文（`Pick up the filled cup from the silver drip tray ...`），因为当前布局、起点和动作空间已经变化；改用与新演示一致的描述：

```text
C1: From the home pose, pick up the cup and place it in cup placement area 1. Return to the home pose.
C2: From the home pose, pick up the cup and place it in cup placement area 2. Return to the home pose.
C3: From the home pose, pick up the cup and place it in cup placement area 3. Return to the home pose.
```

说明：

- 三条只有区域编号不同，均约 25 token，低于 48 token 上限；
- 文字只描述任务语义，颜色和布局变化由图像体现；关键是文案与新演示一致，且录制、训练、推理三处逐字一致；
- 如果实际录制不是从零位出发，去掉 `From the home pose, ` 前缀；
- 如果结束不回零位，去掉 `Return to the home pose.`；
- expo 中已有的 C1/C2/C3 数据不能与本批数据按 prompt 合并。

### 11.4 补采后分布

**touch（299 集）**

| 任务 | 集数 | 占比 |
|---|---:|---:|
| 选 Espresso | 71 | 23.7% |
| 选 Lungo | 70 | 23.4% |
| 选 Americano | 50 | 16.7% |
| 按 Start | 15 | 5.0% |
| 豆量 level1/2/3 | 各 15 | 各 5.0% |
| 容量 Small/Medium/Large | 各 15 | 各 5.0% |
| 抓杯子 | 1 | 0.3% |
| 放杯子 | 1 | 0.3% |
| 选 Latte | 1 | 0.3% |
| **合计** | **299** | 100% |

**full_order（85 集、17 任务）**

| 任务组 | 集数 |
|---|---:|
| 原有 14 种组合 | 70（每种 5 集） |
| C1/C2/C3 | 各 5 集，共 15 |
| **合计** | **85** |

### 11.5 数据量预估

- touch 原有补采 +89 集：约 18.2 分钟（32,766 帧）；
- touch 新增抓杯/放杯 +2 集：约 0.4 分钟（按 10–15s/集估算）；
- full_order 新增 C1/C2/C3 +15 集：按每集 25–30s 估算，约 6.3–7.5 分钟（11,250–13,500 帧）；
- 合计新增约 **106 集 / 25–26 分钟**；
- 补采后 touch 约 **299 集 / 51.2 分钟**；full_order 约 **85 集 / 85 分钟**（原 78.5 分钟 + 约 6.5 分钟）。

### 11.6 待修改项（脚本等确认后再改）

| 文件 | 改动 |
|---|---|
| `lx/record/02_record_coffee_touch_partial.sh` | 增加 `CUP_PICK/CUP_PLACE` 两个任务定义与流程，各 1 集 |
| full_order 录制脚本（待确认路径） | 增加 `C1/C2/C3` 任务定义，各 5 集 |
| `self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/run_pi05_coffee_touch.sh` | 增加抓杯/放杯子任务 ID 与 prompt |
| full_order 推理脚本（待确认路径） | 增加 C1/C2/C3 的任务 ID 与 prompt |
| `self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/task_start_poses.tsv` | 录制完成后补充新增任务真实首帧位姿 |

### 11.7 未纳入本次计划

- `Latte` 当前仅 1 集；若也要做到 15 集，需再补 14 集，touch 总量变为 313 集。
- 饮品三类补采后仍不均衡（Espresso 71、Lungo 70、Americano 50）；如需三者接近，需要额外补 Americano。

### 11.8 采集命令

现有脚本已经支持 `--resume`、`--task/--tasks`、`--episodes`，已有任务可以直接续录；新增的 `CUP_PICK/CUP_PLACE` 和 `C1/C2/C3` 需要先改脚本。

先 dry-run 核对计划（不连接硬件）：

```bash
cd /home/jt/dev/lerobot

# touch：饮品 +10
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks D_ESP,D_LON,D_AME --episodes 10 --dry-run

# touch：豆量 +9
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks G_1,G_2,G_3 --episodes 9 --dry-run

# touch：容量 +9
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --tasks V_S,V_M,V_L --episodes 9 --dry-run

# touch：Start +5
bash lx/record/02_record_coffee_touch_partial.sh \
  --resume b601_pi05_coffee_touch_20261204_115026 \
  --task START --episodes 5 --dry-run
```

实际采集（每条命令会逐任务启动 `lerobot-record`，并续写同一数据集）：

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

新增任务在脚本更新后使用：

```bash
# touch：抓杯/放杯各 1 集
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

注意：

- `DATA_ROOT` 默认是仓库下的 `lx/`，当前两个数据集都在 `lx/` 下，所以 `--resume` 只传数据集名即可；
- `--episodes` 会应用到本次选中的所有任务，因此只把需要补同样数量的任务放在同一条命令里；
- 每条命令都会要求按 ENTER 准备，然后按 `n` 开始、`→` 保存、`r` 重录、`q` 退出；
- 采集前需要主从臂、三路相机、CAN 和校准文件就绪，脚本会自行检查。

