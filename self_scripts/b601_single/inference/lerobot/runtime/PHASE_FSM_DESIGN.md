# 咖啡机多阶段检测与订单状态机 — 设计与实现文档（v1.0）

> 状态：**已实现并离线验证通过**（含阶段检测 ROI 标定与放杯 ROI 数据集验证）。本文件同时记录设计约定与当前实际实现结果，供交付/验收核对。
> 面向：整机交付给客户前，把「放杯 → 选饮品 → 选水量 → 选豆量 → 启动 → 萃取 → 放置到区域」串成一条带视觉检测门的自动流程。

## 1. 目标

1. 新增多个**阶段完成检测门**（不只现有「空杯是否在托盘」一个）。
2. 根据外部订单参数（饮品类型、水量、豆量、目标区域）自动展开成一组 task prompt，逐个执行并逐个做 ROI 完成检测。
3. 用统一**状态机**做阶段迁移与整体判定（成功 / 失败 / 重试 / 中止归零）。
4. 外部订单入口统一：HTTP/JSON 接口 + 现有语音程序 + 菜单点击，都汇入同一个状态机。

## 2. 实现状态总览

| 组件 | 文件 | 状态 |
|---|---|---|
| 多阶段检测引擎（vlm/threshold/template 三种模式 + PHASES 注册表 + ROI 覆盖） | `phase_gate.py` + `phase_gate_roi.json` | ✅ 已实现 |
| 常驻 agent 新增 `phase_gate` op（复用相机/模型） | `coffee_agent.py` | ✅ 已实现 |
| 常驻 agent 新增 `place_gate` op + `run.watch` 并发放杯检测 | `coffee_agent.py` | ✅ 已实现 |
| 订单状态机（展开订单 → 逐段 run → 逐段检测 → 迁移/重试/中止） | `order_fsm.py` | ✅ 已实现 |
| HTTP/JSON 统一收单接口 | `order_api.py` | ✅ 已实现 |
| 阶段 ROI 标定（drink/volume/bean/start/area） | `deploy/cal/` | ✅ 大部分已标定（见 §5.2） |
| 放杯 ROI 数据集验证（60 集 top 视角） | `test_area_roi.py` | ✅ 已跑（见 §5.3） |

## 3. 总体架构

```
            ┌─────────────── 订单输入层（统一投单）───────────────┐
            │  HTTP/JSON 接口   语音程序    菜单点击               │
            │      └──────────────┬──────────────┘              │
            └─────────────────────┼─────────────────────────────┘
                                  ▼  规范化成 Order
                     ┌─────────────────────────┐
                     │  order_fsm.py（状态机）  │  展开 Order → 阶段序列
                     └────────────┬────────────┘
          ┌─────────────┬─────────┴──────────┬─────────────┐
          ▼             ▼                    ▼             ▼
    prime（摆位）  run（策略/prompt）   phase_gate（ROI检测）  归零/重试/中止
          │             │ (PLACE_AREA 带 watch)      │
          │             └───── 并发 place_gate watcher ┘
          └─────────────┬─────────────────────┘
                        ▼
          coffee_agent.py（常驻机器人+相机+权重，新增 phase_gate / place_gate op）
```

- **策略执行**复用现有 `coffee_agent.py`（常驻机械臂/三路相机/ACT·pi0.5 权重）。
- **阶段检测**把 `cup_gate.py` 泛化成 `phase_gate.py`，同一 SmolVLM2 模型懒加载复用；阈值类阶段（drink/volume/bean/start）走纯像素判定，不走 VLM。
- **状态机**是唯一编排者：它只做「展开订单 → 逐段派发 → 收检测结果 → 迁移/重试/中止」。
- **放杯阶段特殊**：`run` 时由 agent 内起一个 watcher 线程，并发轮询「夹爪松爪 + top 相机杯子在目标区」，命中即终止放置子任务并归零（见 §7）。

## 4. 订单契约 Order

规范化订单（JSON），所有入口最终都变成这个结构（`order_fsm.py` 的 `Order` dataclass）：

```json
{
  "order_id": "20261214-001",
  "drink": "espresso",          // espresso | lungo | americano | latte | hot_water
  "volume": "small",            // small | medium | large（hot_water 忽略）
  "bean":   1,                  // 1 | 2 | 3（hot_water 忽略）
  "area":   1,                  // 1 | 2 | 3
  "retry":  2,                  // 每个阶段失败重试上限（默认 2）
  "timeout_s": 40,              // 每个子任务执行上限
  "brew_wait_s": 0,             // >0 覆盖默认出液时长；=0 按 BREW_DURATIONS 定时
  "brew_timeout_s": 120,        // 出液总超时
  "place_wait_s": 5,            // 放杯检测：先等 5s 再开始轮询
  "place_poll_s": 1,            // 放杯检测：每 1s 检测一次
  "place_timeout_s": 30,        // 放杯检测：总超时
  "place_extra_run_s": 10       // 检测到杯子后，再让模型继续执行 10s 再终止
}
```

- `drink=hot_water` 时跳过豆量/杯量（走 hot_water 路径，见 §8）。
- 字段统一由 `Order.from_dict()` 校验，非法值在动机器人前直接拒绝。

## 5. 阶段检测门 PhaseCheck

### 5.1 检测模型与原则（沿用 cup_gate 已验证结论）

- **模型**：独立 `SmolVLM2-500M-Video-Instruct`（bf16，单帧约 0.3s / RTX 3060）。**不**用 pi0.5 内置 VLM。
- **VLM 类阶段**只裁固定 ROI，不送整幅画面；ROI 3× 双三次放大后提问。
- **阈值类阶段**（drink/volume/bean/start）用「固定 ROI 灰度阈值 + metric(mean/max)」判定，比 VLM 更稳、更快，已在离线样本上 100% 通过（含反例）。
- **多帧多数投票**：默认 5 帧，`min_yes = N//2+1`，消除单帧边界不稳定。

### 5.2 检测模式与当前标定结果

> 全部 ROI/阈值落在 `phase_gate_roi.json`，坐标顺序 `[x0, y0, x1, y1]`，基于 640×480。`phase_gate.py --list-phases` 可查看合并后的最终配置。

| phase | camera | mode | 当前标定 |
|---|---|---|---|
| `cup_on_tray` | front | vlm | ✅ `roi=[310,355,575,480]`（已离线验证） |
| `drink_selected` | top | threshold | ✅ 见下表 |
| `volume_set` | top | threshold | ✅ 递增点阵 |
| `bean_set` | top | threshold | ✅ 递增点阵 |
| `start_pressed` | top | threshold | ⚠️ dark_thr=7 待真机确认 |
| `brew_done` | — | **固定时长等待** | ✅ 不走视觉，按饮品定时 |
| `area_placed` | top | **pixel** | ✅ 像素分布统计（见 §5.3），真机待确认 |

**drink_selected（top，threshold）**：选中饮品 `indicator` 亮 + `start_button` 亮（`start_button=[530,106,550,122] thr=20`）。

| drink | indicator ROI | thr |
|---|---|---|
| espresso | `[380,78,400,90]` | 25 |
| lungo | `[415,78,431,92]` | 25 |
| americano | `[444,81,459,94]` | 25 |
| latte | `[468,79,486,98]` | 41 |
| hot_water | `[546,95,559,105]` | 32 |

**volume_set（top，threshold，递增点阵）**：`bottom` 恒亮，`mid`/`top` 随档位递增（small=0 0 1 / medium=0 1 1 / large=1 1 1，从上到下）。

| dot | ROI | thr | metric |
|---|---|---|---|
| bottom | `[458,104,462,108]` | 60 | max |
| mid | `[462,103,464,105]` | 60 | max |
| top | `[463,101,465,103]` | 50 | max |

**bean_set（top，threshold，递增点阵）**：`down` 恒亮，`mid`/`up` 递增（1=down / 2=down+mid / 3=down+mid+up）。

| dot | ROI | thr |
|---|---|---|
| down | `[484,108,487,110]` | 50 |
| mid | `[486,105,488,107]` | 55 |
| up | `[489,102,490,104]` | 60 |

**start_pressed（top，threshold）**：选中饮品 `indicator` 仍亮 + `start_button` 亮 + 其它饮品熄灭（比待机更暗）。暗参考固定看 **latte 是否变暗到 `< 7`**（`dark_ref=["latte"]`, `dark_thr=7`）；仅当订单饮品本身是 latte 时退回看其余全部非选中饮品。

**brew_done（固定时长）**：`start_pressed` 触发即认为进入出液，按 `BREW_DURATIONS` 定时等待完成：

| drink | espresso | lungo | americano | latte | hot_water |
|---|---|---|---|---|---|
| 出液时长(s) | 20 | 21 | 22 | 23 | 24 |

**area_placed（top，pixel 背景差分）**：预先保存一张「空 ROI」灰度参考图 `bg`，每次检测做 `absdiff(当前, bg)`，统计灰度变化 `>diff_thr` 的像素占比 `diff_ratio`，`diff_ratio >= ratio_min` 即判「有杯」。确定性、无 VLM/GPU、O(HW) CPU 即可。按 `params.area` 选 ROI + 参考图：

| area | ROI | 背景参考图 | 判定 |
|---|---|---|---|
| 1 | `[90,40,220,170]` | `deploy/cal/area_bg/area1_empty.png` | `diff_thr=25, ratio_min=0.05` |
| 2 | `[60,200,200,330]` | `deploy/cal/area_bg/area2_empty.png` | `diff_thr=25, ratio_min=0.05` |
| 3 | `[100,320,250,430]` | `deploy/cal/area_bg/area3_empty.png` | `diff_thr=25, ratio_min=0.05` |

> 背景图由「空首帧灰度中值」生成，真机标定时需在机械臂完全退出 ROI 后重新采集一张（采集命令见 `deploy/cal/CALIBRATION.md` 第一节）。

### 5.3 放杯 ROI 数据集离线验证（2026-12-16）

数据集 `b601_place_cup_20261211_193145`（60 集，top 480×640，fps 30），每 3s 抽一帧跑 `area_placed` VLM 判定；脚本 `test_area_roi.py`。

| area | episode | 过程至少亮一次 | 末帧判到杯子 |
|---|---|---|---|
| 1 | 20–39 | 19/20 (95%) | 3/20 (15%) |
| 2 | 0–19 | 16/20 (80%) | 0/20 (0%) |
| 3 | 40–59 | 20/20 (100%) | 10/20 (50%) |

- **VLM 判定的局限**：「过程至少亮一次」area1 95% / area2 80% / area3 100%；但「末帧」（机械臂归零、只剩一个杯子）VLM 判得很差（area1 15% / area2 0% / area3 50%），是 SmolVLM2-500M 对单独小杯子的识别不稳定，不是 ROI 框错。
- **改用背景差分（最终方案）**：保存空 ROI 参考图，`absdiff(当前, 参考)` 统计变化像素占比即可干净区分，且能吸收背景本身的不均匀纹理。用「末帧」重测（area1 排除 ep21，背景 = 空首帧灰度中值）：

| area | 空桌(首帧) 变化占比 | 有杯(末帧) 变化占比 | 判定 `diff_thr=25` | 末帧召回 |
|---|---|---|---|---|
| 1 | 0.000 | 0.087~0.141 | `ratio>0.05` | **19/19 (100%)** |
| 2 | 0.000~0.027* | 0.082~0.138 | `ratio>0.05` | **20/20 (100%)** |
| 3 | 0.000 | 0.133~0.314 | `ratio>0.05` | **20/20 (100%)** |

> \* area2 空桌干净帧变化占比 0.000~0.027；ep1 首帧因带机械臂达 0.117（异常样本），故背景务必在机械臂完全退出 ROI 时采集。`ratio_min` 取 0.05（用户初值 0.10 会漏掉 area1/area2 的小杯，已下调）。

- **对比**：VLM/嵌入相似度/Hough 圆/纯 std 阈值四种方案都到天花板（area2 末帧 ≤80%、area1 ≤37%），只有背景差分把三个区域末帧都做到 100%，且 area2 余量（0.027 vs 0.082）比亮像素占比（0.158 vs 0.167）更稳。

完整序列见 `deploy/cal/area_roi_report.json`，标注图见 `deploy/cal/area_roi_verify/` 与 `deploy/cal/final_miss_*`（绿框=判到/红框=没判到）。

## 6. 状态机

### 6.1 状态

```
IDLE → RECEIVE_ORDER → PLACE_CUP → SELECT_DRINK → SET_VOLUME → SET_BEAN
     → PRESS_START → WAIT_BREW → PLACE_AREA → DONE
        （任意阶段 FAIL → ABORT；配置了重试则回到本阶段）
```

| 状态 | 动作 | 完成检测门 |
|---|---|---|
| `IDLE` | 待机 | — |
| `RECEIVE_ORDER` | 校验/展开 Order | — |
| `PLACE_CUP` | A1 空杯放托盘 | `cup_on_tray` |
| `SELECT_DRINK` | touch 选饮品 | `drink_selected` |
| `SET_VOLUME` | touch 选杯量（hot_water 跳过） | `volume_set` |
| `SET_BEAN` | touch 选豆量（hot_water 跳过） | `bean_set` |
| `PRESS_START` | touch 按 Start | `start_pressed` |
| `WAIT_BREW` | 定时等待出液（BREW_DURATIONS） | 固定时长 |
| `PLACE_AREA` | C1/C2/C3 满杯放区域 | `area_placed`（并发 place_gate） |
| `DONE` | 整单成功 | — |
| `ABORT` | 归零，报失败原因 | — |

### 6.2 迁移规则

- 每个阶段检测 **PASS** → 下一阶段；**FAIL** → 本阶段重试（`retry` 次）→ 仍 FAIL → `ABORT`。
- 任意子任务 `error/timeout/中止` → 归零 → 记 `stage=...`, `result=fail`。
- `WAIT_BREW` 阶段不驱动策略，按 `BREW_DURATIONS` 定时等待（`brew_wait_s>0` 时覆盖默认时长）。

### 6.3 错误处理与安全

- 全程复用 `subtask_supervisor.py` 的退出码语义：`0 成功 / 2 判失败 / 3 超时 / 4 环境错误 / 130 中止`。
- 归零沿用现有「固定零位（A1 起点）」机制，逐段不漂移。
- 保留物理急停与键盘 `0/1`、`Ctrl+C`；状态机只在上层编排，不做机械臂底层控制。

## 7. 放杯阶段的并发检测（place_gate）

`PLACE_AREA` 与其它阶段不同：**放置子任务运行的同时并发检测，命中后继续执行 extra_run_s 再终止并归零**，而不是等子任务跑完再判定。

- `order_fsm._exec_concurrent` 在 `run` 请求里带 `watch`：`{"type":"place_gate","area":N,"extra_run_s":10,"wait_s":5,"poll_s":1,"frames":5,"interval":0.2}`。
- `coffee_agent._execute_run` 在 `strategy.run` 前 spawn 一个 watcher 线程 `_place_watch_worker`，`finally` 里 `watch_stop.set()` + `join(2.0)`。
- watcher 逻辑：先等 `wait_s`，之后每 `poll_s` 调 `_check_place`；命中后 `time.sleep(extra_run_s)`，再 `sess.reason="place_done"` + `sess.stop_event.set()` 终止子任务。
- `_check_place(area, frames, interval)`：只看 top 相机 `area_placed` **pixel 背景差分**判定杯子在目标区（`absdiff(当前, 空 ROI 参考图)` 变化像素占比超 `ratio_min`，多数投票），**不再依赖夹爪角度**。
- agent 协议新增退出码 `"place_done": 0`、触发源 `"place_done": "place_gate"`；`run` 的 `done` 里带 `result="place_done"` 即放杯成功。

## 8. 任务展开表（Order → prompt → phase）

prompt 与训练数据集 `meta/tasks.parquet` **逐字一致**、≤48 token（`order_fsm.py` 内常量）。

| Order 字段 | 值 | task prompt（与训练逐字一致） | 检测 phase |
|---|---|---|---|
| （固定第一步） | — | `Pick up an empty paper cup from the cup dispenser and place it on the silver drip tray under the coffee machine spout. Return to the home pose.` | `cup_on_tray` |
| drink | espresso | `Use the gripper tip to select Espresso on the coffee machine panel.` | `drink_selected` |
| drink | lungo | `Use the gripper tip to select Lungo on the coffee machine panel.` | `drink_selected` |
| drink | americano | `Use the gripper tip to select Americano on the coffee machine panel.` | `drink_selected` |
| drink | latte | `Use the gripper tip to select Latte on the coffee machine panel.` | `drink_selected` |
| drink | hot_water | `Use the gripper tip to select Hot Water on the coffee machine panel.` | `drink_selected` |
| volume | small | `Use the gripper tip to set the cup volume to Small on the coffee machine panel.` | `volume_set` |
| volume | medium | `Use the gripper tip to set the cup volume to Medium on the coffee machine panel.` | `volume_set` |
| volume | large | `Use the gripper tip to set the cup volume to Large on the coffee machine panel.` | `volume_set` |
| bean | 1 | `Use the gripper tip to set the bean amount to level 1 on the coffee machine panel.` | `bean_set` |
| bean | 2 | `Use the gripper tip to set the bean amount to level 2 on the coffee machine panel.` | `bean_set` |
| bean | 3 | `Use the gripper tip to set the bean amount to level 3 on the coffee machine panel.` | `bean_set` |
| （固定） | — | `Use the gripper tip to press the Start button on the coffee machine panel.` | `start_pressed` |
| area | 1 | `Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 1. Return to the home pose.` | `area_placed` |
| area | 2 | `Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 2. Return to the home pose.` | `area_placed` |
| area | 3 | `Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 3. Return to the home pose.` | `area_placed` |

> `hot_water` 订单的 `build_subtasks` 只走 `PLACE_CUP → SELECT_DRINK(hot_water) → PRESS_START → WAIT_BREW → PLACE_AREA`（跳过 volume/bean）。
> `SELECT_DRINK/SET_VOLUME/SET_BEAN/PRESS_START` 用 touch 子技能；`PLACE_CUP` 用 expo A1；`PLACE_AREA` 用 expo C1/C2/C3。

## 9. 与现有组件的关系

### 9.1 coffee_agent 新增 op

- `phase_gate` op：`{"op":"phase_gate","phase":"drink_selected","frames":5,"interval":0.2,"params":{...}}`，是原 `cup_gate` 的超集；原 `cup_gate` op 保留兼容。
- `place_gate` op + `run.watch`：放杯并发检测（见 §7）。
- 复用常驻 front/hand/top 相机与 SmolVLM2 模型懒加载；检测期间 `busy=true`，与 `run` 互斥（`place_gate` watcher 在 run 内部并发，属例外）。

### 9.2 统一投单层

- `order_api.py`：HTTP 服务（默认端口 8770）。
  - `POST /order` → 202 `{"order_id","status":"queued"}`
  - `GET /order/<id>` → 订单状态与结果
  - `GET /orders` → 最近订单列表
  - `GET /health` → `{"ok":true,"busy":...,"queue":...}`
- 单 worker 串行执行（机械臂只能串行）；语音/菜单/上位机都往这里 POST，避免各自拼脚本。

### 9.3 保持不变的契约

- 退出码 `0/2/3/4/130`、`subtask_last.json`、按键 `0/1`、`Ctrl+C`、归零、`coffee_task_table.sh` 单点任务表。
- 旧 `run_subtask.sh` / `run_coffee.sh` 不动，状态机是新增的更高一层编排。

## 10. 待现场确认清单（真机前必须完成）

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| 1 | `cup_on_tray` ROI | ✅ 已离线验证 | 复用 `cup_gate.py --self-test` 回归 |
| 2 | `drink_selected` ROI/阈值 | ✅ 已标定 | 离线样本 100% 通过（含反例） |
| 3 | `volume_set` 递增点阵 | ✅ 已标定 | 离线样本 100% 通过 |
| 4 | `bean_set` 递增点阵 | ✅ 已标定 | 离线样本 100% 通过 |
| 5 | `start_pressed` `dark_thr=7` | ⚠️ 待真机确认 | latte 暗参考阈值需真机复核 |
| 6 | `brew_done` | ✅ 已定 | 固定时长等待，不走视觉 |
| 7 | `area_placed` 三区 ROI/背景图 | ⚠️ 已离线 100% 验证，待真机确认 | 背景差分；真机需重新采集空 ROI 背景图（见 §5.2/§5.3） |
| 8 | `place_extra_run_s`（命中后继续执行时长 10s） | ✅ 已定 | 默认 10s，真机可调 |

## 11. 实施进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 本设计确认 | ✅ 定稿 |
| P1 | `phase_gate.py` + `coffee_agent.py` 增 `phase_gate` op | ✅ 完成 |
| P2 | `order_fsm.py` 状态机 + 任务展开表 | ✅ 完成 |
| P3 | `order_api.py` HTTP 接口 + 语音/菜单统一投单 | ✅ 完成 |
| P4 | 现场标定 ROI/prompt + 每阶段真机回归 | ⏳ 进行中（drink/volume/bean 已标定，start/area 待真机） |
| P5 | 客户交付文档 + 验收用例 | ⏳ 待做 |

## 12. 风险与约束

- **ROI/背景依赖现场布局**：drink/volume/bean 阈值 ROI 已按离线样本标定，但换机/换位需重标；`start_pressed` 的 `dark_thr` 真机仍需确认；`area_placed` 三区 ROI/背景图已离线 100% 验证，但真机需重新采集空 ROI 背景图（机械臂退出 ROI 后采）。
- **`area_placed` 已改用背景差分**：不再依赖 VLM（VLM 对单独小杯子不稳定），改为「空 ROI 参考图 + absdiff 变化像素占比」判定，确定性、O(HW) CPU 级、0 延迟；命中后继续 `extra_run_s` 再终止。
- **检测延迟**：阈值类阶段近零延迟；VLM 类单帧 ~0.3s，5 帧投票 ~1.5s/阶段。
- **面板状态可见性**：drink/volume/bean/start 现走 top 相机像素阈值，需确认 top 相机能稳定拍到面板；若拍不到需回退 front 或外部信号。
- **提示词约束**：≤48 token、与训练逐字一致；新增动作必须先补采数据再进状态机。
