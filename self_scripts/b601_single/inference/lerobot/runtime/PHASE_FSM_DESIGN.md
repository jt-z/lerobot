# 咖啡机多阶段检测与订单状态机 — 设计文档（v0.1 草案）

> 状态：设计稿，供确认；本文件不含代码改动。确认后再进入实现。
> 面向：整机交付给客户前，把「放杯 → 选饮品 → 选水量 → 选豆量 → 启动 → 萃取 → 放置到区域」串成一条带视觉检测门的自动流程。

## 1. 目标

1. 新增多个**阶段完成检测门**（不只现有「空杯是否在托盘」一个）。
2. 根据外部订单参数（饮品类型、水量、豆量、目标区域）自动展开成一组 task prompt，逐个执行并逐个做 ROI 完成检测。
3. 用统一**状态机**做阶段迁移与整体判定（成功 / 失败 / 重试 / 中止归零）。
4. 外部订单入口统一：HTTP/JSON 接口 + 现有语音程序 + 菜单点击，都汇入同一个状态机。

## 2. 现状与缺口

| 能力 | 现状 | 位置 |
|---|---|---|
| 6 任务 expo 任务表 | ✅ | `runtime/coffee_task_table.sh` |
| 新数据 32 任务推理入口 | ✅（仅推理，无编排） | `g4_2026-12_new_data/run_pi05_coffee_mix4ds.sh` |
| 单点检测：空杯是否在托盘 | ✅（SmolVLM2-500M + 固定 ROI + 多帧投票） | `runtime/cup_gate.py` |
| 常驻推理后端（已内置 cup_gate op） | ✅ | `runtime/coffee_agent.py` |
| 单子任务超时/按键/归零 | ✅ | `runtime/subtask_supervisor.py` |
| 线性调度 A1→B→C | ⚠️ 只支持热水/美式，无检测门 | `runtime/run_coffee.sh` |
| 语音触发 | ⚠️ 只读退出码 | `/home/jt/dev/m260c-voice-assistant/demo/coffee_voice_trigger.py` |
| **多阶段检测 / 状态机 / 统一订单入口** | ❌ 缺失 | 本次新增 |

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
                     └─────────────┬─────────────────────┘
                                   ▼
                     coffee_agent.py（常驻机器人+相机+权重，新增 phase_gate op）
```

- **策略执行**复用现有 `coffee_agent.py`（常驻机械臂/三路相机/ACT·pi0.5 权重）。
- **阶段检测**把 `cup_gate.py` 泛化成 `phase_gate.py`，同一 SmolVLM2 模型懒加载复用。
- **状态机**是唯一编排者：它只做「展开订单 → 逐段派发 → 收检测结果 → 迁移/重试/中止」。

## 4. 订单契约 Order

规范化订单（JSON），所有入口最终都变成这个结构：

```json
{
  "order_id": "20261214-001",
  "drink": "espresso",          // espresso | lungo | americano | latte | hot_water
  "volume": "small",            // small | medium | large
  "bean":   1,                  // 1 | 2 | 3
  "area":   1,                  // 1 | 2 | 3
  "retry":  2,                  // 每个阶段失败重试上限（默认 2）
  "timeout_s": 40               // 每个子任务执行上限
}
```

- `drink=hot_water` 时跳过豆量/杯量（对应 expo B1 热水路径，但当前新数据以 touch 子技能为主，见第 7 节取舍）。
- 字段统一由状态机校验，非法值在动机器人前直接拒绝。

## 5. 阶段检测门 PhaseCheck

### 5.1 检测模型与原则（沿用 cup_gate 已验证结论）

- **模型**：独立 `SmolVLM2-500M-Video-Instruct`（bf16，单帧约 0.3s / RTX 3060）。**不**用 pi0.5 内置 VLM（无独立问答训练，不可用于判定）。
- **只裁固定 ROI**，不送整幅画面（整幅画面误报率极高）。
- **末 N 帧多数投票**（默认 5 帧，`min_yes = N//2+1`），消除单帧边界不稳定。
- **末位验证**：只在子任务结束、机械臂回到验证位之后判定，**不在动作执行过程中连续判定**，避免夹爪停在目标上方造成误报。

### 5.2 阶段注册表（PhaseCheck 四元组）

每个阶段 = `(camera, roi, prompt, frames/min_yes)`。ROI 坐标先留占位，**现场标定**（见第 9 节）。

| phase | 判定问题（prompt 草案） | 参考 camera | ROI 状态 |
|---|---|---|---|
| `cup_on_tray` | Is there a cup resting on the drip tray? | front | ✅ 已有 `(310,355,575,480)` |
| `drink_selected` | Is {drink} selected / lit on the panel? | front/top | ⏳ 待标定 |
| `volume_set` | Is the cup volume set to {volume}? | front/top | ⏳ 待标定 |
| `bean_set` | Is the bean amount set to level {bean}? | front/top | ⏳ 待标定 |
| `start_pressed` | Has dispensing started (Start pressed / liquid flowing)? | front/top | ⏳ 待标定 |
| `brew_done` | Has dispensing finished (liquid stopped / cup filled)? | front | ⏳ 待标定 |
| `area_placed` | Is the cup placed in area {area}? | front | ⏳ 待标定（3 区） |

实现：`phase_gate.py` 内置 `PHASES` 表；`coffee_agent.py` 的 `cup_gate` op 升级为 `phase_gate` op（带 `phase` 与可选参数覆盖），继续复用常驻相机。`cup_gate.py` 保留为 `phase=cup_on_tray` 的兼容入口，不动既有调用方。

### 5.3 检测时序

每个阶段的执行/检测循环：

```
prime(摆位) → run(policy, prompt) → 子任务结束归零 → phase_gate(phase) → PASS/FAIL
```

检测只发生在「子任务已结束、臂已归零」之后。`phase_gate` 与 `run` 互斥（复用 agent 单飞 + busy 约束，检测时机械臂必须静止）。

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
| `SET_VOLUME` | touch 选杯量 | `volume_set` |
| `SET_BEAN` | touch 选豆量 | `bean_set` |
| `PRESS_START` | touch 按 Start | `start_pressed` |
| `WAIT_BREW` | 等待萃取完成（外部信号或 ROI） | `brew_done` |
| `PLACE_AREA` | C1/C2/C3 满杯放区域 | `area_placed` |
| `DONE` | 整单成功 | — |
| `ABORT` | 归零，报失败原因 | — |

### 6.2 迁移规则

- 每个阶段检测 **PASS** → 下一阶段；**FAIL** → 本阶段重试（`retry` 次）→ 仍 FAIL → `ABORT`。
- 任意子任务 `error/timeout/中止` → 归零 → 记 `stage=...`, `result=fail`。
- `WAIT_BREW` 阶段不驱动策略，只轮询外部「萃取完成」信号或定时做 `brew_done` ROI 检测，超时未完成 → `ABORT`。

### 6.3 错误处理与安全

- 全程复用 `subtask_supervisor.py` 的退出码语义：`0 成功 / 2 判失败 / 3 超时 / 4 环境错误 / 130 中止`。
- 归零沿用现有「固定零位（A1 起点）」机制，逐段不漂移。
- 保留物理急停与键盘 `0/1`、`Ctrl+C`；状态机只在上层编排，不做机械臂底层控制。

## 7. 任务展开表（Order → prompt → phase）

prompt 必须与训练数据集 `meta/tasks.parquet` **逐字一致**、≤48 token。下面 prompt 直接取自 g4 脚本原文。

| Order 字段 | 值 | task prompt（与训练逐字一致） | 检测 phase |
|---|---|---|---|
| （固定第一步） | — | `Pick up an empty paper cup from the cup dispenser and place it on the silver drip tray under the coffee machine spout. Return to the home pose.` | `cup_on_tray` |
| drink | espresso | `Use the gripper tip to select Espresso on the coffee machine panel.` | `drink_selected` |
| drink | lungo | `Use the gripper tip to select Lungo on the coffee machine panel.` | `drink_selected` |
| drink | americano | `Use the gripper tip to select Americano on the coffee machine panel.` | `drink_selected` |
| drink | latte | `Use the gripper tip to select Latte on the coffee machine panel.` | `drink_selected` |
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

> 说明：`SELECT_DRINK/SET_VOLUME/SET_BEAN/PRESS_START` 用 g4 的 **touch 子技能**（11 条面板技能，与 `coffee_mix4ds_12k` 权重训练集一致）；`PLACE_CUP` 用 expo A1；`PLACE_AREA` 用 expo C1/C2/C3。
> 若客户要求「整单一条 prompt 走完」（full_order 14 组合），状态机可切换成「`PLACE_CUP` + 单条 full_order prompt + `WAIT_BREW` + `PLACE_AREA`」，但那样中间每个面板动作没有独立检测门。默认采用**分步 touch + 逐步检测**方案，保证每阶段可判。

## 8. 与现有组件的关系

### 8.1 coffee_agent 新增 `phase_gate` op

- 现有 `cup_gate` op 保留，`phase_gate` 是其超集（`{"op":"phase_gate","phase":"drink_selected","frames":5,"interval":0.2}`）。
- 复用常驻 front/hand/top 相机与 SmolVLM2 模型懒加载；`phase_gate` 执行期间 `busy=true`，与 `run` 互斥。

### 8.2 统一投单层

- 新增 `order_api.py`：HTTP/JSON `POST /order`，校验并 `enqueue` 到状态机；返回 `order_id`，另提供 `GET /order/{id}` 查状态。
- 语音程序 `coffee_voice_trigger.py` 改为「把识别到的饮品/区域组装成 Order 投给 API」；菜单点击同理。三种入口最终都走同一状态机，避免各自拼 `run_subtask.sh`。

### 8.3 保持不变的契约

- 退出码 `0/2/3/4/130`、`subtask_last.json`、按键 `0/1`、`Ctrl+C`、归零、`coffee_task_table.sh` 单点任务表。
- 旧 `run_subtask.sh` / `run_coffee.sh` 不动，状态机是新增的更高一层编排，不破坏现有脚本。

## 9. 待标定清单（现场，实现前/真机前必须完成）

### 9.1 每阶段检测标定项

| # | phase | 需要现场确认 | 标定方法 |
|---|---|---|---|
| 1 | `cup_on_tray` | 已有 ROI 是否仍有效 | 复用 `cup_gate.py --self-test` 回归 |
| 2 | `drink_selected` | 用哪路相机、面板选区 ROI、prompt | 抓「选对/选错」两组帧，离线跑 SmolVLM 多数投票定阈值 |
| 3 | `volume_set` | 同上（杯量档位显示 ROI） | 同上 |
| 4 | `bean_set` | 同上（豆量档位显示 ROI） | 同上 |
| 5 | `start_pressed` | 出液/指示灯 ROI 或是否依赖外部信号 | 同上；或改由咖啡机外部 IO/串口信号代替视觉 |
| 6 | `brew_done` | 出液停止/液位 ROI 或外部信号 | 同上；推荐外部信号（更稳） |
| 7 | `area_placed` | 三区在 front 相机里的 ROI 或「哪区」分类 | 抓三区正/误帧，离线定 ROI/分类 prompt |

### 9.2 标定流程建议

1. 用 `cup_gate.py --images` 或复用数据集末帧，离线对每个 phase 抽「正样本 / 负样本」各 ≥30 帧。
2. 逐个调 ROI + prompt，记录 `yes 票数 / 误报`，达到「正样本多数 yes、负样本 0 误报」再定。
3. 把最终 ROI/prompt/阈值写回 `phase_gate.py` 的 `PHASES` 表。
4. 真机验证：每个阶段单独跑一次子任务，人工核对检测门输出与画面一致。

## 10. 实施计划（分阶段，确认设计后执行）

| 阶段 | 内容 | 产出 |
|---|---|---|
| P0 | 本设计确认 | 本文档定稿 |
| P1 | `phase_gate.py`（泛化 cup_gate）+ `coffee_agent.py` 增 `phase_gate` op | 多阶段检测能力，cup_gate 兼容 |
| P2 | `order_fsm.py` 状态机 + 任务展开表 | 单线程/常驻编排，收 Order 跑完整流程 |
| P3 | `order_api.py` HTTP 接口 + 语音/菜单统一投单 | 外部入口统一 |
| P4 | 现场标定 ROI/prompt + 每阶段真机回归 | 标定表填实、检测门验证 |
| P5 | 客户交付文档 + 验收用例 | 交付 |

## 11. 风险与约束

- **ROI 依赖现场布局**：面板/放置区坐标未知，必须在真机标定，代码只能给框架和默认占位。
- **检测延迟**：SmolVLM2 单帧 ~0.3s，5 帧投票 ~1.5s/阶段；7 阶段合计检测时间可控，但需纳入整单节拍估算。
- **面板状态可见性**：需确认 front 或 top 相机能稳定拍到面板与出液口；若拍不到，`start_pressed/brew_done` 优先改走咖啡机外部信号。
- **提示词约束**：≤48 token、与训练逐字一致；新增任何动作都必须先补采数据再进状态机，不能凭空造 prompt。
- **整单 vs 分步**：默认分步 touch + 逐步检测（可逐段判）；如客户更看重整体成功率而非逐段可观测，可切换 full_order 单条 prompt 方案（见第 7 节说明）。
