# 子任务 v2 交接文档（2026-12-17）

> 用途：跨会话交接。记录本次已完成的工作、当前架构、以及**下一步要做的事**（逐子任务设置时长）。
> 相关设计文档：`PHASE_FSM_DESIGN.md`（阶段状态机 v1.0，仍有效，本文件只补充 v2 子任务入口层的增量）。

---

## 1. 背景：新子任务划分（替代旧 A1/B1/B2/C1/C2/C3）

旧命名（A1/B1/B2/C1/C2/C3）是旧 expo 数据的命名，已废弃但保留回退。新划分：

```
放置杯子 → 选择饮品 → 选水量 → 咖啡浓度 → 按 Start → 萃取等待 → 放杯子
```

底层复用：
- **touch 11 子技能**：`espresso latte lungo americano vol_s vol_m vol_l bean1 bean2 bean3 start`（+ 抓/放杯 `pick_cup` `place_down`）
- **full_order 14 组合**：`es_s1 es_m2 es_l3 ...`（短名编码 饮品+杯量+豆量）
- prompt 与训练集 `meta/tasks.parquet` **逐字一致**（touch 数据集 `lx/b601_pi05_coffee_touch_20261204_115026`、full 数据集 `lx/b601_pi05_coffee_full_order_20261208_100802`）

---

## 2. 本次已完成的工作

### 2.1 `order_fsm.py`（重构 + 新功能）

- **`Subtask` 抽象**：`name / prompt / gate / gate_params / gate_mode / wait_s`。`gate_mode` 三值：
  - `wait`：不动机器人，定时等待（WAIT_BREW）
  - `sequential`：先跑完动作，再 `phase_gate` 检测（默认，多数面板阶段）
  - `concurrent`：边跑边 `watch` 检测，命中后继续 `extra_run_s` 再停（PLACE_AREA）
- **三种执行原语** `_exec_wait` / `_exec_sequential` / `_exec_concurrent` + `_do_subtask` 分发器。重试循环**在 `_exec_*` 内部**（`for attempt in range(retry+1)`），上层 `run()` 只做「继续下一段 / ABORT」二选一，不做重试决策。
- **`--subtask` 单子任务 CLI 模式**：阶段名与 touch 短名统一走同一个参数化执行器。
- **抓/放杯 prompt 已查证**：`pick_cup` = "Use the gripper to pick up the coffee cup at the current position."、`place_down` = "Use the gripper to place the coffee cup down at the current position."（两者 `gate=None`，纯动作不检测）。
- **修复项**（本次）：`aborted` 结果不再重试（立即中止）；`run()` 补 `TimeoutError`/`RuntimeError` 捕获；路径 `expandvars+expanduser`；`--policy` 默认 `None`（尊重 `B601_ORDER_POLICY`）；每次 run 前清空 `stage_results` 并重置状态；校验收紧（`timeout_s` 有限正数、`retry` 0..10、`place_*` 非负、`bean`/`area` 严格整数）；`gate.get("ok") is True` 严格判定；日志走 stderr；补 `SIGTERM` handler（视同 Ctrl+C 走归零→130）。

### 2.2 `run_subtask_v2.sh`（新建）

- 子任务名（阶段名或 touch 短名）+ 参数解析 → 转发 `order_fsm.py --subtask`。
- 选项：`--drink --volume --bean --area --ckpt --policy --timeout --retry --brew-wait --status-file --dry-run --json`。
- 退出码契约（与旧脚本一致）：`0 成功 · 2 检测失败 · 3 超时 · 4 参数/环境错误 · 130 中止`。
- 模型默认 `~/pi05_bf16/coffee_mix5ds_12k`。

### 2.3 `coffee_agent.py`（rename_map 修复）

- 原代码 `_execute_run` 对**所有 pi05 权重**硬编码 `PI05_RENAME_MAP`（`front→base_0_rgb` 等），只对旧 expo/250ep 正确，对 mix 权重（期望 `front/hand/top`）会搞坏相机键。
- 新增 `_infer_rename_map(ckpt)`：读 `ckpt/config.json` 的 `input_features` 相机键——期望 `front/hand/top` 返回 `{}`，期望 `base_0_rgb/...` 返回 `PI05_RENAME_MAP`，读不到配置保守回退 expo 映射。
- `_execute_run` pi05 分支改调用 `self._infer_rename_map(ckpt)`。

### 2.4 模型切换

`coffee_mix4ds_12k` / `coffee_mix12k` → **`coffee_mix5ds_12k`**（最新 5ds 数据，798 集 / 504,910 帧 / 36 任务）。已更新：`order_fsm.py` 默认 ckpt、`run_subtask_v2.sh`、`run_order_api.sh`。参考脚本 `g4_2026-12_new_data/run_pi05_coffee_mix5ds.sh`（`rename_map={}`，相机 `hand/front/top` 直进策略）。

---

## 3. 当前 7 阶段 / 检测门 / 时长对照

| 子任务 | gate | 模式 | 当前时长 |
|---|---|---|---|
| place_cup | `cup_on_tray` | sequential | **全局 40s** |
| select_drink | `drink_selected` | sequential | **全局 40s** |
| set_volume | `volume_set` | sequential | **全局 40s** |
| set_bean | `bean_set` | sequential | **全局 40s** |
| press_start | `start_pressed` | sequential | **全局 40s** |
| wait_brew | `brew_done` | wait | 20–24s（按饮品 `BREW_DURATIONS`） |
| place_area | `area_placed` | concurrent | 40s + 命中后续跑 10s |

**关键点**：5 个 sequential 阶段的动作时长**当前是全局统一 `timeout_s=40s`**（来自 `--timeout 40` / 订单 `timeout_s`），`Subtask` 上没有 per-subtask 时长字段。检测门 `phase_gate` 自身的等待超时是另一个值 `120s`（`_phase_gate` 内等事件），`frames=5`、`interval=0.2`。

---

## 4. 下一步任务：逐子任务设置时长（本交接的待办）

用户已确认要对这 5 个 sequential 门设置**单独时长**：

```
place_cup / select_drink / set_volume / set_bean / press_start
```

### 4.1 当前实现位置（改动点）

- `Order.timeout_s = 40.0`（全局），`Subtask` dataclass **无** timeout 字段。
- `_exec_sequential` / `_exec_concurrent` 都调 `self._run_subtask(st.prompt, order.timeout_s, ...)`。
- `_run_subtask(prompt, timeout, watch=None)` 的 `timeout` 就是动作执行时长（agent 跑满后报 `timeout`，等价「正常跑完」）。

### 4.2 建议改法（Option A，推荐）

1. `Subtask` 加字段 `timeout_s: float | None = None`。
2. `build_subtasks` / `build_single_subtask` 里按子任务名设置各自时长。
3. `_exec_sequential` / `_exec_concurrent` 里改为 `timeout = st.timeout_s if st.timeout_s is not None else order.timeout_s`，传给 `_run_subtask`。
4. （可选）`run_subtask_v2.sh` 暴露 per-subtask `--timeout` 或内置映射表。

> 也可以做一个 `SUBTASK_DURATIONS` 字典（类似 `BREW_DURATIONS`）集中管理各门时长，不改 `Subtask` 结构。

### 4.3 ⚠️ 开始前需先向用户确认

**用户还没有给出 5 个门各自的具体秒数**（目前都还是 40s）。切入新会话后，第一件事是问清楚各门的目标时长，再动手改。建议同时确认：
- `wait_brew` 的 `BREW_DURATIONS` 和 `place_area` 的 `place_extra_run_s=10s` 是否也要一起调。
- 是否需要 per-subtask 的 `policy/ckpt`（当前全局单一，review 里「技能级模型配置」建议仍未做）。

---

## 5. 已测 vs 未测（重要，别误判状态）

**已验证（离线/模拟）：**
- `py_compile`（order_fsm / coffee_agent）通过。
- dry-run：阶段粒度 + touch 细粒度 + 整单展开 + `--json` 纯 JSON 输出。
- 模拟 RPC：`aborted`（只跑 1 次不重试）、`timeout`、校验拦截（`timeout=NaN`、`place_poll=-1`、`retry=999`、`bean=1.9`）。
- `_infer_rename_map`：4 个权重 + 不存在路径回退，结果正确。

**未验证（真机）：**
- **7 个检测门从未真机跑过**（`cup_on_tray`/`drink_selected`/`volume_set`/`bean_set`/`start_pressed`/`brew_done`/`area_placed`）。dry-run 会跳过 `phase_gate`，模拟只替换 `_run_subtask` 返回。
- `phase_gate.py` 完整源码本次未拿到，ROI 配置与 vlm/threshold/pixel 三种检测器行为未静态确认。
- 整单端到端（真机械臂 + 真相机 + 常驻 agent）未跑。

---

## 6. 关键文件清单

| 文件 | 作用 |
|---|---|
| `runtime/order_fsm.py` | 状态机 + Subtask 抽象 + 三种原语 + `--subtask` 模式 |
| `runtime/run_subtask_v2.sh` | 子任务 v2 入口（薄封装，转发 order_fsm） |
| `runtime/run_subtask.sh` | 旧入口（A1/B1/B2/C1/C2/C3），保留回退，未动 |
| `runtime/coffee_task_table.sh` | 旧任务表，保留未动 |
| `runtime/coffee_agent.py` | 常驻 agent（本次改 `_infer_rename_map`） |
| `runtime/phase_gate.py` + `phase_gate_roi.json` | 检测引擎（ROI 唯一数据源） |
| `runtime/order_api.py` | HTTP/JSON 统一收单接口 |
| `g4_2026-12_new_data/run_pi05_coffee_mix5ds.sh` | 新模型 12k 权重参考脚本（`rename_map={}`） |
| `runtime/PHASE_FSM_DESIGN.md` | 阶段状态机设计文档（v1.0，主文档） |

---

## 7. 环境与命令速查

- Python 环境：`/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python`。
- 模型：`~/pi05_bf16/coffee_mix5ds_12k`（新）；旧 expo `~/pi05_bf16/expo012000_250ep` 需 rename_map。
- dry-run 验证：`bash runtime/run_subtask_v2.sh place_cup --dry-run`
- 列全部子任务：`python order_fsm.py --list-subtasks`
- 整单 dry-run：`python order_fsm.py --order '{"drink":"espresso","volume":"small","bean":1,"area":2}' --dry-run`
- 常驻 agent：`bash run_coffee_agent.sh`（先起服务，`B601_AGENT_SOCKET` 默认 `_logs/coffee_agent.sock`）。
