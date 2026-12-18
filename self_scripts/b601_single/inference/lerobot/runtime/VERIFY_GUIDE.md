# 咖啡子任务 v2 真机验证手册

> 目的：换新对话后，照着本手册即可完成「启动常驻 agent（模型）→ 验证各子任务 → 整单端到端」。
> 相关文档：`SUBTASK_V2_HANDOFF.md`（架构与改动记录）、`PHASE_FSM_DESIGN.md`（阶段状态机设计）。

---

## 0. 关键路径与约定

| 项 | 值 |
|---|---|
| runtime 目录 | `/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime` |
| Python | `/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python` |
| 模型 | `~/pi05_bf16/coffee_mix5ds_12k` |
| agent socket | `$HOME/dev/lerobot/self_scripts/_logs/coffee_agent.sock`（可用 `B601_AGENT_SOCKET` 覆盖） |
| 结果 JSON | `$HOME/dev/lerobot/self_scripts/_logs/subtask_v2_last.json` |
| agent 日志 | `_logs/coffee_agent_<时间戳>.log`（手动启动）或 `journalctl --user -u coffee-agent`（systemd） |

**退出码契约（稳定）：**

| 码 | 含义 |
|---|---|
| 0 | 成功（动作 + 检测门都通过） |
| 2 | 阶段检测失败（动作做了，但 gate 判定未通过） |
| 3 | 超时 |
| 4 | 参数 / 环境错误（含 agent 连不上、模型不存在） |
| 130 | 人为中止（Ctrl+C / SIGTERM） |

---

## 1. 前置检查

```bash
cd /home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime

# 1) 模型权重存在（9.3GB）
ls -la ~/pi05_bf16/coffee_mix5ds_12k/model.safetensors

# 2) 机械臂 CAN 口 UP
ip link show can0        # 期望看到 <...,UP,LOWER_UP>

# 3) 三路相机就绪（hand / front / top 设备节点存在）
ls /dev/video*           # 按实际设备核对
```

---

## 2. 启动常驻 agent（模型驻留其中）

模型不是单独启动的，而是由常驻 agent 加载并常驻显存。任选一种方式：

**方式 A（推荐，自动）：** 直接跑子任务，脚本会探测 agent 并询问是否拉起。

```bash
bash run_subtask_v2.sh place_cup --dry-run   # dry-run 不探测
bash run_subtask_v2.sh place_cup             # 非 dry-run：没起 agent 会问「是否后台启动？[y/N]」，回答 y
```

**方式 B（手动前台）：**

```bash
bash run_coffee_agent.sh
# 可选：启动即预加载全部权重（约 8.2GB，先看 nvidia-smi）
PRELOAD=all bash run_coffee_agent.sh
```

**方式 C（systemd 用户级服务）：**

```bash
systemctl --user start coffee-agent
systemctl --user status coffee-agent          # 看状态
journalctl --user -u coffee-agent -f         # 看日志
```

**验证 agent 是否在线（可选，connect 探测）：**

```bash
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python -c "
import socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(1.0)
try:
    s.connect('$HOME/dev/lerobot/self_scripts/_logs/coffee_agent.sock')
    print('agent 在线')
except OSError as e:
    print('agent 不在线：', e)
finally:
    s.close()
"
```

---

## 3. dry-run 冒烟（不动机器人，不连 agent）

dry-run 只验证「命令 / 参数 / 子任务展开」，**跳过 phase_gate 检测**。

```bash
# 列出全部子任务（阶段粒度 + touch 细粒度）
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python order_fsm.py --list-subtasks

# 阶段粒度 dry-run
bash run_subtask_v2.sh place_cup --dry-run
bash run_subtask_v2.sh select_drink --drink lungo --dry-run
bash run_subtask_v2.sh set_volume --volume large --dry-run

# touch 细粒度 dry-run
bash run_subtask_v2.sh bean2 --dry-run
bash run_subtask_v2.sh vol_m --dry-run

# 整单 dry-run
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python order_fsm.py \
  --order '{"drink":"americano","volume":"large","bean":3,"area":2}' --dry-run
```

---

## 4. 单子任务真机验证（核心，逐个跑）

建议顺序：先跑 1 个 sequential 门（如 `select_drink`）确认 `phase_gate` 判定链路通了，再逐个跑完全部 7 阶段。

| # | 子任务 | gate | 命令示例 | 参数说明 |
|---|---|---|---|---|
| 1 | place_cup | cup_on_tray | `bash run_subtask_v2.sh place_cup` | 无参数 |
| 2 | select_drink | drink_selected | `bash run_subtask_v2.sh select_drink --drink espresso` | `--drink` 选饮品 |
| 3 | set_volume | volume_set | `bash run_subtask_v2.sh set_volume --volume medium` | `--volume` 选杯量 |
| 4 | set_bean | bean_set | `bash run_subtask_v2.sh set_bean --bean 2` | `--bean` 1/2/3 |
| 5 | press_start | start_pressed | `bash run_subtask_v2.sh press_start --drink espresso` | `--drink` 选饮品 |
| 6 | wait_brew | brew_done | `bash run_subtask_v2.sh wait_brew --drink espresso` | `--drink` 决定等待时长；`--brew-wait` 可覆盖 |
| 7 | place_area | area_placed | `bash run_subtask_v2.sh place_area --area 1` | `--area` 1/2/3 |

touch 细粒度等价命令（同一执行器）：

```bash
bash run_subtask_v2.sh espresso          # = select_drink --drink espresso
bash run_subtask_v2.sh vol_m             # = set_volume --volume medium
bash run_subtask_v2.sh bean2             # = set_bean --bean 2
bash run_subtask_v2.sh start --drink latte   # = press_start --drink latte
bash run_subtask_v2.sh pick_cup          # 纯动作，无检测门
bash run_subtask_v2.sh place_down        # 纯动作，无检测门
```

**每次跑完看两处：**

1. stdout 里的 gate 判定：`[fsm] drink_selected: PASS yes=4/5`（PASS=通过，FAIL=未通过）。
2. 结果 JSON：`cat $HOME/dev/lerobot/self_scripts/_logs/subtask_v2_last.json`，看 `result` 和 `stages[].gate`。

---

## 5. 整单端到端

所有单子任务验证通过后，再跑整单：

```bash
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python order_fsm.py \
  --order '{"drink":"americano","volume":"large","bean":3,"area":2}'

# 热水订单（忽略 volume/bean）
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python order_fsm.py \
  --order '{"drink":"hot_water","area":1}'

# 从文件读订单
/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python order_fsm.py --order-file /tmp/order.json
```

---

## 6. 结果与日志位置

| 内容 | 位置 |
|---|---|
| 子任务结果 JSON | `$HOME/dev/lerobot/self_scripts/_logs/subtask_v2_last.json` |
| agent 日志（手动起） | `$HOME/dev/lerobot/self_scripts/_logs/coffee_agent_<时间戳>.log` |
| agent 日志（systemd） | `journalctl --user -u coffee-agent -f` |
| agent nohup 日志（脚本自动拉起） | `_logs/coffee_agent_nohup.log` |

---

## 7. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| 退出 4，`连不上 agent` / `Connection refused` | agent 没起；手动 `bash run_coffee_agent.sh`，或让脚本自动拉起 |
| 退出 4，`模型不存在` | 模型路径错；用 `--ckpt PATH` 或 `B601_ORDER_MODEL` 覆盖 |
| 退出 2，gate 一直 FAIL（动作看着对） | **最大风险点**：7 个检测门从未真机验证，查 `phase_gate.py` ROI 配置 / vlm threshold / pixel 阈值 |
| 退出 3 超时 | 动作时长不够；6 个动作阶段已内置固定时长（见 `SUBTASK_TIMEOUTS`），`--timeout` 只兜底 |
| 退出 130 | 人为 Ctrl+C / SIGTERM，属正常中止 |

---

## 8. 重要提醒

- **检测门是真机验证的最大未知数**：`cup_on_tray / drink_selected / volume_set / bean_set / start_pressed / brew_done / area_placed` 从未真机跑过。第一个真机测试务必盯 gate 的 `yes/n` 输出，而不是只看机械臂动作。
- **时长已内置**：`place_cup 25s / select_drink 20s / set_volume 30s / set_bean 30s / press_start 20s / place_area 18s`；`--timeout` 现仅作兜底。
- **遗留未定**：`place_area` 的续跑 `place_extra_run_s=10s` 尚未一起调（只改了动作时长 18s）；per-subtask `policy/ckpt` 仍未做（当前全局单一）。
