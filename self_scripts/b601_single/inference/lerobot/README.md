# b601 单臂推理入口（lerobot-rollout）

本目录按**代码代际**组织：四代入口并列放在 `g1~g4`，跨代共用只有两层。

| 路径 | 作用 |
|---|---|
| `_common.sh` | 公共库：设备档案、CAN/相机/校准检查、日志、`b601_run_rollout` 参数拼装 |
| `runtime/` | 常驻运行时（第 3 代引入、第 4 代复用）：任务表、子任务监督器、常驻 agent、空杯视觉判定、笛卡尔护栏、进程内摆位入口 |

## 四代对照

| | 目录 | 时间 | 任务 | 权重指纹 | 状态 |
|---|---|---|---|---|---|
| 第 1 代 | `g1_2026-10_single_skill/` | 2026-10 | 1 条：端纸杯→托盘→按按钮 | `180_new_datasets_act_model/100k` 等 | 归档 |
| 第 2 代 | `g2_2026-11_panel_act/` | 2026-11 上半月 | 2 组：cup_and_button、place_area 1/2/3 | `act_*_1110_*` | 归档（cup_button 偶用） |
| 第 3 代 | `g3_2026-11_coffee_expo/` | 2026-11 下半月 | 6 条：A1/B1/B2/C1/C2/C3 | `expo008000`、`expo015000_250ep` | 250ep 仍在用 |
| 第 4 代 | `g4_2026-12_new_data/` | 2026-12 | 11 / 14 / 25 条（三套新数据） | `coffee12k`、`expo003000_touch`、full_order | 主线 |

## 现在该用哪个

- **整杯六任务、250 集权重**：`g3_2026-11_coffee_expo/run_pi05_coffee_250ep.sh`，调度与常驻 agent 在 `runtime/`
- **新数据跑真机**：`g4_2026-12_new_data/` 三个入口，先看该目录 README
- **回放数据集**：`replay_menu.sh`（复用 `b601_single/03_replay.sh`）
- **g1 / g2 只作历史参考**：任务文本和权重都已不在主线里，误跑会得到"看起来坏了"的结果

## 通用前置

CAN（can0）在线、相机设备档案匹配、`lerobot_b601` 环境可用；各代脚本自己会做 CAN/相机/校准自检。
大多数入口支持"只看计划、不动机器人"：`PRIME_DRY=1`、`--dry-run` 或无参数直接运行。

## 迁移说明（2026-12-11）

- `new_auto_coffee/` → `runtime/`：systemd 单元的 3 处绝对路径已改，装过 `coffee-agent` 服务的需重新 `cp` + `systemctl --user daemon-reload`
- 删除：`run_act_area1~3.sh`（5 行纯转发）、9 个 `*.bak-*`、`infer.log`
- 迁出：`cam_align_3cam.py` → `../tools/`
