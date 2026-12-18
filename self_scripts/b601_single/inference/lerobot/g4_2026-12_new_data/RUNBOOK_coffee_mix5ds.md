# coffee_mix5ds 上机清单（36 任务 / 798 集五源混合 · 8k / 10k / 12k 三档）

> 脚本：`~/dev/lerobot/self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/run_pi05_coffee_mix5ds.sh`
> 位姿表：`task_start_poses_coffee_mix5ds.tsv`（36 条，任务文本在最后一列）
> 数据：`b601_coffee_mix_5ds_20261214` = full_order 70 + **place_cup_clean 58（区域 1/2/3）** + touch 420 + expo250 250 = 798 集 / 504,910 帧 / 36 任务（过采样 `[0,548)` ×2）
> 训练：232 八卡 LoRA r=64/α=128/all-linear、lr 5e-5、12,000 步（12-14 20:01 起，12-15 15:17 完，19h06m，5.73 s/step，末步 loss 0.005 / epoch 1.73）

## 权重（`~/pi05_bf16/` 下，同一份脚本靠 `MODEL_PATH` 切换）

| MODEL_PATH | 步数 | 体积 | sha256 | 状态 |
|---|---|---|---|---|
| `~/pi05_bf16/coffee_mix5ds_12k` | 12k | 8.71 GiB | `2668a4a7dc2232c224d7f42431c64319be6b56a9ac41be6fc091d4b49a17e73a` | 12-15 15:20 起传（最终档） |
| `~/pi05_bf16/coffee_mix5ds_10k` | 10k | 8.71 GiB | `65048b73a7c12ea08d5265f434541d29914c840d903e32c46a20d8eaa328df3c` | 12-15 15:24 起传 |
| `~/pi05_bf16/coffee_mix5ds_8k` | 8k | 8.71 GiB | `9e536f5329277d263ea8338b6de06ffb483ffdf6f4ebca9ab284436971d2146b` | 12-15 12:26 已到 |

`VERIFY_SHA=1` 会自动读权重目录里的 `model.safetensors.sha256`，不用手填 sha。

## 一、三条命令（按顺序用）

```bash
cd ~/dev/lerobot/self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data

# 1) 只看计划：打印任务表、权重、起点位姿，不连机器人
TASK_ID=15 PRIME_DRY=1 ./run_pi05_coffee_mix5ds.sh

# 2) 指定 10k 权重 + 校验 sha + 摆位 dry-run（整套链路一次过）
MODEL_PATH=$HOME/pi05_bf16/coffee_mix5ds_10k TASK_ID=15 PRIME_DRY=1 VERIFY_SHA=1 ./run_pi05_coffee_mix5ds.sh

# 3) 真机单跑一条任务（本例：放杯到区域 2；90 秒自动退出）
MODEL_PATH=$HOME/pi05_bf16/coffee_mix5ds_10k TASK_ID=15 DURATION=90 ./run_pi05_coffee_mix5ds.sh
```

无 tty 环境（ssh 直接跑）必须显式加 `B601_ASSUME_READY=1`，否则脚本只做检查、不启动推理。
不设 `MODEL_PATH` 时脚本默认用 `$HOME/pi05_bf16/coffee_mix5ds_12k`。

## 二、36 个任务对照（TASK_ID = 数据集 task_index）

| 组 | TASK_ID | 起点 ep | 内容（prompt 原文缩略） | 来源 |
|---|---|---|---|---|
| 全流程 Espresso | 0–4 | 3/5/10/18/22 | From the home pose ... Espresso ... (S,豆1)/(M,豆2)/(L,豆3)/(M,豆1)/(S,豆3) ... Start ... return home | full_order |
| 全流程 Lungo | 5–9 | 28/32/39/42/48 | 同上，Lungo × (S,豆1)/(M,豆2)/(L,豆3)/(L,豆2)/(S,豆2) | full_order |
| 全流程 Americano | 10–13 | 54/56/61/65 | 同上，Americano × (S,豆1)/(M,豆2)/(L,豆3)/(M,豆3) | full_order |
| **放杯到区域 1** | **14** | 104 | "Pick up the coffee cup from the silver tray under the coffee machine spout and place it in cup placement area 1" | place_cup 58 |
| **放杯到区域 2** | **15** | 75 | 同上 "… place it in cup placement area 2" | place_cup 58 |
| **放杯到区域 3** | **16** | 118 | 同上 "… place it in cup placement area 3" | place_cup 58 |
| 面板：选饮品 | 17 Espresso / 18 Latte / 19 Lungo / 21 Americano | 529/465/547/384 | "Use the gripper tip to select X on the coffee machine panel." | touch 420 |
| 面板：杯量 | 23 Medium / 24 Small / 26 Large | 302/426/445 | "Use the gripper tip to set the cup volume to X on the coffee machine panel." | touch 420 |
| 面板：豆量 | 20 level 2 / 25 level 3 / 27 level 1 | 315/325/398 | "Use the gripper tip to set the bean amount to level N on the coffee machine panel." | touch 420 |
| 面板：Start | 22 | 332 | "Use the gripper tip to press the Start button on the coffee machine panel." | touch 420 |
| **新抓放：抓杯** | **28** | 504 | "Use the gripper to pick up the coffee cup at the current position." | touch 420 |
| **新抓放：放杯** | **29** | 516 | "Use the gripper to place the coffee cup down at the current position." | touch 420 |
| 满杯放区域 2 | 30 | 773 | "Pick up the filled cup from the silver drip tray ... place it in cup placement area 2. Return to the home pose." | expo250 |
| 空杯上托盘 | 31 | 746 | "Pick up an empty paper cup from the cup dispenser and place it on the silver drip tray ... Return to the home pose." | expo250 |
| 热水 | 32 | 593 | "Use the gripper tip to select Hot Water and press the Start button ... Return to the home pose." | expo250 |
| 满杯放区域 1 | 33 | 684 | 满杯 → area 1 → home | expo250 |
| Americano 现设出液 | 34 | 765 | "Use the gripper tip to select Americano and press the Start button to brew coffee ... Return to the home pose." | expo250 |
| 满杯放区域 3 | 35 | 793 | 满杯 → area 3 → home | expo250 |

任务文本原文见 `task_start_poses_coffee_mix5ds.tsv` 最后一列（`awk -F'\t' '{print $1, $NF}'`）。
起点散布大（面板子技能 30–55°、28 号 68.7°）属正常——这批采集就是随手起手，摆位只求不落到分布外。

## 三、常用开关

| 变量 | 作用 |
|---|---|
| `TASK_ID=N` | 选任务（0–35） |
| `MODEL_PATH=...` | 换权重（8k / 10k / 12k 或别的合并目录） |
| `DURATION=N` | 跑 N 秒自动退出（默认 0 = 直到 Ctrl+C） |
| `PRIME_DRY=1` | 只打印摆位计划（目标关节角 + 来源 episode），不连机器人 |
| `PRIME=0` | 跳过自动摆位，自己手摆 |
| `PRIME_STEPS=150` | 摆位更慢（默认 90 步 ≈ 3 s） |
| `PRIME_MAX_DELTA=120` | 放宽单关节变化上限（默认 90°） |
| `VERIFY_SHA=1` | 校验 `model.safetensors` 的 sha256（读权重目录的 `.sha256` 文件） |
| `B601_ASSUME_READY=1` | 无 tty 时要真跑，必须显式加 |
| `B601_NO_JOINT_CLIP=0` | 恢复 send_action 的关节限位裁剪（默认已放开，仅告警） |

## 四、判据（不看 MAE）

- **14/15/16（放杯 区域 1/2/3）**：杯子从银色托盘抓起、落到对应区域内、中途不掉杯；**这是五源相比四源的对照点**（四源只加过区域 2）
- **28/29（新抓放）**：抓得起、放得稳（当前位姿，原地动作）
- **0–13（全流程）**：面板灯/出液正确、杯量豆量数字变化、Start 被触发、最后回 home
- 日志：`~/dev/lerobot/self_scripts/_logs/inference_b601_pi05_coffee_mix5ds_<时间>.log`

## 五、和别的权重切换

| 权重 | 数据 | 命令 |
|---|---|---|
| `coffee_mix5ds_12k`（默认） | 798 集 / 36 任务 | `./run_pi05_coffee_mix5ds.sh` |
| `coffee_mix5ds_10k` / `_8k` | 同上 | `MODEL_PATH=$HOME/pi05_bf16/coffee_mix5ds_10k ./run_pi05_coffee_mix5ds.sh` |
| `coffee_mix4ds_12k` | 546 集 / 32 任务 | `./run_pi05_coffee_mix4ds.sh`（任务表和本表不同！14=区域2） |
| `expo015000_250ep` | 250 集 / 6 任务 | `../g3_2026-11_coffee_expo/run_pi05_coffee_250ep.sh` |

## 六、排错

| 现象 | 处理 |
|---|---|
| 报"模型路径不存在" | 权重没传完/路径写错：`ls ~/pi05_bf16/coffee_mix5ds_10k` |
| `VERIFY_SHA=1` 报不匹配 | 看 `model.safetensors.sha256` 是否与上表一致；没传完时 `.sha256` 可能是旧的 |
| 摆位报"单关节要动 X° > 90°" | 确认路径无障碍后 `PRIME_MAX_DELTA=120` 再跑，或 `PRIME=0` 手摆 |
| 不确定这次跑的是哪份权重 | 看日志里 `Loading policy from '/home/jt/pi05_bf16/...'` 那一行，**别信文件名** |
| 脚本无反应/只打印不跑 | stdin 不是 tty 且没设 `B601_ASSUME_READY=1`（安全守卫） |
| TASK_ID 对错风险 | 本表 14/15/16 = 区域 1/2/3（与 mix4ds 的 14=区域2 不同）；以 tsv 最后一列文本为准 |
