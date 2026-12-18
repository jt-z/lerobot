# coffee_mix4ds 上机清单（32 任务 / 546 集四源混合 12k）

> 权重：`~/pi05_bf16/coffee_mix4ds_12k`（8.71 GiB，sha256 `fcb8b17a86beececce6856f00f67eea09838769971585d9bd84b72a42da72291`）
> 脚本：`~/dev/lerobot/self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/run_pi05_coffee_mix4ds.sh`
> 数据：`b601_coffee_mix_4ds_20261211` = full_order 70 + **place_cup 18（区域2，新采）** + touch 208 + expo250 250 = 546 集 / 428,784 帧 / 32 任务
> 训练：232 八卡 LoRA r=64/α=128/all-linear、lr 5e-5、12,000 步（12-12 14:21 完成，末步 loss 0.005）

## 一、三条命令（按顺序用）

```bash
cd ~/dev/lerobot/self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data

# 1) 只看计划：打印任务表、权重、起点位姿，不连机器人
TASK_ID=14 PRIME_DRY=1 ./run_pi05_coffee_mix4ds.sh

# 2) 真机单跑一条任务（本例：放杯到区域 2；90 秒自动退出）
TASK_ID=14 DURATION=90 ./run_pi05_coffee_mix4ds.sh

# 3) 上机前顺手校验一次权重完整性（9.3 GB，约 15 秒）
TASK_ID=14 PRIME_DRY=1 VERIFY_SHA=1 ./run_pi05_coffee_mix4ds.sh
```

无 tty 环境（ssh 直接跑）必须显式加 `B601_ASSUME_READY=1`，否则脚本只做检查、不启动推理。

## 二、32 个任务对照（TASK_ID = 数据集 task_index）

| 组 | TASK_ID | 内容 | 训练集数 |
|---|---|---|---|
| 全流程 | 0–4 | Espresso × {Small/豆1, Medium/豆2, Large/豆3, Medium/豆1, Small/豆3} | 各 5 |
| 全流程 | 5–9 | Lungo × {Small/豆1, Medium/豆2, Large/豆3, Large/豆2, Small/豆2} | 各 5 |
| 全流程 | 10–13 | Americano × {Small/豆1, Medium/豆2, Large/豆3, Medium/豆3} | 各 5 |
| **放杯（新采）** | **14** | **"Pick up the coffee cup from the silver tray … place it in cup placement area 2"** | **18** |
| 面板（expo 旧 6 任务） | 15–18 | 选 Lungo / Americano / Espresso / Latte 并启动 | 旧 250 集内 |
| 面板子技能 | 19–25 | 杯量 S/M/L、豆量 1/2/3、Start | touch 208 集 |
| 放杯（expo 旧写法） | 26 | "…filled cup from the silver drip tray … area 2" | 40 |
| expo 其余 | 27–31 | 空杯放托盘、选热水、选 Americano、满杯放 1 区 / 3 区 | — |

⚠️ **14 与 26 都是"放杯到 2 区"，但提示词不同**（新采 vs expo 旧写法），是两个独立 task_index。
想验"新数据学没学会"，用 **14**；想比"旧数据那条学得怎样"，用 **26**。

## 三、常用开关

| 变量 | 作用 |
|---|---|
| `TASK_ID=N` | 选任务（0–31，上表） |
| `DURATION=N` | 跑 N 秒自动退出（默认 0 = 直到 Ctrl+C） |
| `PRIME_DRY=1` | 只打印摆位计划（目标关节角 + 来源 episode），不连机器人 |
| `PRIME=0` | 跳过自动摆位，自己手摆 |
| `PRIME_STEPS=150` | 摆位更慢（默认 90 步 ≈ 3 s） |
| `PRIME_MAX_DELTA=120` | 放宽单关节变化上限（默认 90°；子技能起点散布大时可能需要） |
| `VERIFY_SHA=1` | 校验 `model.safetensors` 的 sha256 |
| `B601_ASSUME_READY=1` | 无 tty 时要真跑，必须显式加 |
| `B601_NO_JOINT_CLIP=0` | 恢复 send_action 的关节限位裁剪（默认已放开，仅告警） |
| `MODEL_PATH=...` | 换权重（见第五节） |

## 四、判据（不看 MAE）

- **放杯（14）**：杯子从银色托盘被抓起、落到**区域 2**、落点在区域内、中途不掉杯
- **全流程（0–13）**：面板灯/出液正确、杯量豆量数字变化、Start 被触发、最后回 home
- 日志：`~/dev/lerobot/self_scripts/_logs/inference_b601_pi05_coffee_mix4ds_<时间>.log`

## 五、和另外两份权重切换

| 权重 | 用途 | 命令 |
|---|---|---|
| `coffee_mix4ds_12k`（本次） | 546 集，含**新采放杯** 18 集，32 任务 | `./run_pi05_coffee_mix4ds.sh`（默认） |
| `coffee_mix12k_232` | 528 集（无新放杯），31 任务 | `MODEL_PATH=$HOME/pi05_bf16/coffee_mix12k_232 ./run_pi05_coffee12k.sh`（任务表只有 25 条，注意别错配） |
| `coffee12k` | 278 集（touch+full_order），25 任务 | 同上换路径 |
| `expo015000_250ep` | 旧 250 集 6 任务 | `../g3_2026-11_coffee_expo/run_pi05_coffee_250ep.sh` |

## 六、排错

| 现象 | 处理 |
|---|---|
| 启动即报 `缺少 …policy_preprocessor_step_2_normalizer_processor.safetensors` | 合并产物要连同 ckpt 里两个 `*_processor.safetensors` 一起拷（已在 2026-12-14 补齐） |
| 报"模型路径不存在" | 权重没传完或路径写错；`ls ~/pi05_bf16/coffee_mix4ds_12k` |
| 摆位报"单关节要动 X° > 90°" | 确认路径无障碍后 `PRIME_MAX_DELTA=120` 再跑，或 `PRIME=0` 手摆 |
| 不确定这次跑的是哪份权重 | 看日志里 `Loading policy from '/home/jt/pi05_bf16/...'` 那一行，**别信文件名** |
| 脚本无反应/只打印不跑 | stdin 不是 tty 且没设 `B601_ASSUME_READY=1`（安全守卫） |
