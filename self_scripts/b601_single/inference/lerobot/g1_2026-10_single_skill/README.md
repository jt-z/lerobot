# 第 1 代（2026-10）：单技能 · 多策略对比

同一段"端纸杯 → 放咖啡机托盘 → 按按钮 → 回桌面"的单技能，用四种策略各跑一遍，用于选型。
**已归档**：任务文本和权重都不在现在的主线里，保留是为了对照当时的行为与参数。

| 入口 | 策略 | 默认权重 |
|---|---|---|
| `run_act.sh` | ACT（base 策略，纯推理） | `180_new_datasets_act_model/100k`；`a800` 参数切 8×A800 50k |
| `run_pi05_lora.sh` | π0.5 LoRA adapter | r64 重训 run 的 `040000`（可传步数换档） |
| `run_smolvla.sh` | SmolVLA | `smolvla_b601_20260910_164106_20260924/090000` |
| `run_xvla.sh` | X-VLA | 需先用 `b601_single/train/xvla/` 微调，`MODEL_PATH` 必须显式传 |

共同点：任务文本 / 相机 / fps / 方向修正与 `b601_single/02_record.sh` 一致；公共逻辑都 source `../_common.sh`。

被谁取代：第 2 代（任务拆成咖啡机分技能）、第 3 代（六任务统一任务表 + 常驻 agent）。
