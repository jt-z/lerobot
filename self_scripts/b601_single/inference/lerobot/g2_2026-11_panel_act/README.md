# 第 2 代（2026-11 上半月）：咖啡机分技能 ACT

相机换成 JYU2C 三路后，把咖啡机操作拆成"取杯并按键"和"托盘取杯 → 放到 1/2/3 号取杯区"两组 ACT 技能。

| 入口 | 任务 | 默认权重 |
|---|---|---|
| `run_act_devcams.sh` | 与第 1 代同一条任务，只换相机设备路径（临时验证） | `act_b601_20261105_130447/015000` |
| `run_act_cup_button.sh` | cup_and_button 单任务 | `act_cup_button_20261110/025000` |
| `run_act_place_area.sh <1\|2\|3>` | 银托盘 → 1/2/3 号取杯区 | `act_place_area{1,2,3}_1110/006000` |

`run_act_area1~3.sh` 三个包装已删除，统一用第一个参数选 area。
文档：`pi05_10GB.md`（10GB 卡部署备忘）、`new_act_run.md`（kfzbox 启动备忘）。

被谁取代：第 3 代——六个任务改由 `runtime/coffee_task_table.sh` 一张表管理。
