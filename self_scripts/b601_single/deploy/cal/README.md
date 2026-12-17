# B601 咖啡机 · 标定目录（cal）索引

> 本目录存放各视觉判定阶段的 ROI 标定样本、背景参考图、验证结果与专题文档。
> 设计总文档：`../inference/lerobot/runtime/PHASE_FSM_DESIGN.md`（状态机 + 检测引擎设计）
> 进度追踪：`PROGRESS.md`（逐阶段标定进度 + 踩坑记录）
> 整机操作：`../RUNBOOK.md`（抓样本 → 标定 → 起 agent → 下单全流程）

## 一、各阶段判定状态总览

| 阶段 | 相机 | 判定模式 | 状态 |
|---|---|---|---|
| cup_on_tray 空杯在托盘 | front | VLM（yes/no 投票） | ✅ 离线验证 |
| drink_selected 选对饮品 | top | threshold（indicator + start_button） | ✅ 35 case 全对 |
| volume_set 杯量档位 | top | threshold（dots 递增点阵） | ✅ 9 case 全对 |
| bean_set 豆量档位 | top | threshold（dots 递增点阵） | ✅ 9 case 全对 |
| start_pressed 已触发开始 | top | threshold（latte 熄灭） | ✅ 待真机确认 |
| brew_done 出液完成 | — | 定时等待 20~24s | ✅ |
| area_placed 放杯到区域 | top | pixel 背景差分 | ✅ 离线 100%，待真机重采背景图 |

## 二、专题文档

| 文件 | 主题 |
|---|---|
| `AREA_PLACED.md` | 放杯区域检测：背景差分最终方案 + 5 种方案探索对比 + 验证数据 |
| `PLACEMENT_WATCHER.md` | 并发放杯检测机制（watch 协议 + watcher 线程 + extra_run_s） |
| `START_PRESSED_AND_BREW.md` | start_pressed（latte 熄灭）与 brew_done（固定时长） |
| `CALIBRATION.md` | 真机标定操作：重采背景图 / 重标 ROI/阈值 |

## 三、关键文件与数据

| 路径 | 作用 |
|---|---|
| `runtime/phase_gate.py` | 阶段注册表 + `PhaseGate.evaluate()`（vlm / threshold / pixel 三模式） |
| `runtime/phase_gate_roi.json` | 各阶段 ROI / prompt / 阈值 / 背景图（唯一数据源） |
| `runtime/calibrate_roi.py` | ROI 标定工具 |
| `runtime/order_fsm.py` | 订单状态机 |
| `runtime/coffee_agent.py` | 常驻 agent（`phase_gate` / `place_gate` op） |
| `cal/area_bg/area{1,2,3}_empty.png` | 三区域空 ROI 背景参考图（背景差分用） |
| `cal/area_roi_report.json` | 放杯 ROI 验证完整序列 |
| `cal/area_roi_verify/`、`cal/final_miss*` | 放杯验证标注图（绿框=判到 / 红框=没判到） |

## 四、目录结构（节选）

```
cal/
  README.md              # 本文件（索引）
  PROGRESS.md            # 逐阶段标定进度
  CALIBRATION.md         # 真机标定指南
  AREA_PLACED.md         # 放杯区域检测专题
  PLACEMENT_WATCHER.md   # 并发放杯检测
  START_PRESSED_AND_BREW.md
  area_bg/               # 三区域空 ROI 背景参考图（背景差分）
  drink_selected/        # 选饮品 正/负样本
  volume_set/            # 杯量档位 样本
  bean_set/              # 豆量档位 样本
  start_pressed/         # 开始出液 样本
  area_placed/           # 放杯 正/负样本
  area_roi_verify/       # 放杯验证标注图
  final_miss*/           # 放杯末帧漏检重测图（探索过程）
  _verify/               # 标定核对图
  _archive/              # 已作废样本
```
