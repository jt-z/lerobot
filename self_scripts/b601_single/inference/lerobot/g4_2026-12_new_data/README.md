# 第 4 代（2026-12）：新数据三条链路

三套新数据集各一条入口，共用 `../runtime/prime_entry.py`（推理进程内摆位）与 `../_common.sh`。

| 入口 | 数据 | 任务数 | 相机键 |
|---|---|---|---|
| `run_pi05_coffee12k.sh` | `b601_coffee_merged`（278 集 / 25 个任务文本） | 25 | `observation.images.*`，**无** rename_map |
| `run_pi05_coffee_touch.sh` | touch 208 集（11 个面板技能） | 11 | 沿用 expo 链路 |
| `run_pi05_coffee_full.sh` | full_order 70 集（14 个整单任务） | 14 | 同 coffee12k |

配套文件：

- `task_start_poses*.tsv`：各任务真实 episode 首帧位姿（touch / full_order / coffee_merged 三份）
- `test_order_coffee12k.md`：coffee12k 的 TASK_ID × 时长分批上机清单
- `new_make_coffee.md`：touch 链路的设计说明与实测记录

通用开关：`PRIME_DRY=1` 只打印摆位计划、不连机器人；`PRIME=0` 跳过摆位；`VERIFY_SHA=1` 校验权重。

为什么要进程内摆位：rollout 的 `connect()` 会先 `disable_all()` 再 `enable_all()`，
臂不在零位时这一下会掉下来，所以 ramp 必须和策略在同一个进程、同一条 CAN 上做。
