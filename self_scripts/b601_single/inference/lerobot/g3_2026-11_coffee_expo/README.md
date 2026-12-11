# 第 3 代（2026-11 下半月）：coffee_expo 六任务 + 常驻 agent

数据：`b601_pi05_coffee_expo_20261118_181510`（250 集 / 6 个任务 A1 B1 B2 C1 C2 C3）。
本目录只放入口；任务表、子任务监督器、常驻 agent 在 `../runtime/`。

| 入口 | 说明 |
|---|---|
| `run_pi05_coffee_expo.sh` | pi0.5 合并权重，带 `rename_map`；默认 `expo008000`（102 集旧 run，只训了 4 个任务） |
| `run_pi05_coffee_250ep.sh` | 250 集 15k 权重（默认 `~/1125_act_pi05/expo015000_250ep`），六任务 prompt 逐字核对 |
| `run_all_tasks_seq.sh` | 六段依次跑，每段之间人工回车放行 |
| `pi05_infer.md` / `pi05_new_3060_infer.md` | 3060 上的运行备忘 |

调度入口：`../runtime/run_coffee.sh`（整杯）、`../runtime/run_subtask.sh`（单子任务）、
`../runtime/run_coffee_agent.sh`（常驻 agent）。

状态：250ep 仍在用；`expo008000` 是 4 任务旧权重，跑 C1/C3 会被 `TRAINED_TASKS` 拦住。
