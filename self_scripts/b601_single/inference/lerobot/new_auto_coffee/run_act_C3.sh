#!/bin/bash
# ACT 真机推理 · coffee_expo 任务 C3：满杯 → 杯位 3 → 回零位
# 默认权重见 coffee_task_table.sh（act_250ep_cup2area3_000800，仅 10 集/800 步，最不可靠）。
exec bash "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/run_act_task.sh" C3 "$@"
