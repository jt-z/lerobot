#!/bin/bash
# ACT 真机推理 · coffee_expo 任务 C1：满杯 → 杯位 1 → 回零位
# 默认权重见 coffee_task_table.sh（act_250ep_cup2area1_002900）。
exec bash "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/run_act_task.sh" C1 "$@"
