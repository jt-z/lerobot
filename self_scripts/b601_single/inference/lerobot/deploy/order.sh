#!/usr/bin/env bash
# 语音/GUI 通用点单适配器：饮品名 -> coffee_mix4ds_12k 的 TASK_ID -> run_pi05_coffee_mix4ds.sh
#
# 用途：让语音点单直接驱动 mix4ds 整套「整杯全流程」权重，不再走旧的 run_subtask.sh
#       （6 任务 expo）。coffee_voice_trigger.py 通过 --phase1-cmd / --zone2-cmd 调用本脚本。
#
# 用法：
#   bash order.sh americano     # 整杯美式(中杯/豆2 = TASK_ID 11)
#   bash order.sh lungo         # 整杯长萃(中杯/豆2 = TASK_ID 6)
#   bash order.sh espresso      # 整杯浓缩(中杯/豆2 = TASK_ID 1)
#   bash order.sh latte         # 面板选拿铁(TASK_ID 18，仅 1 集训练，不可信)
#   bash order.sh place2        # 放杯到区域2(TASK_ID 14)
#   bash order.sh --task-id 12  # 直接指定 TASK_ID(0~31)
#
# 环境变量：DURATION(秒，默认整杯180/放杯90)  B601_MIX4DS_SCRIPT  B601_ENV_BIN
set -uo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
ENV_BIN="${B601_ENV_BIN:-$HOME/dev/miniforge3/envs/lerobot_b601/bin}"
MIX4DS="${B601_MIX4DS_SCRIPT:-$HERE/../g4_2026-12_new_data/run_pi05_coffee_mix4ds.sh}"

TASK_ID=""
DRINK_NAME=""
DUR_DEFAULT=120
case "${1:-}" in
  espresso)  TASK_ID=1;  DRINK_NAME=espresso;  DUR_DEFAULT=180 ;;
  lungo)     TASK_ID=6;  DRINK_NAME=lungo;     DUR_DEFAULT=180 ;;
  americano) TASK_ID=11; DRINK_NAME=americano; DUR_DEFAULT=180 ;;
  latte)     TASK_ID=18; DRINK_NAME=latte;     DUR_DEFAULT=120 ;;
  place2)    TASK_ID=14; DRINK_NAME=place2;    DUR_DEFAULT=90 ;;
  --task-id) TASK_ID="${2:-}"; DRINK_NAME="task${TASK_ID}"; DUR_DEFAULT=120; shift ;;
  *)
    echo "用法: bash $0 <espresso|lungo|americano|latte|place2> | --task-id N"
    exit 2 ;;
esac
[ -n "$TASK_ID" ] || { echo "❌ 需要有效 TASK_ID"; exit 2; }

DURATION="${DURATION:-$DUR_DEFAULT}"
[ -x "$MIX4DS" ] || { echo "❌ 找不到推理入口：$MIX4DS"; exit 1; }

export PATH="$ENV_BIN:$PATH"
export B601_ASSUME_READY=1
export TASK_ID
export DURATION
echo "[order] 饮品=$DRINK_NAME TASK_ID=$TASK_ID DURATION=${DURATION}s"
exec bash "$MIX4DS"
