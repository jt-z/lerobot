#!/usr/bin/env bash
# 全任务（full_order）推理入口。
#
# 一个 prompt = 一整套动作：从 home pose 拿起杯子 → 放到出液口 → 选饮品 → 选杯量
#   → 选豆量 → 按 Start → 回 home pose。
# 训练集：lx/b601_pi05_coffee_full_order_20261208_100802
#   14 个任务 × 5 集 = 70 集，平均 2018 帧（67 秒），最短 43.7 秒、最长 97 秒。
#   14 个任务的起始位姿都≈零位（互相最大差 8.5°），所以摆位基本是原地微调。
#
# 用法：
#   ./run_pi05_coffee_full.sh                          # 打印 14 个任务
#   TASK=lg_m2 ./run_pi05_coffee_full.sh               # 跑 Lungo + 杯量 M + 豆量 2
#   TASK=am_l3 DURATION=300 ./run_pi05_coffee_full.sh
#   PRIME_DRY=1 TASK=es_s1 ./run_pi05_coffee_full.sh   # 只打印计划
#   PRIME=0 TASK=es_s1 ./run_pi05_coffee_full.sh       # 不摆位，从零位直接跑
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# 底层入口按权重的相机键选：coffee12k/coffee_mix12k 是 observation.images.{front,hand,top}，
# 用 run_pi05_coffee12k.sh；expo/250ep 那批带 rename_map 才用 run_pi05_coffee_expo.sh。
BASE="${BASE:-$SCRIPT_DIR/run_pi05_coffee12k.sh}"
POSES="$SCRIPT_DIR/full_order_start_poses.tsv"
DS="${DATASET:-$SCRIPT_DIR/../../../../../lx/b601_pi05_coffee_full_order_20261208_100802}"
PY="${PY:-$HOME/dev/miniforge3/envs/lerobot_b601/bin/python}"

[ -x "$BASE" ] || { echo "❌ 找不到底层脚本 $BASE"; exit 1; }
[ -f "$POSES" ] || { echo "❌ 找不到位姿表 $POSES"; exit 1; }
[ -f "$DS/meta/tasks.parquet" ] || { echo "❌ 找不到数据集 $DS"; exit 1; }

# 短名 → 数据集 task_index（0..13：5 Espresso / 5 Lungo / 4 Americano 组合）
IDS=(es_s1 es_m2 es_l3 es_m1 es_s3 lg_s1 lg_m2 lg_l3 lg_l2 lg_s2 am_s1 am_m2 am_l3 am_m3)
TI=(0 1 2 3 4 5 6 7 8 9 10 11 12 13)

TASK="${TASK:-}"
if [ -z "$TASK" ]; then
  echo "全任务（一条 prompt 走完拿杯→放杯→选饮品→杯量→豆量→Start→回位；各 5 集）"
  echo ""
  printf "  %-8s %-4s %s\n" "TASK" "TI" "prompt（去掉公共前缀部分）"
  for i in "${!IDS[@]}"; do
    p=$(awk -F'\t' -v ti="${TI[$i]}" '$1==ti {print $NF}' "$POSES")
    p="${p#*coffee outlet. }"
    printf "  %-8s %-4s %s\n" "${IDS[$i]}" "${TI[$i]}" "${p:0:100}"
  done
  echo ""
  echo "权重默认：${MODEL_PATH:-$HOME/pi05_bf16/coffee_mix12k}"
  echo "时长默认：${DURATION:-240} 秒（训练集平均 67 秒，最长 97 秒）"
  exit 0
fi

SEL=-1
for i in "${!IDS[@]}"; do [ "${IDS[$i]}" = "$TASK" ] && SEL=$i; done
if [ "$SEL" -lt 0 ]; then
  echo "❌ 未知 TASK=$TASK，可用：" "${IDS[*]}"
  exit 1
fi

# ---------- 1. prompt：直接读数据集原文，不手抄 ----------
PROMPT=$("$PY" - "$DS/meta/tasks.parquet" "${TI[$SEL]}" <<'PY'
import sys

import pyarrow.parquet as pq

t = pq.read_table(sys.argv[1]).to_pydict()
want = int(sys.argv[2])
for i, s in zip(t["task_index"], t["task"]):
    if int(i) == want:
        print(s)
        break
PY
)
[ -n "$PROMPT" ] || { echo "❌ 数据集里找不到 task_index=${TI[$SEL]}"; exit 1; }

# ---------- 2. 起点位姿（该任务真实 episode 首帧） ----------
POSE=$(awk -F'\t' -v ti="${TI[$SEL]}" '$1==ti {printf "%s,%s,%s,%s,%s,%s,%s", $3,$4,$5,$6,$7,$8,$9}' "$POSES")
EP=$(awk -F'\t' -v ti="${TI[$SEL]}" '$1==ti {print $2}' "$POSES")
[ -n "$POSE" ] || { echo "❌ 位姿表里没有 task_index=${TI[$SEL]}"; exit 1; }

# ---------- 3. 权重 ----------
if [ -z "${MODEL_PATH:-}" ]; then
  if [ -d "$HOME/pi05_bf16/coffee_mix12k" ]; then MODEL_PATH="$HOME/pi05_bf16/coffee_mix12k"
  elif [ -d "$HOME/pi05_bf16/expo005000_touch" ]; then MODEL_PATH="$HOME/pi05_bf16/expo005000_touch"
  else MODEL_PATH="$HOME/pi05_bf16/expo003000_touch"; fi
fi
[ -d "$MODEL_PATH" ] || { echo "❌ 权重目录不存在：$MODEL_PATH"; exit 1; }
EXPECT_SHA256="${EXPECT_SHA256:-}"
VERIFY_SHA="${VERIFY_SHA:-0}"

echo "任务        : $TASK（数据集 task_index=${TI[$SEL]}，5 集）"
echo "prompt      : $PROMPT"
echo "起点位姿    : $POSE（ep$EP 首帧）"
echo "权重        : $MODEL_PATH"
echo "时长        : ${DURATION:-240} 秒"

if [ "${PRIME_DRY:-0}" = "1" ]; then
  echo ""
  echo "（PRIME_DRY=1：只打印计划，不连接机器人、不启动推理）"
  exit 0
fi

# ---------- 4. 摆位（推理进程内，见 prime_entry.py） ----------
PRIME="${PRIME:-1}"
if [ "$PRIME" = "1" ]; then
  if [ "${LITE_LOAD:-1}" != "1" ]; then
    echo "❌ PRIME=1 依赖 ENTRY_WRAPPER（prime_entry.py），需要 LITE_LOAD=1；"
    echo "   显存够想用原生加载就设 PRIME=0 自己手摆。"
    exit 1
  fi
  export PRIME_POSE="$POSE"
  export PRIME_STEPS="${PRIME_STEPS:-90}"
  export PRIME_MAX_DELTA="${PRIME_MAX_DELTA:-90}"
  [ "${PRIME_FORCE:-0}" = "1" ] && export PRIME_FORCE=1
  export LITE_WRAPPER="$SCRIPT_DIR/../runtime/prime_entry.py"
else
  echo "PRIME=0：跳过摆位，从零位直接跑（全任务起点本来就≈零位）"
fi

# ---------- 5. 交给底层脚本 ----------
export TASK_DESCRIPTION="$PROMPT"
export MODEL_PATH EXPECT_SHA256 VERIFY_SHA
export TASK_ID=$(( 11 + ${TI[$SEL]} ))   # 底层的 11~24 就是这 14 条全流程；真实 prompt 由 TASK_DESCRIPTION 覆盖
export TRAINED_TASKS=A1
export DURATION="${DURATION:-240}"
exec bash "$BASE" "$@"
