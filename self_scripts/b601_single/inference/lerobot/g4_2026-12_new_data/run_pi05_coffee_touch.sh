#!/bin/bash
# 咖啡机 touch 208 集（11 个面板技能）· pi05 真机推理（含「摆到该任务真实首帧位姿」）
#
# 与旧脚本的关系：这是一条独立的新链路，不改 run_pi05_coffee_expo.sh / run_pi05_coffee_250ep.sh。
#   底层仍复用 ../run_pi05_coffee_expo.sh（相机 rename_map、lite 包装器、CAN/相机/校准自检、
#   base 策略、sync 推理全部不动），本脚本只做四件事：
#     1. TASK 短名 → 数据集 meta/tasks.parquet 的原文 prompt，并逐字核对
#     2. TASK → 该任务「真实 episode 首帧位姿」（task_start_poses.tsv，偏差 0.6–3.1°）
#     3. 用 prime_entry.py 当 ENTRY_WRAPPER：推理进程 connect() 之后、策略启动之前，
#        把臂从零位插值到该位姿（关节空间 ramp，不用 IK），再做推理——同一个进程、
#        同一条 CAN，没有跨进程接管时的失能掉臂窗口
#     4. 底层脚本其余全部沿用（相机 rename_map、lite 包装器、CAN/相机/校准自检、base 策略）
#
# 用法：
#   ./run_pi05_coffee_touch.sh                        # 打印 11 个任务 + 起始位姿，不动机器人
#   TASK=lungo DURATION=120 ./run_pi05_coffee_touch.sh
#   TASK=espresso PRIME=0 ./run_pi05_coffee_touch.sh   # 跳过摆位（自己手摆）
#   TASK=start PRIME_STEPS=150 ./run_pi05_coffee_touch.sh
#   MODEL_PATH=~/pi05_bf16/expo003000_touch TASK=bean2 ./run_pi05_coffee_touch.sh
#   只检查不动机器人：PRIME_DRY=1 TASK=lungo ./run_pi05_coffee_touch.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# 底层入口按权重的相机键选：
#   run_pi05_coffee12k.sh  权重输入是 observation.images.{front,hand,top}，不做 rename（coffee12k/coffee_mix12k）
#   run_pi05_coffee_expo.sh 权重输入是 openpi 的 base_0_rgb/...，靠 rename_map 改名（expo/250ep 那批，带 adapter）
BASE="${BASE:-$SCRIPT_DIR/run_pi05_coffee12k.sh}"
PRIME_PY="$SCRIPT_DIR/../runtime/prime_to_task_pose.py"
POSES="$SCRIPT_DIR/task_start_poses.tsv"
[ -x "$BASE" ] || { echo "❌ 找不到底层脚本 $BASE"; exit 1; }
[ -f "$PRIME_PY" ] || { echo "❌ 找不到摆位脚本 $PRIME_PY"; exit 1; }

IDS=(lungo americano espresso latte vol_s vol_m vol_l bean1 bean2 bean3 start)
TI=(0 1 2 3 4 6 7 5 8 9 10)
EPS=(60 40 61 1 6 6 6 6 6 6 10)
PROMPTS=(
"Use the gripper tip to select Lungo on the coffee machine panel."
"Use the gripper tip to select Americano on the coffee machine panel."
"Use the gripper tip to select Espresso on the coffee machine panel."
"Use the gripper tip to select Latte on the coffee machine panel."
"Use the gripper tip to set the cup volume to Small on the coffee machine panel."
"Use the gripper tip to set the cup volume to Medium on the coffee machine panel."
"Use the gripper tip to set the cup volume to Large on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 1 on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 2 on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 3 on the coffee machine panel."
"Use the gripper tip to press the Start button on the coffee machine panel."
)

TASK="${TASK:-}"
if [ -z "$TASK" ]; then
  echo "可用子任务（同一份 touch 权重，切换只改 prompt；每行末是该任务的真实首帧位姿）"
  printf "  %-10s %-4s %-4s %-46s %s\n" "TASK" "TI" "集数" "prompt" "起点(取自真实集首帧)"
  for i in "${!IDS[@]}"; do
    p=$(awk -F'\t' -v t="${PROMPTS[$i]}" '$NF==t {printf "%s j0..j6=%s,%s,%s,%s,%s,%s,%s (ep%s)", "", $3,$4,$5,$6,$7,$8,$9,$2}' "$POSES" 2>/dev/null)
    printf "  %-10s %-4s %-4s %-46s %s\n" "${IDS[$i]}" "${TI[$i]}" "${EPS[$i]}" "${PROMPTS[$i]:0:44}" "$p"
  done
  echo
  echo "权重默认：${MODEL_PATH:-$HOME/pi05_bf16/coffee_mix12k}（不存在则回落 expo005000 → expo003000）"
  echo "示例：TASK=espresso DURATION=120 $0"
  echo "跳过摆位：PRIME=0；只演练：PRIME_DRY=1"
  exit 0
fi

SEL=-1
for i in "${!IDS[@]}"; do [ "${IDS[$i]}" = "$TASK" ] && SEL=$i; done
[ "$SEL" -ge 0 ] || { echo "❌ 未知 TASK=$TASK（可用：${IDS[*]}）"; exit 1; }
PROMPT="${PROMPTS[$SEL]}"

# ---------- 1. prompt 逐字核对 ----------
DS=${TOUCH_DS:-$HOME/dev/lerobot/lx/b601_pi05_coffee_touch_20261204_115026}
PY="$HOME/dev/miniforge3/envs/lerobot_b601/bin/python"
if [ -f "$DS/meta/tasks.parquet" ] && [ -x "$PY" ]; then
  "$PY" - "$DS/meta/tasks.parquet" "$PROMPT" <<'PY' || exit 1
import sys
import pyarrow.parquet as pq
tasks = [str(t) for t in pq.read_table(sys.argv[1]).to_pydict()["task"]]
want = sys.argv[2]
if want in tasks:
    print(f"✅ prompt 逐字核对通过（数据集 task_index={tasks.index(want)}）")
else:
    near = sorted(tasks, key=lambda t: sum(a != b for a, b in zip(t, want)))[0]
    print("❌ prompt 与数据集不一致：\n  脚本:", want, "\n  数据:", near)
    sys.exit(1)
PY
else
  echo "⚠️  没有 touch 数据集（$DS），跳过 prompt 逐字核对"
fi

# ---------- 2. 权重 ----------
if [ -z "${MODEL_PATH:-}" ]; then
  if [ -d "$HOME/pi05_bf16/coffee_mix12k" ]; then MODEL_PATH="$HOME/pi05_bf16/coffee_mix12k"
  elif [ -d "$HOME/pi05_bf16/expo005000_touch" ]; then MODEL_PATH="$HOME/pi05_bf16/expo005000_touch"
  else MODEL_PATH="$HOME/pi05_bf16/expo003000_touch"; fi
fi
EXPECT_SHA256="${EXPECT_SHA256:-}"
VERIFY_SHA="${VERIFY_SHA:-0}"
[ -d "$MODEL_PATH" ] || { echo "❌ 权重目录不存在：$MODEL_PATH"; exit 1; }

echo "任务        : $TASK（数据集 task_index=${TI[$SEL]}，${EPS[$SEL]} 集）"
echo "prompt      : $PROMPT"
echo "权重        : $MODEL_PATH"
[ -f "$MODEL_PATH/model.safetensors.sha256" ] && echo "权重 sha     : $(cut -d' ' -f1 "$MODEL_PATH/model.safetensors.sha256")（目录内记录值）"
[ "${SEL}" -eq 3 ] && echo "⚠️  Latte 只有 1 集 164 帧，等于没训练过，结果不可信"

# ---------- 3. 摆到真实首帧位姿（放进推理进程内做，见 prime_entry.py） ----------
PRIME="${PRIME:-1}"
if [ -f "$SCRIPT_DIR/../runtime/prime_entry.py" ]; then
  PRIME_ENTRY="$SCRIPT_DIR/../runtime/prime_entry.py"
else
  PRIME_ENTRY=""
fi

if [ "${PRIME_DRY:-0}" = "1" ]; then
  echo ""
  echo "── 摆位计划：$TASK 对应真实 episode 的首帧位姿 ──"
  "$PY" "$PRIME_PY" --task "$PROMPT" --poses-file "$POSES" --dry-run || exit 1
  echo "（PRIME_DRY=1：只打印计划，不连接机器人、不启动推理）"
  exit 0
fi

if [ "$PRIME" = "1" ]; then
  [ -n "$PRIME_ENTRY" ] || { echo "❌ 找不到 $SCRIPT_DIR/../runtime/prime_entry.py"; exit 1; }
  if [ "${LITE_LOAD:-1}" != "1" ]; then
    echo "❌ PRIME=1 依赖 ENTRY_WRAPPER（prime_entry.py），需要 LITE_LOAD=1；"
    echo "   显存够想用原生加载就设 PRIME=0 自己手摆。"
    exit 1
  fi
  echo ""
  echo "── 摆位：$TASK 的真实首帧位姿（在推理进程 connect 之后做）──"
  echo "   臂会先 reset 到零位再由脚本摆过去：改由底层脚本的 ENTER 确认来把关。"
  export PRIME_TASK="$PROMPT"
  export PRIME_POSES_FILE="$POSES"
  export PRIME_STEPS="${PRIME_STEPS:-90}"
  export PRIME_MAX_DELTA="${PRIME_MAX_DELTA:-90}"
  [ "${PRIME_FORCE:-0}" = "1" ] && export PRIME_FORCE=1
  export LITE_WRAPPER="$PRIME_ENTRY"
else
  echo "PRIME=0：跳过摆位，请自己把臂摆到该任务起点（参考 task_start_poses.tsv）"
fi

# ---------- 4. 交给底层脚本 ----------
export TASK_DESCRIPTION="$PROMPT"
export MODEL_PATH EXPECT_SHA256 VERIFY_SHA
export TASK_ID="${TI[$SEL]}"   # 底层只要 0~24 的合法下标；真实 prompt 由 TASK_DESCRIPTION 覆盖
export TRAINED_TASKS=A1
echo "（底层用 TASK_ID=${TI[$SEL]} 过白名单；实际 prompt 是上面这条 touch 任务）"
exec bash "$BASE" "$@"
