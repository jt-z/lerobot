#!/bin/bash
# 单 B601-RS 用「232 上 12k LoRA 合并权重」做 pi05 真机推理（base 策略，不录数据）
#
# 权重：~/pi05_bf16/coffee_mix4ds_12k
#   - 来源：232 self_scripts/.../pi05_coffee_mix4ds_20261211_r64_lr5e5/checkpoints/012000（LoRA r=64/α=128/all-linear）
#     合并进 /home/ubuntu/LX/pai0/pi05_base_local 后转 bf16
#   - 数据：b601_coffee_mix_4ds_20261211（546 集 / 428,784 帧 / 32 任务）
#     = full_order 70 + place_cup 18（放杯到区域2）+ touch 208 + expo250 250
#   - ⚠️ 与 expo/250ep 权重的关键差别：这套**没有 rename_map**，输入特征就是
#     observation.images.{hand,front,top}（训练时 rename_map={}），所以本脚本不改相机键。
#
# 用法：
#   ./run_pi05_coffee12k.sh                 # 打印 25 个任务，不动臂
#   TASK_ID=0 ./run_pi05_coffee12k.sh       # 子技能：0 Lungo / 1 Americano / 2 Espresso / 3 Latte
#                                           # 4 杯量S / 5 豆量1 / 6 杯量M / 7 杯量L / 8 豆量2 / 9 豆量3 / 10 Start
#   TASK_ID=11 DURATION=180 ./run_pi05_coffee12k.sh   # 全流程（11-24 是 Espresso/Lungo/Americano × 杯量 × 豆量）
#   TASK_DESCRIPTION="..." ./run_pi05_coffee12k.sh    # 直接给文本（不做逐字核对时慎用）
#   PRIME=0 ./run_pi05_coffee12k.sh         # 跳过自动摆位（自己手摆到起点）
#   PRIME_DRY=1 TASK_ID=10 ./run_pi05_coffee12k.sh    # 只打印摆位计划，不动臂
#   PRIME_STEPS=150 ./run_pi05_coffee12k.sh # 摆位更慢（默认 90 步≈3 s）
#   VERIFY_SHA=1 ./run_pi05_coffee12k.sh    # 上机前校验 6.74GB 权重 sha256（约 10 秒）
#   B601_NO_JOINT_CLIP=0 ./run_pi05_coffee12k.sh  # 恢复 send_action 里的关节限位裁剪（默认已放开）
#
# 起点姿态：默认用 prime_entry.py 在推理进程内（connect 之后）把臂 ramp 到该任务的首帧位姿，
#   位姿表 task_start_poses_coffee_merged.tsv 由 b601_coffee_merged 每条任务的真实首帧算出
#   （25 条任务各一行，含代表 episode 与跨集最大偏差）。逻辑照搬 run_pi05_coffee_touch.sh。
#
# 提示词硬约束：TASK_ID 对应的文本必须与 b601_coffee_merged/meta/tasks.parquet **逐字一致**，
#   pi05 把 prompt 编成 token，改一个词就是分布外输入。表在下面 TASKS 里，来自该数据集原文。

set -e  # 遇到错误立即退出
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"

# 某些 IDE 终端会把自带的老 libstdc++ 注入 LD_LIBRARY_PATH，导致 pyrealsense2 报 GLIBCXX 缺失
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
  LD_LIBRARY_PATH="$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v 'trae-cn-server' | paste -sd: -)"
  export LD_LIBRARY_PATH
fi

# _common.sh 会把 INFERENCE_TYPE 置 sync、ACTION_TRACE 置 1，用户显式传入的值先存下来
_B601_INFERENCE_TYPE_ENV="${INFERENCE_TYPE:-}"
_B601_ACTION_TRACE_ENV="${ACTION_TRACE:-}"
_B601_TASK_DESC_ENV="${TASK_DESCRIPTION:-}"

# front 倒装：取流层转 180° 扶正（与采集、run_pi05_coffee_touch.sh 链路一致；
# 三方共用同一份 _common.sh，默认值也是 180，这里显式写出来只为可读/可覆盖）。
# ⚠️ 必须在 source _common.sh 之前设定：CAMERAS 的 JSON 是在 source 时一次性拼好的。
B601_FRONT_ROTATION="${B601_FRONT_ROTATION:-180}"
export B601_FRONT_ROTATION

. "$REPO_ROOT/self_scripts/b601_common/_env.sh"
. "$SCRIPT_DIR/../_common.sh"

# ==================== 模型 ====================
MODEL_PATH="${MODEL_PATH:-$HOME/pi05_bf16/coffee_mix4ds_12k}"
EXPECT_SHA256="${EXPECT_SHA256:-fcb8b17a86beececce6856f00f67eea09838769971585d9bd84b72a42da72291}"
VERIFY_SHA="${VERIFY_SHA:-0}"

POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"   # 与训练 config.json 一致
INFERENCE_TYPE="${_B601_INFERENCE_TYPE_ENV:-sync}"
RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-35}"
RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-20}"

ACTION_TRACE="${_B601_ACTION_TRACE_ENV:-0}"        # 1 = 逐 tick 记录动作（仅 sync）
ACTION_TRACE_LOG="$HOME/dev/lerobot/self_scripts/_logs/action_pi05_coffee_mix4ds.log"

LITE_LOAD="${LITE_LOAD:-1}"                        # 1 = 构建期跳过 lm_head（12GB 卡必需）
LITE_TRACE="${LITE_TRACE:-1}"
LITE_VISION_BF16="${LITE_VISION_BF16:-1}"
LITE_WRAPPER="${LITE_WRAPPER:-$REPO_ROOT/lx/tools/pi05_lite.py}"  # 可覆盖为进程内摆位入口

# 注意力热图（可选，默认关）：PI05_ATTN_VIZ=1 打开，详见 self_scripts/tools/pi05_attn_viz.py
export PI05_ATTN_VIZ="${PI05_ATTN_VIZ:-0}"
export PI05_ATTN_EVERY_N="${PI05_ATTN_EVERY_N:-1}"
export PI05_ATTN_LAYER="${PI05_ATTN_LAYER:--1}"
export PI05_ATTN_STEP="${PI05_ATTN_STEP:--1}"
export PI05_ATTN_TOPK="${PI05_ATTN_TOPK:-30}"
export PI05_ATTN_ALPHA="${PI05_ATTN_ALPHA:-0.55}"
export PI05_ATTN_MP4="${PI05_ATTN_MP4:-1}"
if [ -n "${PI05_ATTN_MP4_DIR:-}" ]; then export PI05_ATTN_MP4_DIR; fi

# ==================== 任务文本（与训练集 meta/tasks.parquet 逐字一致） ====================
# 数据集当前 task_index（250 集版）：0=C2, 1=A1, 2=B1, 3=C1, 4=B2, 5=C3。
# ⚠️ task_index 顺序会随数据集重建变化；本脚本的 TASK_INDEX 只是下面 TASKS 的下标，
#    不是数据集 task_index。选任务请优先用 TASK_ID。
# 旧版 TASK_INDEX 顺序是 A1/B2/B1/C2；本版改为 A1/B1/B2/C1/C2/C3，
# 用数字的老命令请改用 TASK_ID（数字含义已经变了）。
TASKS=(
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Espresso on the coffee machine panel, set the cup volume to Small, set the bean amount to level 1, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Espresso on the coffee machine panel, set the cup volume to Medium, set the bean amount to level 2, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Espresso on the coffee machine panel, set the cup volume to Large, set the bean amount to level 3, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Espresso on the coffee machine panel, set the cup volume to Medium, set the bean amount to level 1, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Espresso on the coffee machine panel, set the cup volume to Small, set the bean amount to level 3, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Lungo on the coffee machine panel, set the cup volume to Small, set the bean amount to level 1, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Lungo on the coffee machine panel, set the cup volume to Medium, set the bean amount to level 2, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Lungo on the coffee machine panel, set the cup volume to Large, set the bean amount to level 3, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Lungo on the coffee machine panel, set the cup volume to Large, set the bean amount to level 2, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Lungo on the coffee machine panel, set the cup volume to Small, set the bean amount to level 2, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Americano on the coffee machine panel, set the cup volume to Small, set the bean amount to level 1, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Americano on the coffee machine panel, set the cup volume to Medium, set the bean amount to level 2, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Americano on the coffee machine panel, set the cup volume to Large, set the bean amount to level 3, press the Start button, then return to the home pose."
"From the home pose, pick up the cup, place it on the coffee outlet. Use the gripper tip to select Americano on the coffee machine panel, set the cup volume to Medium, set the bean amount to level 3, press the Start button, then return to the home pose."
"Pick up the coffee cup from the silver tray under the coffee machine spout and place it in cup placement area 2"
"Use the gripper tip to select Lungo on the coffee machine panel."
"Use the gripper tip to select Americano on the coffee machine panel."
"Use the gripper tip to select Espresso on the coffee machine panel."
"Use the gripper tip to select Latte on the coffee machine panel."
"Use the gripper tip to set the cup volume to Small on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 1 on the coffee machine panel."
"Use the gripper tip to set the cup volume to Medium on the coffee machine panel."
"Use the gripper tip to set the cup volume to Large on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 2 on the coffee machine panel."
"Use the gripper tip to set the bean amount to level 3 on the coffee machine panel."
"Use the gripper tip to press the Start button on the coffee machine panel."
"Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 2. Return to the home pose."
"Pick up an empty paper cup from the cup dispenser and place it on the silver drip tray under the coffee machine spout. Return to the home pose."
"Use the gripper tip to select Hot Water and press the Start button to dispense hot water into the cup using the current preset settings. Return to the home pose."
"Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 1. Return to the home pose."
"Use the gripper tip to select Americano and press the Start button to brew coffee into the cup using the current preset settings. Return to the home pose."
"Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 3. Return to the home pose."
)
TASK_INDEX="${TASK_ID:-0}"
if ! [[ "$TASK_INDEX" =~ ^[0-9]+$ ]] || [ -z "${TASKS[$TASK_INDEX]:-}" ]; then
  echo "❌ TASK_ID 必须是 0~31（可用值见上方任务表）"; exit 1
fi
TASK_ID="$TASK_INDEX"

TASK_DESCRIPTION="${_B601_TASK_DESC_ENV:-${TASKS[$TASK_INDEX]}}"

# ==================== 起点姿态（借鉴 run_pi05_coffee_touch.sh）====================
# 为什么要在推理进程内摆位：lerobot-rollout 的 robot.connect() 会 bus.disable_all() 再 enable_all()，
# 臂不在零位时这段失能窗口会让它掉下来。所以用 prime_entry.py 作为 ENTRY_WRAPPER，
# 在 connect() 之后、策略启动之前做一次关节空间 ramp（同一条 CAN、同一进程）。
PRIME_PY="$SCRIPT_DIR/../runtime/prime_to_task_pose.py"
PRIME_ENTRY="$SCRIPT_DIR/../runtime/prime_entry.py"
PY="${PY:-$HOME/dev/miniforge3/envs/lerobot_b601/bin/python}"
POSES="${POSES_FILE:-$SCRIPT_DIR/task_start_poses_coffee_mix4ds.tsv}"
PRIME="${PRIME:-1}"                    # 1=自动摆位（默认） 0=自己手摆
PRIME_STEPS="${PRIME_STEPS:-90}"       # 30fps 下 90 步 ≈ 3 s
PRIME_MAX_DELTA="${PRIME_MAX_DELTA:-90}"   # 零位到各起点约 40~62°，留余量
# send_action 的关节限位裁剪：1 = 放开 6 个臂关节（只告警不裁剪），夹爪仍按 0~270 裁
B601_NO_JOINT_CLIP="${B601_NO_JOINT_CLIP:-1}"
export B601_NO_JOINT_CLIP
FPS="${FPS:-30}"            # 训练数据 30Hz，不能改
DURATION="${DURATION:-0}"   # 0 = 一直推理到 Ctrl+C

TITLE="单臂推理（pi05 coffee_mix4ds 合并权重 / B601-RS / base 纯推理）"
RUN_TAG="pi05_coffee_mix4ds"

# ==================== 相机 key 重命名（robot → policy，与训练 preprocessor 一致） ====================
CAMERA_RENAME_MAP='{}'   # 该权重 rename_map 为空：robot 的 hand/front/top 直接进策略

# ==================== 推理前检查 ====================
b601_require_lerobot
b601_banner "$TITLE"

b601_check_model_files "$MODEL_PATH" \
  model.safetensors config.json extras.pt \
  policy_preprocessor.json policy_postprocessor.json \
  policy_preprocessor_step_2_normalizer_processor.safetensors \
  policy_postprocessor_step_0_unnormalizer_processor.safetensors \
  tokenizer/tokenizer.json

# 权重配置自检：合并权重必须是 pi05、三路相机与训练一致、动作/状态维度对得上
python - "$MODEL_PATH/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
feats = cfg.get("input_features", {})
imgs = sorted(k.rsplit(".", 1)[-1] for k in feats if k.startswith("observation.images."))
state_dim = feats.get("observation.state", {}).get("shape", ["?"])[0]
act_dim = cfg.get("output_features", {}).get("action", {}).get("shape", ["?"])[0]
print(f"   类型={cfg.get('type')} 精度={cfg.get('dtype')} chunk={cfg.get('chunk_size')} "
      f"n_action_steps={cfg.get('n_action_steps')} 去噪={cfg.get('num_inference_steps')} "
      f"state={state_dim} action={act_dim} use_peft={cfg.get('use_peft')} 相机={','.join(imgs)}")
assert cfg.get("type") == "pi05", "不是 pi05 权重"
assert imgs == ["front", "hand", "top"], f"相机键不符：{imgs}"
assert cfg.get("dtype") == "bfloat16", f"权重精度不是 bfloat16：{cfg.get('dtype')}"
assert cfg.get("chunk_size") == 50 and cfg.get("n_action_steps") == 50, "chunk/n_action_steps 不是 50"
assert cfg.get("num_inference_steps") == 10, "去噪步数不是 10"
assert state_dim in (7, 32) and act_dim == 7, f"state/action 维度不符：{state_dim}/{act_dim}"
if cfg.get("use_peft"):
    print("   ⚠️  config.json 里 use_peft=true（合并时未改），本次用 --policy.use_peft=false 覆盖")
PY

# 权重完整性（可选，VERIFY_SHA=1 时校验，8.3GB 约 10 秒）：与 232 上导出的 sha256 对齐
if [ "$VERIFY_SHA" = "1" ]; then
  echo "🔐 校验 model.safetensors sha256..."
  echo "$EXPECT_SHA256  $MODEL_PATH/model.safetensors" | sha256sum -c - || {
    echo "❌ 权重 sha256 不匹配，拒绝上机"; exit 1; }
fi

if [ "$LITE_LOAD" = "1" ] && [ ! -f "$LITE_WRAPPER" ]; then
  echo "❌ 缺少 lite 包装器：$LITE_WRAPPER（或设 LITE_LOAD=0）"
  exit 1
fi

b601_check_trace_wrapper
b601_check_can
b601_check_cameras
b601_check_calibration

# ==================== 推理参数总览 ====================
echo ""
echo "=========================================="
echo "推理参数总览（pi05 / coffee_expo 合并权重）"
echo "=========================================="
echo "模型路径：$MODEL_PATH"
echo "权重类型：合并后的完整 bf16 权重（232 12k LoRA r=32/α=64 已并入 pi05_base_local）"
echo "机器人类型：seeed_b601_rs_follower（can0）"
echo "策略：base（纯推理，不录制、不保存数据）"
echo "推理后端：$INFERENCE_TYPE"
if [ "$INFERENCE_TYPE" = "rtc" ]; then
  echo "RTC 参数：queue_threshold=$RTC_QUEUE_THRESHOLD / execution_horizon=$RTC_EXECUTION_HORIZON"
fi
echo "精度 / 去噪步数：$POLICY_DTYPE / $NUM_INFERENCE_STEPS"
echo "显存包装器：$( [ "$LITE_LOAD" = "1" ] && echo "开启（跳过 lm_head + 分段计时）" || echo "关闭" )"
echo "视觉塔精度：$( [ "$LITE_VISION_BF16" = "1" ] && echo "bf16" || echo "fp32" )"
b601_print_run_params
b601_print_robot_notes
b601_print_trace_summary
echo "相机重命名：无（该权重 rename_map={}，直接用 hand/front/top）"
echo "相机旋转：front ${B601_FRONT_ROTATION}°（倒装扶正，与采集一致；hand/top 不转）"
echo "关节限位裁剪：$( [ "$B601_NO_JOINT_CLIP" = "1" ] && echo "已放开 6 个臂关节（send_action 不再裁，仅告警；夹爪仍裁）" || echo "保持原限位（send_action 会静默裁剪）" )"
echo "任务：TASK_ID=$TASK_ID（b601_coffee_mix_4ds 的 task_index：0-13 全流程 / 14 放杯到区域2 / 15-25 面板子技能 / 26-31 expo 六任务）"
echo "任务文本：$TASK_DESCRIPTION"
echo "录制/保存数据：❌ 否（base 策略不录制）"
if [ -f "$POSES" ]; then
  _row=$(awk -F'\t' -v t="$TASK_DESCRIPTION" '$NF==t {printf "ep%s  j0..j6=%s,%s,%s,%s,%s,%s,%s  跨集最大偏差 %s°", $2,$3,$4,$5,$6,$7,$8,$9,$10}' "$POSES")
  echo "起点姿态：${_row:-（位姿表里没有该任务）}"
fi
echo "摆位方式：$( [ "$PRIME" = "1" ] && echo "自动 ramp（connect 之后，PRIME_STEPS=$PRIME_STEPS）" || echo "跳过（PRIME=0，自己手摆）" )"
echo "注意力热图：$( [ "$PI05_ATTN_VIZ" = "1" ] && echo "开启（层=$PI05_ATTN_LAYER 步=$PI05_ATTN_STEP 每${PI05_ATTN_EVERY_N}个chunk / topK=$PI05_ATTN_TOPK）→ Rerun + MP4" || echo "关闭（PI05_ATTN_VIZ=1 打开）" )" 
echo "=========================================="
echo ""

if [ "${PRIME_DRY:-0}" = "1" ]; then
  echo ""
  echo "── 摆位计划（PRIME_DRY=1：不连机器人）──"
  "$PY" "$PRIME_PY" --task "$TASK_DESCRIPTION" --poses-file "$POSES" --dry-run || exit 1
  echo "（PRIME_DRY=1：只打印计划，不连接机器人、不启动推理）"
  exit 0
fi
if [ "$PRIME" = "1" ] || [ "$PI05_ATTN_VIZ" = "1" ]; then
  [ -f "$PRIME_ENTRY" ] || { echo "❌ 找不到 $PRIME_ENTRY"; exit 1; }
  if [ "$LITE_LOAD" != "1" ]; then
    echo "❌ PRIME=1 / PI05_ATTN_VIZ=1 都依赖 ENTRY_WRAPPER（prime_entry.py），需要 LITE_LOAD=1；"
    echo "   显存够想用原生加载就设 PRIME=0 自己手摆（此时注意力热图不可用）。"
    exit 1
  fi
  if [ "$PRIME" = "1" ]; then
    [ -f "$POSES" ] || { echo "❌ 找不到位姿表 $POSES"; exit 1; }
    export PRIME_TASK="$TASK_DESCRIPTION"
    export PRIME_POSES_FILE="$POSES"
    export PRIME_STEPS PRIME_MAX_DELTA
    [ "${PRIME_FORCE:-0}" = "1" ] && export PRIME_FORCE=1
  else
    echo ""
    echo "PRIME=0：跳过摆位，请自己把臂摆到该任务起点（位姿见上方「起点姿态」）"
  fi
  LITE_WRAPPER="$PRIME_ENTRY"
else
  echo ""
  echo "PRIME=0：跳过摆位，请自己把臂摆到该任务起点（位姿见上方「起点姿态」）"
fi
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "（DRY_RUN=1：以上检查全过，未启动推理）"
  exit 0
fi
if [ ! -t 0 ] && [ "${B601_ASSUME_READY:-0}" != "1" ]; then
  echo ""
  echo "⛔ 非交互终端（stdin 不是 tty）：只做检查，不启动推理。"
  echo "   真要跑请显式：B601_ASSUME_READY=1 TASK_ID=<0-24> $0"
  exit 0
fi
b601_confirm_zero
b601_start_run "开始推理（pi05 coffee_mix4ds / base 模式）..." "$RUN_TAG"

if [ "$LITE_LOAD" = "1" ]; then
  ENTRY_WRAPPER="$LITE_WRAPPER"
else
  ENTRY_WRAPPER=""
fi
export ENTRY_WRAPPER LITE_LOAD LITE_TRACE LITE_VISION_BF16

RTC_ARGS=()
if [ "$INFERENCE_TYPE" = "rtc" ]; then
  RTC_ARGS+=(
    --inference.queue_threshold="$RTC_QUEUE_THRESHOLD"
    --inference.rtc.execution_horizon="$RTC_EXECUTION_HORIZON"
  )
fi

b601_run_rollout \
  --strategy.type=base \
  --inference.type="$INFERENCE_TYPE" \
  "${RTC_ARGS[@]}" \
  --policy.path="$MODEL_PATH" \
  --policy.use_peft=false \
  --policy.dtype="$POLICY_DTYPE" \
  --policy.num_inference_steps="$NUM_INFERENCE_STEPS"

# ==================== 结束 ====================
echo ""
echo "=========================================="
echo "✅ 推理结束（pi05 coffee_mix4ds / base 模式）"
echo "=========================================="
if [ "$ACTION_TRACE" = "1" ]; then
  echo "动作追踪日志：$ACTION_TRACE_LOG"
fi
echo "完整日志：$LOG_FILE"
echo "=========================================="
