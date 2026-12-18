#!/usr/bin/env bash
# B601 咖啡机 · 交付自检（preflight）
#
# 一键体检「推理链路是否就绪」：不连接机械臂、不移动手臂、不加载权重（除非 --verify-sha）。
# 供 GUI 的「自检」按钮或人工在终端直接调用。
#
# 用法：
#   bash preflight.sh              # 快速体检（不校验 8.7GB 权重 sha，约 1~2 秒）
#   bash preflight.sh --verify-sha # 额外校验权重 sha256（约 10~15 秒）
#
# 退出码：0 = 全部通过（仅 WARN 也算通过）  1 = 存在 FAIL
set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../../.." && pwd)"

# 推理环境（与 run_coffee_agent.sh / g4 脚本一致）
ENV_BIN="${B601_ENV_BIN:-$HOME/dev/miniforge3/envs/lerobot_b601/bin}"
PY="$ENV_BIN/python"
ROLLOUT="$ENV_BIN/lerobot-rollout"

# 相机设备路径 / CAN 口 / 校准 id 共用一份档案（不执行任何硬件检查）
# shellcheck source=/dev/null
source "$HERE/../_common.sh"

MODEL_PATH="${B601_MODEL_PATH:-$HOME/pi05_bf16/coffee_mix4ds_12k}"
EXPECT_SHA256="${B601_EXPECT_SHA256:-fcb8b17a86beececce6856f00f67eea09838769971585d9bd84b72a42da72291}"
CALIB="$HOME/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_follower/${FOLLOWER_ID}.json"
LITE_WRAPPER="$REPO_ROOT/lx/tools/pi05_lite.py"
PRIME_ENTRY="$HERE/../runtime/prime_entry.py"
POSES="$HERE/../g4_2026-12_new_data/task_start_poses_coffee_mix4ds.tsv"

# 权重必需文件（与 run_pi05_coffee_mix4ds.sh 的 b601_check_model_files 一致）
WEIGHT_FILES=(
  model.safetensors config.json extras.pt
  policy_preprocessor.json policy_postprocessor.json
  policy_preprocessor_step_2_normalizer_processor.safetensors
  policy_postprocessor_step_0_unnormalizer_processor.safetensors
  tokenizer/tokenizer.json
)

VERIFY_SHA=0
for a in "$@"; do
  case "$a" in
    --verify-sha) VERIFY_SHA=1 ;;
  esac
done

FAIL=0
WARN=0
pass() { echo "  [PASS] $1"; }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL + 1)); }
warn() { echo "  [WARN] $1"; WARN=$((WARN + 1)); }

echo "=========================================================="
echo "B601 咖啡机交付自检"
echo "=========================================================="
echo "主机      : $(hostname -s)"
echo "推理环境  : $ENV_BIN"
echo "权重      : $MODEL_PATH"
echo "CAN       : $B601_FOLLOWER_PORT（id=$FOLLOWER_ID）"
echo "front 旋转: ${B601_FRONT_ROTATION:-180}°"
echo "=========================================================="

# ---- 1. 推理环境 ----
echo "[1] 推理环境"
if [ -x "$PY" ]; then pass "python: $PY"; else fail "python 不存在或不可执行：$PY"; fi
if [ -x "$ROLLOUT" ]; then pass "lerobot-rollout: $ROLLOUT"; else fail "lerobot-rollout 不存在：$ROLLOUT"; fi

# ---- 2. CAN ----
echo "[2] CAN（$B601_FOLLOWER_PORT）"
if ip link show "$B601_FOLLOWER_PORT" >/dev/null 2>&1; then
  if ip link show "$B601_FOLLOWER_PORT" 2>/dev/null | grep -q "state UP"; then
    pass "$B601_FOLLOWER_PORT 已 UP"
  else
    warn "$B601_FOLLOWER_PORT 存在但未 UP（推理脚本会自动 sudo 拉起；请确认免密 sudo 或已配置开机 UP）"
  fi
else
  fail "$B601_FOLLOWER_PORT 接口不存在（检查 PCAN-USB 是否插入）"
fi

# ---- 3. 三路相机 ----
echo "[3] 三路相机"
for cam in "${B601_CAMERA_DEVS[@]}"; do
  if [ -e "$cam" ]; then pass "$cam"; else fail "相机不存在：$cam"; fi
done

# ---- 4. 校准文件 ----
echo "[4] 从臂校准文件"
if [ -f "$CALIB" ]; then pass "$CALIB"; else fail "缺失校准文件：$CALIB"; fi

# ---- 5. 权重文件 ----
echo "[5] 权重文件"
if [ -d "$MODEL_PATH" ]; then
  for f in "${WEIGHT_FILES[@]}"; do
    if [ -f "$MODEL_PATH/$f" ]; then pass "$f"; else fail "缺少 $MODEL_PATH/$f"; fi
  done
else
  fail "权重目录不存在：$MODEL_PATH"
fi

# ---- 6. 权重 sha（可选）----
echo "[6] 权重 sha256（--verify-sha 时校验）"
if [ "$VERIFY_SHA" = "1" ]; then
  if [ -f "$MODEL_PATH/model.safetensors" ]; then
    echo "  校验 model.safetensors（8.7GB，约 10~15 秒）..."
    if echo "$EXPECT_SHA256  $MODEL_PATH/model.safetensors" | sha256sum -c --quiet - 2>/dev/null; then
      pass "sha256 匹配 ${EXPECT_SHA256:0:16}…"
    else
      fail "sha256 不匹配，拒绝上机"
    fi
  else
    fail "model.safetensors 不存在，无法校验 sha"
  fi
else
  pass "跳过（默认快速模式；要校验加 --verify-sha）"
fi

# ---- 7. 显存 ----
echo "[7] 显存"
if command -v nvidia-smi >/dev/null 2>&1; then
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')"
  if [ -n "$free_mb" ]; then
    if [ "$free_mb" -ge 9000 ]; then
      pass "空闲显存 ${free_mb}MB（>= 9000MB）"
    else
      warn "空闲显存 ${free_mb}MB < 9000MB（pi05 lite 需约 7GB，可能不够）"
    fi
  else
    warn "无法读取显存（nvidia-smi 输出异常）"
  fi
else
  warn "未找到 nvidia-smi（无 NVIDIA GPU 或驱动异常）"
fi

# ---- 8. 运行依赖文件 ----
echo "[8] 运行依赖（lite 包装器 / 摆位入口 / 位姿表）"
if [ -f "$LITE_WRAPPER" ]; then pass "pi05 lite: $LITE_WRAPPER"; else fail "缺少 pi05 lite：$LITE_WRAPPER"; fi
if [ -f "$PRIME_ENTRY" ]; then pass "摆位入口: $PRIME_ENTRY"; else fail "缺少摆位入口：$PRIME_ENTRY"; fi
if [ -f "$POSES" ]; then pass "位姿表  : $POSES"; else fail "缺少位姿表：$POSES"; fi

# ---- 汇总 ----
echo "=========================================================="
echo "结果：PASS（通过） FAIL=$FAIL  WARN=$WARN"
if [ "$FAIL" -eq 0 ]; then
  echo "✅ 自检通过，可以上机"
  [ "$WARN" -gt 0 ] && echo "   ⚠️  有 $WARN 项告警，请按需处理"
  exit 0
fi
echo "❌ 自检未通过，请先解决 FAIL 项"
exit 1
