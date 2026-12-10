#!/bin/bash
# 手动引导录制（单 B601-RS 从臂，无主臂）：手推从臂，记录关节状态 + 相机
#
# 与 02_record.sh / 06_record_*.sh 的区别：
#   那些是"主臂 → 从臂跟随"遥操作；本脚本不给主臂，直接把从臂当示教臂：
#   从臂不进位置锁定（MIT kp=0 + 小阻尼 + 重力补偿），用手推着走，边推边记关节角。
#
# 为什么不能彻底失能：
#   B601-RS 驱动失能后不回传反馈（lerobot_robot_seeed_b601 的 configure() 注释：
#   "使能前原始角度: NA（失能无反馈，读不到属正常）"）。读不到角度就无法记录，
#   所以默认是"零刚度"而不是"断电失能"：电机托住自重、只回传状态，不锁定位置。
#   若坚持真正失能，用 --mode free（脚本会先探测反馈，读不到直接退出）。
#
# 数据可回放：
#   action 直接存当前 observation.state（同一坐标系、同一帧），回放时按位置控制
#   复现这条手推轨迹；joint_directions / 端口 / 机器人类型必须与录制时一致。
#
# 用法：
#   bash self_scripts/b601_single/07_record_hand_guided.sh \
#     --prompt "Use the gripper tip to select Americano and press the Start button ..."
#   bash self_scripts/b601_single/07_record_hand_guided.sh --episodes 20 \
#     --prompt "..."
#   bash self_scripts/b601_single/07_record_hand_guided.sh --resume b601_hand_guided_20261126_101500 \
#     --episodes 5 --prompt "..."
#
# 按键：Enter=开始 | n/→=保存本集 | r/←=丢弃本集 | q/Esc=退出

set -e
set -o pipefail

HERE="$(dirname "$(readlink -f "$0")")"
_B601_ENV="$HERE/../b601_common/_env.sh"
[ -f "$_B601_ENV" ] && . "$_B601_ENV"

RECORDER="$HERE/07_record_hand_guided.py"
FOLLOWER_PORT="${B601_FOLLOWER_PORT:-can0}"
FOLLOWER_ID="${B601_FOLLOWER_ID:-follower}"
ADAPTER="${B601_FOLLOWER_ADAPTER:-socketcan}"
DATA_ROOT="${B601_DATA_ROOT:-$HOME/b601_data}"
JOINT_DIRECTIONS="${B601_JOINT_DIRECTIONS:-$B601_JOINT_DIRECTIONS_DEFAULT}"

if [ ! -f "$RECORDER" ]; then
  echo "❌ 缺少录制脚本：$RECORDER"
  exit 1
fi

# ==================== 环境检查 ====================
if ! command -v python >/dev/null 2>&1 || ! python -c "import lerobot" >/dev/null 2>&1; then
  echo "未找到可用的 lerobot python，尝试激活环境..."
  for base in "$HOME/dev/miniforge3" "$HOME/miniforge3" "$HOME/anaconda3" /opt/conda; do
    if [ -f "$base/etc/profile.d/conda.sh" ]; then
      . "$base/etc/profile.d/conda.sh"
      conda activate lerobot 2>/dev/null && break
      conda activate lerobot_b601 2>/dev/null && break
    fi
  done
fi
if ! python -c "import lerobot, lerobot_robot_seeed_b601" >/dev/null 2>&1; then
  echo "❌ python 环境不可用（需要 lerobot + lerobot_robot_seeed_b601）"
  echo "   当前 python：$(command -v python || echo 无)"
  exit 1
fi

# ==================== 从臂 CAN ====================
if ! ip link show "$FOLLOWER_PORT" >/dev/null 2>&1; then
  echo "❌ $FOLLOWER_PORT 不存在（PCAN-USB 是否插好？）"
  exit 1
fi
echo "♻️  复位 $FOLLOWER_PORT（1Mbps）并清空残留 CAN 帧..."
sudo ip link set "$FOLLOWER_PORT" down 2>/dev/null || true
sudo ip link set "$FOLLOWER_PORT" type can bitrate 1000000 || {
  echo "❌ 配置 $FOLLOWER_PORT 失败（是否被其它进程占用？）"; exit 1;
}
sudo ip link set "$FOLLOWER_PORT" up
sleep 0.5
command -v candump >/dev/null 2>&1 && { timeout 0.3 candump "$FOLLOWER_PORT" >/dev/null 2>&1 || true; }
if ! ip link show "$FOLLOWER_PORT" 2>/dev/null | grep -q "state UP"; then
  echo "❌ $FOLLOWER_PORT 未 UP"
  exit 1
fi

# ==================== 校准文件 ====================
CALIB="$HOME/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_follower/${FOLLOWER_ID}.json"
if [ ! -f "$CALIB" ]; then
  echo "❌ 缺少从臂校准文件：$CALIB"
  echo "   请先运行 self_scripts/b601_common/02_follower_calibration.sh"
  exit 1
fi
echo "✅ 从臂校准：$CALIB"

# ==================== 相机 ====================
# 与 b601_cameras_json() 同一套角色→序列号规则，只是改成 --camera role=path 传给 python
CAM_ARGS=()
for role in ${B601_CAM_ROLES:-hand front top}; do
  serial="$(b601_cam_serial "$role")"
  [ -z "$serial" ] && { echo "⚠️  $role 未配置序列号，本次不采该视角"; continue; }
  path="$(b601_cam_path "$serial" || true)"
  [ -z "$path" ] && { echo "⚠️  $role 的相机 $serial 不在线，本次不采该视角"; continue; }
  CAM_ARGS+=(--camera "$role=$path")
done
if [ "${#CAM_ARGS[@]}" -eq 0 ]; then
  echo "❌ 没有任何可用相机（/dev/v4l/by-id）"
  exit 1
fi
echo "✅ 相机：$(printf '%s ' "${CAM_ARGS[@]}")"

mkdir -p "$DATA_ROOT"

echo ""
echo "=========================================="
echo "手动引导录制（零刚度可手推 / 无主臂）"
echo "=========================================="
echo "从臂：$FOLLOWER_PORT（id=$FOLLOWER_ID, adapter=$ADAPTER）"
echo "数据根：$DATA_ROOT"
echo "方向修正：$JOINT_DIRECTIONS"
echo ""
echo "⚠️  开始后从臂不锁定位置、可手推；退出时默认直接失能变软（先用手扶住）。"
echo "    需要退出自动回零位时，加 --safe-zero-on-exit。"
echo ""
read -p "确认夹爪内无物体、周围无障碍，按 ENTER 连接从臂（Ctrl+C 取消）..." _dummy

exec python "$RECORDER" \
  --port "$FOLLOWER_PORT" \
  --can-adapter "$ADAPTER" \
  --follower-id "$FOLLOWER_ID" \
  --data-root "$DATA_ROOT" \
  --joint-directions "$JOINT_DIRECTIONS" \
  --cam-width "${B601_CAM_WIDTH:-640}" \
  --cam-height "${B601_CAM_HEIGHT:-480}" \
  --cam-fourcc "${B601_CAM_FOURCC:-MJPG}" \
  --fps "${B601_CAM_FPS:-30}" \
  "${CAM_ARGS[@]}" \
  "$@"
