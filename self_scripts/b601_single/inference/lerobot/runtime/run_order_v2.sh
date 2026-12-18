#!/bin/bash
# 完整订单（多阶段）统一入口 v2：run_order_v2.sh [--order JSON | --drink ... --area ...]
#
# 跑完整咖啡订单流水线。默认跳过杯量/豆量阶段（SET_VOLUME/SET_BEAN 不执行不检测）；
# 加 --with-volume-bean 恢复这两阶段；hot_water 恒跳过杯量/豆量。
#   PLACE_CUP → SELECT_DRINK → [SET_VOLUME → SET_BEAN] → PRESS_START → WAIT_BREW → PLACE_AREA
# 阶段动作与逐阶段 phase_gate 检测全部交给 order_fsm.py（复用 Subtask + 常驻 agent）。
#
# 用法：
#   bash run_order_v2.sh --drink espresso --volume medium --bean 2 --area 1
#   bash run_order_v2.sh --drink hot_water --area 1
#   bash run_order_v2.sh --order '{"drink":"americano","volume":"large","bean":3,"area":2}'
#   bash run_order_v2.sh --order-file /tmp/order.json --dry-run
#
# 退出码（与 order_fsm.py / run_subtask_v2.sh 一致）：
#   0 成功 · 2 阶段检测失败 · 3 超时 · 4 后端/环境/参数错误 · 130 人为中止
# 结果写入 $HOME/dev/lerobot/self_scripts/_logs/order_v2_last.json
#
# 选项：
#   --order JSON          完整订单 JSON（可选字段 retry/timeout_s/brew_wait_s/place_extra_run_s）
#   --order-file PATH     订单 JSON 文件
#   --drink espresso|lungo|americano|latte|hot_water
#   --volume small|medium|large
#   --bean 1|2|3
#   --area 1|2|3
#   --ckpt PATH           覆盖权重目录（默认 coffee_mix5ds_12k）
#   --policy pi05|act     执行策略，默认 pi05
#   --retry N             阶段检测失败重试上限，默认 2
#   --timeout SEC         子任务兜底上限（动作阶段有内置固定时长，此值仅兜底）
#   --brew-wait SEC       萃取等待（>0 覆盖默认出液时长，=0 用饮品默认）
#   --with-volume-bean    不跳过杯量/豆量阶段（默认跳过这两阶段）
#   --status-file PATH    自定义结果 JSON 路径
#   --dry-run             只打印计划，不动机器人
#   --json                只打印结果 JSON
#
# 常驻 agent：非 dry-run 时自动检测 B601_AGENT_SOCKET 是否连通，未启动会询问后台拉起。
# 也可手动：bash run_coffee_agent.sh   或   systemctl --user start coffee-agent

set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG_DIR="$HOME/dev/lerobot/self_scripts/_logs"
DEFAULT_STATUS_FILE="$LOG_DIR/order_v2_last.json"

FSM="$HERE/order_fsm.py"
PY="${B601_PY:-$HOME/dev/miniforge3/envs/lerobot_b601/bin/python}"
SOCKET="${B601_AGENT_SOCKET:-$LOG_DIR/coffee_agent.sock}"

# 检测 agent 是否在跑：socket 文件存在且能连通
agent_alive() {
  [ -S "$SOCKET" ] || return 1
  "$PY" - "$SOCKET" <<'PYEOF' >/dev/null 2>&1
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(1.0)
try:
    s.connect(sys.argv[1])
except OSError:
    sys.exit(1)
s.close()
PYEOF
}

ORDER_JSON=""
ORDER_FILE=""
MODEL="${B601_ORDER_MODEL:-$HOME/pi05_bf16/coffee_mix5ds_12k}"
POLICY="pi05"
DRINK=""
VOLUME=""
BEAN=""
AREA=""
RETRY=""
TIMEOUT=""
BREW_WAIT=""
WITH_VOLUME_BEAN=0
STATUS_FILE=""
DRY_RUN=0
JSON=0

while [ $# -gt 0 ]; do
  case "$1" in
    --order) ORDER_JSON="${2:-}"; shift 2 ;;
    --order-file) ORDER_FILE="${2:-}"; shift 2 ;;
    --drink) DRINK="${2:-}"; shift 2 ;;
    --volume) VOLUME="${2:-}"; shift 2 ;;
    --bean) BEAN="${2:-}"; shift 2 ;;
    --area) AREA="${2:-}"; shift 2 ;;
    --ckpt|--model) MODEL="${2:-}"; shift 2 ;;
    --policy) POLICY="${2:-}"; shift 2 ;;
    --retry) RETRY="${2:-}"; shift 2 ;;
    --timeout) TIMEOUT="${2:-}"; shift 2 ;;
    --brew-wait) BREW_WAIT="${2:-}"; shift 2 ;;
    --with-volume-bean) WITH_VOLUME_BEAN=1; shift ;;
    --status-file) STATUS_FILE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --json) JSON=1; shift ;;
    -h|--help) sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "❌ 未知选项：$1"; exit 4 ;;
    *) echo "❌ 多余参数：$1"; exit 4 ;;
  esac
done

# 组单：优先 --order-file / --order，否则用 --drink 等快速组单
if [ -z "$ORDER_FILE" ] && [ -z "$ORDER_JSON" ]; then
  if [ -n "$DRINK" ]; then
    ORDER_JSON="{\"drink\":\"$DRINK\""
    [ -n "$VOLUME" ] && ORDER_JSON="$ORDER_JSON,\"volume\":\"$VOLUME\""
    [ -n "$BEAN" ] && ORDER_JSON="$ORDER_JSON,\"bean\":$BEAN"
    [ -n "$AREA" ] && ORDER_JSON="$ORDER_JSON,\"area\":$AREA"
    ORDER_JSON="$ORDER_JSON}"
  else
    echo "用法: bash run_order_v2.sh --drink espresso [--volume medium] [--bean 2] [--area 1]"
    echo "   或 bash run_order_v2.sh --order '{\"drink\":\"...\",\"volume\":\"...\",\"bean\":N,\"area\":M}'"
    echo "   或 bash run_order_v2.sh --order-file /tmp/order.json"
    echo "提示：先 --dry-run 看计划；hot_water 会自动跳过杯量/豆量阶段。"
    exit 4
  fi
fi

case "$POLICY" in
  pi05|act) ;;
  *) echo "❌ 未知策略：$POLICY（可用：pi05 / act）"; exit 4 ;;
esac

if [ "$DRY_RUN" != "1" ] && [ ! -f "$MODEL/model.safetensors" ]; then
  echo "❌ 模型不存在：$MODEL"
  echo "   可用 --ckpt PATH 或 B601_ORDER_MODEL 覆盖（默认 ~/pi05_bf16/coffee_mix5ds_12k）"
  exit 4
fi

# 非 dry-run：自动检测常驻 agent，未启动则询问是否后台拉起
if [ "$DRY_RUN" != "1" ] && ! agent_alive; then
  echo "⚠️ 未检测到常驻 agent（socket: $SOCKET）"
  _ans=""
  read -r -p "是否现在后台启动常驻 agent？[y/N] " _ans || true
  case "$_ans" in
    [Yy]|[Yy][Ee][Ss])
      echo "启动中：bash run_coffee_agent.sh（日志 $LOG_DIR/coffee_agent_nohup.log）"
      nohup bash "$HERE/run_coffee_agent.sh" >> "$LOG_DIR/coffee_agent_nohup.log" 2>&1 &
      _i=0
      while ! agent_alive && [ "$_i" -lt 90 ]; do
        sleep 1
        _i=$((_i + 1))
      done
      if ! agent_alive; then
        echo "❌ 等待 agent 就绪超时（90s），请查看日志：$LOG_DIR/coffee_agent_nohup.log" >&2
        exit 4
      fi
      echo "✅ agent 已就绪"
      ;;
    *)
      echo "已取消。可手动启动：bash $HERE/run_coffee_agent.sh  或  systemctl --user start coffee-agent"
      exit 4
      ;;
  esac
fi

mkdir -p "$LOG_DIR"
STATUS_FILE="${STATUS_FILE:-$DEFAULT_STATUS_FILE}"

CMD=("$PY" "$FSM" --ckpt "$MODEL" --policy "$POLICY")
if [ -n "$ORDER_FILE" ]; then
  CMD+=(--order-file "$ORDER_FILE")
else
  CMD+=(--order "$ORDER_JSON")
fi
[ -n "$RETRY" ] && CMD+=(--retry "$RETRY")
[ -n "$TIMEOUT" ] && CMD+=(--timeout "$TIMEOUT")
[ -n "$BREW_WAIT" ] && CMD+=(--brew-wait "$BREW_WAIT")
[ "$WITH_VOLUME_BEAN" = "1" ] && CMD+=(--with-volume-bean)
[ "$DRY_RUN" = "1" ] && CMD+=(--dry-run)
[ "$JSON" = "1" ] && CMD+=(--json)
CMD+=(--status-file "$STATUS_FILE")

echo "=========================================="
echo "完整订单流水线（policy=$POLICY，默认跳过杯量/豆量，--with-volume-bean 可恢复）"
echo "模型：$MODEL"
if [ -n "$ORDER_FILE" ]; then
  echo "订单：$ORDER_FILE"
else
  echo "订单：$ORDER_JSON"
fi
echo "结果文件：$STATUS_FILE"
echo "=========================================="

"${CMD[@]}"
exit $?
