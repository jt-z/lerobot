#!/bin/bash
# 单子任务统一入口 v2：run_subtask_v2.sh <子任务名> [选项]
#
# 与旧 run_subtask.sh（A1/B1/B2/C1/C2/C3 旧 expo 命名）的差异：
#   * 子任务换成新划分：放置杯子 / 选择饮品 / 选水量 / 咖啡浓度 / 按 Start / 放杯子，
#     底层用 touch 11 子技能 + full_order 14 组合的 prompt + coffee_mix5ds_12k 新模型。
#   * 不做「动作 + 检测」的 shell 特判，也不带操作员按键判定——动作执行和逐阶段
#     phase_gate 检测全部交给 order_fsm.py（复用 Subtask 抽象 + 常驻 agent）。
#
# 子任务名两种粒度（同一执行器，`python order_fsm.py --list-subtasks` 可看全表）：
#   阶段名   place_cup select_drink set_volume set_bean press_start wait_brew place_area
#   touch短名 espresso latte lungo americano vol_s vol_m vol_l bean1 bean2 bean3
#            start pick_cup place_down
#
# 退出码（与旧脚本一致的稳定契约）：
#   0 成功 · 2 阶段检测失败 · 3 超时 · 4 后端/环境/参数错误 · 130 人为中止
# 结果同时写入 $HOME/dev/lerobot/self_scripts/_logs/subtask_v2_last.json
#
# 选项：
#   --drink espresso|lungo|americano|latte|hot_water   select_drink/press_start/start 用
#   --volume small|medium|large                        set_volume 用
#   --bean 1|2|3                                       set_bean 用
#   --area 1|2|3                                       place_area 用
#   --ckpt PATH                                        覆盖权重目录（默认 coffee_mix5ds_12k）
#   --policy pi05|act                                  执行策略，默认 pi05
#   --timeout 40                                       子任务最长执行秒数（默认 40；6 个动作阶段有内置固定时长，此值仅作兜底）
#   --retry 2                                          阶段检测失败重试上限，默认 2
#   --brew-wait SEC                                    wait_brew 萃取等待（>0 覆盖默认）
#   --status-file PATH                                 自定义结果 JSON 路径
#   --dry-run                                          只打印计划，不动机器人
#   --json                                             只打印结果 JSON
#
# 示例：
#   bash run_subtask_v2.sh place_cup --dry-run
#   bash run_subtask_v2.sh select_drink --drink lungo
#   bash run_subtask_v2.sh set_volume --volume large
#   bash run_subtask_v2.sh bean2
#   bash run_subtask_v2.sh place_area --area 2
#
# 常驻 agent：非 dry-run 时自动检测 B601_AGENT_SOCKET（默认 _logs/coffee_agent.sock）
# 是否连通；未启动会询问是否后台拉起 run_coffee_agent.sh。也可手动：
#   bash run_coffee_agent.sh   或   systemctl --user start coffee-agent

set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG_DIR="$HOME/dev/lerobot/self_scripts/_logs"
DEFAULT_STATUS_FILE="$LOG_DIR/subtask_v2_last.json"

FSM="$HERE/order_fsm.py"
PY="${B601_PY:-$HOME/dev/miniforge3/envs/lerobot_b601/bin/python}"

# 常驻 agent 的 unix socket（与 order_fsm.py / run_coffee_agent.sh 同一默认路径）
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

NAME=""
MODEL="${B601_ORDER_MODEL:-$HOME/pi05_bf16/coffee_mix5ds_12k}"
POLICY="pi05"
DRINK="espresso"
VOLUME="medium"
BEAN=1
AREA=1
TIMEOUT=40
RETRY=2
BREW_WAIT=""
STATUS_FILE=""
DRY_RUN=0
JSON=0

while [ $# -gt 0 ]; do
  case "$1" in
    --drink) DRINK="${2:-}"; shift 2 ;;
    --volume) VOLUME="${2:-}"; shift 2 ;;
    --bean) BEAN="${2:-}"; shift 2 ;;
    --area) AREA="${2:-}"; shift 2 ;;
    --ckpt|--model) MODEL="${2:-}"; shift 2 ;;
    --policy) POLICY="${2:-}"; shift 2 ;;
    --timeout) TIMEOUT="${2:-}"; shift 2 ;;
    --retry) RETRY="${2:-}"; shift 2 ;;
    --brew-wait) BREW_WAIT="${2:-}"; shift 2 ;;
    --status-file) STATUS_FILE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --json) JSON=1; shift ;;
    -h|--help) sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "❌ 未知选项：$1"; exit 4 ;;
    *)
      if [ -z "$NAME" ]; then
        NAME="$1"
      else
        echo "❌ 多余参数：$1"; exit 4
      fi
      shift
      ;;
  esac
done

if [ -z "$NAME" ]; then
  echo "用法: bash run_subtask_v2.sh <子任务名> [--drink/--volume/--bean/--area ...]"
  echo "可用子任务：python order_fsm.py --list-subtasks"
  exit 4
fi
case "$POLICY" in
  pi05|act) ;;
  *) echo "❌ 未知策略：$POLICY（可用：pi05 / act）"; exit 4 ;;
esac
if ! [[ "$TIMEOUT" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "❌ --timeout 必须是数字：$TIMEOUT"; exit 4
fi
if ! [[ "$RETRY" =~ ^[0-9]+$ ]]; then
  echo "❌ --retry 必须是非负整数：$RETRY"; exit 4
fi

if [ "$DRY_RUN" != "1" ] && [ ! -f "$MODEL/model.safetensors" ]; then
  echo "❌ 模型不存在：$MODEL"
  echo "   可用 --ckpt PATH 或 B601_ORDER_MODEL 覆盖（默认 ~/pi05_bf16/coffee_mix5ds_12k）"
  exit 4
fi

# 非 dry-run：自动检测常驻 agent，未启动则询问是否后台拉起（免手动查看状态）
if [ "$DRY_RUN" != "1" ] && ! agent_alive; then
  echo "⚠️ 未检测到常驻 agent（socket: $SOCKET）"
  _ans=""
  read -r -p "是否现在后台启动常驻 agent？[y/N] " _ans || true
  case "$_ans" in
    [Yy]|[Yy][Ee][Ss])
      echo "启动中：nohup bash run_coffee_agent.sh（日志 $LOG_DIR/coffee_agent_nohup.log）"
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

CMD=("$PY" "$FSM" --subtask "$NAME"
     --drink "$DRINK" --volume "$VOLUME" --bean "$BEAN" --area "$AREA"
     --ckpt "$MODEL" --policy "$POLICY" --timeout "$TIMEOUT" --retry "$RETRY"
     --status-file "$STATUS_FILE")
[ -n "$BREW_WAIT" ] && CMD+=(--brew-wait "$BREW_WAIT")
[ "$DRY_RUN" = "1" ] && CMD+=(--dry-run)
[ "$JSON" = "1" ] && CMD+=(--json)

echo "=========================================="
echo "子任务 $NAME（policy=$POLICY，上限 ${TIMEOUT}s，重试 ${RETRY}）"
echo "模型：$MODEL"
echo "参数：drink=$DRINK volume=$VOLUME bean=$BEAN area=$AREA"
echo "结果文件：$STATUS_FILE"
echo "=========================================="

"${CMD[@]}"
exit $?
