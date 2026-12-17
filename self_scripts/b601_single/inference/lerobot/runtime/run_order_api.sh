#!/bin/bash
# 启动咖啡订单 HTTP 接口（状态机编排 + 多阶段 ROI 检测）。
#
# 依赖：常驻 coffee agent 已在跑（bash run_coffee_agent.sh），本接口只做上层编排。
#
# 用法：
#   bash run_order_api.sh                        # 默认端口 8770，接默认 agent socket / 权重
#   PORT=9000 bash run_order_api.sh              # 换端口
#   DRY_RUN=1 bash run_order_api.sh              # 只打印计划，不动机器人（联调接口用）
#
# 收单示例：
#   curl -X POST localhost:8770/order -H 'Content-Type: application/json' \
#     -d '{"drink":"espresso","volume":"small","bean":1,"area":2}'

set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# 与训练同版本的 lerobot（0.6.2）；phase_gate / order_fsm 会 import lerobot.cameras
_B601_ENV_BIN="$HOME/dev/miniforge3/envs/lerobot_b601/bin"
if [ -x "$_B601_ENV_BIN/python" ]; then
  export PATH="$_B601_ENV_BIN:$PATH"
fi

export B601_ORDER_API_PORT="${PORT:-8770}"
export B601_AGENT_SOCKET="${B601_AGENT_SOCKET:-$HOME/dev/lerobot/self_scripts/_logs/coffee_agent.sock}"
export B601_ORDER_MODEL="${B601_ORDER_MODEL:-$HOME/pi05_bf16/coffee_mix5ds_12k}"

ARGS=(--port "$B601_ORDER_API_PORT" --socket "$B601_AGENT_SOCKET" --ckpt "$B601_ORDER_MODEL")
[ "${DRY_RUN:-0}" = "1" ] && ARGS+=(--dry-run)

exec python "$HERE/order_api.py" "${ARGS[@]}" "$@"
