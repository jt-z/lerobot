#!/usr/bin/env bash
# 启动 B601 咖啡机操作台 GUI（供 XDG autostart / 手动调用）。
set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=/dev/null
[ -f "$HERE/deploy.env" ] && source "$HERE/deploy.env"
export B601_ENV_BIN="${B601_ENV_BIN:-$HOME/dev/miniforge3/envs/lerobot_b601/bin}"

exec "${B601_ENV_BIN}/python" "$HERE/coffee_gui.py"
