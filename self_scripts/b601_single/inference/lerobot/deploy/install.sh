#!/usr/bin/env bash
# B601 咖啡机交付装机脚本（2 台简单交付）。
#
# 做三件事：
#   1) 校验 deploy 目录关键文件齐全；
#   2) 写 ~/.config/autostart/coffee-gui.desktop —— 图形登录后自动启动操作台 GUI；
#   3) 可选 --with-agent 安装常驻 agent 的 systemd 用户单元（本 v1 默认不用，
#       GUI 直接跑 run_pi05_coffee_mix4ds.sh 子进程；省 14s 冷启动是 Phase2 优化）。
#
# 用法：
#   bash install.sh              # 只装 GUI 自启
#   bash install.sh --with-agent # 额外装常驻 agent 自启
set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
AUTOSTART_DIR="$HOME/.config/autostart"
DESKTOP="$AUTOSTART_DIR/coffee-gui.desktop"

for f in coffee_gui.py preflight.sh order.sh start_gui.sh deploy.env; do
  [ -f "$HERE/$f" ] || { echo "❌ 缺少 $HERE/$f"; exit 1; }
done

mkdir -p "$AUTOSTART_DIR"
cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=B601 咖啡机操作台
Comment=B601 咖啡机客户操作台（开机自动启动）
Exec=/bin/bash "$HERE/start_gui.sh"
Terminal=false
X-GNOME-Autostart-enabled=true
EOF
echo "✅ 已写入 $DESKTOP"

WITH_AGENT=0
[ "${1:-}" = "--with-agent" ] && WITH_AGENT=1
if [ "$WITH_AGENT" = "1" ]; then
  UNIT_SRC="$HERE/../runtime/systemd/coffee-agent.service"
  UNIT_DIR="$HOME/.config/systemd/user"
  [ -f "$UNIT_SRC" ] || { echo "❌ 找不到 $UNIT_SRC"; exit 1; }
  mkdir -p "$UNIT_DIR"
  cp "$UNIT_SRC" "$UNIT_DIR/"
  systemctl --user daemon-reload
  systemctl --user enable --now coffee-agent
  loginctl enable-linger "$USER"
  echo "✅ 常驻 agent 已装入 systemd 用户单元并开机自启"
fi

echo ""
echo "=========================================================="
echo "装机完成。剩余两项需在客户机手动做一次："
echo "  1) 系统设置里开启「自动登录」（上电免输密码进桌面，GUI 才会自启）"
echo "  2) BIOS 设置「上电自动开机」（断电来电自动恢复）"
echo "  3) 自检：bash $HERE/preflight.sh"
echo "=========================================================="
