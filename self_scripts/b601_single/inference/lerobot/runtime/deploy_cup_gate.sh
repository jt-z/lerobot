#!/bin/bash
# 阶段一视觉判定（cup_gate）生产部署预检 + 离线自检。
#
# 检查内容：
#   1. Python 环境（默认 lerobot_b601）
#   2. torch / transformers / PIL / numpy 版本与 CUDA
#   3. GPU 显存（判定模型约 1.2GB；agent 已占显存时看剩余）
#   4. 模型目录与权重文件
#   5. agent 健康状态与 cup_gate 支持情况；agent 不在时检查 front 相机
#   6. 用数据集里带标签的 A1/C 帧跑 6 个 episode 的离线回归
#
# 用法：
#   bash deploy_cup_gate.sh                     # 全量预检 + 自检
#   bash deploy_cup_gate.sh --skip-selftest     # 只做环境/模型/相机预检
#   bash deploy_cup_gate.sh --skip-camera       # 无相机/CI 环境下预检
#   bash deploy_cup_gate.sh --dataset /path/to/dataset --strict
#
# 退出码：0 = 全部通过；1 = 有失败项；2 = 参数错误。

set -u

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${B601_PYTHON:-$HOME/dev/miniforge3/envs/lerobot_b601/bin/python}"
DATASET="${B601_COFFEE_DATASET:-/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510}"
SOCKET="${B601_AGENT_SOCKET:-$HOME/dev/lerobot/self_scripts/_logs/coffee_agent.sock}"
SELFTEST=1
STRICT=0
CHECK_CAMERA=1

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-selftest) SELFTEST=0; shift ;;
    --skip-camera) CHECK_CAMERA=0; shift ;;
    --strict) STRICT=1; shift ;;
    --dataset) DATASET="${2:-}"; shift 2 ;;
    --python) PY="${2:-}"; shift 2 ;;
    --socket) SOCKET="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "❌ 未知参数：$1"; exit 2 ;;
  esac
done

FAIL=0
WARN=0
ok()   { echo "  ✅ $*"; }
bad()  { echo "  ❌ $*"; FAIL=$((FAIL + 1)); }
warn() { echo "  ⚠️  $*"; WARN=$((WARN + 1)); }

resolve_front_camera() {
  if [ -n "${B601_AGENT_CAM_FRONT:-}" ]; then printf '%s' "$B601_AGENT_CAM_FRONT"; return 0; fi
  if [ -n "${B601_CUP_GATE_CAMERA:-}" ]; then printf '%s' "$B601_CUP_GATE_CAMERA"; return 0; fi
  ( set +u; source "$HERE/../_common.sh" >/dev/null 2>&1; printf '%s' "${B601_CAM_FRONT_DEV:-}" )
}

echo "=========================================="
echo "cup_gate 部署预检"
echo "=========================================="
echo "脚本目录：$HERE"
echo "Python  ：$PY"
echo "数据集  ：$DATASET"
echo "agent   ：$SOCKET"
echo ""

echo "[1/6] Python 环境"
if [ -x "$PY" ]; then
  ok "$("$PY" -V 2>&1)"
else
  bad "Python 不存在：$PY（用 --python 或 B601_PYTHON 指定）"
fi

echo "[2/6] 依赖与 CUDA"
if [ -x "$PY" ]; then
  if "$PY" - <<'PY'
import sys
import numpy
import PIL
import torch
import transformers

print(f"  torch={torch.__version__} transformers={transformers.__version__} "
      f"numpy={numpy.__version__} pillow={PIL.__version__}")
print(f"  cuda_available={torch.cuda.is_available()} "
      f"devices={torch.cuda.device_count()}")
sys.exit(0 if torch.cuda.is_available() else 1)
PY
  then
    ok "torch / transformers / CUDA 可用"
  else
    bad "torch / transformers / CUDA 检查未通过"
  fi
fi

echo "[3/6] GPU 显存"
if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  if [[ "$free_mib" =~ ^[0-9]+$ ]]; then
    if [ "$free_mib" -ge 2048 ]; then
      ok "$name 空闲 ${free_mib}MiB（判定约需 1.2GB）"
    elif [ "$free_mib" -ge 1024 ]; then
      warn "$name 空闲 ${free_mib}MiB，偏紧（建议先停掉空闲服务再上机）"
    else
      bad "$name 空闲 ${free_mib}MiB，不足以加载判定模型"
    fi
  else
    warn "读不到显存信息"
  fi
else
  bad "没有 nvidia-smi，无法确认 GPU"
fi

echo "[4/6] 模型"
if [ -x "$PY" ]; then
  if model_path="$("$PY" - "$HERE" "${B601_CUP_GATE_MODEL:-}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import cup_gate

path = cup_gate.resolve_model_path(sys.argv[2] or None)
weights = list(path.glob("*.safetensors"))
if not weights:
    raise SystemExit(f"缺少 *.safetensors：{path}")
print(f"{path}（{sum(p.stat().st_size for p in weights) / 1e9:.2f}GB）")
PY
  )"; then
    ok "SmolVLM2-500M：$model_path"
  else
    bad "模型不可用（B601_CUP_GATE_MODEL 或 HF 缓存）"
  fi
fi

echo "[5/6] agent / 相机"
AGENT_ONLINE=0
if [ "$CHECK_CAMERA" = "0" ]; then
  warn "已按 --skip-camera 跳过（仅做离线/CI 预检时使用）"
elif [ -x "$PY" ] && "$PY" "$HERE/agent_health.py" --socket "$SOCKET" --quiet 2>/dev/null; then
  AGENT_ONLINE=1
  health="$("$PY" "$HERE/agent_health.py" --socket "$SOCKET" --json 2>/dev/null)"
  gate_state="$(printf '%s' "$health" | "$PY" -c '
import json, sys
msg = json.load(sys.stdin)
g = msg.get("cup_gate")
if g is None:
    print("missing")
else:
    print(("enabled" if g.get("enabled") else "disabled") + ":" + ("loaded" if g.get("loaded") else "lazy"))
' 2>/dev/null)"
  case "$gate_state" in
    enabled:*)
      ok "agent 在线，cup_gate 已启用（${gate_state#enabled:}）" ;;
    disabled:*)
      warn "agent 在线，但 B601_CUP_GATE=0（判定被关闭）" ;;
    missing*)
      bad "agent 在线但仍是旧版本（health 无 cup_gate 字段）：请重启 agent" ;;
    *)
      warn "agent 在线，但读不到 cup_gate 状态" ;;
  esac
else
  cam="$(resolve_front_camera)"
  if [ -n "$cam" ] && [ -e "$cam" ]; then
    ok "agent 未运行；front 相机就绪：$cam（会走 --camera 回退）"
  elif [ -n "$cam" ]; then
    bad "agent 未运行，front 相机不存在：$cam"
  else
    bad "agent 未运行，也解析不到 front 相机"
  fi
fi

echo "[6/6] 离线自检（数据集带标签帧）"
if [ "$SELFTEST" = "0" ]; then
  warn "已按 --skip-selftest 跳过"
elif [ ! -f "$DATASET/meta/info.json" ]; then
  bad "数据集不存在：$DATASET"
elif [ ! -x "$PY" ]; then
  bad "没有 Python，跳过自检"
else
  if "$PY" "$HERE/cup_gate.py" --self-test --dataset "$DATASET" \
      --model "${B601_CUP_GATE_MODEL:-}" --frames "${B601_CUP_GATE_FRAMES:-5}"; then
    ok "离线自检通过（A1 末帧 / A1 首帧 / C 末帧）"
  else
    bad "离线自检未通过，先别上生产"
  fi
fi

echo ""
echo "=========================================="
if [ "$FAIL" -eq 0 ] && { [ "$STRICT" = "0" ] || [ "$WARN" -eq 0 ]; }; then
  echo "✅ 预检通过（warn=$WARN）"
  echo ""
  echo "上机步骤："
  echo "  1) 重启常驻 agent 让新代码生效："
  echo "     bash \"$HERE/run_coffee_agent.sh\""
  echo "     或 systemctl --user restart coffee-agent"
  echo "  2) 跑一次阶段一："
  echo "     bash \"$HERE/run_subtask.sh\" A1 --policy pi05 --yes"
  echo "  3) 关闭自动判定（排障时）：B601_CUP_GATE=0 bash run_subtask.sh A1 ..."
  echo "=========================================="
  exit 0
else
  echo "❌ 预检失败：$FAIL 项失败，$WARN 项警告（--strict 时警告也算失败）"
  echo "=========================================="
  exit 1
fi
