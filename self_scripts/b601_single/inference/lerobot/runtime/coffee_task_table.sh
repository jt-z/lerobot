#!/bin/bash
# coffee_expo 六子任务唯一任务表：prompt / ACT 权重 / pi0.5 权重 / replay episode 解析。
#
# 被 run_subtask.sh、run_coffee.sh、run_act_task.sh 与各 run_act_<ID>.sh source。
# 这里只定义函数和默认值，不检查硬件、不打印、不执行。
#
# ⚠️ prompt 必须与数据集 meta/tasks.parquet 逐字一致（含大小写与句号）。
#    数据集默认：/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510（250 集 / 6 任务）

COFFEE_TASK_IDS="A1 B1 B2 C1 C2 C3"

# ACT 权重根目录：1124/1125 新场景咖啡机，六任务各一份 pretrained_model。
# 单任务可用环境变量覆盖：B601_ACT_CKPT_C1=/path/to/pretrained_model
COFFEE_ACT_ROOT="${B601_ACT_ROOT:-$HOME/1125_act_pi05/new_act}"

# pi0.5：250 集 run 的 15k 权重一份覆盖 6 个任务（切换只换 prompt）。
# 旧 12k / 9k（expo012000_250ep / expo009000_250ep）已备份到 ~/weights_bak_20261125_old；
# 102 集旧 run 的 expo008000 / expo012000（无 _250ep 后缀）只训了 4 个任务，别混。
COFFEE_PI05_MODEL="${B601_PI05_MODEL:-$HOME/1125_act_pi05/expo015000_250ep}"
COFFEE_PI05_SHA="${B601_PI05_EXPECT_SHA:-41aeb8acd057b32aa955eddbe0d5c3921b6205b82a24247ff0f84d874d922af3}"

coffee_task_valid() {
  case " $COFFEE_TASK_IDS " in
    *" $1 "*) return 0 ;;
  esac
  return 1
}

coffee_task_prompt() {
  case "$1" in
    A1) echo "Pick up an empty paper cup from the cup dispenser and place it on the silver drip tray under the coffee machine spout. Return to the home pose." ;;
    B1) echo "Use the gripper tip to select Hot Water and press the Start button to dispense hot water into the cup using the current preset settings. Return to the home pose." ;;
    B2) echo "Use the gripper tip to select Americano and press the Start button to brew coffee into the cup using the current preset settings. Return to the home pose." ;;
    C1) echo "Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 1. Return to the home pose." ;;
    C2) echo "Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 2. Return to the home pose." ;;
    C3) echo "Pick up the filled cup from the silver drip tray under the coffee machine spout and place it in cup placement area 3. Return to the home pose." ;;
    *) return 1 ;;
  esac
}

# ACT 权重目录（pretrained_model）。250 集 run，六任务各一份；C3 只有 10 集/800 步，最不可靠。
coffee_task_act_ckpt() {
  case "$1" in
    A1) echo "${B601_ACT_CKPT_A1:-$COFFEE_ACT_ROOT/act_250ep_empty2tray_007600}" ;;
    B1) echo "${B601_ACT_CKPT_B1:-$COFFEE_ACT_ROOT/act_250ep_hotwater_003500}" ;;
    B2) echo "${B601_ACT_CKPT_B2:-$COFFEE_ACT_ROOT/act_250ep_americano_003500}" ;;
    C1) echo "${B601_ACT_CKPT_C1:-$COFFEE_ACT_ROOT/act_250ep_cup2area1_002900}" ;;
    C2) echo "${B601_ACT_CKPT_C2:-$COFFEE_ACT_ROOT/act_250ep_cup2area2_003300}" ;;
    C3) echo "${B601_ACT_CKPT_C3:-$COFFEE_ACT_ROOT/act_250ep_cup2area3_000800}" ;;
    *) return 1 ;;
  esac
}

coffee_task_step_info() {
  case "$1" in
    A1) echo "step 007600 / 7600（last）" ;;
    B1) echo "step 003500 / 3500（last）" ;;
    B2) echo "step 003500 / 3500（last）" ;;
    C1) echo "step 002900 / 2900（last）" ;;
    C2) echo "step 003300 / 3300（last）" ;;
    C3) echo "step 000800 / 800（last，仅 10 集）" ;;
    *) echo "unknown" ;;
  esac
}

coffee_task_default_dataset() {
  echo "${B601_COFFEE_DATASET:-/home/jt/b601_data/b601_pi05_coffee_expo_20261118_181510}"
}

# 人工指定的默认 replay episode，优先于下面按 prompt 自动取中间集。
coffee_task_fixed_episode() {
  case "$1" in
    A1) echo 186 ;;
    B1) echo 205 ;;
    B2) echo 256 ;;
    C1) echo 233 ;;
    C2) echo 227 ;;
    *) return 1 ;;
  esac
}

# 按 prompt 在数据集里找该任务所有 episode，取中间编号作为默认 replay 目标
# （中间批次通常比最早/最晚的稳定；B1 取中间集的前一集；可用 B601_REPLAY_EPISODE_<ID> 或 --episode 覆盖）。
coffee_task_replay_episode() {
  local task="$1" dataset="${2:-$(coffee_task_default_dataset)}"
  local override_var="B601_REPLAY_EPISODE_${task}"
  local override="${!override_var:-}"
  if [ -n "$override" ]; then
    echo "$override"
    return 0
  fi
  local fixed
  if fixed="$(coffee_task_fixed_episode "$task")"; then
    echo "$fixed"
    return 0
  fi
  local back=0
  [ "$task" = "B1" ] && back=1
  python - "$dataset" "$(coffee_task_prompt "$task")" "$back" <<'PY'
import glob
import sys

# 只读两列做匹配，不用 pandas：pandas 逐行取字符串块退出时会 abort
# （terminate called without an active exception，rc=134），pyarrow 直接读列没有这个问题。
import pyarrow.parquet as pq

root, prompt, back = sys.argv[1], sys.argv[2], int(sys.argv[3])
matches = []
for path in sorted(glob.glob(root + "/meta/episodes/**/*.parquet", recursive=True)):
    table = pq.read_table(path, columns=["episode_index", "tasks"])
    for ep, tasks in zip(table.column("episode_index").to_pylist(),
                         table.column("tasks").to_pylist()):
        if prompt in (tasks or ()):
            matches.append(int(ep))
if not matches:
    sys.exit(1)
matches.sort()
idx = max(len(matches) // 2 - back, 0)
print(matches[idx])
PY
}
