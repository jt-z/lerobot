# coffee12k 逐任务测试清单（TASK_ID × 建议时长）

前置（每次开跑前都可以先只看计划，不动机器人）：

    cd ~/dev/lerobot/self_scripts/b601_single/inference/lerobot
    PRIME_DRY=1 TASK_ID=<N> ./run_pi05_coffee12k.sh

正式跑（PRIME=1 默认自动摆位；DURATION 到了自动退出）：

## 第一批：数据足、动作短（先验链路）
    TASK_ID=10 DURATION=60  ./run_pi05_coffee12k.sh   # Start 键      10 集
    TASK_ID=2  DURATION=60  ./run_pi05_coffee12k.sh   # Espresso 键   61 集
    TASK_ID=0  DURATION=60  ./run_pi05_coffee12k.sh   # Lungo 键      60 集
    TASK_ID=1  DURATION=60  ./run_pi05_coffee12k.sh   # Americano 键  40 集

## 第二批：杯量 / 豆量（各 6 集，预期最容易飘）
    TASK_ID=6  DURATION=75  ./run_pi05_coffee12k.sh   # 杯量 M        6 集
    TASK_ID=4  DURATION=75  ./run_pi05_coffee12k.sh   # 杯量 S        6 集
    TASK_ID=7  DURATION=75  ./run_pi05_coffee12k.sh   # 杯量 L        6 集
    TASK_ID=5  DURATION=90  ./run_pi05_coffee12k.sh   # 豆量 1        6 集
    TASK_ID=8  DURATION=90  ./run_pi05_coffee12k.sh   # 豆量 2        6 集
    TASK_ID=9  DURATION=90  ./run_pi05_coffee12k.sh   # 豆量 3        6 集

## 跳过
    # TASK_ID=3  Latte 键 —— 只有 1 集 / 164 帧，别用它判断模型

## 第三批：全流程（每组合 5 集，单集 8.4k–11.4k 帧 ≈ 56–76 s）
    TASK_ID=11 DURATION=240 ./run_pi05_coffee12k.sh   # Espresso / Small  / 豆1
    TASK_ID=12 DURATION=240 ./run_pi05_coffee12k.sh   # Espresso / Medium / 豆2
    TASK_ID=13 DURATION=240 ./run_pi05_coffee12k.sh   # Espresso / Large  / 豆3
    TASK_ID=14 DURATION=240 ./run_pi05_coffee12k.sh   # Espresso / Medium / 豆1
    TASK_ID=15 DURATION=240 ./run_pi05_coffee12k.sh   # Espresso / Small  / 豆3
    TASK_ID=16 DURATION=240 ./run_pi05_coffee12k.sh   # Lungo    / Small  / 豆1
    TASK_ID=17 DURATION=240 ./run_pi05_coffee12k.sh   # Lungo    / Medium / 豆2
    TASK_ID=18 DURATION=240 ./run_pi05_coffee12k.sh   # Lungo    / Large  / 豆3
    TASK_ID=19 DURATION=240 ./run_pi05_coffee12k.sh   # Lungo    / Large  / 豆2
    TASK_ID=20 DURATION=240 ./run_pi05_coffee12k.sh   # Lungo    / Small  / 豆2
    TASK_ID=21 DURATION=240 ./run_pi05_coffee12k.sh   # Americano/ Small  / 豆1
    TASK_ID=22 DURATION=240 ./run_pi05_coffee12k.sh   # Americano/ Medium / 豆2
    TASK_ID=23 DURATION=240 ./run_pi05_coffee12k.sh   # Americano/ Large  / 豆3
    TASK_ID=24 DURATION=240 ./run_pi05_coffee12k.sh   # Americano/ Medium / 豆3

## 运行中/收尾
- 中途停：Ctrl+C（臂保持当前姿态；下一个任务靠 PRIME 自己走过去）
- 单关节跨度 > PRIME_MAX_DELTA（默认 90°）会拒执行：确认无误加 PRIME_MAX_DELTA=120 或先手摆
- 日志：~/dev/lerobot/self_scripts/_logs/inference_b601_pi05_coffee12k_<时间>.log
- 判据：面板灯/出液、杯量/豆量数字变化、Start 是否触发；不是 MAE
