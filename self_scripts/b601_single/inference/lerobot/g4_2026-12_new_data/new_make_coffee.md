推理脚本已经写好，是独立的新脚本，旧的 run_pi05_coffee_expo.sh / run_pi05_coffee_250ep.sh 一个字没动。权重也传完了 。

一、脚本（kfzbox 上）
  ~/dev/lerobot/self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/
    run_pi05_coffee_touch.sh     ← 新派发器（唯一入口）
    run_pi05_coffee_full.sh      ← 整单 full_order 入口
  ~/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime/
    prime_entry.py               ← 推理进程内的入口包装：connect 之后先摆位，再交给策略
    prime_to_task_pose.py        ← 单独摆位 / --dry-run 看计划（正式流程不再用它连机器人）
    task_start_poses.tsv         ← 11 个任务各自的真实首帧位姿

  一次运行的四步：
    1) TASK → tasks.parquet 原文 prompt，并逐字核对（不一致直接拒跑，会告诉你最近的那条）
    2) TASK → 该任务的真实 episode 首帧位姿（表里带 episode 号）
    3) 摆位在**推理进程内**做（prime_entry.py 当 ENTRY_WRAPPER）：
       connect() 之后、策略跑之前，把臂从零位线性插值到起点（30fps，默认 90 步≈3 秒）
       安全：单关节变化 >90° 拒执行（PRIME_FORCE=1 放开）；夹爪按最短弧；到位打印残差
       为什么不能先单独摆位再起推理：rollout 的 connect() 里 configure() 会
       bus.disable_all() 再 enable_all()，臂停在起点（离零位 40–62°）时这一下会直接掉下来。
       同一进程/同一条 CAN 内做完就没有这个失能窗口。
    4) 摆完立刻进入 base 策略循环（相机 rename_map、lite 包装器、CAN·相机·校准自检全部沿用）
  内置：TASK=latte 会打「只有 1 集，结果不可信」的警告。

  用法：
    ./run_pi05_coffee_touch.sh                      # 打印 11 个任务 + 各自的起点位姿，不动臂
    TASK=lungo DURATION=120 ./run_pi05_coffee_touch.sh
    TASK=espresso PRIME=0 ./run_pi05_coffee_touch.sh # 自己手摆，脚本不碰臂
    PRIME_DRY=1 TASK=bean2 ./run_pi05_coffee_touch.sh # 只核对 prompt/权重/位姿，不连机器人、不起推理

二、已实测（不动机器人）
  PRIME_DRY=1 TASK=lungo 跑通：prompt 逐字通过（task_index=0）→ 权重选到 expo003000_touch
  → 位姿取到 episode 157 的 j0..j6 = -4.86 / -44.65 / -57.50 / 17.64 / -10.85 / -1.01 / -0.11 → 退出。
  真正连 CAN 的那一步我没跑：kfzbox 上还在采集，不想和录制抢 can0。

三、权重
  expo003000_touch 已传到 kfzbox：8.8G，5.97 MB/s，25 分钟，sha256sum -c 通过（model.safetensors: OK）
  目录内记录 sha 6841e65b8ee037592beda0cddaae7e6bbb7aee5aef229735c4a6aa4e8121134f
  训练现在 93%（4,632/5,000），预计 16:40 收；结束后 232 上会自动合并 004000/005000 并用 4 个种子做按任务评估
  脚本默认就优先 ~/pi05_bf16/expo005000_touch，5k 传过来后不用改脚本，直接就是它（现在不存在会自动回落到 3k）

四、上机前建议的顺序
  1. PRIME_DRY=1 TASK=<任务> 先看计划（有位姿数值，可对照现场）
  2. 第一次实跑用 PRIME=0 手摆，确认 prompt/相机/策略链路都对
  3. 再用默认 PRIME=1：把臂放到零位（夹爪闭合）→ 底层提示按 ENTER → 脚本自己摆到起点并直接开跑
  4. 判据是子任务完成（Lungo/Americano/Espresso 灯或出液、杯量/豆量数字变化、Start 是否启动），不是 MAE

一点提醒：现在摆位和推理在同一条 CAN 上、同一个进程里。跑到一半 Ctrl+C，策略循环会先按
return_to_initial_position 平滑回零再断开；中途掉电/拔线还是老规矩——先跑 b601 的 stop，别直接拔 CAN。