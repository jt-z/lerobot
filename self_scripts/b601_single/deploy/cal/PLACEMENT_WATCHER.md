# 并发放杯检测（place_gate watcher）专题

> 主题：放置子任务运行的同时并发检测「杯子是否已放到目标区域」，命中即终止子任务、回零位。
> 关键点：**只看 ROI 判杯，不再依赖夹爪角度**；命中后再让模型继续执行 `extra_run_s` 再终止。

## 一、目标

放杯子到区域 1/2/3 的 prompt 任务执行时，机械臂动作与「杯子落位检测」**并发**进行：
检测一旦命中（top 相机 ROI 判到杯子），就结束放置子任务、回到零位，而不是等动作自然跑完。

## 二、机制（都在 `coffee_agent.py` 内）

1. `order_fsm.py` 的 `_exec_concurrent()` 发 `run` 指令，payload 里带 `watch` 字段：
   ```json
   {
     "op": "run", "prompt": "...place it in cup placement area N...",
     "watch": {
       "type": "place", "area": 1,
       "wait_s": 5.0, "poll_s": 1.0,
       "frames": 5, "interval": 0.2,
       "extra_run_s": 10.0
     }
   }
   ```
2. `_execute_run()` 在 `strategy.run` 之前 spawn 一个 watcher 线程，`finally` 里 `watch_stop.set()` + `join()`。
3. watcher `_place_watch_worker()` 循环：
   - 先 `sleep(wait_s)`（等机械臂开始动作）；
   - 之后每 `poll_s` 调一次 `_check_place(area, frames, interval)`；
   - 命中 → `sleep(extra_run_s)`（让模型继续执行，把杯子放稳）→ 置 `sess.reason = "place_done"` + `sess.stop_event.set()` → 返回。
4. `_check_place()`：top 相机抓 `frames` 帧（默认 5，间隔 `interval`）→ `gate.evaluate(phase="area_placed", params={"area": area})` 多数投票 → `ok`。

## 三、判定本身

`area_placed` 阶段用 **pixel 背景差分**（见 `AREA_PLACED.md`），确定性、0 延迟：
- `ok` = 末 `frames` 帧多数投票（背景差分变化占比 `>= ratio_min`）。

## 四、协议与退出码

- `EXIT_CODES["place_done"] = 0`；`TRIGGER_OF["place_done"] = "place_gate"`。
- `_run_worker` 里 `result = sess.reason if sess.reason is not None else ("ok" if replay else "timeout")`。
- `_exec_concurrent` 检查 `done.get("result") == "place_done"`。

## 五、可调参数（`Order` 字段 / watch 字段）

| 字段 | 默认 | 说明 |
|---|---|---|
| `place_wait_s` / `wait_s` | 5.0 | 放置开始后先等多久再开始轮询 |
| `place_poll_s` / `poll_s` | 1.0 | 轮询间隔 |
| `place_timeout_s` | 30.0 | 总超时 |
| `place_extra_run_s` / `extra_run_s` | 10.0 | 命中后让模型继续执行的时长 |
| `frames` | 5 | 每次检测抓几帧 |
| `interval` | 0.2 | 抓帧间隔 |

## 六、历史变更

- 早期方案：`gripper.pos < 30°`（夹爪角度）**且** top VLM 判杯，双条件。
- 现方案：**去掉夹爪角度**（`gripper_max_deg` 字段已移除，改名 `place_extra_run_s`），只保留 top 相机 ROI 判杯 + 命中后 `extra_run_s` 缓冲。
