# start_pressed 与 brew_done 专题

> 主题：判断「是否已按下 Start 开始出液」和「出液是否完成」。

## 一、start_pressed（已触发开始）

- 相机：**top**（俯视面板）。
- 模式：`threshold` + `exclusive`（phase_gate 的 `_evaluate_targets`）。
- 信号（用户确认）：按下 Start 后，**除当前饮品外其它菜单图标全部熄灭**，比待机时还要暗。
- 判定：**只看 `latte` 图标是否变暗到 `< 7`**（`dark_ref: ["latte"]`, `dark_thr: 7`）。
  - 制作其它饮品时：`latte` 亮度 < 7 即视为已 start_pressed（其它图标也熄灭，但 latte 是统一暗参考）。
  - 制作 latte 时：退回看其余全部图标是否都熄灭。
- 复用了 `drink_selected` 里 5 个已知 indicator ROI + 各自阈值。
- 状态：离线已定方案，**真机需确认 `dark_thr=7`**（真机 start_pressed 状态下 latte 实测 ~5-7）。

## 二、brew_done（出液完成）

- 方案：**不做视觉判定，改为固定时长等待**。
- 逻辑：`start_pressed` 正常触发即认为已进入出液，按饮品固定等待时长即视为出液完成。

| 饮品 | 时长 |
|---|---|
| espresso | 20s |
| lungo | 21s |
| americano | 22s |
| latte | 23s |
| hot_water | 24s |

- 实现：`order_fsm.py` 的 `BREW_DURATIONS` 常量；`brew_wait_s > 0` 可覆盖默认。
- `brew_timeout_s`（默认 120s）为总兜底。

## 三、待办

- 真机确认 start_pressed 的 `dark_thr=7`（按实际 latte 暗态亮度微调）。
- hot_water 的 SELECT_AND_START 阶段 phase 仍为 `start_pressed`（未改 drink_selected），如需调整再定。
