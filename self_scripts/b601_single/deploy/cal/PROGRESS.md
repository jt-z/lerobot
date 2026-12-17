# B601 咖啡机 ROI 标定进度

> 本文件记录 B601 咖啡机各视觉判定阶段的 ROI 标定进度，供跨对话续接。
> 最后更新：2026-12-17（start_pressed / brew_done / area_placed 已完成；area_placed 定为背景差分）
>
> 专题文档见本目录：`README.md`（索引）、`AREA_PLACED.md`、`PLACEMENT_WATCHER.md`、
> `START_PRESSED_AND_BREW.md`、`CALIBRATION.md`。设计总文档：`runtime/PHASE_FSM_DESIGN.md`。

## 一、目标与方案

对咖啡机每个「状态判定阶段」做固定 ROI + 视觉判定（替代 VLM 语义问答，因 top 相机下 VLM 召回仅 3%）。

判定分两种模式（在 `phase_gate.py` 里实现）：

| 模式 | 适用 | 逻辑 |
|---|---|---|
| `VLM`（默认） | cup_on_tray 等 | SmolVLM2 对 ROI 裁剪图答 yes/no，末 N 帧多数投票 |
| `threshold`（亮度阈值） | drink_selected 等 | 每个 ROI 灰度均值超阈值判「亮」，所有 ROI 都亮 = 通过 |

`threshold` 模式当前实现（`phase_gate.py` `_evaluate_threshold`）支持两种形态：
1. **drinks + start_button**（drink_selected）：`params["drink"]` 选饮品 → 该饮品 `indicator` ROI + 共用 `start_button` ROI；判定 = 饮品图标亮点亮 **且** 开始按钮亮。
2. **dots + targets**（volume_set 等）：`params[params_key]` 选档位 → 每个 dot 的 (灰度均值 >= thr) 必须等于该档位对该 dot 的期望亮/灭；末 N 帧多数投票。

## 二、关键路径与命令

```bash
RT=/home/jt/dev/lerobot/self_scripts/b601_single/inference/lerobot/runtime
CAL=/home/jt/dev/lerobot/self_scripts/b601_single/deploy/cal
PY=/home/jt/dev/miniforge3/envs/lerobot_b601/bin/python   # lerobot 0.6.2, py3.12
```

关键文件：
- `$RT/phase_gate.py` — 阶段注册表 + `PhaseGate.evaluate()`（含 threshold 模式）
- `$RT/phase_gate_roi.json` — 阶段 ROI/prompt/阈值配置（唯一数据源）
- `$RT/calibrate_roi.py` — `--pick-roi` 手动框选 / `--list` / `--pos --neg` 评估 / `--apply`
- `$RT/order_fsm.py` — 订单状态机（`build_stages()` 展开阶段，`validate()` 校验）
- `$RT/coffee_agent.py` — 常驻 agent（`phase_gate` op 调 `gate.evaluate()`）
- `$CAL/capture.sh` — 抓图：`bash capture.sh <阶段> <pos|neg> [张数] [front|top|hand]`

相机（by-id，640×480 MJPG）：

| 名 | 序列号 | rotation |
|---|---|---|
| top | 2610057 | 0 |
| front | 2608006 | 180 |
| hand | 2609010 | 0 |

设备路径：`/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-<SN>-video-index0`

手动框选 ROI（需要 DISPLAY=:0 图形界面）：
```bash
cd $RT && DISPLAY=:0 $PY calibrate_roi.py --pick-roi <图片路径>
```

抓三个档位（capture.sh 只支持 pos/neg，多档位用内联 python）：
```bash
cd $RT && $PY - <<'PY'
import time
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from phase_gate import to_pil
out = Path("<输出目录>")
dev = Path("/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-<SN>-video-index0")
cfg = OpenCVCameraConfig(index_or_path=dev, fps=30, width=640, height=480, fourcc="MJPG", rotation=<ROT>)
cam = OpenCVCamera(cfg); cam.connect()
for _ in range(5): cam.async_read(); time.sleep(0.05)
out.mkdir(parents=True, exist_ok=True)
to_pil(cam.async_read()).save(out/"000.jpg")
cam.disconnect()
PY
```

## 三、已完成阶段

### 1. cup_on_tray ✅（front，VLM 模式）
- ROI `(310,355,575,480)`，空杯是否放到托盘，已离线验证零误报。

### 2. drink_selected ✅（top，threshold 模式）
判定逻辑：`饮品图标亮点亮 AND 开始按钮亮 = 该饮品已选中`。

最终 ROI（`phase_gate_roi.json` 的 `drink_selected`）：

| 饮品 | indicator ROI | thr |
|---|---|---|
| espresso | (380,78,400,90) | 25 |
| lungo | (415,78,431,92) | 25 |
| americano | (444,81,459,94) | 25 |
| latte | (468,79,486,98) | 41 |
| hot_water | (546,95,559,105) | 32 |
| start_button（共用） | (530,106,550,122) | 20 |

- 开始按钮三个状态：亮起 29~32 / 待机全黑 9.0 / 熄屏浅背光 12.4，thr=20 两侧 margin ≥7.6。
- 判定矩阵 **35 case（5 饮品 × 7 状态）全对**，含熄屏态。
- 样本在 `$CAL/drink_selected/`：
  - 选中态：`espresso/pos.jpg`、`lungo/000.jpg`、`americano/000.jpg`、`latte/000.jpg`、`hot_water/000.jpg`
  - 待机：`espresso/neg.jpg`；熄屏：`neg/000.jpg`
- 图标从左到右 7 个：espresso(380) / lungo(416) / americano(445) / **latte(472)** / cappuccino(500) / milk foam(525) / hot water(546)，最右侧 x560+ 是数字显示区。

### 3. volume_set ✅（top，threshold 模式，dots+targets）
判定逻辑：三个固定亮斑按档位亮灭，`targets` 逐点比对（亮/灭 == 期望）。

| dot | ROI | thr | 说明 |
|---|---|---|---|
| dot1 | (466,104,475,108) | 55 | 基础亮斑，S/M/L 三档都亮 |
| dot2 | (460,102,463,104) | 25 | M/L 亮，S 灭 |
| dot3 | (462,99,464,101) | 30 | 仅 L 亮 |

档位映射（`targets`）：

| 档位 | dot1 | dot2 | dot3 |
|---|---|---|---|
| small | 亮 | 灭 | 灭 |
| medium | 亮 | 亮 | 灭 |
| large | 亮 | 亮 | 亮 |

- 三个亮斑都在 top 画面用户框的 ROI `(457,97,474,111)` 内，右侧 x491~499 是固定杯子图标（三档一致，不参与判定）。
- 实测正样本灰度均值（`$CAL/volume_set/top_{small,medium,large}.jpg`）：
  - small：dot1=111.2 / dot2=18.0 / dot3=23.2
  - medium：dot1=113.3 / dot2=69.2 / dot3=21.8
  - large：dot1=111.7 / dot2=59.0 / dot3=87.8
- 判定矩阵 3×3 = 9 case 全对（每张图对三档参数分别判定，仅对角线 pass，负样本全 fail）。
- 最紧 margin 在 dot3 灭态（small 23.2 vs thr 30，margin 6.8）与 dot2 灭态（small 18.0 vs thr 25，margin 7.0），现场亮度波动时留意。

### 4. bean_set ✅（top，threshold 模式，dots+targets）
判定逻辑：豆量档位是**三个竖排指示灯（从上到下）累计亮灯**——001=S、011=M、111=L，与 volume_set 的 S/M/L 逻辑同构。

| dot | ROI | thr | 说明 |
|---|---|---|---|
| down（下灯） | (484,108,487,110) | 50 | S/M/L 都亮（基础灯） |
| mid（中灯） | (486,105,488,107) | 55 | M/L 亮，S 灭 |
| up（上灯） | (489,102,490,104) | 60 | 仅 L 亮 |

档位映射（`targets`，key 为字符串 "1"/"2"/"3"，对应 `params["bean"]` 的 int 经 str 转换）：

| 档位 | down | mid | up |
|---|---|---|---|
| 1(S) | 亮 | 灭 | 灭 |
| 2(M) | 亮 | 亮 | 灭 |
| 3(L) | 亮 | 亮 | 亮 |

- 实测正样本灰度均值（`$CAL/bean_set/top_bean{1,2,3}.jpg`）：
  - S 档：down=71.8 / mid=28.0 / up=27.5
  - M 档：down=67.7 / mid=98.8 / up=30.5
  - L 档：down=72.3 / mid=88.8 / up=143.5
- 判定矩阵 3×3 = 9 case 全对。
- margin 充足：down 亮 67~72 vs thr 50；mid 亮 89~99 / 灭 28 vs thr 55；up 亮 143 / 灭 27~31 vs thr 60。

### 5. order_fsm.py 改动 ✅
- `DRINK_PROMPTS` 新增 `hot_water`，`DRINKS` = 5 个（含 hot_water）
- 删除废弃的 `HOT_WATER_PROMPT` 和 `SELECT_AND_START`
- `validate()` 改为 `if self.drink not in DRINKS`
- `build_stages()` 热水分支拆成两步：`SELECT_DRINK(drink_selected)` + `PRESS_START(start_pressed)`（热水无 SET_VOLUME/SET_BEAN）

### 6. start_pressed ✅（top，threshold 模式，exclusive 暗参考）
判定逻辑：按下 Start 后**除当前饮品外其它图标熄灭**，只看 `latte` 图标是否变暗（除非在制作 latte，则退回看其余全部）。

- `dark_ref: ["latte"]`、`dark_thr: 7`（latte 亮度 < 7 视为「已变暗/熄灭」）。
- 真机 start_pressed 状态下 latte 暗到 ~5-7；待机时 latte 明显更亮，用 7 作阈值两侧 margin 足够。
- 与 drink_selected 的 indicator ROI 复用同一批坐标。
- 详情见 `START_PRESSED_AND_BREW.md`。

### 7. brew_done ✅（定时等待，非视觉）
- 按下 Start 即认为已进入出液，按饮品固定时长等待即视为出液完成：
  espresso 20s / lungo 21s / americano 22s / latte 23s / hot_water 24s。
- `order_fsm.py` 的 `BREW_DURATIONS` 常量；`brew_wait_s>0` 可覆盖。

### 8. area_placed ✅（top，pixel 背景差分）
判定逻辑：预先保存一张「空 ROI」灰度参考图，检测时 `absdiff(当前, 参考)` 统计灰度变化 `>diff_thr` 的像素占比，`>=ratio_min` 即判「有杯」。

| area | ROI | 背景图 | 判定 |
|---|---|---|---|
| 1 | `[90,40,220,170]` | `area_bg/area1_empty.png` | `diff_thr=25, ratio_min=0.05` |
| 2 | `[60,200,200,330]` | `area_bg/area2_empty.png` | `diff_thr=25, ratio_min=0.05` |
| 3 | `[100,320,250,430]` | `area_bg/area3_empty.png` | `diff_thr=25, ratio_min=0.05` |

- 数据集 60 集（ep0-59，排除异常 ep21）离线验证：**三个区域末帧 100% 召回、非目标区 0 误报**。
- 探索历程（VLM → SigLIP 嵌入 → Hough 圆 → 像素 std → 背景差分）与数据见 `AREA_PLACED.md`。
- 背景图由「空首帧灰度中值」生成，真机需在机械臂退出 ROI 后重采一张（见 `CALIBRATION.md`）。

## 四、进行中阶段

（暂无）

## 五、待标定阶段（未开始）

（暂无 —— 全 8 阶段已完成离线标定；剩真机复标/确认）

| 阶段 | 相机 | 内容 | 备注 |
|---|---|---|---|
| start_pressed | top | latte 熄灭判开始 | ✅ 已定 dark_thr=7，真机确认 |
| brew_done | — | 固定时长 | ✅ 已定 20~24s |
| area_placed | top | 三区放杯 | ✅ 已定背景差分，真机重采背景图 |

## 六、采集结果清单（`$CAL/` 现有样本）

| 阶段 | 正样本（关键） | 负样本（关键） | 判定结果 |
|---|---|---|---|
| drink_selected | espresso/pos.jpg、lungo/000.jpg、americano/000.jpg、latte/000.jpg、hot_water/000.jpg | espresso/neg.jpg、lungo/neg.jpg、americano/neg.jpg、latte/neg.jpg、neg/000.jpg(熄屏) | ✅ 35 case 全对 |
| volume_set | top_small.jpg、top_medium.jpg、top_large.jpg | 三档互为负样本 | ✅ 9 case 全对 |
| bean_set | top_bean1.jpg、top_bean2.jpg、top_bean3.jpg | 三档互为负样本 | ✅ 9 case 全对 |
| start_pressed | latte 熄灭判定（复用 drink_selected ROI） | — | ✅ 已定 dark_thr=7，真机确认 |
| brew_done | —（固定时长） | — | ✅ espresso20/lungo21/americano22/latte23/hot_water24 |
| area_placed | `area_bg/area{1,2,3}_empty.png` + 数据集 60 集末帧 | 三区互为负 | ✅ 背景差分 100% |

说明：
- volume_set 的 `pos/000.jpg`、`medium/000.jpg`、`large/000.jpg` 已作废（见踩坑 7），以 `top_small/medium/large.jpg` 为准。
- bean_set 的 `front_*.jpg`、`hand_*.jpg` 是随动视角探索样本，不作为 top 判定依据。
- cup_on_tray 无本地样本（离线验证结论见三-1，ROI 直接写入 json）。

## 七、踩坑记录

1. ~~**top 相机看不到档位灯**~~（已纠正）：volume_set 与 bean_set 的档位显示都在 top 俯视下可见，不在正面面板。
2. **图标 vs 指示灯**：drink_selected 里 espresso 早期误框成「杯量灯」(356,109,413,133)，实际应框图标亮点 (380,78,400,90)。杯量灯是选中后常亮的通用指示灯，不区分档位。
3. **latte/hot_water 图标有残留背光**：选中其他饮品时仍亮 20~35，故 thr 需单独调高（latte 41、hot_water 32），不能统一 25。
4. **开始按钮两个 neg 场景**：待机全黑(9.0) + 熄屏浅背光(12.4)，thr 要能同时压住两者（取 20）。
5. **中文标签字体**：matplotlib 生成图需注册 Noto Sans CJK，否则中文变方块：
   ```python
   from matplotlib import font_manager
   font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
   plt.rcParams["font.family"] = "Noto Sans CJK SC"
   ```
6. **capture.sh 只支持 pos/neg 目录**：三档位等多类别样本需用内联 python 抓图（见上文命令）。
7. **旧 volume_set 样本作废**：`pos/000.jpg`(小杯) 与 `medium/000.jpg`(中杯) 实为同一档位（没切过去），`large/000.jpg` 实为熄屏而非大杯；正确样本是 `top_small/top_medium/top_large.jpg`。
8. **三亮斑 vs 杯子图标**：右侧 x491~499 的亮斑是固定杯子图标（三档都一样），不能当作档位灯参与判定，只取 dot1/dot2/dot3。
9. **bean_set 是三个竖排指示灯（累计亮灯），不是数字**：豆量档位是三个竖排灯，001=S / 011=M / 111=L（累加），与 volume_set 同构。早期误判成"1/2/3 数字笔画"（dot1/dot2/dot3），且 top_bean1 曾被误重拍成 M 档，导致三档 diff 分析全错，重拍正确 S 档后才定位出 down/mid/up 三灯。
10. **SmolVLM 对 S/M/L 小灯完全不可用（hand 随动视角实测）**：hand 相机（随机械臂动）动态定位面板可行——阈值 `<30` 找黑色面板暗矩形，三档抓图 bbox 均稳定为 `(120,51,445,186)`；但把面板 ROI（3x 放大 975×405）送 SmolVLM 判 S/M/L 彻底失败：yes/no 问法全答 yes（yes 偏置），三选一 "Which level?" 三张图全答 `small`，"How many lit?" 全答 `three`——模型根本没在看灯，是固定偏置乱答。结论：S/M/L 三个 3px 小灯的像素级差异，VLM 无法分辨（与 top 相机 VLM 召回 3% 一致）。S/M/L、bean 档位必须用阈值方案，不可用 VLM。
11. **SmolVLM 输出坐标同样不可行（不要试）**：让 SmolVLM 输出杯量/豆量 ROI 坐标不可靠——SmolVLM2-500M 视觉编码 SigLIP patch=14、输入缩到 ~384px，640×480 里的 3px 小灯缩到 ~1.8px 连一个 patch 都填不满，模型物理上"看不见"，输出坐标只会乱编/抖动（与踩坑 10 同根因）。面板级动态定位用阈值 <30 找黑色面板暗矩形即可（hand 三档 bbox 稳定 (120,51,445,186)），不需要 VLM。
12. **area_placed 用 VLM 判「单独小杯子」不可靠**：top 相机下 SmolVLM 对「末帧只剩一个杯子」召回很差（area1 15% / area2 0% / area3 50%），是 VLM 对单独小杯子的识别不稳定，不是 ROI 框错。改 prompt（white paper cup / circular object）、多帧投票（2/3/5 帧）都只能到 area2 80%、area1 37% 的天花板。
13. **area_placed 用特征相似度/Hough 圆都分不开**：SigLIP 全局特征对「小杯子 vs 空桌面」余弦相似度都在 0.98 附近无区分；Hough 圆在 area2 正样本只找到 2/16（白杯在浅色桌面边缘梯度太弱）。根因是 ROI 里杯子占比小、低纹理。
14. **area_placed 最终用背景差分才达标**：纯色空桌面 vs 有杯子像素分布差异大，`absdiff(当前, 空参考)` 统计变化像素占比即可干净区分，三区域末帧 100%。注意两个参数：`diff_thr=25`（灰度变化阈值）、`ratio_min=0.05`（变化像素占比，用户初值 0.10 会漏小杯，已下调）。
15. **背景参考图必须「机械臂退出 ROI 后」采集**：area2 的 ep1 首帧带机械臂，变化占比达 0.117（正常空桌仅 0.000~0.027），会误报；故背景图务必在臂完全退出 ROI 时抓。真机重新采集背景图的灰度转换必须与运行时一致（BGR/RGB 通道顺序）。
16. **ep21 是异常数据**：area1 唯一全程没判到杯子的集（11 帧全 N），时长正常（32.6s），疑似失败/中断演示，离线验证已排除。
