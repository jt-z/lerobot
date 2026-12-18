#!/usr/bin/env python
"""pi05 推理的注意力热图可视化（运行时打补丁，不改 lerobot / transformers 源码）。

用途：在不拖慢 30Hz 控制循环的前提下，把「动作 expert 对 prefix token 的注意力」实时画出来，
用来观察
  ① 任务文本里哪些词被真正"看上"（换 prompt 后同一视图直接对比）；
  ② 同一 chunk 内 50 步动作分别在看哪些词（动作阶段与语言 grounding 的对应）；
  ③ 三路相机（模型实际输入、resize_with_pad 后的 224×224 方图）上注意力落在什么位置；
  ④ 每个 chunk 的注意力总量随时间怎么变（配合实机动作看是否"看着目标抓"）。

为什么是"动作 expert → prefix"：
    pi05 的一次推理分两段：
      embed_prefix（3 路相机 SigLIP token + 文本 token）先做一次 prefill，缓存每层 K/V；
      然后 10 步去噪，每步 50 个 action token 作为 query，靠 past_key_values 去 attend 全部
      prefix token（图像 + 文本）以及前序 action token。
    所以 action query 的行、prefix token 的列，就是"模型在按指令做动作时到底参考了什么"。
    pi05 的 prompt 是 "Task: <任务>, State: <离散到 256 桶的本体状态数字>;\nAction: "，
    所以文本列里同时包含任务词和本体状态数字（state 数字按橙色区分）。

不额外算力：
    - 不加一次前向；只在本就该物化注意力权重的 eager 路径上（transformers 的
      eager_attention_forward）取一次返回值引用，不做任何 matmul。
    - 每个 chunk（50 tick）只抓最后一层、指定去噪步的一次注意力（8 head × 50 × ~968，
      约 0.8MB），CPU 拷贝与渲染全部丢到后台线程。
    - 关闭时（默认）不装任何补丁，零开销。

用法：
    由 runtime/prime_entry.py 在 PI05_ATTN_VIZ=1 时自动装载；命令行参数与 lerobot-rollout 完全一致。
    一般在 g4 的 run_pi05_coffee_*.sh 上开：
        PI05_ATTN_VIZ=1 TASK_ID=2 ./run_pi05_coffee_mix4ds.sh
        PI05_ATTN_VIZ=1 TASK_DESCRIPTION="Use the gripper tip to select Lungo ..." ./run_pi05_coffee12k.sh

环境变量：
    PI05_ATTN_VIZ        1 = 打开（默认 0）
    PI05_ATTN_EVERY_N    每 N 个 chunk 抓一次（默认 1；chunk 约 50 tick ≈ 1.7s）
    PI05_ATTN_LAYER      抓哪一层 expert（默认 -1 = 最后一层，共 18 层）
    PI05_ATTN_STEP       抓第几个去噪步（默认 -1 = 最后一步，动作最"干净"）
    PI05_ATTN_TOPK       文本条形图显示前 K 个 token（默认 30）
    PI05_ATTN_ALPHA      相机叠图最大强度 0~1（默认 0.55）
    PI05_ATTN_MP4        1 = 同时落 MP4（默认 1；相机叠图 + 文本条形图两个文件）
    PI05_ATTN_MP4_DIR    输出目录（默认 self_scripts/_logs/pi05_attn_<时间戳>/）
    PI05_ATTN_ENTITY_ROOT Rerun 实体前缀（默认 pi05_attn）
    PI05_ATTN_BLUEPRINT  1 = 补发含这些视图的 Rerun blueprint（默认 1）
    PI05_ATTN_MP4_CRF    x264 质量，越小越清晰越大（默认 23）

实现约束：
    - 任何异常都只提示一次，绝不影响推理（补丁全部 try/except 兜底）。
    - 只支持 pi05（结构里要有 paligemma_with_expert）；其它策略自动降级为不装补丁。
"""

from __future__ import annotations

import os
import sys
import threading
import time
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

# ==================== 参数 ====================
ENABLED = os.environ.get("PI05_ATTN_VIZ", "0") == "1"
EVERY_N = max(1, int(os.environ.get("PI05_ATTN_EVERY_N", "1")))
LAYER = int(os.environ.get("PI05_ATTN_LAYER", "-1"))
STEP = int(os.environ.get("PI05_ATTN_STEP", "-1"))
TOPK = max(4, int(os.environ.get("PI05_ATTN_TOPK", "30")))
ALPHA = min(1.0, max(0.0, float(os.environ.get("PI05_ATTN_ALPHA", "0.55"))))
MP4_ENABLED = os.environ.get("PI05_ATTN_MP4", "1") == "1"
MP4_DIR = os.environ.get("PI05_ATTN_MP4_DIR", "").strip()
MP4_CRF = int(os.environ.get("PI05_ATTN_MP4_CRF", "23"))
ENTITY_ROOT = os.environ.get("PI05_ATTN_ENTITY_ROOT", "pi05_attn").strip("/")
SEND_BLUEPRINT = os.environ.get("PI05_ATTN_BLUEPRINT", "1") == "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
_BAR_W = 1000
_BAR_ROW_H = 22
_BAR_TOP = 68

# ==================== 运行期状态 ====================
_lock = threading.Lock()
_active = False  # 成功挂上补丁后为 True（失败则保持 False，后续调用直接走原路径）
_installed = False
_patched_model = False
_patched_attn = False

_cam_names: list[str] = []
_tokenizer = None
_expert_layer: int | None = None

# 当前 chunk 的元信息（在 sample_actions 前后填写）
_chunk_gate = False
_step_idx = -1
_step_total = 0
_armed = False
_n_text = 0
_n_state = 0
_n_cams = 0
_token_ids: list[int] = []
_token_mask: np.ndarray | None = None
_pending_base: list[torch.Tensor] | None = None

# 抓到的注意力引用（不拷贝，避免在前向里同步）
_slot: dict | None = None

# 后台渲染
_pending: tuple | None = None
_event = threading.Event()
_blueprint_sent = False
_first_log_ts = 0.0
_chunk_seen = 0
_stats = {"chunk": 0, "captured": 0, "render": 0, "logged": 0, "skipped": 0}
_warned: set[str] = set()

# MP4
_mp4_lock = threading.Lock()
_mp4_writers: dict[str, object] = {}
_mp4_paths: list[str] = []
_mp4_count: dict[str, int] = {}
_mp4_bad: set[str] = set()
_mp4_dir = ""
_mp4_closed = False


def _warn(msg: str) -> None:
    if msg in _warned:
        return
    _warned.add(msg)
    print(f"[pi05_attn] 降级（推理不受影响）：{msg}", file=sys.stderr, flush=True)


# ==================== 小工具 ====================
def _to_u8_hwc(x) -> np.ndarray | None:
    """torch/numpy 图像 -> (H,W,3) uint8；CHW 自动转 HWC，[-1,1] 或 [0,1] 浮点放大到 0~255。"""
    if x is None:
        return None
    with torch.no_grad():
        if isinstance(x, torch.Tensor):
            x = x.detach().float().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3:
        return None
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo = float(arr.min(initial=0.0))
        if lo < -0.05:  # pi05 喂模型的图在 [-1,1]
            arr = (arr + 1.0) * 127.5
        elif float(arr.max(initial=0.0)) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _jet(x: np.ndarray) -> np.ndarray:
    """x∈[0,1] (H,W) -> jet 伪彩 (H,W,3) uint8。"""
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _p_lo_hi(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 1.0)), float(np.percentile(values, 99.5))


def _norm01(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((values - lo) / max(hi - lo, 1e-8), 0.0, 1.0)


def _upsample01(h: np.ndarray, height: int, width: int) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32))[None, None]
    return F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()


def _argv_value(flag: str) -> str | None:
    for i, arg in enumerate(sys.argv):
        if arg.startswith(f"--{flag}="):
            return arg.split("=", 1)[1]
        if arg == f"--{flag}" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


# ==================== MP4 ====================
class _Mp4Writer:
    def __init__(self, path: str, fps: float, width: int, height: int) -> None:
        import av

        self.path = path
        self.container = av.open(path, mode="w")
        self.stream = self.container.add_stream("libx264", rate=Fraction(round(fps * 1000), 1000))
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": str(MP4_CRF), "preset": "veryfast"}

    def write(self, image: np.ndarray) -> None:
        import av

        h, w = image.shape[:2]
        if (w, h) != (self.stream.width, self.stream.height):
            raise ValueError(f"帧尺寸 {w}x{h} 与视频流 {self.stream.width}x{self.stream.height} 不一致")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


def _mp4_out_dir() -> str:
    global _mp4_dir
    if not _mp4_dir:
        _mp4_dir = MP4_DIR or os.path.join(
            os.path.dirname(_HERE), "_logs", f"pi05_attn_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(_mp4_dir, exist_ok=True)
    return _mp4_dir


def _mp4_put(key: str, fps: float, image: np.ndarray | None) -> None:
    if not MP4_ENABLED or image is None or _mp4_closed or key in _mp4_bad:
        return
    with _mp4_lock:
        try:
            writer = _mp4_writers.get(key)
            if writer is None:
                w, h = int(image.shape[1]), int(image.shape[0])
                if w % 2 or h % 2:
                    _mp4_bad.add(key)
                    _warn(f"MP4 需要偶数宽高（{key}: {w}×{h}），该文件跳过")
                    return
                path = os.path.join(_mp4_out_dir(), f"{key}.mp4")
                writer = _Mp4Writer(path, fps, w, h)
                _mp4_writers[key] = writer
                _mp4_paths.append(path)
                print(f"[pi05_attn] 开始录制 {os.path.basename(path)}（{w}x{h}, {fps:.2f} fps）", flush=True)
            writer.write(image)
            _mp4_count[key] = _mp4_count.get(key, 0) + 1
        except Exception as exc:
            _mp4_bad.add(key)
            _warn(f"MP4 写入失败（{key}）：{exc!r}")


def _close_mp4() -> None:
    global _mp4_closed
    _mp4_closed = True
    with _mp4_lock:
        for writer in _mp4_writers.values():
            try:
                writer.close()
            except Exception as exc:
                _warn(f"MP4 收尾失败：{exc!r}")
        _mp4_writers.clear()


# ==================== 文本图 ====================
def _font(size: int):
    try:
        from PIL import ImageFont

        return ImageFont.load_default(size=size)
    except Exception:
        return None


def _render_text_bars(token_strs: list[str], mass: np.ndarray, valid_idx: np.ndarray,
                      state_start: int, prompt: str) -> np.ndarray:
    """横向条形图：按注意力从大到小列出 token（附原始序号与数值）。"""
    from PIL import Image, ImageDraw

    order = sorted(valid_idx.tolist(), key=lambda i: float(mass[i]), reverse=True)[:TOPK]
    width = _BAR_W
    height = _BAR_TOP + max(1, len(order)) * _BAR_ROW_H + 10
    img = Image.new("RGB", (width, height), (22, 23, 28))
    draw = ImageDraw.Draw(img)
    f_title = _font(16)
    f_row = _font(13)

    max_v = max((float(mass[i]) for i in order), default=1.0) or 1.0
    draw.text((10, 8), "pi05 action-expert attention over prompt tokens (head-mean, query-mean)",
              fill=(235, 235, 240), font=f_title)
    draw.text((10, 28), f"prompt: {prompt}", fill=(180, 210, 255), font=f_row)
    draw.text((10, 46), "blue = task words, orange = proprio state digits", fill=(150, 150, 160), font=f_row)

    bar_x, bar_max = 300, width - 400
    for r, i in enumerate(order):
        y = _BAR_TOP + r * _BAR_ROW_H
        tok = token_strs[i] if i < len(token_strs) else f"id{i}"
        tok = tok[:22]
        color = (95, 175, 255) if i < state_start else (255, 170, 90)
        draw.text((10, y), f"{i:3d}", fill=(140, 140, 150), font=f_row)
        draw.text((44, y), tok, fill=(225, 225, 230), font=f_row)
        w = int((float(mass[i]) / max_v) * bar_max)
        if w > 0:
            draw.rectangle([bar_x, y + 3, bar_x + w, y + 3 + _BAR_ROW_H - 8], fill=color)
        draw.text((bar_x + bar_max + 8, y), f"{float(mass[i]):.4f}", fill=(190, 190, 200), font=f_row)
    return np.asarray(img, dtype=np.uint8)


def _render_text_matrix(attn_text: np.ndarray, valid_idx: np.ndarray) -> np.ndarray | None:
    """热图：行 = 文本 token（序列顺序），列 = chunk 内动作步（0→49）。"""
    if attn_text.size == 0 or valid_idx.size == 0:
        return None
    m = attn_text[:, valid_idx].T  # (tokens, steps)
    lo, hi = _p_lo_hi(m)
    norm = _norm01(m, lo, hi)
    rows, cols = norm.shape
    row_h, col_w = 10, 6
    up = _upsample01(norm, rows * row_h, cols * col_w)
    img = _jet(up)
    for r in range(1, rows):
        img[r * row_h : r * row_h + 1] = 70
    return img


def _render_cam_overlay(base: np.ndarray, heat: np.ndarray) -> np.ndarray:
    lo, hi = _p_lo_hi(heat)
    t = _upsample01(_norm01(heat, lo, hi), base.shape[0], base.shape[1])
    rgb = _jet(t)
    alpha = (ALPHA * t)[:, :, None]
    return (base.astype(np.float32) * (1.0 - alpha) + rgb.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


# ==================== Rerun ====================
def _has_session() -> bool:
    import rerun as rr

    return rr.get_global_data_recording() is not None


def _log_image(entity: str, image: np.ndarray) -> bool:
    import rerun as rr

    if not _has_session():
        return False
    rr.log(entity, rr.Image(image).compress())
    return True


def _send_blueprint() -> None:
    global _blueprint_sent
    import rerun as rr
    import rerun.blueprint as rrb

    if rr.get_global_data_recording() is None:
        return
    views = [rrb.Spatial2DView(origin=f"observation.images.{cam}", name=f"cam/{cam}") for cam in _cam_names]
    views += [rrb.Spatial2DView(origin=f"{ENTITY_ROOT}/attn/{cam}", name=f"attn/{cam}") for cam in _cam_names]
    views += [
        rrb.Spatial2DView(origin=f"{ENTITY_ROOT}/text_bars", name="text bars"),
        rrb.Spatial2DView(origin=f"{ENTITY_ROOT}/text_matrix", name="step × token"),
        rrb.TimeSeriesView(name="attention mass", contents=[f"{ENTITY_ROOT}/mass/**"]),
        rrb.TimeSeriesView(name="observation", contents=["observation", "observation/**", "observation.*"]),
        rrb.TimeSeriesView(name="action", contents=["action", "action/**", "action.*"]),
    ]
    rr.send_blueprint(rrb.Blueprint(rrb.Grid(*views)))
    _blueprint_sent = True
    print(f"[pi05_attn] 已补发 Rerun blueprint（{len(views)} 个视图）", flush=True)


# ==================== 注意力解析 ====================
def _decode_tokens(token_ids: list[int]) -> list[str]:
    if _tokenizer is None:
        return [f"id{i}" for i in token_ids]
    out = []
    for i in token_ids:
        try:
            # 必须逐 id 传 int：GemmaTokenizer(slow) 传 list 会把下标当 id，解出错词
            tok = _tokenizer.convert_ids_to_tokens(int(i))
        except Exception:
            tok = None
        if tok is None:
            out.append(f"id{i}")
        else:
            out.append(str(tok).replace("▁", " ").strip() or "·")
    return out


def _state_start_index(token_strs: list[str]) -> int:
    """state 数字块的起点（"State" 之后跳过冒号/空格 token）。"""
    for i, tok in enumerate(token_strs):
        if "State" in tok:
            j = i + 1
            while j < len(token_strs) and token_strs[j] in (":", "·", ",", ""):
                j += 1
            return j
    return len(token_strs)


def _compute_views(slot: dict, meta: dict) -> dict | None:
    """把 (1,H,Q,K) 的注意力拆成文本/相机两块，返回 numpy 视图。"""
    attn = slot["attn"]
    n_prefix = int(slot["n_prefix"])
    q_len = int(slot["q_len"])
    if n_prefix <= 0 or q_len <= 0:
        return None
    with torch.no_grad():
        a = attn[0].float().mean(dim=0).cpu().numpy()  # (Q, K) head-mean
    prefix = a[:, :n_prefix]  # (Q, n_prefix)
    suffix = a[:, n_prefix:] if a.shape[1] > n_prefix else np.zeros((q_len, 0), np.float32)

    n_text = int(meta["n_text"])
    n_state = int(meta["n_state"])
    n_cams = int(meta["n_cams"])
    n_img = n_prefix - n_text - n_state
    if n_text <= 0 or n_img < 0:
        return None

    text_attn = prefix[:, n_img + n_state : n_img + n_state + n_text]  # (Q, n_text)
    imgs = None
    per_cam = n_img // n_cams if n_cams > 0 else 0
    side = int(round(per_cam**0.5)) if per_cam > 0 else 0
    if n_cams > 0 and per_cam > 0 and side * side == per_cam:
        block = prefix[:, :n_img]
        imgs = block.reshape(q_len, n_cams, side, side)

    token_mass = text_attn.mean(axis=0)  # (n_text,)
    return {
        "text_attn": text_attn,
        "token_mass": token_mass,
        "imgs": imgs,
        "n_img": n_img,
        "prefix_mass": float(prefix.sum(axis=1).mean()),
        "suffix_mass": float(suffix.sum(axis=1).mean()) if suffix.size else 0.0,
        "per_cam_mass": (
            [float(prefix[:, i * per_cam : (i + 1) * per_cam].sum(axis=1).mean()) for i in range(n_cams)]
            if imgs is not None
            else []
        ),
    }


def _render_and_log(item: tuple) -> None:
    global _first_log_ts
    slot, meta, base_imgs = item
    views = _compute_views(slot, meta)
    if views is None:
        _stats["skipped"] += 1
        return
    fps = _chunk_fps(int(meta.get("q_len", 50)))

    token_ids = meta["token_ids"]
    token_strs = _decode_tokens(token_ids)
    mask = meta["mask"]
    valid_idx = np.where(mask > 0.5)[0] if mask is not None else np.arange(len(token_ids))
    valid_idx = valid_idx[valid_idx < len(token_strs)]
    if valid_idx.size == 0:
        valid_idx = np.arange(len(token_strs))
    state_start = _state_start_index(token_strs)

    overlays: list[np.ndarray] = []
    if views["imgs"] is not None:
        heat = views["imgs"].mean(axis=0)  # (n_cams, side, side)
        for i, cam in enumerate(_cam_names):
            if i >= heat.shape[0]:
                break
            base = base_imgs[i] if i < len(base_imgs) else None
            base = _to_u8_hwc(base)
            if base is not None:
                overlay = _render_cam_overlay(base, heat[i])
            else:
                side = heat.shape[-1]
                overlay = _jet(_upsample01(_norm01(heat[i], *_p_lo_hi(heat[i])), side * 24, side * 24))
            overlays.append(overlay)
            if _log_image(f"{ENTITY_ROOT}/attn/{cam}", overlay):
                _stats["logged"] += 1
                if _first_log_ts == 0.0:
                    _first_log_ts = time.time()

    try:
        prompt = "".join(token_strs[:state_start]).strip()[:96]
        bars = _render_text_bars(token_strs, views["token_mass"], valid_idx, state_start, prompt)
        if _log_image(f"{ENTITY_ROOT}/text_bars", bars):
            _stats["logged"] += 1
        _mp4_put("pi05_attn_text", fps, _pad_to(bars, _BAR_W, _BAR_TOP + TOPK * _BAR_ROW_H + 10))
    except Exception as exc:
        _warn(f"渲染文本条形图失败：{exc!r}")

    try:
        matrix = _render_text_matrix(views["text_attn"], valid_idx)
        if matrix is not None and _log_image(f"{ENTITY_ROOT}/text_matrix", matrix):
            _stats["logged"] += 1
    except Exception as exc:
        _warn(f"渲染动作步×token 热图失败：{exc!r}")

    if overlays and len({o.shape for o in overlays}) == 1:
        _mp4_put("pi05_attn_cams", fps, np.concatenate(overlays, axis=1))

    # 质量曲线（每 chunk 一个点）
    try:
        import rerun as rr

        if _has_session():
            rr.log(f"{ENTITY_ROOT}/mass/text_total", rr.Scalars(float(views["token_mass"][valid_idx].sum())))
            rr.log(f"{ENTITY_ROOT}/mass/prefix_total", rr.Scalars(float(views["prefix_mass"])))
            rr.log(f"{ENTITY_ROOT}/mass/suffix_self", rr.Scalars(float(views["suffix_mass"])))
            for cam, v in zip(_cam_names, views["per_cam_mass"], strict=False):
                rr.log(f"{ENTITY_ROOT}/mass/cam_{cam}", rr.Scalars(float(v)))
            top = int(valid_idx[int(np.argmax(views["token_mass"][valid_idx]))])
            rr.log(f"{ENTITY_ROOT}/mass/top_token_mass", rr.Scalars(float(views["token_mass"][top])))
            rr.log(f"{ENTITY_ROOT}/mass/top_token_index", rr.Scalars(float(top)))
    except Exception as exc:
        _warn(f"记录注意力质量失败：{exc!r}")

    _stats["render"] += 1


def _pad_to(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """把条形图垫到固定尺寸，保证 MP4 每帧大小一致。"""
    h, w = img.shape[:2]
    if (w, h) == (width, height):
        return img
    out = np.full((height, width, 3), 22, dtype=np.uint8)
    out[: min(h, height), : min(w, width)] = img[: min(h, height), : min(w, width)]
    return out


def _chunk_fps(q_len: int) -> float:
    """每个 chunk 出一帧，chunk 时长 = q_len / 控制频率；隔 N 个 chunk 才出一帧。"""
    try:
        control_fps = float(_argv_value("fps") or 30.0)
    except ValueError:
        control_fps = 30.0
    return max(0.02, control_fps / (max(int(q_len), 1) * EVERY_N))


def _worker() -> None:
    global _pending, _blueprint_sent
    while True:
        got = _event.wait(0.5)
        if got:
            with _lock:
                item, _pending = _pending, None
                _event.clear()
        else:
            item = None
        try:
            if item is not None:
                _render_and_log(item)
            if (
                SEND_BLUEPRINT
                and not _blueprint_sent
                and _first_log_ts > 0.0
                and time.time() - _first_log_ts > 2.0
            ):
                _send_blueprint()
        except Exception as exc:
            _warn(f"可视化线程异常（已忽略，继续下一帧）：{exc!r}")


def _ensure_worker() -> None:
    if getattr(_ensure_worker, "started", False):
        return
    _ensure_worker.started = True
    threading.Thread(target=_worker, name="pi05_attn", daemon=True).start()


# ==================== 前向钩子 ====================
def _target_step() -> int:
    return STEP if STEP >= 0 else max(_step_total - 1, 0)


def _begin_chunk(images, tokens, masks, states, num_steps) -> None:
    global _chunk_gate, _step_idx, _step_total, _armed, _n_text, _n_state, _n_cams
    global _token_ids, _token_mask, _slot, _pending_base
    _chunk_gate = _stats["chunk"] % EVERY_N == 0
    _stats["chunk"] += 1
    _step_idx = -1
    _step_total = int(num_steps or 10)
    _armed = False
    _slot = None
    if not _chunk_gate:  # 本轮不采样，连 token 拷贝都省掉
        return
    _n_text = int(tokens.shape[1])
    _n_state = int(states.shape[1]) if states is not None else 0
    _n_cams = len(images)
    _token_ids[:] = tokens[0].detach().to("cpu").tolist()
    if masks is not None:
        _token_mask = masks[0].detach().to("cpu").numpy().astype(np.float32)
    else:
        _token_mask = None
    # 只存引用：模型输入图（224×224、resize_with_pad 之后的方图）与 16×16 patch 网格几何一致，
    # 转 uint8 放到后台线程做，前向里零额外计算。
    _pending_base = [im[0].detach() for im in images]


def _denoise_patch(orig):
    def patched(self, *args, **kwargs):
        global _step_idx, _armed
        if not _active or not _chunk_gate:
            return orig(self, *args, **kwargs)
        _step_idx += 1
        _armed = _step_idx == _target_step()
        try:
            return orig(self, *args, **kwargs)
        finally:
            _armed = False

    return patched


def _eager_patch(orig):
    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        out = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        if _active and _armed and getattr(module, "_pi05_expert_layer", None) == _expert_layer:
            # 只存引用：模型自身也要用这份权重，不额外算、不额外拷贝
            _slot_store(out[1], key.shape[-2] - query.shape[-2], query.shape[-2])
        return out

    return patched


def _slot_store(attn_tensor, n_prefix: int, q_len: int) -> None:
    global _slot
    _slot = {"attn": attn_tensor, "n_prefix": int(n_prefix), "q_len": int(q_len)}


def _install_model_patches(policy) -> bool:
    global _expert_layer, _patched_model, _patched_attn
    model = getattr(policy, "model", None)
    inner = getattr(model, "paligemma_with_expert", None)
    if inner is None or not hasattr(inner, "gemma_expert"):
        _warn("策略不是 pi05（没有 paligemma_with_expert），注意力可视化不启用")
        return False

    expert = inner.gemma_expert.model
    layers = list(expert.layers)
    if not layers:
        _warn("expert 没有 layers，注意力可视化不启用")
        return False
    _expert_layer = len(layers) - 1 if LAYER < 0 else min(LAYER, len(layers) - 1)
    for i, layer in enumerate(layers):
        attn_mod = getattr(layer, "self_attn", None)
        if attn_mod is not None:
            attn_mod._pi05_expert_layer = i

    if not _patched_model:
        from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

        PI05Pytorch.denoise_step = _denoise_patch(PI05Pytorch.denoise_step)

        original_sample = PI05Pytorch.sample_actions

        def sample_patch(self, images, img_masks, tokens, masks, states=None, state_masks=None,
                         noise=None, num_steps=None, **kwargs):
            if _active:
                try:
                    _begin_chunk(images, tokens, masks, states, num_steps)
                except Exception as exc:
                    _warn(f"记录 chunk 输入失败：{exc!r}")
            out = original_sample(
                self, images, img_masks, tokens, masks,
                states=states, state_masks=state_masks, noise=noise, num_steps=num_steps, **kwargs,
            )
            if _active:
                try:
                    _finish_chunk()
                except Exception as exc:
                    _warn(f"提交注意力帧失败：{exc!r}")
            return out

        PI05Pytorch.sample_actions = sample_patch
        _patched_model = True

    if not _patched_attn:
        from transformers.models.gemma import modeling_gemma

        modeling_gemma.eager_attention_forward = _eager_patch(modeling_gemma.eager_attention_forward)
        _patched_attn = True

    print(
        f"[pi05_attn] 已挂上 pi05 注意力钩子：层={_expert_layer}/{len(layers) - 1}，"
        f"去噪步={'最后一步' if STEP < 0 else STEP}，每 {EVERY_N} chunk 刷一次，"
        f"topK={TOPK}，alpha={ALPHA}",
        flush=True,
    )
    return True


def _finish_chunk() -> None:
    global _pending, _slot, _chunk_gate
    with _lock:
        slot = _slot
        _slot = None
        if slot is None or not _chunk_gate:
            return
        meta = {
            "token_ids": list(_token_ids),
            "mask": None if _token_mask is None else _token_mask.copy(),
            "n_text": _n_text,
            "n_state": _n_state,
            "n_cams": _n_cams,
            "q_len": slot["q_len"],
        }
        base = list(_pending_base) if _pending_base else []
        _pending = (dict(slot), meta, base)
        _stats["captured"] += 1
    _event.set()


# ==================== 引擎补丁 ====================
def _patch_engine_class(cls) -> bool:
    if getattr(cls, "_pi05_attn_patched", False):
        return True
    original = cls.get_action

    def get_action(self, obs_frame):
        if not _active:
            return original(self, obs_frame)
        try:
            if not _installed:
                _ensure_installed(self._policy, getattr(self, "_preprocessor", None))
        except Exception as exc:
            _warn(f"可视化准备失败：{exc!r}")
        return original(self, obs_frame)

    get_action._pi05_attn_original = original
    cls.get_action = get_action
    cls._pi05_attn_patched = True
    return True


def _ensure_installed(policy, preprocessor) -> None:
    global _installed, _tokenizer, _cam_names, _active
    if _installed:
        return
    config = getattr(policy, "config", None)
    feats = list(getattr(config, "image_features", None) or [])
    _cam_names = [str(k).split(".")[-1] for k in feats]

    if preprocessor is not None:
        for step in getattr(preprocessor, "steps", []) or []:
            tok = getattr(step, "input_tokenizer", None)
            if tok is not None:
                _tokenizer = tok
                break
    if _tokenizer is None:
        _warn("没找到 tokenizer，token 只显示编号")

    ok = _install_model_patches(policy)
    _active = ok
    _installed = ok
    if ok:
        _ensure_worker()


# ==================== 对外入口 ====================
def install() -> bool:
    """装载可视化（只打引擎补丁 + 起后台线程；模型钩子在首次推理时挂）。"""
    global _active
    if not ENABLED:
        return False
    try:
        from lerobot.rollout.inference.sync import SyncInferenceEngine

        _patch_engine_class(SyncInferenceEngine)
        try:
            from lerobot.rollout.inference.rtc import RTCInferenceEngine

            _patch_engine_class(RTCInferenceEngine)
        except Exception:
            pass
    except Exception as exc:
        _warn(f"装载引擎补丁失败：{exc!r}")
        return False
    _active = True  # 先置 True，让首个 get_action 走进 _ensure_installed；失败会被置回 False
    print("[pi05_attn] 可视化已装载（PI05_ATTN_VIZ=1）", flush=True)
    return True


def shutdown() -> None:
    global _active
    _active = False
    time.sleep(0.3)
    _close_mp4()
    if not _installed:
        return
    print(
        f"[pi05_attn] 结束：chunk {_stats['chunk']} 个，抓取 {_stats['captured']} 次，"
        f"渲染 {_stats['render']} 帧，写入 Rerun {_stats['logged']} 张，跳过 {_stats['skipped']} 次",
        flush=True,
    )
    if MP4_ENABLED and _mp4_paths:
        print("[pi05_attn] MP4 已保存：", flush=True)
        for path in _mp4_paths:
            key = os.path.splitext(os.path.basename(path))[0]
            print(f"    {path}（{_mp4_count.get(key, 0)} 帧）", flush=True)
    elif MP4_ENABLED:
        print("[pi05_attn] MP4 未生成（运行时间不足一个 chunk，或渲染未出帧）", flush=True)
