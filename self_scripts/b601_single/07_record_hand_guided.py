#!/usr/bin/env python3
"""手动引导录制（无主臂）：手推从臂，记录关节状态 + 相机，action=state 保证可回放。

为什么不是"彻底失能"：
    B601-RS 的驱动在 disable 后不回传反馈（见 lerobot_robot_seeed_b601 的 configure()：
    "使能前原始角度: NA（失能无反馈，读不到属正常）"）。读不到关节角就没法记录。
    所以默认用 MIT **零刚度**模式：kp=0 + 小阻尼 kd + 重力补偿，
    电机只负责回传状态和托住自重，人可以随意推着走。
    --mode free 会真正 disable_all()；若驱动确实不回传反馈，脚本会检测到并退出。

数据格式：
    与 lerobot-record 录制完全一致（LeRobotDataset v3.0）：
      observation.state  = 当前 7 个关节角（已乘 joint_directions，与遥操作数据同坐标系）
      action             = 同一帧的关节角（回放时按位置控制复现这条轨迹）
      observation.images.{hand,front,top}
    prompt 必须和训练/推理用的逐字一致。

按键：
    Enter / Space 开始新的一集
    n / 右方向键   结束当前集并保存
    r / 左方向键   丢弃当前集（不保存）
    q / Esc        退出

回放：
    用 self_scripts/b601_single/03_replay.sh（或 lerobot-replay）指向本数据集即可，
    joint_directions / 端口 / 机器人类型必须与录制时一致。
"""

import argparse
import os
import sys
import threading
import time

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.robots import make_robot_from_config
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.keyboard_input import create_key_listener
from lerobot_robot_seeed_b601.config_seeed_b601_rs_follower import SeeedB601RSFollowerConfig

GRIPPER = "gripper"


def parse_flow_map(text: str) -> dict[str, float]:
    """解析 draccus 风格的 '{shoulder_pan: -1.0, ...}'。"""
    out: dict[str, float] = {}
    for part in text.strip().strip("{}").split(","):
        part = part.strip()
        if not part:
            continue
        key, value = part.split(":", 1)
        out[key.strip()] = float(value)
    return out


def parse_camera_args(pairs: list[str]) -> dict[str, str]:
    cams: dict[str, str] = {}
    for item in pairs:
        role, path = item.split("=", 1)
        cams[role.strip()] = path.strip()
    return cams


class Flags:
    """键盘回调（监听线程）→ 主循环的状态位。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.enter = False
        self.save = False
        self.discard = False
        self.quit = False

    def dispatch(self, key: str) -> None:
        with self.lock:
            if key in ("enter", "space"):
                self.enter = True
            elif key in ("n", "right"):
                self.save = True
            elif key in ("r", "left"):
                self.discard = True
            elif key in ("q", "esc"):
                self.quit = True

    def take(self, name: str) -> bool:
        with self.lock:
            value = getattr(self, name)
            setattr(self, name, False)
            return value

    def clear(self) -> None:
        with self.lock:
            self.enter = self.save = self.discard = self.quit = False


def build_robot(args, cam_paths: dict[str, str]):
    cameras = {
        role: OpenCVCameraConfig(
            index_or_path=path,
            width=args.cam_width,
            height=args.cam_height,
            fps=args.fps,
            fourcc=args.cam_fourcc,
        )
        for role, path in cam_paths.items()
    }
    cfg = SeeedB601RSFollowerConfig(
        port=args.port,
        can_adapter=args.can_adapter,
        id=args.follower_id,
        cameras=cameras,
        joint_directions=parse_flow_map(args.joint_directions),
        gravity_compensation=not args.no_gravity,
        max_relative_target=None,  # 零刚度模式下不做相对限幅
    )
    return make_robot_from_config(cfg), cfg


def enter_teach_mode(robot, cfg, damping: float, gripper_damping: float) -> None:
    """kp=0 + 小阻尼：电机托住自重、持续回传状态，但可以被手推动。"""
    cfg.mit_kp = {name: 0.0 for name in cfg.mit_kp}
    cfg.mit_kd = {name: damping for name in cfg.mit_kd}
    cfg.gripper_mit_kp = 0.0
    cfg.gripper_mit_kd = gripper_damping


def main() -> int:
    ap = argparse.ArgumentParser(description="手动引导录制（无主臂，action=state）")
    ap.add_argument("--prompt", required=True, help="任务文本（与训练/推理逐字一致）")
    ap.add_argument("--dataset-name", default="", help="数据集名；留空自动生成 b601_hand_guided_<时间戳>")
    ap.add_argument("--data-root", default="", help="数据根目录；默认 $B601_DATA_ROOT 或 ~/b601_data")
    ap.add_argument("--resume", default="", help="续录已有数据集名（带完整时间戳）")
    ap.add_argument("--episodes", type=int, default=10, help="本次录制集数")
    ap.add_argument("--episode-time-s", type=float, default=120.0, help="单集安全上限（秒）")
    ap.add_argument("--min-frames", type=int, default=10, help="少于此帧数的集丢弃")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--mode", choices=("teach", "free"), default="teach",
                    help="teach=零刚度可手推（默认）；free=真正 disable_all（需驱动支持失能反馈）")
    ap.add_argument("--damping", type=float, default=1.5, help="teach 模式下 kd 阻尼")
    ap.add_argument("--gripper-damping", type=float, default=0.05)
    ap.add_argument("--limp", action="store_true",
                    help="完全零力矩：无重力补偿、无阻尼、kp=kd=tau=0（松手会自然下垂）")
    ap.add_argument("--no-gravity", action="store_true", help="关闭重力补偿（臂会变沉，需手托）")
    ap.add_argument("--gravity-scale", type=float, default=1.0,
                    help="重力补偿系数：1=原值，0=关闭，-1=反向，0.5=半补偿")
    ap.add_argument("--safe-zero-on-exit", action="store_true",
                    help="退出时用位置控制回零位；默认直接失能变软，请先用手扶住")
    ap.add_argument("--port", default="can0")
    ap.add_argument("--can-adapter", default="socketcan")
    ap.add_argument("--follower-id", default="follower")
    ap.add_argument("--joint-directions", default="{}")
    ap.add_argument("--camera", action="append", default=[], metavar="ROLE=PATH")
    ap.add_argument("--cam-width", type=int, default=640)
    ap.add_argument("--cam-height", type=int, default=480)
    ap.add_argument("--cam-fourcc", default="MJPG")
    args = ap.parse_args()

    if args.episodes < 1:
        ap.error("--episodes 必须是正整数")
    if args.limp:
        args.no_gravity = True
        args.damping = 0.0
        args.gripper_damping = 0.0
    if not args.resume and not args.dataset_name:
        args.dataset_name = time.strftime("b601_hand_guided_%Y%m%d_%H%M%S")

    data_root = args.data_root or os.path.join(os.path.expanduser("~"), "b601_data")
    dataset_name = args.resume or args.dataset_name
    root = f"{data_root}/{dataset_name}"

    robot, cfg = build_robot(args, parse_camera_args(args.camera))
    flags = Flags()

    print("=" * 60)
    print("手动引导录制（无主臂，action = observation.state）")
    print("=" * 60)
    print(f"数据集：{dataset_name}")
    print(f"路径：  {root}")
    print(f"任务：  {args.prompt}")
    print(f"模式：  {'limp' if args.limp else args.mode}（damping={args.damping}, gravity={not args.no_gravity}）")
    print()
    if args.limp:
        print("⚠️  limp 模式：电机零力矩（kp=kd=tau=0），无重力补偿、无阻尼——松手会直接下垂。")
    elif args.mode == "teach":
        print("⚠️  启动后从臂会进入【零刚度】状态：不锁定位置、可手推，仅托住自重并回传角度。")
    else:
        print("⚠️  free 模式会真正失能；若读不到反馈会立即退出。")
    print("⚠️  退出时从臂默认直接失能变软，请先用手扶住或在低姿态时退出。")
    print()

    listener = create_key_listener(
        flags.dispatch,
        controls_help="Enter=开始, n/→=保存, r/←=丢弃, q/Esc=退出",
    )
    if listener is None:
        print("❌ 没有可用的键盘监听后端（需要 TTY 或图形会话），无法控制录制。")
        return 1

    dataset = None
    saved = 0
    try:
        dataset = (
            LeRobotDataset.resume(dataset_name, root=root, rgb_encoder=RGBEncoderConfig(vcodec="h264"))
            if args.resume
            else None
        )

        robot.connect()
        if args.mode == "teach":
            enter_teach_mode(robot, cfg, args.damping, args.gripper_damping)
            gravity_on = not args.no_gravity and args.gravity_scale != 0.0
            if gravity_on and getattr(robot, "_gravity_pairing", None) is None:
                print("❌ 重力补偿未生效（URDF 关节配对失败）。零刚度下从臂会自由下坠，已中止。")
                print("   请检查 gravity_urdf_path；或加 --no-gravity 并全程用手托住示教。")
                return 3
            if gravity_on:
                print(f"✅ 重力补偿已生效（{len(robot._gravity_pairing)} 个关节）")
                if args.gravity_scale != 1.0:
                    base_gravity = robot._gravity_feedforward
                    robot._gravity_feedforward = lambda: {
                        k: v * args.gravity_scale for k, v in base_gravity().items()
                    }
                    print(f"   重力补偿系数 = {args.gravity_scale:+.2f}")

            if args.limp:
                # 真·零力矩：直接给每个电机发 kp=kd=tau=0 的 MIT 指令，
                # 不加阻尼、不加重力补偿，电机只负责回传角度（松手会自然下垂）。
                def tick():
                    obs = robot.get_observation()
                    for motor in robot.motors.values():
                        motor.send_mit(0.0, 0.0, 0.0, 0.0, 0.0)
                    return obs
            else:

                def tick():
                    obs = robot.get_observation()
                    robot.send_action({f"{name}.pos": obs[f"{name}.pos"] for name in robot.motor_names})
                    return obs
        else:
            robot.disable_torque()
            probe = robot.get_observation()
            zeros = all(abs(float(probe[f"{name}.pos"])) < 1e-9 for name in robot.motor_names)
            if zeros:
                print("❌ free 模式读不到关节角（失能后驱动不回传反馈）。")
                print("   请改用默认 --mode teach：不锁定位置，仍可手推。")
                return 2

            def tick():
                return robot.get_observation()

        if dataset is None:
            features: dict = {}
            features.update(hw_to_dataset_features(robot.action_features, ACTION, use_video=True))
            features.update(hw_to_dataset_features(robot.observation_features, OBS_STR, use_video=True))
            dataset = LeRobotDataset.create(
                dataset_name,
                args.fps,
                features=features,
                root=root,
                robot_type=robot.name,
                use_videos=True,
                batch_encoding_size=1,
                rgb_encoder=RGBEncoderConfig(vcodec="h264"),
            )
        else:
            print(f"续录已有数据集，当前 {dataset.num_episodes} 集")

        print("✅ 已连接。按 Enter 开始第 1 集。")
        print()

        # 等待 + 录制都在这个循环里；teach 模式下 tick() 持续下发零刚度指令
        with VideoEncodingManager(dataset):
            while saved < args.episodes:
                # ── 待机：保持零刚度，等 Enter ──
                last_print = 0.0
                while not flags.take("enter"):
                    if flags.take("quit"):
                        raise KeyboardInterrupt
                    obs = tick()
                    now = time.perf_counter()
                    if now - last_print > 1.0:
                        last_print = now
                        joints = " ".join(
                            f"{n[:6]}={float(obs[f'{n}.pos']):6.1f}" for n in robot.motor_names
                        )
                        print(f"[待机] {joints}   （Enter 开始第 {saved + 1} 集）", end="\r", flush=True)
                    time.sleep(1.0 / args.fps)
                print()
                flags.clear()

                # ── 录制本集 ──
                print(f"▶ 第 {saved + 1}/{args.episodes} 集录制中…（n 保存 / r 丢弃 / q 退出）")
                start = time.perf_counter()
                frames = 0
                discarded = False
                while True:
                    if flags.take("quit") or flags.take("discard"):
                        discarded = True
                        break
                    if flags.take("save"):
                        break
                    elapsed = time.perf_counter() - start
                    if elapsed > args.episode_time_s:
                        print(f"⚠️  达到单集上限 {args.episode_time_s}s，自动结束")
                        break

                    obs = tick()
                    obs_frame = build_dataset_frame(dataset.features, obs, prefix=OBS_STR)
                    act = {f"{n}.pos": obs[f"{n}.pos"] for n in robot.motor_names}
                    act_frame = build_dataset_frame(dataset.features, act, prefix=ACTION)
                    dataset.add_frame({**obs_frame, **act_frame, "task": args.prompt})
                    frames += 1

                    if frames % args.fps == 0:
                        print(f"   {elapsed:5.1f}s  {frames} 帧", end="\r", flush=True)

                    # 按 fps 节拍
                    sleep_s = start + frames / args.fps - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                print()
                if discarded or frames < args.min_frames:
                    dataset.clear_episode_buffer()
                    print(f"🗑  丢弃本集（{frames} 帧）")
                    continue

                # 视频编码可能耗时数秒；放到线程里，主循环继续以 30Hz 下发零刚度指令，
                # 避免电机因 CAN 超时掉使能导致从臂突然变软。
                save_errors: list[BaseException] = []

                def _save() -> None:
                    try:
                        dataset.save_episode()
                    except BaseException as exc:  # noqa: BLE001
                        save_errors.append(exc)

                saver = threading.Thread(target=_save, name="save-episode")
                saver.start()
                while saver.is_alive():
                    tick()
                    time.sleep(1.0 / args.fps)
                saver.join()
                if save_errors:
                    raise save_errors[0]

                saved += 1
                print(f"✅ 已保存第 {saved} 集（{frames} 帧，共 {dataset.num_episodes} 集）")
                print("   把从臂摆回起点，按 Enter 开始下一集。")
                print()

    except KeyboardInterrupt:
        print("\n⏹  结束录制")
    finally:
        if listener is not None:
            listener.stop()
        if dataset is not None:
            dataset.finalize()
        if getattr(robot, "is_connected", False):
            if not args.safe_zero_on_exit:
                robot._skip_safe_zero_on_disconnect = True
            robot.disconnect()
        print()
        print("=" * 60)
        print(f"本次保存 {saved} 集")
        print(f"数据集：{root}")
        print("回放：bash self_scripts/b601_single/03_replay.sh   （DATASET_ROOT 指向上面路径）")
        print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
