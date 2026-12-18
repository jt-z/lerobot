#!/usr/bin/env python
"""B601 咖啡机 · 客户操作台（桌面 Qt 骨架）。

只做「遥控器」：菜单按钮 → 拼命令 → 子进程跑 run_pi05_coffee_mix4ds.sh → 实时回显日志
→ 按退出码亮灯 + 急停（SIGINT，脚本会平滑归零）。不碰推理进程内部，机械臂/CAN/相机
仍由底层脚本独占，避免破坏「单进程独占」安全契约。

运行（用推理环境里的 PySide6）：
    $HOME/dev/miniforge3/envs/lerobot_b601/bin/python coffee_gui.py

可用环境变量覆盖（两台机器路径不同时用）：
    B601_ENV_BIN       推理 python/lerobot-rollout 所在 bin（默认 ~/dev/miniforge3/envs/lerobot_b601/bin）
    B601_MIX4DS_SCRIPT 推理入口（默认 g4_2026-12_new_data/run_pi05_coffee_mix4ds.sh）
    B601_PREFLIGHT     自检脚本（默认同目录 preflight.sh）
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]

ENV_BIN = os.environ.get("B601_ENV_BIN", str(Path.home() / "dev/miniforge3/envs/lerobot_b601/bin"))
MIX4DS_SCRIPT = os.environ.get(
    "B601_MIX4DS_SCRIPT",
    str(REPO_ROOT / "self_scripts/b601_single/inference/lerobot/g4_2026-12_new_data/run_pi05_coffee_mix4ds.sh"),
)
PREFLIGHT = os.environ.get("B601_PREFLIGHT", str(HERE / "preflight.sh"))

# 标签 -> TASK_ID。必须与 run_pi05_coffee_mix4ds.sh 的 TASKS 数组（0 起下标）逐条对齐。
# 0-13 整杯全流程 / 14 放杯到区域2（新采） / 15-25 面板点按。
FULL_ORDER = [
    ("Espresso · 杯量S · 豆1", 0),
    ("Espresso · 杯量M · 豆2", 1),
    ("Espresso · 杯量L · 豆3", 2),
    ("Espresso · 杯量M · 豆1", 3),
    ("Espresso · 杯量S · 豆3", 4),
    ("Lungo · 杯量S · 豆1", 5),
    ("Lungo · 杯量M · 豆2", 6),
    ("Lungo · 杯量L · 豆3", 7),
    ("Lungo · 杯量L · 豆2", 8),
    ("Lungo · 杯量S · 豆2", 9),
    ("Americano · 杯量S · 豆1", 10),
    ("Americano · 杯量M · 豆2", 11),
    ("Americano · 杯量L · 豆3", 12),
    ("Americano · 杯量M · 豆3", 13),
]
PANEL = [
    ("选美式", 16),
    ("选长萃", 15),
    ("选浓缩", 17),
    ("选拿铁", 18),
    ("杯量 小", 19),
    ("杯量 中", 21),
    ("杯量 大", 22),
    ("豆量 1", 20),
    ("豆量 2", 23),
    ("豆量 3", 24),
    ("按 Start", 25),
]
PLACE = [("放杯到区域2（新采）", 14)]


class Runner(QThread):
    """在独立线程跑一个 bash 命令，逐行回传 stdout/stderr。"""

    line = Signal(str)
    done = Signal(int)

    def __init__(self, cmd, env, parent=None):
        super().__init__(parent)
        self._cmd = cmd
        self._env = env
        self._proc = None

    def run(self):  # noqa: D102
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=self._env,
        )
        assert self._proc.stdout is not None
        for raw in self._proc.stdout:
            self.line.emit(raw.rstrip("\n"))
        rc = self._proc.wait()
        self.done.emit(rc)

    def stop(self):  # 发 SIGINT 到整个进程组（脚本走归零后退出）
        if self._proc is not None and self._proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                self._proc.terminate()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("B601 咖啡机操作台")
        self.resize(720, 720)

        self._task_runner = None
        self._check_runner = None

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)

        # ---- 顶部状态 ----
        top = QHBoxLayout()
        self.lamp = QLabel("●")
        self._set_lamp("#888888")
        self.status_text = QLabel("就绪")
        top.addWidget(self.lamp)
        top.addWidget(self.status_text)
        top.addStretch(1)
        self.btn_preflight = QPushButton("自检")
        self.btn_preflight.clicked.connect(self.run_preflight)
        top.addWidget(self.btn_preflight)
        root.addLayout(top)

        self.weight_label = QLabel(f"权重：{MIX4DS_SCRIPT}\n入口：{MIX4DS_SCRIPT}")
        self.weight_label.setStyleSheet("color:#666; font-size:10px;")
        root.addWidget(self.weight_label)

        # ---- 整杯全流程 ----
        g_full = QGroupBox("整杯全流程（拿杯→放→选饮品→杯量→豆量→Start→回位）")
        l_full = QVBoxLayout(g_full)
        row_full = QHBoxLayout()
        row_full.addWidget(QLabel("选择订单"))
        self.combo_full = QComboBox()
        for label, _ in FULL_ORDER:
            self.combo_full.addItem(label)
        row_full.addWidget(self.combo_full, 1)
        self.btn_full = QPushButton("开始整杯")
        self.btn_full.clicked.connect(self._start_full)
        row_full.addWidget(self.btn_full)
        l_full.addLayout(row_full)
        root.addWidget(g_full)

        # ---- 面板点按 ----
        g_panel = QGroupBox("面板点按（单技能）")
        grid = QGridLayout(g_panel)
        for idx, (label, tid) in enumerate(PANEL):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, t=tid, l=label: self._start_task(t, l))
            if tid == 18:  # Latte 仅 1 集，几乎没训练
                btn.setToolTip("⚠️ 拿铁只有 1 集训练数据，结果不可信")
            grid.addWidget(btn, idx // 4, idx % 4)
        root.addWidget(g_panel)

        # ---- 放杯 ----
        g_place = QGroupBox("放杯")
        l_place = QHBoxLayout(g_place)
        for label, tid in PLACE:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, t=tid, l=label: self._start_task(t, l))
            l_place.addWidget(btn)
        l_place.addStretch(1)
        root.addWidget(g_place)

        # ---- 运行参数 + 控制 ----
        g_run = QGroupBox("运行控制")
        l_run = QVBoxLayout(g_run)
        row_cfg = QHBoxLayout()
        row_cfg.addWidget(QLabel("最长时长(秒，0=直到手动停止)"))
        self.spin_dur = QSpinBox()
        self.spin_dur.setRange(0, 600)
        self.spin_dur.setValue(120)
        row_cfg.addWidget(self.spin_dur)
        self.chk_prime = QCheckBox("自动摆位到任务起点（推荐）")
        self.chk_prime.setChecked(True)
        row_cfg.addWidget(self.chk_prime)
        self.chk_sha = QCheckBox("自检时校验权重sha(慢)")
        row_cfg.addWidget(self.chk_sha)
        row_cfg.addStretch(1)
        l_run.addLayout(row_cfg)

        row_ctl = QHBoxLayout()
        self.btn_estop = QPushButton("急停（归零）")
        self.btn_estop.setStyleSheet("background:#c62828; color:white; font-weight:bold;")
        self.btn_estop.setEnabled(False)
        self.btn_estop.clicked.connect(self._estop)
        row_ctl.addWidget(self.btn_estop)
        row_ctl.addStretch(1)
        l_run.addLayout(row_ctl)
        root.addWidget(g_run)

        # ---- 日志 ----
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        root.addWidget(self.log, 1)

        self.setCentralWidget(central)
        self._append("操作台就绪。先点「自检」，通过后再开始任务。")

    # ------------------------------------------------------------------ UI 辅助
    def _set_lamp(self, color):
        self.lamp.setStyleSheet(f"color:{color}; font-size:22px;")

    def _append(self, text):
        self.log.appendPlainText(text)

    def _set_busy(self, busy, text=None):
        for w in (self.btn_full, self.btn_preflight):
            w.setEnabled(not busy)
        # 面板/放杯按钮逐个禁用
        for w in self.findChildren(QPushButton):
            if w in (self.btn_full, self.btn_preflight, self.btn_estop):
                continue
            w.setEnabled(not busy)
        self.btn_estop.setEnabled(busy)
        if busy:
            self._set_lamp("#e6a700")
            self.status_text.setText(text or "运行中")
        else:
            self.status_text.setText(text or "就绪")

    # ------------------------------------------------------------------ 自检
    def run_preflight(self):
        if self._check_runner is not None and self._check_runner.isRunning():
            return
        cmd = ["bash", PREFLIGHT]
        if self.chk_sha.isChecked():
            cmd.append("--verify-sha")
        env = os.environ.copy()
        env["PATH"] = ENV_BIN + os.pathsep + env.get("PATH", "")
        self._append("\n=== 开始自检 ===")
        self._check_runner = Runner(cmd, env)
        self._check_runner.line.connect(self._append)
        self._check_runner.done.connect(self._on_preflight_done)
        self._check_runner.start()

    def _on_preflight_done(self, rc):
        self._append(f"=== 自检结束（退出码 {rc}）===\n")
        if rc == 0:
            self._set_lamp("#2e7d32")
        else:
            self._set_lamp("#c62828")

    # ------------------------------------------------------------------ 任务
    def _build_env(self, task_id, duration, prime):
        env = os.environ.copy()
        env["PATH"] = ENV_BIN + os.pathsep + env.get("PATH", "")
        env["B601_ASSUME_READY"] = "1"  # 非 tty 子进程必须显式放行，否则脚本只检查不跑
        env["TASK_ID"] = str(task_id)
        env["DURATION"] = str(duration)
        if not prime:
            env["PRIME"] = "0"
        return env

    def _start_full(self):
        label = self.combo_full.currentText()
        tid = dict(FULL_ORDER)[label]
        self._start_task(tid, label)

    def _start_task(self, task_id, label):
        if self._task_runner is not None and self._task_runner.isRunning():
            QMessageBox.information(self, "忙", "已有任务在运行，请先急停或等待结束。")
            return
        ret = QMessageBox.question(
            self,
            "安全确认",
            f"即将执行：{label}\n\n"
            "请确认：机械臂处于零位（夹爪闭合）、周边无人员、急停电源在可触及范围。\n\n"
            "确认开始？",
        )
        if ret != QMessageBox.StandardButton.Yes:
            return

        duration = self.spin_dur.value()
        prime = self.chk_prime.isChecked()
        env = self._build_env(task_id, duration, prime)
        cmd = ["bash", MIX4DS_SCRIPT]

        self._append(f"\n=== 开始任务：{label}（TASK_ID={task_id}，DURATION={duration}s）===")
        self._task_runner = Runner(cmd, env)
        self._task_runner.line.connect(self._append)
        self._task_runner.done.connect(self._on_task_done)
        self._set_busy(True, "运行中…")
        self._task_runner.start()

    def _estop(self):
        if self._task_runner is not None and self._task_runner.isRunning():
            self._append("⚠️ 收到急停：向推理进程发 SIGINT，机械臂平滑归零后退出…")
            self._task_runner.stop()

    def _on_task_done(self, rc):
        self._task_runner = None
        if rc == 0:
            self._set_lamp("#2e7d32")
            self._set_busy(False, "完成")
            self._append(f"=== 任务完成（退出码 0）===\n")
        elif rc == 130:
            self._set_lamp("#e6a700")
            self._set_busy(False, "已中止")
            self._append(f"=== 已中止（退出码 130，SIGINT/急停，已归零）===\n")
        else:
            self._set_lamp("#c62828")
            self._set_busy(False, "异常")
            self._append(f"=== 任务异常（退出码 {rc}）=== 请查看上方日志 ===\n")

    def closeEvent(self, event):  # noqa: N802
        if self._task_runner is not None and self._task_runner.isRunning():
            ret = QMessageBox.question(self, "退出", "任务仍在运行，确认退出并急停？")
            if ret != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._estop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
