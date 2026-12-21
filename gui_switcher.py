"""PySide6 Desktop GUI for live FP8 (TFP8) <-> NVFP4 (Blackwell 4-bit) switching & benchmarking.

Run directly:
    python -I gui_switcher.py
or double-click `launch_gui.bat`.
"""
from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from PySide6 import QtCore, QtGui, QtWidgets

import precision_runtime as rt
import image_scenarios as img_sc


# --------------------------------------------------------------------------- Styling
APP_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel, QCheckBox {
    background-color: transparent;
}
QFrame#TopBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}
QFrame#Panel {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}
QFrame#ModeCard {
    background-color: #161b22;
    border: 2px solid #30363d;
    border-radius: 12px;
}
QFrame#ModeCard:hover {
    border-color: #58a6ff;
    background-color: #1c222c;
}
QFrame#ModeCard[active="fp8"] {
    border: 2px solid #10b981;
    background-color: #0f241f;
}
QFrame#ModeCard[active="nvfp4"] {
    border: 2px solid #a855f7;
    background-color: #1f1530;
}
QFrame#ModeCard[active="fp16"] {
    border: 2px solid #f59e0b;
    background-color: #261e0f;
}
QLabel#TitleLabel {
    font-size: 18px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#SubLabel {
    color: #8b949e;
    font-size: 12px;
}
QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#BadgeFP8 {
    background-color: #064e3b;
    color: #34d399;
    border: 1px solid #10b981;
    border-radius: 14px;
    padding: 4px 14px;
    font-weight: 700;
    font-size: 13px;
}
QLabel#BadgeNVFP4 {
    background-color: #3b0764;
    color: #d8b4fe;
    border: 1px solid #a855f7;
    border-radius: 14px;
    padding: 4px 14px;
    font-weight: 700;
    font-size: 13px;
}
QLabel#BadgeFP16 {
    background-color: #451a03;
    color: #fcd34d;
    border: 1px solid #f59e0b;
    border-radius: 14px;
    padding: 4px 14px;
    font-weight: 700;
    font-size: 13px;
}
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #363b42;
    border-radius: 7px;
    padding: 6px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QPushButton:disabled {
    color: #6e7681;
    background-color: #161b22;
    border-color: #21262d;
}
QPushButton#PrimaryBtn {
    background-color: #1f6feb;
    border: 1px solid #388bfd;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #388bfd;
}
QPushButton#AccentPurple {
    background-color: #7c3aed;
    border: 1px solid #a855f7;
    color: #ffffff;
}
QPushButton#AccentPurple:hover {
    background-color: #8b5cf6;
}
QPushButton#AccentGreen {
    background-color: #059669;
    border: 1px solid #10b981;
    color: #ffffff;
}
QPushButton#AccentGreen:hover {
    background-color: #10b981;
}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    color: #484f58;
    border-color: #21262d;
    background-color: #11151b;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
    background: transparent;
}
QComboBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #8b949e;
    margin-right: 6px;
}
QComboBox::down-arrow:disabled {
    border-top-color: #484f58;
}
QComboBoxPrivateContainer {
    background-color: #161b22;
    border: 1px solid #58a6ff;
    border-radius: 6px;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #58a6ff;
    outline: 0;
    padding: 3px;
    selection-background-color: #1f6feb;
    selection-color: #ffffff;
}
QComboBox QAbstractItemView::item {
    background-color: #161b22;
    color: #e6edf3;
    min-height: 26px;
    padding: 4px 10px;
    border-radius: 4px;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #21262d;
    color: #ffffff;
}
QComboBox QAbstractItemView::item:selected {
    background-color: #1f6feb;
    color: #ffffff;
}
QMenu {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
}
QMenu::item:selected {
    background-color: #1f6feb;
    color: #ffffff;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 10px;
    background-color: #161b22;
    top: -1px;
}
QTabBar::tab {
    background-color: #0d1117;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 18px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #161b22;
    color: #f0f6fc;
    border-color: #58a6ff;
}
QTableWidget {
    background-color: #0d1117;
    alternate-background-color: #131820;
    border: 1px solid #30363d;
    border-radius: 8px;
    gridline-color: #21262d;
}
QHeaderView::section {
    background-color: #1c2128;
    color: #c9d1d9;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    font-weight: 600;
}
QTextEdit, QPlainTextEdit {
    background-color: #0d1117;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 8px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 12px;
}
QProgressBar {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    text-align: center;
    color: #e6edf3;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #1f6feb;
    border-radius: 5px;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox:disabled {
    color: #484f58;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #484f58;
    background-color: #0d1117;
}
QCheckBox::indicator:checked {
    border-color: #10b981;
    background-color: #059669;
}
QCheckBox::indicator:disabled {
    border-color: #21262d;
    background-color: #11151b;
}
"""


# --------------------------------------------------------------------------- Background GPU Worker
class GpuWorker(QtCore.QThread):
    progress = QtCore.Signal(str)
    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self):
        try:
            self._kwargs["progress_cb"] = lambda msg: self.progress.emit(msg)
            res = self._fn(*self._args, **self._kwargs)
            self.finished_ok.emit(res)
        except Exception as exc:
            tb = traceback.format_exc()
            self.failed.emit(f"{exc}\n\n{tb}")


# --------------------------------------------------------------------------- Custom Widgets
class ModeCard(QtWidgets.QFrame):
    clicked = QtCore.Signal(str)

    def __init__(self, mode_key: str, title: str, badge_text: str, metrics: str, desc: str, accent_hex: str):
        super().__init__()
        self.mode_key = mode_key
        self.accent_hex = accent_hex
        self.setObjectName("ModeCard")
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(5)

        top = QtWidgets.QHBoxLayout()
        self.lbl_title = QtWidgets.QLabel(title)
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f0f6fc; background: transparent;")
        self.lbl_state = QtWidgets.QLabel(badge_text)
        self.lbl_state.setStyleSheet(
            f"font-size: 11px; font-weight: 700; color: {accent_hex}; "
            f"background: rgba(255,255,255,0.05); border: 1px solid {accent_hex}; "
            f"border-radius: 9px; padding: 2px 8px;"
        )
        top.addWidget(self.lbl_title)
        top.addStretch()
        top.addWidget(self.lbl_state)
        lay.addLayout(top)

        self.lbl_metrics = QtWidgets.QLabel(metrics)
        self.lbl_metrics.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {accent_hex}; background: transparent;")
        lay.addWidget(self.lbl_metrics)

        self.lbl_desc = QtWidgets.QLabel(desc)
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet("font-size: 12px; color: #8b949e; background: transparent;")
        lay.addWidget(self.lbl_desc)

    def set_selected(self, selected: bool):
        self.setProperty("active", self.mode_key if selected else "")
        self.lbl_state.setText("● 当前启用" if selected else "点击切换")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked.emit(self.mode_key)
        super().mousePressEvent(event)


class BarComparisonWidget(QtWidgets.QWidget):
    """Lightweight native Qt bar chart for Speedup & VRAM comparison."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 210)
        self._items: list[tuple[str, float, float, str]] = []  # (label, speedup_x, weight_mb, hex_color)
        self._subtitle = "点击左侧按钮运行真实 CUDA 实测后显示对比图"

    def set_data(self, items: list[tuple[str, float, float, str]], subtitle: str):
        self._items = items
        self._subtitle = subtitle
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        r = self.rect()
        p.fillRect(r, QtGui.QColor("#0d1117"))

        pen_border = QtGui.QPen(QtGui.QColor("#30363d"))
        p.setPen(pen_border)
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 8, 8)

        p.setPen(QtGui.QColor("#8b949e"))
        p.setFont(QtGui.QFont("Microsoft YaHei UI", 9))
        p.drawText(r.adjusted(12, 8, -12, -8), QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft, self._subtitle)

        if not self._items:
            p.setPen(QtGui.QColor("#6e7681"))
            p.drawText(r, QtCore.Qt.AlignmentFlag.AlignCenter, "尚无实测数据")
            return

        w = r.width()
        h = r.height()
        mid_y = int(h * 0.56)

        def draw_group(title: str, y_top: int, y_bot: int, values: list[tuple[str, float, str, str]]):
            p.setPen(QtGui.QColor("#c9d1d9"))
            p.setFont(QtGui.QFont("Microsoft YaHei UI", 9, QtGui.QFont.Weight.Bold))
            p.drawText(14, y_top + 14, title)
            max_v = max((v[1] for v in values), default=1.0)
            max_v = max(max_v, 1e-6)
            row_h = max(20, (y_bot - y_top - 24) // max(1, len(values)))
            bar_x = 76
            bar_max_w = max(60, w - bar_x - 88)
            p.setFont(QtGui.QFont("Microsoft YaHei UI", 9))
            for idx, (lbl, val, txt, col) in enumerate(values):
                cy = y_top + 22 + idx * row_h
                p.setPen(QtGui.QColor("#e6edf3"))
                p.drawText(14, cy + 13, lbl)
                bw = max(6, int(bar_max_w * (val / max_v)))
                rect_bg = QtCore.QRect(bar_x, cy + 2, bar_max_w, 14)
                p.setPen(QtCore.Qt.PenStyle.NoPen)
                p.setBrush(QtGui.QColor("#1c2128"))
                p.drawRoundedRect(rect_bg, 4, 4)
                p.setBrush(QtGui.QColor(col))
                p.drawRoundedRect(QtCore.QRect(bar_x, cy + 2, bw, 14), 4, 4)
                p.setPen(QtGui.QColor("#e6edf3"))
                p.drawText(bar_x + bar_max_w + 8, cy + 13, txt)

        speed_vals = [(lbl, sp, f"{sp:.2f}×", col) for (lbl, sp, _, col) in self._items]
        vram_vals = [(lbl, mb, f"{mb:.1f} MB", col) for (lbl, _, mb, col) in self._items]
        draw_group("相对原生基准速度倍率 (越高越快)", 34, mid_y, speed_vals)
        draw_group("权重显存占用 (越低越省)", mid_y + 4, h - 8, vram_vals)


def _np_rgb_to_pixmap(arr: np.ndarray, target_size: int = 210) -> QtGui.QPixmap:
    h, w, _ = arr.shape
    qimg = QtGui.QImage(arr.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888).copy()
    pix = QtGui.QPixmap.fromImage(qimg)
    return pix.scaled(target_size, target_size, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.FastTransformation)


# --------------------------------------------------------------------------- Main Window
class PrecisionSwitcherWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Turing FP8 / NVFP4 精度切换与实测控制台")
        self.resize(1260, 860)
        self.cfg = rt.load_config()
        self._worker: GpuWorker | None = None
        self._syncing_ui = False

        self._build_ui()
        self._apply_config_to_ui()
        self._refresh_gpu_status()

        # Poll GPU VRAM every 1.5s
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._refresh_gpu_status)
        self._timer.start(1500)

    # -------------------------------------------------------------- Build UI
    def _build_ui(self):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        main = QtWidgets.QVBoxLayout(root)
        main.setContentsMargins(14, 12, 14, 10)
        main.setSpacing(10)

        # 1. Top GPU & Active Badge Bar
        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QtWidgets.QHBoxLayout(top_bar)
        top_lay.setContentsMargins(14, 10, 14, 10)
        top_lay.setSpacing(14)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        lbl_t = QtWidgets.QLabel("Turing FP8 / NVFP4 精度切换控制台")
        lbl_t.setObjectName("TitleLabel")
        self.lbl_gpu = QtWidgets.QLabel("正在检测 GPU...")
        self.lbl_gpu.setObjectName("SubLabel")
        title_col.addWidget(lbl_t)
        title_col.addWidget(self.lbl_gpu)
        top_lay.addLayout(title_col, 3)

        vram_col = QtWidgets.QVBoxLayout()
        vram_col.setSpacing(3)
        self.lbl_vram = QtWidgets.QLabel("显存: -- / -- GiB")
        self.lbl_vram.setObjectName("SubLabel")
        self.pb_vram = QtWidgets.QProgressBar()
        self.pb_vram.setFixedHeight(16)
        self.pb_vram.setRange(0, 1000)
        vram_col.addWidget(self.lbl_vram)
        vram_col.addWidget(self.pb_vram)
        top_lay.addLayout(vram_col, 2)

        self.btn_gc = QtWidgets.QPushButton("清理显存缓存")
        self.btn_gc.clicked.connect(self._clear_vram_cache)
        top_lay.addWidget(self.btn_gc)

        self.lbl_active_badge = QtWidgets.QLabel("ACTIVE: FP8")
        self.lbl_active_badge.setObjectName("BadgeFP8")
        self.lbl_active_badge.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        top_lay.addWidget(self.lbl_active_badge)

        main.addWidget(top_bar)

        # 2. Three Precision Mode Cards
        cards_row = QtWidgets.QHBoxLayout()
        cards_row.setSpacing(10)

        self.card_fp8 = ModeCard(
            "fp8",
            "8-bit FP8 转译 (7 种 ML 格式)",
            "点击切换",
            "8.0 b/w · 显存 -50% · 精度 25.5–41.8 dB",
            "含 E4M3FN / E5M2 / E4M3FNUZ / E5M2FNUZ / E4M3-IEEE / E3M4 / E2M5 + MXFP8(G32)。",
            "#10b981",
        )
        self.card_nvfp4 = ModeCard(
            "nvfp4",
            "4-bit W4A16 转译 (5 种 ML 格式)",
            "点击切换",
            "4.1–4.5 b/w · 显存 -72% · 单并发快 3.45×",
            "含 NVFP4 / MXFP4 / NF4 (QLoRA) / INT4-Sym (GPTQ) / INT4-Asym (AWQ)，全零溢出核。",
            "#a855f7",
        )
        self.card_fp16 = ModeCard(
            "fp16",
            "高精度原生格式 (5 种 ML 格式)",
            "点击切换",
            "16–32 b/w · 基准与大动态范围对照",
            "含 FP16 / BF16 / TBF16 (Turing 4× 缩放加速) / FP32 / TF32。",
            "#f59e0b",
        )
        for card in (self.card_fp8, self.card_nvfp4, self.card_fp16):
            card.clicked.connect(self._on_mode_card_clicked)
            cards_row.addWidget(card)
        main.addLayout(cards_row)

        # 3. Settings & Smart VRAM Advisor Row
        mid_row = QtWidgets.QHBoxLayout()
        mid_row.setSpacing(10)

        # Left: Per-Mode Stacked ML Format Config Panel
        cfg_panel = QtWidgets.QFrame()
        cfg_panel.setObjectName("Panel")
        cfg_lay = QtWidgets.QVBoxLayout(cfg_panel)
        cfg_lay.setContentsMargins(12, 10, 12, 10)
        cfg_lay.setSpacing(6)

        cfg_head = QtWidgets.QHBoxLayout()
        self.lbl_cfg_title = QtWidgets.QLabel("当前精度格式与参数（修改自动同步 precision_config.json）")
        self.lbl_cfg_title.setObjectName("SectionTitle")
        cfg_head.addWidget(self.lbl_cfg_title)
        cfg_head.addStretch()
        cfg_lay.addLayout(cfg_head)

        self.cfg_stack = QtWidgets.QStackedWidget()
        self.cfg_stack.setStyleSheet("background: transparent;")

        # --- Page 0: FP8 (7 formats + 3 group scalings)
        pg_fp8 = QtWidgets.QWidget()
        pg_fp8.setStyleSheet("background: transparent;")
        g8 = QtWidgets.QGridLayout(pg_fp8)
        g8.setContentsMargins(0, 2, 0, 0)
        g8.setHorizontalSpacing(10)
        g8.setVerticalSpacing(6)

        self.cmb_fp8_fmt = QtWidgets.QComboBox()
        for fmt_key, fmt_label in rt.FP8_FORMAT_CATALOG:
            self.cmb_fp8_fmt.addItem(fmt_label, fmt_key)
        self.cmb_fp8_grp = QtWidgets.QComboBox()
        for grp_val, grp_label in rt.FP8_GROUP_CATALOG:
            self.cmb_fp8_grp.addItem(grp_label, grp_val)
        self.cmb_fp8_backend = QtWidgets.QComboBox()
        self.cmb_fp8_backend.addItems(["chunked (分块 cuBLAS)", "fused (TC 融合核)"])
        self.spn_fp8_lm = QtWidgets.QSpinBox()
        self.spn_fp8_lm.setRange(16, 8192)
        self.spn_fp8_lm.setSingleStep(64)
        self.spn_ws_fp8 = QtWidgets.QSpinBox()
        self.spn_ws_fp8.setRange(8, 256)
        self.spn_ws_fp8.setSingleStep(8)
        self.spn_ws_fp8.setSuffix(" MiB")
        workspace_tip = "分块推理时，反量化权重和 FP32 累加结果共用的显存上限。调小可节省显存，可能增加分块次数。"
        self.spn_ws_fp8.setToolTip(workspace_tip)
        self.chk_fp8_nan = QtWidgets.QCheckBox("启用 NaN 自动回退保护")

        g8.addWidget(QtWidgets.QLabel("FP8 格式:"), 0, 0)
        g8.addWidget(self.cmb_fp8_fmt, 0, 1, 1, 3)
        g8.addWidget(QtWidgets.QLabel("缩放分组:"), 1, 0)
        g8.addWidget(self.cmb_fp8_grp, 1, 1)
        g8.addWidget(QtWidgets.QLabel("大M后端:"), 1, 2)
        g8.addWidget(self.cmb_fp8_backend, 1, 3)
        g8.addWidget(QtWidgets.QLabel("大M阈值:"), 2, 0)
        g8.addWidget(self.spn_fp8_lm, 2, 1)
        g8.addWidget(QtWidgets.QLabel("工作区:"), 2, 2)
        ws_row8 = QtWidgets.QHBoxLayout()
        ws_row8.addWidget(self.spn_ws_fp8)
        ws_row8.addWidget(self.chk_fp8_nan)
        g8.addLayout(ws_row8, 2, 3)

        # --- Page 1: 4-bit (5 ML formats + group size + adaLN)
        pg_w4 = QtWidgets.QWidget()
        pg_w4.setStyleSheet("background: transparent;")
        g4 = QtWidgets.QGridLayout(pg_w4)
        g4.setContentsMargins(0, 2, 0, 0)
        g4.setHorizontalSpacing(10)
        g4.setVerticalSpacing(6)

        self.cmb_w4_fmt = QtWidgets.QComboBox()
        for fmt_key, fmt_label in rt.W4_FORMAT_CATALOG:
            self.cmb_w4_fmt.addItem(fmt_label, fmt_key)
        self.cmb_w4_grp = QtWidgets.QComboBox()
        for grp_val, grp_label in rt.W4_GROUP_CATALOG:
            self.cmb_w4_grp.addItem(grp_label, grp_val)
        self.spn_fp4_lm = QtWidgets.QSpinBox()
        self.spn_fp4_lm.setRange(16, 4096)
        self.spn_fp4_lm.setSingleStep(32)
        self.cmb_fp4_adaln = QtWidgets.QComboBox()
        self.cmb_fp4_adaln.addItems(["fp8 (推荐·画图保画质)", "nvfp4 (极限省显存)", "fp16 (最高精度调制)"])
        self.spn_ws_w4 = QtWidgets.QSpinBox()
        self.spn_ws_w4.setRange(8, 256)
        self.spn_ws_w4.setSingleStep(8)
        self.spn_ws_w4.setSuffix(" MiB")
        self.spn_ws_w4.setToolTip(workspace_tip)
        self.lbl_w4_info = QtWidgets.QLabel("")
        self.lbl_w4_info.setStyleSheet("color: #a78bfa; font-size: 12px;")

        g4.addWidget(QtWidgets.QLabel("4-bit 格式:"), 0, 0)
        g4.addWidget(self.cmb_w4_fmt, 0, 1, 1, 3)
        g4.addWidget(QtWidgets.QLabel("块大小:"), 1, 0)
        g4.addWidget(self.cmb_w4_grp, 1, 1)
        g4.addWidget(QtWidgets.QLabel("画图 adaLN:"), 1, 2)
        g4.addWidget(self.cmb_fp4_adaln, 1, 3)
        g4.addWidget(QtWidgets.QLabel("NVFP4 大M:"), 2, 0)
        g4.addWidget(self.spn_fp4_lm, 2, 1)
        g4.addWidget(QtWidgets.QLabel("工作区:"), 2, 2)
        ws_row4 = QtWidgets.QHBoxLayout()
        ws_row4.addWidget(self.spn_ws_w4)
        ws_row4.addWidget(self.lbl_w4_info, 1)
        g4.addLayout(ws_row4, 2, 3)

        # --- Page 2: Native High-Precision (5 ML formats)
        pg_nat = QtWidgets.QWidget()
        pg_nat.setStyleSheet("background: transparent;")
        gn = QtWidgets.QVBoxLayout(pg_nat)
        gn.setContentsMargins(0, 4, 0, 0)
        gn.setSpacing(8)
        nat_row = QtWidgets.QHBoxLayout()
        nat_row.addWidget(QtWidgets.QLabel("高精度格式:"))
        self.cmb_native_fmt = QtWidgets.QComboBox()
        for fmt_key, fmt_label in rt.NATIVE_FORMAT_CATALOG:
            self.cmb_native_fmt.addItem(fmt_label, fmt_key)
        nat_row.addWidget(self.cmb_native_fmt, 1)
        gn.addLayout(nat_row)

        self.lbl_native_note = QtWidgets.QLabel("")
        self.lbl_native_note.setWordWrap(True)
        self.lbl_native_note.setStyleSheet(
            "background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:8px 10px; color:#c9d1d9; font-size:12px;"
        )
        gn.addWidget(self.lbl_native_note)
        gn.addStretch()

        self.cfg_stack.addWidget(pg_fp8)
        self.cfg_stack.addWidget(pg_w4)
        self.cfg_stack.addWidget(pg_nat)
        cfg_lay.addWidget(self.cfg_stack)

        for w in (self.cmb_fp8_fmt, self.cmb_fp8_grp, self.cmb_fp8_backend,
                  self.cmb_w4_fmt, self.cmb_w4_grp, self.cmb_fp4_adaln, self.cmb_native_fmt):
            w.currentIndexChanged.connect(self._on_config_widget_changed)
        for sp in (self.spn_fp8_lm, self.spn_fp4_lm, self.spn_ws_fp8, self.spn_ws_w4):
            sp.valueChanged.connect(self._on_config_widget_changed)
        self.chk_fp8_nan.stateChanged.connect(self._on_config_widget_changed)

        mid_row.addWidget(cfg_panel, 3)

        # Right: Smart VRAM Advisor
        adv_panel = QtWidgets.QFrame()
        adv_panel.setObjectName("Panel")
        adv_lay = QtWidgets.QVBoxLayout(adv_panel)
        adv_lay.setContentsMargins(12, 10, 12, 10)
        adv_lay.setSpacing(6)

        adv_head = QtWidgets.QHBoxLayout()
        lbl_adv = QtWidgets.QLabel("智能显存适配顾问")
        lbl_adv.setObjectName("SectionTitle")
        adv_head.addWidget(lbl_adv)
        adv_head.addStretch()
        self.btn_apply_rec = QtWidgets.QPushButton("按推荐一键切换")
        self.btn_apply_rec.setObjectName("AccentPurple")
        self.btn_apply_rec.clicked.connect(self._apply_recommended_mode)
        adv_head.addWidget(self.btn_apply_rec)
        adv_lay.addLayout(adv_head)

        self.cmb_preset = QtWidgets.QComboBox()
        self._preset_keys = list(rt.MODEL_PRESETS.keys())
        for k in self._preset_keys:
            self.cmb_preset.addItem(rt.MODEL_PRESETS[k]["title"], k)
        self.cmb_preset.currentIndexChanged.connect(self._update_advisor)
        adv_lay.addWidget(self.cmb_preset)

        pills_row = QtWidgets.QHBoxLayout()
        self.lbl_fit_fp16 = QtWidgets.QLabel("FP16: --")
        self.lbl_fit_fp8 = QtWidgets.QLabel("FP8: --")
        self.lbl_fit_fp4 = QtWidgets.QLabel("NVFP4: --")
        for lbl in (self.lbl_fit_fp16, self.lbl_fit_fp8, self.lbl_fit_fp4):
            lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            pills_row.addWidget(lbl)
        adv_lay.addLayout(pills_row)

        self.lbl_adv_reason = QtWidgets.QLabel("")
        self.lbl_adv_reason.setWordWrap(True)
        self.lbl_adv_reason.setStyleSheet("font-size: 12px; color: #c9d1d9;")
        adv_lay.addWidget(self.lbl_adv_reason)
        adv_lay.addStretch()

        mid_row.addWidget(adv_panel, 2)
        main.addLayout(mid_row)

        # 4. Tabs: Layer Lab | Image Fidelity & FLUX | LLM Benchmark | Audit & Integration
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_tab_layer(), "⚡ 单层实测与对比")
        self.tabs.addTab(self._build_tab_image(), "🎨 AI 画图实战 (文生图 / 图生图)")
        self.tabs.addTab(self._build_tab_llm(), "💬 LLM 端到端实测")
        self.tabs.addTab(self._build_tab_audit(), "🔬 核函数体检与代码集成")
        main.addWidget(self.tabs, 1)

        # 5. Bottom Status Bar
        status_row = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel("就绪 — 点击上方卡片即可随时切换 FP8 / NVFP4 精度。")
        self.lbl_status.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.pb_busy = QtWidgets.QProgressBar()
        self.pb_busy.setFixedWidth(180)
        self.pb_busy.setFixedHeight(14)
        self.pb_busy.setRange(0, 1)
        self.pb_busy.setValue(0)
        self.pb_busy.setTextVisible(False)
        status_row.addWidget(self.lbl_status, 1)
        status_row.addWidget(self.pb_busy)
        main.addLayout(status_row)

        # Ensure every QComboBox popup uses a dark-themed QListView (fixes white-on-white items on Windows Qt6 Fusion)
        dark_pal = build_dark_palette()
        for cmb in self.findChildren(QtWidgets.QComboBox):
            view = QtWidgets.QListView(cmb)
            view.setPalette(dark_pal)
            view.viewport().setPalette(dark_pal)
            view.viewport().setAutoFillBackground(True)
            view.setStyleSheet(COMBO_POPUP_QSS)
            view.setUniformItemSizes(True)
            cmb.setView(view)
            cmb.setPalette(dark_pal)

    # -------------------------------------------------------------- Tab 1: Single-Layer Lab
    def _build_tab_layer(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        ctrl = QtWidgets.QHBoxLayout()
        self.cmb_shape = QtWidgets.QComboBox()
        self.cmb_shape.addItems([
            "12288 × 4096 (Llama FFN / QKV)",
            "11008 × 4096 (Llama-7B up/gate)",
            "4096 × 11008 (Llama-7B down)",
            "4096 × 4096 (Attention proj)",
            "自定义尺寸...",
        ])
        self.cmb_shape.currentIndexChanged.connect(self._on_shape_preset_changed)

        self.spn_N = QtWidgets.QSpinBox()
        self.spn_N.setRange(64, 32768)
        self.spn_N.setSingleStep(128)
        self.spn_N.setValue(12288)
        self.spn_K = QtWidgets.QSpinBox()
        self.spn_K.setRange(64, 32768)
        self.spn_K.setSingleStep(16)
        self.spn_K.setValue(4096)

        self.cmb_M = QtWidgets.QComboBox()
        for m in (1, 2, 4, 8, 16, 32, 128, 256, 1024, 2048, 4096, 8192, 16384):
            self.cmb_M.addItem(f"M = {m}", m)
        self.cmb_M.setCurrentIndex(0)

        self.chk_outlier = QtWidgets.QCheckBox("含 0.5% 8× 离群值")
        self.chk_outlier.setChecked(True)

        self.btn_run_active = QtWidgets.QPushButton("用当前精度实测")
        self.btn_run_active.setObjectName("AccentGreen")
        self.btn_run_active.clicked.connect(lambda: self._run_layer_bench(compare_all=False))

        self.btn_run_all = QtWidgets.QPushButton("一键三方同屏对比 (原生 vs FP8 vs 4-bit)")
        self.btn_run_all.setObjectName("PrimaryBtn")
        self.btn_run_all.clicked.connect(lambda: self._run_layer_bench(compare_all=True))

        ctrl.addWidget(QtWidgets.QLabel("层形状:"))
        ctrl.addWidget(self.cmb_shape)
        ctrl.addWidget(QtWidgets.QLabel("N:"))
        ctrl.addWidget(self.spn_N)
        ctrl.addWidget(QtWidgets.QLabel("K:"))
        ctrl.addWidget(self.spn_K)
        ctrl.addWidget(QtWidgets.QLabel("Batch:"))
        ctrl.addWidget(self.cmb_M)
        ctrl.addWidget(self.chk_outlier)
        ctrl.addStretch()
        ctrl.addWidget(self.btn_run_active)
        ctrl.addWidget(self.btn_run_all)
        lay.addLayout(ctrl)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(10)

        self.tbl_layer = QtWidgets.QTableWidget(0, 10)
        self.tbl_layer.setHorizontalHeaderLabels([
            "方案", "耗时\nµs", "加速比", "带宽\nGB/s", "算力\nTF/s", "权重\nMiB", "临时峰值\nMiB",
            "权重变化", "误差\n%", "SNR\ndB"
        ])
        self.tbl_layer.horizontalHeaderItem(6).setToolTip(
            "预热后单次前向的显存增量峰值，扣除输出张量。仅统计 PyTorch 分配的显存。")
        self.tbl_layer.horizontalHeaderItem(7).setToolTip("权重显存相对原生精度的变化，负数表示节省。")
        self.tbl_layer.verticalHeader().setVisible(False)
        self.tbl_layer.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_layer.setAlternatingRowColors(True)
        hdr = self.tbl_layer.horizontalHeader()
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        body.addWidget(self.tbl_layer, 3)

        self.chart_layer = BarComparisonWidget()
        body.addWidget(self.chart_layer, 2)
        lay.addLayout(body, 1)
        return tab

    # -------------------------------------------------------------- Tab 2: Real-World AI Image Studio (txt2img + img2img)
    def _build_tab_image(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        # Row 1: Task (txt2img / img2img) + Engine (Pretrained Diffusers / Offline Real Pipeline) + Model
        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(8)
        self.cmb_img_task = QtWidgets.QComboBox()
        self.cmb_img_task.addItem("📝 文生图 (txt2img)", "txt2img")
        self.cmb_img_task.addItem("🖼️ 图生图 (img2img)", "img2img")
        self.cmb_img_task.currentIndexChanged.connect(self._on_img_mode_changed)

        self.cmb_img_engine = QtWidgets.QComboBox()
        self.cmb_img_engine.addItem("免下载端到端管线压测 (0下载立即可跑)", "offline")
        self.cmb_img_engine.addItem("真实预训练模型 (Diffusers 真图 · 本地/HF)", "pretrained")
        self.cmb_img_engine.currentIndexChanged.connect(self._on_img_engine_changed)

        self.cmb_img_model = QtWidgets.QComboBox()
        self.cmb_img_model.setEditable(False)
        self.cmb_img_model.currentIndexChanged.connect(self._on_img_model_changed)

        self.btn_img_browse_model = QtWidgets.QPushButton("浏览本地模型...")
        self.btn_img_browse_model.clicked.connect(self._browse_local_model)
        self.chk_hf_mirror = QtWidgets.QCheckBox("HF 镜像")
        self.chk_hf_mirror.setChecked(False)
        self.chk_hf_mirror.setToolTip(f"勾选启用 https://hf-mirror.com（无代理时勾选；所有模型均缓存在 {img_sc.MODELS_CACHE_DIR}）")

        row1.addWidget(QtWidgets.QLabel("任务:"))
        row1.addWidget(self.cmb_img_task)
        row1.addWidget(QtWidgets.QLabel("引擎:"))
        row1.addWidget(self.cmb_img_engine)
        row1.addWidget(QtWidgets.QLabel("模型:"))
        row1.addWidget(self.cmb_img_model, 1)
        row1.addWidget(self.btn_img_browse_model)
        row1.addWidget(self.chk_hf_mirror)
        lay.addLayout(row1)

        # Row 2: Prompt + Negative Prompt + Init Image (for img2img)
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(8)
        self.edt_prompt = QtWidgets.QLineEdit(
            "a cinematic photo of a red fox sitting on a snowy pine branch at golden hour, sharp focus, 8k"
        )
        self.edt_prompt.setPlaceholderText("输入正向提示词 (Prompt)...")
        self.edt_neg_prompt = QtWidgets.QLineEdit("blurry, low quality, distorted, artifacts")
        self.edt_neg_prompt.setPlaceholderText("反向提示词 (Negative Prompt)...")

        row2.addWidget(QtWidgets.QLabel("提示词:"))
        row2.addWidget(self.edt_prompt, 3)
        row2.addWidget(QtWidgets.QLabel("反向词:"))
        row2.addWidget(self.edt_neg_prompt, 1)
        lay.addLayout(row2)

        # Row 3: Img2Img Reference + Sampling Params + Run Buttons
        row3 = QtWidgets.QHBoxLayout()
        row3.setSpacing(8)

        sample_path = str(img_sc.ensure_sample_image())
        self._init_img_path = sample_path
        self.edt_init_img = QtWidgets.QLineEdit(Path(sample_path).name)
        self.edt_init_img.setToolTip(sample_path)
        self.edt_init_img.setReadOnly(True)
        self.edt_init_img.setMinimumWidth(120)
        self.edt_init_img.setMaximumWidth(160)
        self.btn_pick_init_img = QtWidgets.QPushButton("选参考图...")
        self.btn_pick_init_img.clicked.connect(self._pick_init_image)

        self.spn_strength = QtWidgets.QDoubleSpinBox()
        self.spn_strength.setRange(0.10, 0.95)
        self.spn_strength.setSingleStep(0.05)
        self.spn_strength.setValue(0.60)
        self.spn_strength.setToolTip("图生图重绘幅度 (Strength): 越小越保留原图，越大重绘越强")

        self.cmb_img_res = QtWidgets.QComboBox()
        self.cmb_img_res.addItem("512×512", 512)
        self.cmb_img_res.addItem("768×768", 768)
        self.cmb_img_res.addItem("1024×1024", 1024)

        self.spn_img_steps = QtWidgets.QSpinBox()
        self.spn_img_steps.setRange(1, 50)
        self.spn_img_steps.setValue(4)

        self.spn_img_cfg = QtWidgets.QDoubleSpinBox()
        self.spn_img_cfg.setRange(0.0, 15.0)
        self.spn_img_cfg.setSingleStep(0.5)
        self.spn_img_cfg.setValue(0.0)

        self.spn_img_seed = QtWidgets.QSpinBox()
        self.spn_img_seed.setRange(0, 999999)
        self.spn_img_seed.setValue(42)

        self.chk_img_cmp = QtWidgets.QCheckBox("同种子 FP16 对比")
        self.chk_img_cmp.setChecked(True)

        self.btn_img_run = QtWidgets.QPushButton("🚀 运行画图实测 (当前精度)")
        self.btn_img_run.setObjectName("PrimaryBtn")
        self.btn_img_run.clicked.connect(self._run_image_scenario)

        self.btn_img_open_out = QtWidgets.QPushButton("输出目录")
        self.btn_img_open_out.clicked.connect(self._open_image_outputs)

        row3.addWidget(QtWidgets.QLabel("参考图:"))
        row3.addWidget(self.edt_init_img)
        row3.addWidget(self.btn_pick_init_img)
        row3.addWidget(QtWidgets.QLabel("重绘:"))
        row3.addWidget(self.spn_strength)
        row3.addWidget(QtWidgets.QLabel("尺寸:"))
        row3.addWidget(self.cmb_img_res)
        row3.addWidget(QtWidgets.QLabel("步数:"))
        row3.addWidget(self.spn_img_steps)
        row3.addWidget(QtWidgets.QLabel("CFG:"))
        row3.addWidget(self.spn_img_cfg)
        row3.addWidget(QtWidgets.QLabel("种子:"))
        row3.addWidget(self.spn_img_seed)
        row3.addWidget(self.chk_img_cmp)
        row3.addStretch()
        row3.addWidget(self.btn_img_run)
        row3.addWidget(self.btn_img_open_out)
        lay.addLayout(row3)

        # Row 4: Visual 3-Panel Comparison + Stage Breakdown History Log
        content = QtWidgets.QHBoxLayout()
        content.setSpacing(10)

        vis_box = QtWidgets.QFrame()
        vis_box.setStyleSheet("background:#0d1117; border:1px solid #30363d; border-radius:8px;")
        vis_lay = QtWidgets.QVBoxLayout(vis_box)
        vis_lay.setContentsMargins(10, 8, 10, 8)
        vis_lay.setSpacing(6)
        imgs_row = QtWidgets.QHBoxLayout()

        def make_img_slot(caption: str):
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(4)
            cap = QtWidgets.QLabel(caption)
            cap.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            cap.setStyleSheet("font-weight:600; color:#c9d1d9; border:none; font-size:12px;")
            pic = QtWidgets.QLabel("等待运行")
            pic.setFixedSize(210, 210)
            pic.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            pic.setStyleSheet("background:#161b22; border:1px dashed #30363d; color:#6e7681; border-radius:6px;")
            col.addWidget(cap)
            col.addWidget(pic, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
            return col, cap, pic

        c1, self.img_ref_cap, self.img_ref_lbl = make_img_slot("FP16 参考图 / 输入原图")
        c2, self.img_cur_cap, self.img_cur_lbl = make_img_slot("当前精度生成图")
        c3, self.img_diff_cap, self.img_diff_lbl = make_img_slot("10× 放大残差热力图")
        imgs_row.addLayout(c1)
        imgs_row.addLayout(c2)
        imgs_row.addLayout(c3)
        vis_lay.addLayout(imgs_row)

        self.lbl_img_metrics = QtWidgets.QLabel(
            "支持真实预训练出图（SD-Turbo / Tiny-SD / SD1.5 / SDXL / 本地 .safetensors）与免下载端到端管线压测（含 SD3.5 8B / FLUX 12B），均完整支持文生图与图生图！"
        )
        self.lbl_img_metrics.setWordWrap(True)
        self.lbl_img_metrics.setStyleSheet("color:#8b949e; border:none; font-size:12px;")
        vis_lay.addWidget(self.lbl_img_metrics)
        content.addWidget(vis_box, 3)

        self.txt_img_log = QtWidgets.QPlainTextEdit()
        self.txt_img_log.setReadOnly(True)
        self.txt_img_log.setPlaceholderText("文生图 / 图生图分阶段耗时（文本编码 + VAE编解码 + 去噪）、显存与 PSNR/SSIM 对比历史将在此累计...")
        content.addWidget(self.txt_img_log, 2)

        lay.addLayout(content, 1)

        # Initialize dropdown presets & preview sample image
        self._custom_model_path: str | None = None
        self._on_img_engine_changed()
        self._on_img_mode_changed()
        return tab

    # -------------------------------------------------------------- Tab 3: LLM End-to-End
    def _build_tab_llm(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        ctrl = QtWidgets.QHBoxLayout()
        self.btn_llm_7b = QtWidgets.QPushButton("实测 7.1B LLM (Llama-3-8B 级 · 当前精度)")
        self.btn_llm_7b.setObjectName("PrimaryBtn")
        self.btn_llm_7b.clicked.connect(lambda: self._run_llm_bench("llm_7b"))

        self.btn_llm_14b = QtWidgets.QPushButton("实测 13.4B LLM (Qwen2.5-14B 级 · 当前精度)")
        self.btn_llm_14b.setObjectName("AccentPurple")
        self.btn_llm_14b.clicked.connect(lambda: self._run_llm_bench("llm_14b"))

        btn_clear = QtWidgets.QPushButton("清空对比记录")
        btn_clear.clicked.connect(lambda: self.tbl_llm.setRowCount(0))

        ctrl.addWidget(self.btn_llm_7b)
        ctrl.addWidget(self.btn_llm_14b)
        ctrl.addStretch()
        ctrl.addWidget(btn_clear)
        lay.addLayout(ctrl)

        self.tbl_llm = QtWidgets.QTableWidget(0, 9)
        self.tbl_llm.setHorizontalHeaderLabels([
            "模型", "激活精度", "权重显存", "峰值显存", "构建耗时", "Prefill 512", "Decode B=1", "Decode B=4", "Decode B=8"
        ])
        self.tbl_llm.verticalHeader().setVisible(False)
        self.tbl_llm.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_llm.setAlternatingRowColors(True)
        self.tbl_llm.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl_llm, 1)

        hint = QtWidgets.QLabel(
            "使用技巧：先点顶部 FP8 卡片测一遍 7.1B，再点 NVFP4 卡片测一遍 7.1B 与 13.4B，结果会自动追加到上表方便直接横比（均启用 CUDA Graph Decode @ctx=512）。"
        )
        hint.setStyleSheet("color:#8b949e; font-size:12px;")
        lay.addWidget(hint)
        return tab

    # -------------------------------------------------------------- Tab 4: Audit & Code Integration
    def _build_tab_audit(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(tab)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(12)

        # Left: Kernel Audit
        left = QtWidgets.QVBoxLayout()
        left_top = QtWidgets.QHBoxLayout()
        self.btn_audit = QtWidgets.QPushButton("运行全格式自检 (27个4-bit核 + 7种FP8 + 5种原生)")
        self.btn_audit.setObjectName("PrimaryBtn")
        self.btn_audit.clicked.connect(self._run_audit)
        self.lbl_audit_badge = QtWidgets.QLabel("未运行")
        self.lbl_audit_badge.setStyleSheet("color:#8b949e; font-weight:700;")
        left_top.addWidget(self.btn_audit)
        left_top.addStretch()
        left_top.addWidget(self.lbl_audit_badge)
        left.addLayout(left_top)

        self.tbl_kernels = QtWidgets.QTableWidget(0, 4)
        self.tbl_kernels.setHorizontalHeaderLabels(["4-bit CUDA 核函数 (NVFP4 + W4A16)", "寄存器 (Regs)", "局部内存溢出 (LocalB)", "共享内存 (SmemB)"])
        self.tbl_kernels.verticalHeader().setVisible(False)
        self.tbl_kernels.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_kernels.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        left.addWidget(self.tbl_kernels, 2)

        self.txt_audit_log = QtWidgets.QPlainTextEdit()
        self.txt_audit_log.setReadOnly(True)
        self.txt_audit_log.setPlaceholderText("自检日志...")
        left.addWidget(self.txt_audit_log, 1)
        lay.addLayout(left, 1)

        # Right: Live Code Integration Snippet
        right = QtWidgets.QVBoxLayout()
        r_top = QtWidgets.QHBoxLayout()
        lbl_code = QtWidgets.QLabel("Python 项目接入代码（随上方切换实时更新）")
        lbl_code.setObjectName("SectionTitle")
        btn_copy = QtWidgets.QPushButton("复制代码")
        btn_copy.clicked.connect(self._copy_snippet)
        btn_open_dir = QtWidgets.QPushButton("打开配置目录")
        btn_open_dir.clicked.connect(self._open_config_dir)
        r_top.addWidget(lbl_code)
        r_top.addStretch()
        r_top.addWidget(btn_copy)
        r_top.addWidget(btn_open_dir)
        right.addLayout(r_top)

        self.txt_snippet = QtWidgets.QPlainTextEdit()
        self.txt_snippet.setReadOnly(True)
        right.addWidget(self.txt_snippet, 1)

        self.lbl_cfg_path = QtWidgets.QLabel(f"配置文件路径：{rt.DEFAULT_CONFIG_PATH}")
        self.lbl_cfg_path.setStyleSheet("color:#8b949e; font-size:12px;")
        right.addWidget(self.lbl_cfg_path)
        lay.addLayout(right, 1)
        return tab

    # -------------------------------------------------------------- Sync Config <-> UI
    def _apply_config_to_ui(self):
        self._syncing_ui = True
        try:
            self.card_fp8.set_selected(self.cfg.mode == "fp8")
            self.card_nvfp4.set_selected(self.cfg.mode == "nvfp4")
            self.card_fp16.set_selected(self.cfg.mode == "fp16")

            if self.cfg.mode == "fp8":
                self.lbl_active_badge.setObjectName("BadgeFP8")
                self.cfg_stack.setCurrentIndex(0)
            elif self.cfg.mode == "nvfp4":
                self.lbl_active_badge.setObjectName("BadgeNVFP4")
                self.cfg_stack.setCurrentIndex(1)
            else:
                self.lbl_active_badge.setObjectName("BadgeFP16")
                self.cfg_stack.setCurrentIndex(2)
            self.lbl_active_badge.setText(f"ACTIVE: {self.cfg.active_short_label()}")
            self.lbl_active_badge.style().unpolish(self.lbl_active_badge)
            self.lbl_active_badge.style().polish(self.lbl_active_badge)

            # Sync FP8 page
            fmt_idx = self.cmb_fp8_fmt.findData(self.cfg.fp8_fmt)
            self.cmb_fp8_fmt.setCurrentIndex(fmt_idx if fmt_idx >= 0 else 0)
            grp_idx = self.cmb_fp8_grp.findData(self.cfg.fp8_group_size)
            self.cmb_fp8_grp.setCurrentIndex(grp_idx if grp_idx >= 0 else 0)
            self.cmb_fp8_backend.setCurrentIndex(0 if self.cfg.fp8_large_m_backend == "chunked" else 1)
            self.spn_fp8_lm.setValue(self.cfg.fp8_large_m)
            self.spn_ws_fp8.setValue(self.cfg.fp8_workspace_mb)
            self.chk_fp8_nan.setChecked(self.cfg.fp8_nan_check)

            # Sync 4-bit page
            w4_idx = self.cmb_w4_fmt.findData(self.cfg.w4_fmt)
            self.cmb_w4_fmt.setCurrentIndex(w4_idx if w4_idx >= 0 else 0)
            w4g_idx = self.cmb_w4_grp.findData(self.cfg.w4_group_size)
            self.cmb_w4_grp.setCurrentIndex(w4g_idx if w4g_idx >= 0 else 0)
            fixed_g = self.cfg.w4_fmt in ("nvfp4", "mxfp4")
            self.cmb_w4_grp.setEnabled(not fixed_g)
            self.spn_fp4_lm.setEnabled(self.cfg.w4_fmt == "nvfp4")
            self.spn_fp4_lm.setValue(self.cfg.nvfp4_large_m)
            adaln_map = {"fp8": 0, "nvfp4": 1, "fp16": 2}
            self.cmb_fp4_adaln.setCurrentIndex(adaln_map.get(self.cfg.nvfp4_adaln_mode, 0))
            self.spn_ws_w4.setValue(self.cfg.nvfp4_workspace_mb)
            g_eff = self.cfg.effective_w4_group()
            bw_map = {"nvfp4": 4.50, "mxfp4": 4.25, "nf4": 4.0 + 16.0 / g_eff,
                      "int4_sym": 4.0 + 16.0 / g_eff, "int4_asym": 4.0 + 32.0 / g_eff}
            self.lbl_w4_info.setText(f"实际 G={g_eff} · {bw_map[self.cfg.w4_fmt]:.2f} b/w")

            # Sync Native page
            n_idx = self.cmb_native_fmt.findData(self.cfg.native_fmt)
            self.cmb_native_fmt.setCurrentIndex(n_idx if n_idx >= 0 else 0)
            native_notes = {
                "fp16": "IEEE FP16 (1s5e10m, 范围 ±65504)：RTX 2080 Ti (sm_75) Tensor Core 原生最快精度 (~75 TFLOPS 实测)，小模型和基准对比首选。",
                "bf16": "Brain Float16 (1s8e7m, 范围 ±3.4e38)：Llama/Qwen/FLUX 现代标准。注：Turing sm_75 无原生 BF16 Tensor Core，速度较 FP16 慢 ~4–5×；如需速度请选下方 TBF16！",
                "tbf16": "Turing-BF16（本项目行级 2 的幂缩放 FP16）：同时拥有 BF16 的 ±3.4e38 防溢出动态范围 + FP16 的 10-bit 尾数精度，并跑满 Turing FP16 Tensor Core（较原生 BF16 快 4–5×）。",
                "fp32": "IEEE FP32 (1s8e23m, 32-bit 单精度)：零量化误差的黄金参考基准（显存 2× FP16，速度约 14 TFLOPS）。",
                "tf32": "TensorFloat-32 (1s8e10m 策略)：启用 PyTorch allow_tf32=True；在 RTX 30/40/50 系 (Ampere+) 自动硬件加速，在当前 Turing sm_75 上自动无缝兼容为 IEEE FP32。",
            }
            self.lbl_native_note.setText(native_notes.get(self.cfg.native_fmt, ""))

            self.txt_snippet.setPlainText(rt.generate_usage_snippet(self.cfg))
            self._update_advisor()
        finally:
            self._syncing_ui = False

    def _on_mode_card_clicked(self, mode_key: str):
        self.cfg.mode = mode_key
        rt.save_config(self.cfg)
        self._apply_config_to_ui()
        self.lbl_status.setText(f"已切换到 {self.cfg.active_short_label()}，并自动保存到 precision_config.json")

    def _on_config_widget_changed(self):
        if self._syncing_ui:
            return
        self.cfg.fp8_fmt = self.cmb_fp8_fmt.currentData() or "e4m3fn"
        self.cfg.fp8_group_size = self.cmb_fp8_grp.currentData()
        self.cfg.fp8_large_m_backend = "chunked" if self.cmb_fp8_backend.currentIndex() == 0 else "fused"
        self.cfg.fp8_large_m = self.spn_fp8_lm.value()
        self.cfg.fp8_workspace_mb = self.spn_ws_fp8.value()
        self.cfg.fp8_nan_check = self.chk_fp8_nan.isChecked()
        self.cfg.w4_fmt = self.cmb_w4_fmt.currentData() or "nvfp4"
        self.cfg.w4_group_size = self.cmb_w4_grp.currentData()
        self.cfg.nvfp4_large_m = self.spn_fp4_lm.value()
        self.cfg.nvfp4_adaln_mode = ("fp8", "nvfp4", "fp16")[self.cmb_fp4_adaln.currentIndex()]
        self.cfg.nvfp4_workspace_mb = self.spn_ws_w4.value()
        self.cfg.native_fmt = self.cmb_native_fmt.currentData() or "fp16"
        rt.save_config(self.cfg)
        self._apply_config_to_ui()
        self.lbl_status.setText(f"已更新为 {self.cfg.active_short_label()} 并保存至 precision_config.json")

    def _update_advisor(self):
        key = self.cmb_preset.currentData()
        if not key:
            return
        rec = rt.recommend_precision(key)
        p = rec["preset"]

        def style_pill(lbl: QtWidgets.QLabel, name: str, gb: float, fits: bool, is_rec: bool):
            if not fits:
                lbl.setText(f"{name}: {gb:.1f}G (OOM)")
                lbl.setStyleSheet("background:#3b1219; color:#f87171; border:1px solid #ef4444; border-radius:6px; padding:3px 6px; font-weight:700; font-size:11px;")
            elif is_rec:
                lbl.setText(f"★ {name}: {gb:.1f}G (推荐)")
                lbl.setStyleSheet("background:#064e3b; color:#34d399; border:1px solid #10b981; border-radius:6px; padding:3px 6px; font-weight:700; font-size:11px;")
            else:
                lbl.setText(f"{name}: {gb:.1f}G (可用)")
                lbl.setStyleSheet("background:#1c2128; color:#c9d1d9; border:1px solid #30363d; border-radius:6px; padding:3px 6px; font-weight:600; font-size:11px;")

        style_pill(self.lbl_fit_fp16, "FP16", p["fp16_gb"], rec["fits_fp16"], rec["recommended"] == "fp16")
        style_pill(self.lbl_fit_fp8, "FP8", p["fp8_gb"], rec["fits_fp8"], rec["recommended"] == "fp8")
        style_pill(self.lbl_fit_fp4, "NVFP4", p["nvfp4_gb"], rec["fits_nvfp4"], rec["recommended"] == "nvfp4")
        self.lbl_adv_reason.setText(rec["reason"])
        self._last_rec = rec

    def _apply_recommended_mode(self):
        rec = getattr(self, "_last_rec", None)
        if not rec:
            return
        self.cfg.mode = rec["recommended"]
        self.cfg.profile = rec["preset"]["category"]
        if self.cfg.mode == "nvfp4" and self.cfg.profile == "image":
            self.cfg.nvfp4_adaln_mode = "fp8"
        rt.save_config(self.cfg)
        self._apply_config_to_ui()
        self.lbl_status.setText(f"已按顾问推荐切换到 {self.cfg.mode.upper()}（适配 {rec['preset']['title']}）")

    def _on_shape_preset_changed(self, idx: int):
        presets = [(12288, 4096), (11008, 4096), (4096, 11008), (4096, 4096)]
        if 0 <= idx < len(presets):
            self.spn_N.setValue(presets[idx][0])
            self.spn_K.setValue(presets[idx][1])

    # -------------------------------------------------------------- GPU Status
    def _refresh_gpu_status(self):
        info = rt.get_gpu_info()
        if not info["available"]:
            self.lbl_gpu.setText("未检测到 CUDA GPU（请检查驱动与 PyTorch CUDA 环境）")
            self.lbl_vram.setText("显存: N/A")
            self.pb_vram.setValue(0)
            return
        k_state = "NVFP4 核已编译" if info["nvfp4_compiled"] else "NVFP4 核按需编译"
        self.lbl_gpu.setText(f"{info['name']}  ·  {info['arch']} ({info['sm_count']} SMs)  ·  {k_state}")
        used, total, free = info["used_gb"], info["total_gb"], info["free_gb"]
        self.lbl_vram.setText(f"显存已用 {used:.2f} / {total:.2f} GiB  (空闲 {free:.2f} GiB · Torch 分配 {info['torch_alloc_mb']:.0f} MB)")
        pct = int(min(1000, max(0, (used / max(total, 1e-6)) * 1000)))
        self.pb_vram.setValue(pct)
        self.pb_vram.setFormat(f"{used / max(total, 1e-6) * 100:.1f}%")

    def _clear_vram_cache(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._refresh_gpu_status()
        self.lbl_status.setText("已触发 gc.collect() 与 torch.cuda.empty_cache()。")

    # -------------------------------------------------------------- Async Task Runner
    def _set_busy(self, busy: bool, message: str = ""):
        for btn in (self.btn_run_active, self.btn_run_all, self.btn_img_run,
                    self.btn_llm_7b, self.btn_llm_14b, self.btn_audit):
            btn.setEnabled(not busy)
        self.pb_busy.setRange(0, 0 if busy else 1)
        if not busy:
            self.pb_busy.setValue(0)
        if message:
            self.lbl_status.setText(message)

    def _start_gpu_task(self, fn, on_ok, *args, **kwargs):
        if self._worker is not None and self._worker.isRunning():
            QtWidgets.QMessageBox.information(self, "任务运行中", "当前已有 GPU 实测任务正在运行，请等待其完成后再启动新任务。")
            return
        self._set_busy(True, "正在启动 GPU 实测任务...")
        self._worker = GpuWorker(fn, *args, **kwargs)
        self._worker.progress.connect(lambda msg: self.lbl_status.setText(msg))

        def _done(res):
            self._set_busy(False, "实测完成。")
            self._refresh_gpu_status()
            on_ok(res)

        def _err(err_msg):
            self._set_busy(False, "任务中断或出错。")
            self._refresh_gpu_status()
            first_line = err_msg.splitlines()[0]
            QtWidgets.QMessageBox.warning(self, "运行提示", first_line)

        self._worker.finished_ok.connect(_done)
        self._worker.failed.connect(_err)
        self._worker.start()

    # -------------------------------------------------------------- Actions
    def _run_layer_bench(self, compare_all: bool):
        N, K = self.spn_N.value(), self.spn_K.value()
        alignment = max(32, self.cfg.effective_w4_group())
        if (compare_all or self.cfg.mode == "nvfp4") and K % alignment:
            QtWidgets.QMessageBox.warning(self, "维度不合法", f"所选 4-bit 内核要求 K={K} 是 {alignment} 的倍数。")
            return
        M = self.cmb_M.currentData()
        cfg_copy = rt.PrecisionConfig(**asdict(self.cfg))
        self._start_gpu_task(
            rt.benchmark_single_layer,
            self._on_layer_bench_done,
            N, K, M, cfg_copy,
            compare_all=compare_all,
            with_outliers=self.chk_outlier.isChecked(),
        )

    def _on_layer_bench_done(self, data: dict):
        res = data["results"]
        self.tbl_layer.setRowCount(0)
        chart_items = []
        colors = {"fp16": "#f59e0b", "fp8": "#10b981", "nvfp4": "#a855f7"}
        g8_tag = "/G32" if data["fp8_group_size"] == 32 else (f"/G{data['fp8_group_size']}" if data["fp8_group_size"] else "")
        labels = {
            "fp16": f"原生 ({data['native_fmt'].upper()})",
            "fp8": f"FP8 ({data['fp8_fmt']}{g8_tag})",
            "nvfp4": f"4-bit ({data['w4_fmt']}/G{data['w4_group']})",
        }
        short_bar = {
            "fp16": data["native_fmt"].upper(),
            "fp8": data["fp8_fmt"].upper(),
            "nvfp4": data["w4_fmt"].upper()[:7],
        }

        for m_key in ("fp16", "fp8", "nvfp4"):
            if m_key not in res:
                continue
            r = res[m_key]
            row = self.tbl_layer.rowCount()
            self.tbl_layer.insertRow(row)
            is_active = (m_key == data["active_mode"])
            name_str = f"★ {labels[m_key]}" if is_active else labels[m_key]
            snr_str = "∞ (无损)" if math.isinf(r["snr_db"]) else f"{r['snr_db']:.1f}"
            vals = [
                name_str,
                f"{r['us']:.1f}",
                f"{r['speedup_vs_fp16']:.2f}×",
                f"{r['bw_gbs']:.1f}",
                f"{r['tflops']:.2f}",
                f"{r['weight_mb']:.1f}",
                f"{r['peak_temp_mb']:.1f}",
                f"{-r['vram_saving_pct']:+.1f}%" if abs(r["vram_saving_pct"]) >= 0.05 else "0.0%",
                f"{r['y_err_pct']:.2f}%",
                snr_str,
            ]
            for c, txt in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(txt)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if is_active:
                    item.setForeground(QtGui.QColor(colors[m_key]))
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self.tbl_layer.setItem(row, c, item)
            chart_items.append((short_bar[m_key], r["speedup_vs_fp16"], r["weight_mb"], colors[m_key]))

        self.chart_layer.set_data(chart_items, f"层 {data['N']}×{data['K']} · Batch M={data['M']} · 当前激活: {self.cfg.active_short_label()}")
        self.lbl_status.setText(f"单层实测完成：{data['N']}×{data['K']} (M={data['M']})")

    def _populate_img_models(self):
        self.cmb_img_model.blockSignals(True)
        self.cmb_img_model.clear()
        engine = self.cmb_img_engine.currentData()
        if engine == "pretrained":
            for mid, label, meta in img_sc.PRETRAINED_PRESETS:
                self.cmb_img_model.addItem(label, (mid, meta))
            if self._custom_model_path:
                self.cmb_img_model.addItem(f"本地模型: {Path(self._custom_model_path).name}", (self._custom_model_path, dict(steps=20, cfg=7.5, size=512)))
        else:
            for akey, label, meta in img_sc.OFFLINE_ARCH_PRESETS:
                self.cmb_img_model.addItem(label, (akey, meta))
        self.cmb_img_model.blockSignals(False)
        self._on_img_model_changed()

    def _on_img_engine_changed(self):
        is_pre = self.cmb_img_engine.currentData() == "pretrained"
        self.btn_img_browse_model.setEnabled(is_pre)
        self.chk_hf_mirror.setEnabled(is_pre)
        self._populate_img_models()

    def _on_img_model_changed(self):
        data = self.cmb_img_model.currentData()
        if not data:
            return
        _id, meta = data
        self.spn_img_steps.setValue(int(meta.get("steps", 20)))
        self.spn_img_cfg.setValue(float(meta.get("cfg", 4.5)))
        idx = self.cmb_img_res.findData(int(meta.get("size", 512)))
        if idx >= 0:
            self.cmb_img_res.setCurrentIndex(idx)

    def _on_img_mode_changed(self):
        is_i2i = self.cmb_img_task.currentData() == "img2img"
        self.edt_init_img.setEnabled(is_i2i)
        self.btn_pick_init_img.setEnabled(is_i2i)
        self.spn_strength.setEnabled(is_i2i)
        if is_i2i:
            arr, _ = img_sc.load_rgb_image(self._init_img_path, 210, 210)
            self.img_ref_cap.setText("输入参考原图 (图生图)")
            self.img_ref_lbl.setPixmap(_np_rgb_to_pixmap(arr, 206))
        else:
            self.img_ref_cap.setText("FP16 参考基准图 (文生图)")

    def _pick_init_image(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择图生图参考图片", str(img_sc.OUTPUTS_DIR),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All Files (*)"
        )
        if fn:
            self._init_img_path = fn
            self.edt_init_img.setText(Path(fn).name)
            self.edt_init_img.setToolTip(fn)
            arr, _ = img_sc.load_rgb_image(fn, 210, 210)
            self.img_ref_cap.setText(f"输入参考原图: {Path(fn).name}")
            self.img_ref_lbl.setPixmap(_np_rgb_to_pixmap(arr, 206))

    def _browse_local_model(self):
        # Allow picking either a diffusers directory or a single .safetensors file
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择本地 .safetensors 模型文件（取消则选择模型目录）", str(img_sc.MODELS_CACHE_DIR),
            "Model Files (*.safetensors *.ckpt);;All Files (*)"
        )
        if not fn:
            fn = QtWidgets.QFileDialog.getExistingDirectory(self, "选择本地 Diffusers 模型目录", str(img_sc.MODELS_CACHE_DIR))
        if fn:
            self._custom_model_path = fn
            self._populate_img_models()
            self.cmb_img_model.setCurrentIndex(self.cmb_img_model.count() - 1)

    def _open_image_outputs(self):
        img_sc.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(img_sc.OUTPUTS_DIR)])

    def _run_image_scenario(self):
        cfg_copy = rt.PrecisionConfig(**asdict(self.cfg))
        task = self.cmb_img_task.currentData()
        engine = self.cmb_img_engine.currentData()
        model_data = self.cmb_img_model.currentData()
        model_key = model_data[0] if model_data else "dit_fast"
        prompt = self.edt_prompt.text().strip() or "a scenic mountain landscape at sunset"
        neg_prompt = self.edt_neg_prompt.text().strip()
        size = int(self.cmb_img_res.currentData() or 512)
        steps = self.spn_img_steps.value()
        cfg_scale = self.spn_img_cfg.value()
        seed = self.spn_img_seed.value()
        strength = self.spn_strength.value()
        init_path = self._init_img_path if task == "img2img" else None
        cmp_fp16 = self.chk_img_cmp.isChecked()

        if engine == "pretrained":
            self._start_gpu_task(
                img_sc.run_pretrained_generation,
                self._on_image_scenario_done,
                model_key, task, prompt, neg_prompt, cfg_copy,
                steps=steps, guidance_scale=cfg_scale, width=size, height=size,
                seed=seed, init_image_path=init_path, strength=strength,
                compare_fp16=cmp_fp16, use_hf_mirror=self.chk_hf_mirror.isChecked(),
            )
        else:
            self._start_gpu_task(
                img_sc.run_offline_pipeline_scenario,
                self._on_image_scenario_done,
                model_key, task, prompt, neg_prompt, cfg_copy,
                steps=steps, guidance_scale=cfg_scale, width=size, height=size,
                seed=seed, init_image_path=init_path, strength=strength,
                compare_fp16=cmp_fp16,
            )

    def _on_image_scenario_done(self, r: dict):
        cur = r["cur"]
        ref = r["ref"]
        task_zh = "图生图" if r["task"] == "img2img" else "文生图"

        # Left slot: show FP16 reference if available, else init photo (for img2img)
        if ref is not None:
            self.img_ref_cap.setText(f"FP16 基准图 ({ref['total_ms']/1000:.2f}s)")
            self.img_ref_lbl.setPixmap(_np_rgb_to_pixmap(ref["rgb"], 206))
        elif r["init_rgb"] is not None:
            self.img_ref_cap.setText("输入参考原图 (图生图)")
            self.img_ref_lbl.setPixmap(_np_rgb_to_pixmap(r["init_rgb"], 206))
        else:
            self.img_ref_cap.setText("单精度模式（未开 FP16 对照）")

        self.img_cur_cap.setText(f"{cur['label']} ({cur['total_ms']/1000:.2f}s)")
        self.img_cur_lbl.setPixmap(_np_rgb_to_pixmap(cur["rgb"], 206))
        self.img_diff_cap.setText("10× 残差热力图 (vs FP16)" if ref is not None else ("10× 变化热力图 (vs 原图)" if r["init_rgb"] is not None else "10× 残差热力图"))
        self.img_diff_lbl.setPixmap(_np_rgb_to_pixmap(r["diff_rgb"], 206))

        psnr_str = "∞ dB" if math.isinf(r["psnr_db"]) else ("N/A (FP16 OOM)" if math.isnan(r["psnr_db"]) else f"{r['psnr_db']:.2f} dB")
        ssim_str = "N/A" if math.isnan(r["ssim"]) else f"{r['ssim']:.4f}"
        stages = f"文本 {cur['text_ms']:.0f}ms"
        if r["task"] == "img2img":
            stages += f" + VAE编 {cur['vae_enc_ms']:.0f}ms"
        stages += f" + 去噪 {cur['denoise_ms']/1000:.2f}s + VAE解 {cur['vae_dec_ms']:.0f}ms"

        summary = (
            f"[{task_zh} · {cur['label']}]  总耗时 {cur['total_ms']/1000:.2f}s  ({stages})  |  "
            f"峰值显存 {cur['peak_mb']:.0f} MB  |  PSNR={psnr_str}  SSIM={ssim_str}"
        )
        self.lbl_img_metrics.setText(summary)
        self.lbl_img_metrics.setStyleSheet("color:#e6edf3; font-weight:600; border:none; font-size:12px;")

        model_name = r.get("model_id") or r.get("arch_title", "")
        str_info = f" · strength={r['strength']:.2f}" if r["task"] == "img2img" else ""
        log_entry = (
            f"=== [{task_zh}] {model_name} ({r['width']}×{r['height']}, {r['steps']}步{str_info}, CFG={r['cfg_scale']:.1f}) ===\n"
            f"  当前精度: {cur['label']} | 总耗时 {cur['total_ms']/1000:.2f}s | 峰值 {cur['peak_mb']:.0f} MB\n"
            f"  分阶段:   {stages}\n"
            f"  画质指标: PSNR={psnr_str} | SSIM={ssim_str}"
            + (f" | 相对 FP16 耗时 {cur['total_ms']/max(ref['total_ms'],1e-6):.2f}×" if ref is not None else "")
            + f"\n  已保存:   {r['saved_cur']}\n"
        )
        self.txt_img_log.appendPlainText(log_entry)
        self.lbl_status.setText(f"{task_zh}实测完成：{cur['label']} 耗时 {cur['total_ms']/1000:.2f}s，已保存至 outputs/")

    def _run_llm_bench(self, model_key: str):
        cfg_copy = rt.PrecisionConfig(**asdict(self.cfg))
        self._start_gpu_task(rt.run_llm_benchmark, self._on_llm_done, model_key, cfg_copy)

    def _on_llm_done(self, r: dict):
        row = self.tbl_llm.rowCount()
        self.tbl_llm.insertRow(row)
        vals = [
            r["title"],
            r.get("mode_label", r["mode"].upper()),
            f"{r['weights_mb']:.0f} MB",
            f"{r['peak_mb']:.0f} MB",
            f"{r['build_s']:.1f} s",
            f"{r['prefill512_tps']:.0f} t/s",
            f"{r['decode_b1_tps']:.1f} tok/s",
            f"{r['decode_b4_tps']:.1f} tok/s",
            f"{r['decode_b8_tps']:.1f} tok/s",
        ]
        color = "#a855f7" if r["mode"] == "nvfp4" else ("#10b981" if r["mode"] == "fp8" else "#f59e0b")
        for c, txt in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(txt)
            it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if c == 1:
                it.setForeground(QtGui.QColor(color))
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.tbl_llm.setItem(row, c, it)
        self.lbl_status.setText(f"LLM 实测完成：{r['title']} [{r['mode'].upper()}] Decode B=1 = {r['decode_b1_tps']:.1f} tok/s")

    def _run_audit(self):
        self.txt_audit_log.clear()
        self._start_gpu_task(rt.run_kernel_audit, self._on_audit_done)

    def _on_audit_done(self, r: dict):
        self.tbl_kernels.setRowCount(0)
        for k in r["kernels"]:
            row = self.tbl_kernels.rowCount()
            self.tbl_kernels.insertRow(row)
            for c, txt in enumerate([k["name"], str(k["regs"]), str(k["local_b"]), str(k["smem_b"])]):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if c == 2:
                    it.setForeground(QtGui.QColor("#34d399" if k["local_b"] == 0 else "#f87171"))
                self.tbl_kernels.setItem(row, c, it)
        self.txt_audit_log.setPlainText("\n".join(r["logs"]))
        if r["all_passed"]:
            self.lbl_audit_badge.setText("✓ 全部通过 (0 溢出)")
            self.lbl_audit_badge.setStyleSheet("color:#34d399; font-weight:700;")
        else:
            self.lbl_audit_badge.setText("✗ 存在异常")
            self.lbl_audit_badge.setStyleSheet("color:#f87171; font-weight:700;")

    def _copy_snippet(self):
        QtWidgets.QApplication.clipboard().setText(self.txt_snippet.toPlainText())
        self.lbl_status.setText("已复制 Python 接入代码到剪贴板。")

    def _open_config_dir(self):
        rt.save_config(self.cfg)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(rt.DEFAULT_CONFIG_PATH)])


COMBO_POPUP_QSS = """
QListView {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #58a6ff;
    outline: 0;
    padding: 3px;
}
QListView::item {
    background-color: #161b22;
    color: #e6edf3;
    min-height: 26px;
    padding: 4px 10px;
    border-radius: 4px;
}
QListView::item:hover {
    background-color: #21262d;
    color: #ffffff;
}
QListView::item:selected {
    background-color: #1f6feb;
    color: #ffffff;
}
"""


def build_dark_palette() -> QtGui.QPalette:
    pal = QtGui.QPalette()
    bg = QtGui.QColor("#0d1117")
    card = QtGui.QColor("#161b22")
    alt = QtGui.QColor("#1c2128")
    btn = QtGui.QColor("#21262d")
    txt = QtGui.QColor("#e6edf3")
    dim = QtGui.QColor("#6e7681")
    hi = QtGui.QColor("#1f6feb")
    white = QtGui.QColor("#ffffff")

    pal.setColor(QtGui.QPalette.ColorRole.Window, bg)
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, txt)
    pal.setColor(QtGui.QPalette.ColorRole.Base, card)
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, alt)
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, card)
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, txt)
    pal.setColor(QtGui.QPalette.ColorRole.Text, txt)
    pal.setColor(QtGui.QPalette.ColorRole.Button, btn)
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, txt)
    pal.setColor(QtGui.QPalette.ColorRole.BrightText, white)
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, hi)
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, white)
    pal.setColor(QtGui.QPalette.ColorRole.PlaceholderText, dim)

    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text, dim)
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.ButtonText, dim)
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText, dim)
    return pal


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Dark)
    app.setPalette(build_dark_palette())
    app.setStyleSheet(APP_QSS)
    win = PrecisionSwitcherWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
