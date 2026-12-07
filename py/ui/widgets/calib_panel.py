"""
颜色标定操作面板
================
悬浮在产线页预览区上方的标定模式 UI（仅标定时 show）。

职责：
- 醒目横幅「颜色标定模式」
- 颜色类别下拉（可编辑 = 类别可自定义）＋增/删类别
- 每个颜色的 H/S/V 分类区间（与面积规格区间同款）
- 当前选中框信息 + 「添加样本」（由 page 喂入选中状态）
- 当前类别样本列表（删除单条 / 重算 HSV）
- 「退出标定」

样本的帧裁剪/校验在 production_page（需要访问 Worker），
本面板只做展示与用户意图转发，数据操作走 ColorSampleStore。
"""
from typing import Dict, List, Optional
import os

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QListWidget, QListWidgetItem, QFrame, QMessageBox,
    QSpinBox, QScrollArea
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap

from vision.color_samples import ColorSampleStore


class CalibPanel(QFrame):
    """标定模式操作面板。"""

    # page 必须连接的两个信号（涉及帧/检测数据，只能 page 做）
    add_sample_requested = pyqtSignal(str, str)   # (颜色类别, 规格)
    exit_requested = pyqtSignal()

    def __init__(self, store: ColorSampleStore, parent=None):
        super().__init__(parent)
        self._store = store
        self._hsv_loading = False
        self.setObjectName("calibPanel")
        self.setStyleSheet("""
            #calibPanel {
                background: rgba(20, 24, 32, 230);
                border: 2px solid #ffdc00;
                border-radius: 8px;
            }
            #calibPanel QWidget {
                background-color: transparent;
                color: #eee;
            }
            #calibPanel QScrollArea {
                border: none; background: transparent;
            }
            QToolTip {
                color: #ffffff; background: #222222;
                border: 1px solid #666666; padding: 4px 6px;
            }
            QLabel { color: #eee; font-size: 12px; background: transparent; }
            QLabel#banner {
                color: #ffdc00; font-size: 15px; font-weight: bold;
                padding: 4px 2px;
            }
            QLabel#sel_info { color: #8f8; font-size: 12px; }
            QPushButton {
                background: #2d3748; color: #eee; border: 1px solid #4a5568;
                border-radius: 4px; padding: 5px 12px; font-size: 12px;
            }
            QPushButton:hover { background: #3d4a5c; }
            QPushButton:disabled { color: #777; background: #222; }
            QPushButton#addBtn {
                background: #2b6cb0; border-color: #3182ce; font-weight: bold;
            }
            QPushButton#addBtn:hover { background: #3182ce; }
            QPushButton#exitBtn {
                background: #c53030; border-color: #e53e3e; font-weight: bold;
            }
            QPushButton#exitBtn:hover { background: #e53e3e; }
            QComboBox, QListWidget {
                background: #1a202c; color: #eee;
                border: 1px solid #4a5568; border-radius: 4px;
                padding: 2px 4px; font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background: #1a202c; color: #eee;
                selection-background-color: #3182ce;
            }
            QListWidget::item { padding: 2px; }
            QListWidget::item:selected { background: #3182ce; }
            QScrollBar:vertical {
                background: #1a202c; width: 10px; margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #4a5568; border-radius: 5px; min-height: 30px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
        """)
        self.setFixedWidth(380)

        # 外层：滚动区包住全部内容（小屏可上下滑）
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)  # 内容随面板宽度拉伸
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        inner.setObjectName("calibInner")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._scroll = scroll

        # --- 横幅 + 退出 ---
        top = QHBoxLayout()
        banner = QLabel("● 颜色标定模式 · 槽位1 深度相机")
        banner.setObjectName("banner")
        top.addWidget(banner, 1)
        btn_exit = QPushButton("退出标定")
        btn_exit.setObjectName("exitBtn")
        btn_exit.clicked.connect(self.exit_requested.emit)
        top.addWidget(btn_exit)
        lay.addLayout(top)

        # --- 选中框信息 ---
        self._lbl_sel = QLabel("未选中检测框")
        self._lbl_sel.setObjectName("sel_info")
        self._lbl_sel.setWordWrap(True)
        lay.addWidget(self._lbl_sel)

        # --- 颜色类别（可编辑=自定义） + 增删 ---
        row_c = QHBoxLayout()
        row_c.addWidget(QLabel("颜色:"))
        self.combo_color = QComboBox()
        self.combo_color.setEditable(True)
        self.combo_color.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo_color.setMinimumWidth(90)
        self.combo_color.setToolTip("选择或输入新颜色类别（回车确认）")
        self._enable_input_method(self.combo_color)
        # 切颜色 → 下方列表立刻跟着显示该颜色的样本
        self.combo_color.currentTextChanged.connect(self._on_color_selected)
        row_c.addWidget(self.combo_color, 1)
        btn_add_color = QPushButton("＋类别")
        btn_add_color.setFixedWidth(60)
        btn_add_color.clicked.connect(self._on_add_color)
        row_c.addWidget(btn_add_color)
        btn_del_color = QPushButton("－类别")
        btn_del_color.setFixedWidth(60)
        btn_del_color.setToolTip("删除当前类别及其全部样本")
        btn_del_color.clicked.connect(self._on_del_color)
        row_c.addWidget(btn_del_color)
        lay.addLayout(row_c)

        # --- 规格（大小，可自定义） + 增删 ---
        row_s = QHBoxLayout()
        row_s.addWidget(QLabel("规格:"))
        self.combo_spec = QComboBox()
        self.combo_spec.setEditable(True)
        self.combo_spec.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo_spec.setMinimumWidth(90)
        self.combo_spec.setToolTip("选择或输入规格名（如 大/小），回车确认")
        self._enable_input_method(self.combo_spec)
        # 切规格 → 区间回显跟着换到该 颜色+规格 绑定的值
        self.combo_spec.currentTextChanged.connect(self._on_spec_selected)
        row_s.addWidget(self.combo_spec, 1)
        btn_add_spec = QPushButton("＋规格")
        btn_add_spec.setFixedWidth(60)
        btn_add_spec.clicked.connect(self._on_add_spec)
        row_s.addWidget(btn_add_spec)
        btn_del_spec = QPushButton("－规格")
        btn_del_spec.setFixedWidth(60)
        btn_del_spec.setToolTip("删除当前规格（样本上的规格清空）")
        btn_del_spec.clicked.connect(self._on_del_spec)
        row_s.addWidget(btn_del_spec)
        lay.addLayout(row_s)

        # --- 规格判断依据：面积 px² 或深度 mm，两种区间独立保存 ---
        row_metric = QHBoxLayout()
        row_metric.addWidget(QLabel("判定依据:"))
        self.combo_spec_metric = QComboBox()
        self.combo_spec_metric.addItem("检测框大小", "area")
        self.combo_spec_metric.addItem("深度值", "depth")
        self.combo_spec_metric.setStyleSheet("""
            background: #1a202c; color: #eee;
            border: 1px solid #4a5568; border-radius: 4px;
            padding: 2px 4px; font-size: 12px;
        """)
        self.combo_spec_metric.setToolTip(
            "检测框大小按精测框面积 px²；深度值按检测框中心深度 mm")
        row_metric.addWidget(self.combo_spec_metric, 1)
        lay.addLayout(row_metric)

        # --- 规格区间（与当前 颜色+规格 绑定，两头都满足才命中） ---
        row_t = QHBoxLayout()
        row_t.addWidget(QLabel("区间:"))
        self.spin_min = QSpinBox()
        self.spin_min.setRange(0, 10_000_000)
        self.spin_min.setSingleStep(500)
        self.spin_min.setGroupSeparatorShown(True)
        self.spin_min.setSuffix(" px²")
        self.spin_min.setToolTip("框面积下限（含）：≥ 下限 且 ≤ 上限 才算该规格")
        row_t.addWidget(self.spin_min, 1)
        row_t.addWidget(QLabel("～"))
        self.spin_max = QSpinBox()
        self.spin_max.setRange(0, 10_000_000)
        self.spin_max.setSingleStep(500)
        self.spin_max.setGroupSeparatorShown(True)
        self.spin_max.setSuffix(" px²")
        self.spin_max.setToolTip("框面积上限（含）：≥ 下限 且 ≤ 上限 才算该规格")
        row_t.addWidget(self.spin_max, 1)
        lay.addLayout(row_t)
        self.spin_min.valueChanged.connect(self._on_spec_range_changed)
        self.spin_max.valueChanged.connect(self._on_spec_range_changed)
        self.combo_spec_metric.currentIndexChanged.connect(
            self._on_spec_metric_changed)

        # --- HSV 区间（当前颜色绑定；H/S/V 三头都满足才认色） ---
        hsv_head = QHBoxLayout()
        hsv_head.addWidget(QLabel("HSV:"))
        self._lbl_hsv_hint = QLabel("未设置")
        self._lbl_hsv_hint.setObjectName("sel_info")
        hsv_head.addWidget(self._lbl_hsv_hint, 1)
        btn_hsv_sample = QPushButton("按样本")
        btn_hsv_sample.setFixedWidth(60)
        btn_hsv_sample.setToolTip("按当前颜色已有样本的 HSV 范围生成并保存阈值")
        btn_hsv_sample.clicked.connect(self._on_hsv_from_samples)
        hsv_head.addWidget(btn_hsv_sample)
        btn_hsv_clear = QPushButton("清除")
        btn_hsv_clear.setFixedWidth(52)
        btn_hsv_clear.setToolTip("清除当前颜色 HSV 阈值")
        btn_hsv_clear.clicked.connect(self._on_hsv_clear)
        hsv_head.addWidget(btn_hsv_clear)
        lay.addLayout(hsv_head)

        self._hsv_spins = {}
        for key, label, max_value, tip in (
            ("h", "H:", 179, "色相 0~179；下限大于上限表示跨 0 区间，如 170~10"),
            ("s", "S:", 255, "饱和度 0~255，闭区间"),
            ("v", "V:", 255, "明度 0~255，闭区间"),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            spin_min = QSpinBox()
            spin_min.setRange(0, max_value)
            spin_min.setToolTip(tip)
            row.addWidget(spin_min, 1)
            row.addWidget(QLabel("～"))
            spin_max = QSpinBox()
            spin_max.setRange(0, max_value)
            spin_max.setToolTip(tip)
            row.addWidget(spin_max, 1)
            self._hsv_spins[key] = (spin_min, spin_max)
            spin_min.valueChanged.connect(self._on_hsv_range_changed)
            spin_max.valueChanged.connect(self._on_hsv_range_changed)
            lay.addLayout(row)

        # --- 添加样本 ---
        self.btn_add_sample = QPushButton("添加样本")
        self.btn_add_sample.setObjectName("addBtn")
        self.btn_add_sample.setEnabled(False)
        self.btn_add_sample.setToolTip("截取当前选中检测框的原始图像区域并保存")
        self.btn_add_sample.clicked.connect(self._on_add_sample)
        lay.addWidget(self.btn_add_sample)

        # --- 样本列表 ---
        row_l = QHBoxLayout()
        self._lbl_count = QLabel("样本: 0")
        row_l.addWidget(self._lbl_count)
        row_l.addStretch(1)
        lay.addLayout(row_l)

        self.list_samples = QListWidget()
        self.list_samples.setMinimumHeight(90)
        self.list_samples.setMaximumHeight(130)
        self.list_samples.currentRowChanged.connect(self._on_sample_row_changed)
        lay.addWidget(self.list_samples, 1)

        # --- 选中样本的截图预览（点击列表条目显示当时的裁剪图） ---
        self._lbl_preview_cap = QLabel("")
        self._lbl_preview_cap.setObjectName("sel_info")
        self._lbl_preview_cap.setWordWrap(True)
        lay.addWidget(self._lbl_preview_cap)
        self._lbl_preview = QLabel("")
        self._lbl_preview.setFixedHeight(110)
        self._lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_preview.setStyleSheet(
            "background:#111; border:1px solid #4a5568; border-radius:4px;")
        self._lbl_preview.setText("点击列表条目查看截图")
        lay.addWidget(self._lbl_preview)

        btn_del_sample = QPushButton("删除选中样本")
        btn_del_sample.clicked.connect(self._on_del_sample)
        lay.addWidget(btn_del_sample)

        self._reload_colors()

    # ============ 供 page 调用 ============
    def set_selected_info(self, text: str, has_selection: bool):
        """page 在点选/清选时更新；has_selection 控制添加按钮使能。"""
        self._lbl_sel.setText(text or "未选中检测框")
        self.btn_add_sample.setEnabled(bool(has_selection))

    def refresh(self):
        """颜色/规格/样本/区间数据变化后刷新下拉与列表。"""
        self._load_spec_metric()
        self._reload_colors()
        self._reload_specs()
        self._load_spec_range()

    def current_color(self) -> str:
        return self.combo_color.currentText().strip()

    @staticmethod
    def _enable_input_method(combo: QComboBox) -> None:
        """确保可编辑下拉框的内部编辑器可以接收 Linux 输入法事件。"""
        combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        combo.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        editor = combo.lineEdit()
        if editor is not None:
            editor.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            editor.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
            editor.setInputMethodHints(Qt.InputMethodHint.ImhNone)

    def _on_color_selected(self, _text: str):
        """颜色下拉切换 → 列表只显示该颜色的样本，区间回显该颜色的绑定。"""
        self._reload_samples()
        self._load_spec_range()
        self._load_hsv_range()

    def _on_spec_selected(self, _text: str):
        """规格下拉切换 → 区间回显该 颜色+规格 绑定的值。"""
        self._load_spec_range()

    def wheelEvent(self, event):
        """滚轮只滚面板内容，绝不透传给底层预览（否则预览跟着缩放）。"""
        sb = self._scroll.verticalScrollBar()
        delta = event.angleDelta().y()
        if delta and sb.maximum() > sb.minimum():
            sb.setValue(sb.value() - delta)
        event.accept()

    # ============ 内部 ============
    def _reload_colors(self):
        cur = self.current_color()
        colors = self._store.list_colors()
        self.combo_color.blockSignals(True)
        self.combo_color.clear()
        self.combo_color.addItems(colors)
        if cur and cur in colors:
            self.combo_color.setCurrentText(cur)
        elif colors:
            self.combo_color.setCurrentIndex(0)
        elif cur:
            self.combo_color.setCurrentText(cur)
        self.combo_color.blockSignals(False)
        self._reload_samples()
        self._load_hsv_range()

    def current_spec(self) -> str:
        return self.combo_spec.currentText().strip()

    def _reload_specs(self):
        cur = self.current_spec()
        specs = self._store.list_specs()
        self.combo_spec.blockSignals(True)
        self.combo_spec.clear()
        self.combo_spec.addItems(specs)
        if cur and cur in specs:
            self.combo_spec.setCurrentText(cur)
        elif specs:
            self.combo_spec.setCurrentIndex(0)
        elif cur:
            self.combo_spec.setCurrentText(cur)
        self.combo_spec.blockSignals(False)

    def _load_spec_metric(self):
        metric = self._store.get_spec_metric()
        self.combo_spec_metric.blockSignals(True)
        idx = self.combo_spec_metric.findData(metric)
        self.combo_spec_metric.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_spec_metric.blockSignals(False)
        self._update_spec_range_controls(metric)

    def _update_spec_range_controls(self, metric: str):
        is_depth = metric == "depth"
        for spin in (self.spin_min, self.spin_max):
            spin.blockSignals(True)
            spin.setRange(0, 10_000 if is_depth else 10_000_000)
            spin.setSingleStep(10 if is_depth else 500)
            spin.setSuffix(" mm" if is_depth else " px²")
            spin.blockSignals(False)

    def _on_spec_metric_changed(self, _index: int):
        metric = self.combo_spec_metric.currentData() or "area"
        self._store.set_spec_metric(metric)
        self._update_spec_range_controls(metric)
        self._load_spec_range()

    def _load_spec_range(self):
        """回显当前判断依据下 颜色+规格 的绑定区间。"""
        color, spec = self.current_color(), self.current_spec()
        metric = self.combo_spec_metric.currentData() or "area"
        r = (self._store.get_spec_range(color, spec, metric)
             if color and spec else None)
        default_hi = 10_000 if metric == "depth" else 10_000_000
        lo, hi = r if r is not None else (0, default_hi)
        self.spin_min.blockSignals(True)
        self.spin_max.blockSignals(True)
        self.spin_min.setValue(lo)
        self.spin_max.setValue(hi)
        self.spin_min.blockSignals(False)
        self.spin_max.blockSignals(False)

    def _on_spec_range_changed(self, *_):
        """改区间数值 → 立刻写回当前 颜色+规格 的绑定。"""
        color, spec = self.current_color(), self.current_spec()
        if not color or not spec:
            return
        metric = self.combo_spec_metric.currentData() or "area"
        self._store.set_spec_range(
            color, spec, self.spin_min.value(), self.spin_max.value(), metric)

    def _set_hsv_controls(self, values: Dict[str, List[int]]):
        """写入三组 spinbox，不触发自动保存。"""
        self._hsv_loading = True
        for key in ("h", "s", "v"):
            spin_min, spin_max = self._hsv_spins[key]
            lo, hi = values.get(key, [spin_min.minimum(), spin_max.maximum()])
            spin_min.blockSignals(True)
            spin_max.blockSignals(True)
            spin_min.setValue(int(lo))
            spin_max.setValue(int(hi))
            spin_min.blockSignals(False)
            spin_max.blockSignals(False)
        self._hsv_loading = False

    def _load_hsv_range(self):
        """选中颜色 → 回显已保存阈值；未保存时显示样本建议值。"""
        color = self.current_color()
        self._lbl_hsv_hint.setText("未设置" if color else "无颜色")
        values = (
            self._store.get_hsv_range(color)
            or self._store.suggested_hsv_range(color)
            or {"h": [0, 179], "s": [0, 255], "v": [0, 255]}
        )
        self._set_hsv_controls(values)
        if self._store.get_hsv_range(color) is not None:
            self._lbl_hsv_hint.setText("已设置")
        elif color:
            self._lbl_hsv_hint.setText("样本建议（未保存）")

    def _on_hsv_range_changed(self, *_):
        """修改任意 HSV 上下限 → 立刻保存当前颜色阈值。"""
        if self._hsv_loading:
            return
        color = self.current_color()
        if not color:
            return
        values = {
            key: [spins[0].value(), spins[1].value()]
            for key, spins in self._hsv_spins.items()
        }
        if self._store.set_hsv_range(
                color,
                values["h"][0], values["h"][1],
                values["s"][0], values["s"][1],
                values["v"][0], values["v"][1]):
            self._lbl_hsv_hint.setText("已设置")

    def _on_hsv_from_samples(self):
        """按当前颜色样本的 HSV 覆盖范围生成阈值并保存。"""
        color = self.current_color()
        values = self._store.suggested_hsv_range(color) if color else None
        if values is None:
            self._lbl_hsv_hint.setText("无样本")
            return
        self._set_hsv_controls(values)
        self._on_hsv_range_changed()

    def _on_hsv_clear(self):
        """清除当前颜色 HSV 阈值并显示样本建议。"""
        color = self.current_color()
        if color:
            self._store.clear_hsv_range(color)
        self._load_hsv_range()

    def _on_add_spec(self):
        name = self.current_spec()
        if not name:
            return
        if self._store.add_spec(name):
            self._reload_specs()
        self.combo_spec.setCurrentText(name)
        # setCurrentText 触发 _on_spec_selected → 区间回显新规格的绑定（默认值）

    def _on_del_spec(self):
        name = self.current_spec()
        if not name:
            return
        n = self._store.remove_spec(name)
        self._reload_specs()
        self._load_spec_range()
        self.set_selected_info(f"已删规格 {name}（{n} 样本清空规格）", False)

    def _reload_samples(self):
        color = self.current_color()
        self.list_samples.blockSignals(True)
        self.list_samples.clear()
        self.list_samples.blockSignals(False)
        samples = self._store.list_samples(color)
        # 显示格式：编号 颜色 规格 检测类别（规格未设显示 —）
        for i, s in enumerate(samples, 1):
            spec = s.get("spec") or "—"
            item = QListWidgetItem(
                f"{i:02d}  {color}  {spec}  {s.get('cls_name', '')}")
            item.setData(Qt.ItemDataRole.UserRole, s.get("id"))
            self.list_samples.addItem(item)
        self._lbl_count.setText(f"样本: {len(samples)}")
        # 列表重建 → 预览同步清掉（避免显示已删/他类别的图）
        self._clear_preview()

    def _clear_preview(self):
        self._lbl_preview.setText("点击列表条目查看截图")
        self._lbl_preview.setPixmap(QPixmap())
        self._lbl_preview_cap.setText("")

    def _on_sample_row_changed(self, row: int):
        """点列表条目 → 显示该样本当时裁剪的截图。"""
        if row < 0:
            self._clear_preview()
            return
        item = self.list_samples.item(row)
        if item is None:
            self._clear_preview()
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        samples = self._store.list_samples(self.current_color())
        sample = next((s for s in samples if s.get("id") == sid), None)
        if sample is None:
            self._clear_preview()
            return
        path = os.path.join(self._store._base_dir, sample.get("image", ""))
        pix = QPixmap(path)
        if pix.isNull():
            self._lbl_preview.setText("截图文件不存在")
            self._lbl_preview_cap.setText("")
            return
        # 保持比例缩进预览框
        self._lbl_preview.setPixmap(pix.scaled(
            self._lbl_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        hsv = sample.get("hsv", [])
        self._lbl_preview_cap.setText(
            f"{sample.get('id', '')[-12:]}  {sample.get('color', '')}·"
            f"{sample.get('spec') or '—'}  "
            f"{sample.get('cls_name', '')}  HSV={hsv}")

    def _on_add_color(self):
        name = self.current_color()
        if not name:
            return
        if self._store.add_color(name):
            self._reload_colors()
            self.combo_color.setCurrentText(name)
        else:
            self.combo_color.setCurrentText(name)

    def _on_del_color(self):
        name = self.current_color()
        if not name:
            return
        n = self._store.sample_count(name)
        ret = QMessageBox.question(
            self, "删除类别",
            f"删除颜色「{name}」及其 {n} 个样本？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            return
        removed = self._store.remove_color(name)
        self._reload_colors()
        self.set_selected_info(
            f"已删类别 {name}（{removed} 样本）", False)

    def _on_add_sample(self):
        color = self.current_color()
        if not color:
            self.set_selected_info("请先选择/输入颜色类别", False)
            return
        self.add_sample_requested.emit(color, self.current_spec())

    def _on_del_sample(self):
        item = self.list_samples.currentItem()
        if item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid and self._store.remove_sample(sid):
            self._reload_samples()

