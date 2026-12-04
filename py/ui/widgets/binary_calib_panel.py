"""HSV 二值化标定面板。"""

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vision.binary_calibration import (
    GROUP_EXCLUDE,
    GROUP_INCLUDE,
    BinaryCalibrationStore,
)


class BinaryCalibPanel(QFrame):
    exit_requested = pyqtSignal()
    sample_rect_requested = pyqtSignal()
    preview_changed = pyqtSignal(str)

    def __init__(self, store: BinaryCalibrationStore, parent=None):
        super().__init__(parent)
        self._store = store
        self._pending_patch = None
        self.setObjectName("binaryCalibPanel")
        self.setStyleSheet("""
            #binaryCalibPanel {
                background: rgba(20, 24, 32, 230);
                border: 2px solid #42d392;
                border-radius: 8px;
            }
            #binaryCalibPanel QWidget {
                background-color: transparent;
                color: #eee;
            }
            #binaryCalibPanel QScrollArea {
                border: none; background: transparent;
            }
            QToolTip {
                color: #ffffff; background: #222222;
                border: 1px solid #666666; padding: 4px 6px;
            }
            QLabel { color: #eee; font-size: 12px; background: transparent; }
            QLabel#banner {
                color: #42d392; font-size: 15px; font-weight: bold;
                padding: 4px 2px;
            }
            QLabel#sel_info { color: #8f8; font-size: 12px; }
            QLabel#groupTitle {
                font-size: 12px; font-weight: bold; padding: 3px 2px;
            }
            QLabel#groupInclude { color: #42d392; }
            QLabel#groupExclude { color: #ff8c69; }
            QPushButton {
                background: #2d3748; color: #eee; border: 1px solid #4a5568;
                border-radius: 4px; padding: 5px 10px; font-size: 12px;
            }
            QPushButton:hover { background: #3d4a5c; }
            QPushButton:checked {
                background: #2b6cb0; border-color: #3182ce; font-weight: bold;
            }
            QPushButton#exitBtn {
                background: #c53030; border-color: #e53e3e; font-weight: bold;
            }
            QPushButton#exitBtn:hover { background: #e53e3e; }
            QListWidget, QSpinBox {
                background: #1a202c; color: #eee;
                border: 1px solid #4a5568; border-radius: 4px;
                padding: 2px 4px; font-size: 12px;
            }
            QListWidget::item { padding: 3px; }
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

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        top = QHBoxLayout()
        banner = QLabel("● 二值化标定 · HSV范围")
        banner.setObjectName("banner")
        top.addWidget(banner, 1)
        btn_exit = QPushButton("退出标定")
        btn_exit.setObjectName("exitBtn")
        btn_exit.clicked.connect(self.exit_requested.emit)
        top.addWidget(btn_exit)
        lay.addLayout(top)

        row_pick = QHBoxLayout()
        row_pick.addWidget(QLabel("样本范围:"))
        row_pick.addStretch(1)
        self.btn_pick = QPushButton("框选样本")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("在画面中拖动矩形，采集矩形内过滤黑白后的颜色")
        self.btn_pick.clicked.connect(self._on_sample_rect_clicked)
        row_pick.addWidget(self.btn_pick)
        lay.addLayout(row_pick)

        self._spins = {}
        for key, label, max_value in (
                ("h", "H:", 179), ("s", "S:", 255), ("v", "V:", 255)):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            spin_min = QSpinBox()
            spin_min.setRange(0, max_value)
            row.addWidget(spin_min, 1)
            row.addWidget(QLabel("～"))
            spin_max = QSpinBox()
            spin_max.setRange(0, max_value)
            row.addWidget(spin_max, 1)
            self._spins[key] = (spin_min, spin_max)
            lay.addLayout(row)
        for key, (lo, hi) in (
                ("h", (0, 179)), ("s", (0, 255)), ("v", (0, 255))):
            self._spins[key][0].setValue(lo)
            self._spins[key][1].setValue(hi)
        self._spins["h"][0].setToolTip("H 下限大于上限表示跨0，如 170～10")

        row_actions = QHBoxLayout()
        btn_add_include = QPushButton("＋保留范围")
        btn_add_include.clicked.connect(
            lambda: self._on_add_range(GROUP_INCLUDE))
        row_actions.addWidget(btn_add_include, 1)
        btn_add_exclude = QPushButton("＋排除范围")
        btn_add_exclude.clicked.connect(
            lambda: self._on_add_range(GROUP_EXCLUDE))
        row_actions.addWidget(btn_add_exclude, 1)
        btn_del_range = QPushButton("删除")
        btn_del_range.clicked.connect(self._on_remove_range)
        row_actions.addWidget(btn_del_range, 1)
        lay.addLayout(row_actions)

        row_preview = QHBoxLayout()
        row_preview.addWidget(QLabel("预览:"))
        self.btn_highlight = QPushButton("原图")
        self.btn_highlight.setCheckable(True)
        self.btn_highlight.setChecked(True)
        self.btn_binary = QPushButton("黑白结果")
        self.btn_binary.setCheckable(True)
        preview_group = QButtonGroup(self)
        preview_group.setExclusive(True)
        preview_group.addButton(self.btn_highlight)
        preview_group.addButton(self.btn_binary)
        self.btn_highlight.clicked.connect(
            lambda: self.preview_changed.emit("highlight"))
        self.btn_binary.clicked.connect(
            lambda: self.preview_changed.emit("calibration_binary"))
        row_preview.addWidget(self.btn_highlight, 1)
        row_preview.addWidget(self.btn_binary, 1)
        lay.addLayout(row_preview)

        row_connect = QHBoxLayout()
        row_connect.addWidget(QLabel("断裂连接:"))
        self.spin_connect_gap = QSpinBox()
        self.spin_connect_gap.setRange(0, 30)
        self.spin_connect_gap.setSuffix(" px")
        self.spin_connect_gap.setToolTip(
            "距离不超过该值的白色碎片连接为连续前景，0 为关闭")
        self.spin_connect_gap.valueChanged.connect(
            self._on_connect_gap_changed)
        row_connect.addWidget(self.spin_connect_gap, 1)
        lay.addLayout(row_connect)

        include_title = QLabel("保留范围（输出 1）")
        include_title.setObjectName("groupTitle")
        include_title.setProperty("class", "groupInclude")
        include_title.setStyleSheet("color: #42d392;")
        lay.addWidget(include_title)
        self.list_include_ranges = QListWidget()
        self.list_include_ranges.setMinimumHeight(105)
        self.list_include_ranges.itemSelectionChanged.connect(
            lambda: self._on_range_selected(GROUP_INCLUDE))
        lay.addWidget(self.list_include_ranges)

        exclude_title = QLabel("排除范围（输出 0，优先）")
        exclude_title.setObjectName("groupTitle")
        exclude_title.setStyleSheet("color: #ff8c69;")
        lay.addWidget(exclude_title)
        self.list_exclude_ranges = QListWidget()
        self.list_exclude_ranges.setMinimumHeight(105)
        self.list_exclude_ranges.itemSelectionChanged.connect(
            lambda: self._on_range_selected(GROUP_EXCLUDE))
        lay.addWidget(self.list_exclude_ranges)

        self.lbl_sample_preview = QLabel("选择范围查看当时保存的矩形截图")
        self.lbl_sample_preview.setFixedHeight(100)
        self.lbl_sample_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sample_preview.setStyleSheet(
            "background:#111; border:1px solid #4a5568; border-radius:4px;")
        lay.addWidget(self.lbl_sample_preview)

        self._lbl_status = QLabel("可分别添加保留范围和排除范围")
        self._lbl_status.setObjectName("sel_info")
        lay.addWidget(self._lbl_status)
        self.refresh()

    def refresh(self):
        self.spin_connect_gap.blockSignals(True)
        self.spin_connect_gap.setValue(self._store.get_connect_gap_px())
        self.spin_connect_gap.blockSignals(False)
        self._reload_ranges()

    def _on_connect_gap_changed(self, value: int):
        if self._store.set_connect_gap_px(value):
            self._lbl_status.setText(f"断裂连接距离：{int(value)} px")
        else:
            self._lbl_status.setText("断裂连接距离保存失败")

    def _list_for_group(self, group_id: str) -> QListWidget:
        return (
            self.list_exclude_ranges
            if group_id == GROUP_EXCLUDE else self.list_include_ranges
        )

    def _reload_ranges(self):
        for group_id in (GROUP_INCLUDE, GROUP_EXCLUDE):
            list_widget = self._list_for_group(group_id)
            list_widget.blockSignals(True)
            list_widget.clear()
            for item in self._store.list_ranges(group_id):
                list_item = QListWidgetItem(self._range_text(item))
                list_item.setData(Qt.ItemDataRole.UserRole, item["id"])
                list_widget.addItem(list_item)
            list_widget.blockSignals(False)

    @staticmethod
    def _range_text(item) -> str:
        return (
            f"H {item['h'][0]}~{item['h'][1]}   "
            f"S {item['s'][0]}~{item['s'][1]}   "
            f"V {item['v'][0]}~{item['v'][1]}"
        )

    def _on_add_range(self, group_id: str):
        values = {
            key: (spins[0].value(), spins[1].value())
            for key, spins in self._spins.items()
        }
        range_id = self._store.add_range(
            group_id,
            values["h"][0], values["h"][1],
            values["s"][0], values["s"][1],
            values["v"][0], values["v"][1],
            sample_bgr=self._pending_patch)
        if range_id:
            self._reload_ranges()
            self._show_range_sample(group_id, range_id)
            name = "保留" if group_id == GROUP_INCLUDE else "排除"
            self._lbl_status.setText(f"已添加{name}范围")
        else:
            self._lbl_status.setText("HSV 范围添加失败")

    def _selected_range(self) -> Optional[tuple]:
        for group_id in (GROUP_INCLUDE, GROUP_EXCLUDE):
            list_widget = self._list_for_group(group_id)
            item = list_widget.currentItem()
            if item is not None:
                return group_id, item
        return None

    def _on_remove_range(self):
        selected = self._selected_range()
        if selected is None:
            self._lbl_status.setText("请先选择要删除的范围")
            return
        group_id, item = selected
        range_id = item.data(Qt.ItemDataRole.UserRole)
        if self._store.remove_range(group_id, range_id):
            self._reload_ranges()
            self._clear_sample_preview()
            self._lbl_status.setText("已删除 HSV 范围")

    def _on_range_selected(self, group_id: str):
        other_id = (
            GROUP_INCLUDE if group_id == GROUP_EXCLUDE else GROUP_EXCLUDE)
        other_list = self._list_for_group(other_id)
        other_list.blockSignals(True)
        other_list.clearSelection()
        other_list.blockSignals(False)

        list_widget = self._list_for_group(group_id)
        item = list_widget.currentItem()
        if item is None:
            return
        selected = next(
            (entry for entry in self._store.list_ranges(group_id)
             if entry.get("id") == item.data(Qt.ItemDataRole.UserRole)),
            None)
        if selected is None:
            return
        for key in ("h", "s", "v"):
            self._spins[key][0].setValue(int(selected[key][0]))
            self._spins[key][1].setValue(int(selected[key][1]))
        self._show_range_sample(group_id, selected["id"])

    def _on_sample_rect_clicked(self):
        self._lbl_status.setText("请在预览画面拖动矩形框选样本…")
        self.btn_pick.setChecked(True)
        self.sample_rect_requested.emit()

    @staticmethod
    def _patch_pixmap(patch, width: int, height: int):
        if patch is None or getattr(patch, "size", 0) == 0:
            return QPixmap()
        rgb = np.ascontiguousarray(patch[..., ::-1])
        source_height, source_width = rgb.shape[:2]
        image = QImage(
            rgb.data, source_width, source_height, rgb.strides[0],
            QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(image).scaled(
            int(width), int(height), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)

    def _show_patch_preview(self, patch):
        pixmap = self._patch_pixmap(
            patch, self.lbl_sample_preview.width(),
            self.lbl_sample_preview.height())
        if pixmap.isNull():
            self._clear_sample_preview()
            return
        self.lbl_sample_preview.setText("")
        self.lbl_sample_preview.setPixmap(pixmap)

    def _show_range_sample(self, group_id: str, range_id: str):
        path = self._store.sample_image_path(group_id, range_id)
        if path is None:
            self._clear_sample_preview("该范围没有保存像素截图")
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self._clear_sample_preview("样本截图文件不存在")
            return
        self.lbl_sample_preview.setText("")
        self.lbl_sample_preview.setPixmap(pixmap.scaled(
            self.lbl_sample_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def _clear_sample_preview(
            self, text: str = "选择范围查看当时保存的矩形截图"):
        self.lbl_sample_preview.setText(text)
        self.lbl_sample_preview.setPixmap(QPixmap())

    def set_sample_rect(self, patch, rect):
        sample = self._store.analyze_sample_patch(patch)
        if sample is None:
            self.set_sample_error("有效颜色不足：请减少黑白区域后重新框选")
            return
        self.btn_pick.setChecked(False)
        for key in ("h", "s", "v"):
            self._spins[key][0].setValue(int(sample[key][0]))
            self._spins[key][1].setValue(int(sample[key][1]))
        self._pending_patch = patch.copy()
        self._show_patch_preview(self._pending_patch)
        valid_ratio = sample["valid_pixels"] / max(1, sample["total_pixels"])
        rect_text = ""
        if rect is not None and len(rect) == 4:
            x1, y1, x2, y2 = [int(round(value)) for value in rect]
            rect_text = f"，区域=({x1},{y1})-({x2},{y2})"
        self._lbl_status.setText(
            f"有效颜色 {valid_ratio * 100:.1f}%（黑 {sample['black_pixels']}，"
            f"白 {sample['white_pixels']}）{rect_text}")

    def set_sample_error(self, message: str):
        self.btn_pick.setChecked(False)
        self._lbl_status.setText(message or "样本框选失败")

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            bar = self.findChild(QScrollArea).verticalScrollBar()
            bar.setValue(bar.value() - delta)
        event.accept()
