"""双相机标定覆盖弹窗。

C1 使用槽位1的 HP60C RGB 帧，C2 使用槽位2的 RGB 帧。
窗口只做标定交互与结果显示，实际扫码 ROI 由产线页调用
ProductionManager.set_auto_scan_roi() 接入。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QPointF, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget
)

from ui.widgets.camera_view import CameraView
from vision.dual_calibration import DualCalibrationStore


class CalibrationView(CameraView):
    """支持标定点/测试点叠加的相机预览。"""

    point_clicked = pyqtSignal(str, float, float)

    def __init__(self, side: str, title: str, parent=None):
        super().__init__(parent)
        self.side = side
        self.title = title
        # 标定画面只用于点击采集对应点：允许缩放，不启用拖拽平移。
        self._point_mode = True
        self._points: List[Dict] = []
        self._test_points: List[Dict] = []
        self._mapped_quad = None
        self._mapped_roi = None
        self._source_bbox = None

    def set_point_mode(self, enabled: bool) -> None:
        self._point_mode = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_points(self, points: List[Dict]) -> None:
        self._points = list(points or [])
        self.update()

    def set_test_points(self, points: List[Dict]) -> None:
        self._test_points = list(points or [])
        self.update()

    def set_mapped_quad(self, quad) -> None:
        self._mapped_quad = list(quad) if quad else None
        self.update()

    def set_mapped_roi(self, roi) -> None:
        self._mapped_roi = list(roi) if roi else None
        self.update()

    def set_source_bbox(self, bbox) -> None:
        self._source_bbox = list(bbox) if bbox else None
        self.update()

    def mousePressEvent(self, event):
        if self._point_mode and event.button() == Qt.MouseButton.LeftButton:
            point = self.widget_to_frame(event.position())
            if point is not None:
                self.point_clicked.emit(self.side, float(point[0]), float(point[1]))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """标定画面不参与 CameraView 的拖拽平移。"""
        if self._point_mode:
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """标定画面不参与 CameraView 的拖拽释放。"""
        if self._point_mode:
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """标定画面允许滚轮缩放，但不启动拖拽平移。"""
        if self._point_mode:
            super().wheelEvent(event)
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._frame is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        target = self._last_target_rect
        if target is None:
            return
        frame_h, frame_w = self._frame.shape[:2]
        sx = target.width() / max(1, frame_w)
        sy = target.height() / max(1, frame_h)

        if self._source_bbox and len(self._source_bbox) == 4:
            x1, y1, x2, y2 = self._source_bbox
            rect = self._frame_rect(target, sx, sy, x1, y1, x2, y2)
            painter.setPen(QPen(QColor(255, 196, 0), 3, Qt.PenStyle.DashLine))
            painter.drawRect(rect)

        if self._mapped_quad and len(self._mapped_quad) == 4:
            polygon = QPolygonF([
                QPointF(target.left() + x * sx, target.top() + y * sy)
                for x, y in self._mapped_quad
            ])
            painter.setPen(QPen(QColor(0, 220, 255), 3))
            painter.setBrush(QColor(0, 220, 255, 42))
            painter.drawPolygon(polygon)

        if self._mapped_roi and len(self._mapped_roi) == 4:
            x1, y1, x2, y2 = self._mapped_roi
            rect = self._frame_rect(target, sx, sy, x1, y1, x2, y2)
            painter.setPen(QPen(QColor(0, 220, 255), 3, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(0, 220, 255, 24))
            painter.drawRect(rect)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(
                QPointF(rect.left() + 4, rect.top() + 16), "扫码 ROI")

        for point in self._points:
            self._draw_marker(
                painter, target, sx, sy, point,
                QColor(255, 196, 0) if self.side == "source" else QColor(0, 230, 120))
        for point in self._test_points:
            self._draw_marker(
                painter, target, sx, sy, point, QColor(0, 220, 255), test=True)

    def _draw_marker(self, painter, target, sx, sy, point, color, test=False):
        coords = point.get(self.side) or point.get("mapped")
        if not coords:
            return
        x = target.left() + float(coords[0]) * sx
        y = target.top() + float(coords[1]) * sy
        painter.setPen(QPen(QColor(20, 24, 32), 2))
        painter.setBrush(color)
        radius = 8 if test else 7
        painter.drawEllipse(QPointF(x, y), radius, radius)
        painter.setPen(QColor("#ffffff"))
        label = "T" if test else str(point.get("id", ""))
        painter.drawText(QPointF(x - 4, y + 4), label)

    @staticmethod
    def _frame_rect(target, sx, sy, x1, y1, x2, y2):
        from PyQt6.QtCore import QRectF
        return QRectF(
            target.left() + min(x1, x2) * sx,
            target.top() + min(y1, y2) * sy,
            abs(x2 - x1) * sx,
            abs(y2 - y1) * sy,
        )


class MaterialDialog(QDialog):
    """新增/编辑物料规格。"""

    def __init__(self, parent=None, name="", length=100.0,
                 width=100.0, height=50.0):
        super().__init__(parent)
        self.setWindowTitle("物料规格")
        self.setMinimumWidth(360)
        self.name_edit = QLineEdit(name)
        self.length_spin = self._dimension_spin(length)
        self.width_spin = self._dimension_spin(width)
        self.height_spin = self._dimension_spin(height)
        form = QFormLayout(self)
        form.addRow("规格名称", self.name_edit)
        form.addRow("长度 (mm)", self.length_spin)
        form.addRow("宽度 (mm)", self.width_spin)
        form.addRow("高度 (mm)", self.height_spin)
        buttons = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        save = QPushButton("保存")
        save.setObjectName("primaryBtn")
        save.clicked.connect(self._validate_accept)
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        form.addRow(buttons)

    @staticmethod
    def _dimension_spin(value):
        spin = QDoubleSpinBox()
        spin.setRange(0.1, 100000.0)
        spin.setDecimals(1)
        spin.setSuffix(" mm")
        spin.setValue(float(value))
        return spin

    def values(self):
        return (self.name_edit.text().strip(), self.length_spin.value(),
                self.width_spin.value(), self.height_spin.value())

    def _validate_accept(self):
        if not self.values()[0]:
            QMessageBox.warning(self, "规格", "规格名称不能为空")
            return
        self.accept()


class DualCameraCalibrationDialog(QDialog):
    """覆盖当前软件窗口的双相机标定弹窗。"""

    calibration_saved = pyqtSignal(str)

    def __init__(self, store: DualCalibrationStore, manager,
                 get_latest_c1_bbox: Optional[Callable] = None,
                 get_source_params: Optional[Callable] = None,
                 get_target_params: Optional[Callable] = None,
                 parent=None):
        super().__init__(parent)
        self.store = store
        self.manager = manager
        self._get_latest_c1_bbox = get_latest_c1_bbox
        self._get_source_params = get_source_params or (lambda: {})
        self._get_target_params = get_target_params or (lambda: {})
        self._started_slots = set()
        self._attached = []
        self._attached_workers = []
        self._frame_sizes = {}
        self._working_points: List[Dict] = []
        self._point_validity: List[bool] = []
        self._resume_point_capture = False
        self._pending = {}
        self._test_points: List[Dict] = []
        self._current_spec_id = None
        self._setup_ui()
        self._reload_specs()

    def _setup_ui(self):
        self.setWindowTitle("双相机标定")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setStyleSheet(self._style())
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        back = QPushButton("返回产线控制")
        back.setObjectName("exitBtn")
        back.clicked.connect(self.close)
        top.addWidget(back)
        title = QLabel("● 双相机标定 · C1 深度相机 → C2 RGB 相机")
        title.setObjectName("banner")
        top.addWidget(title, 1)
        self.status_label = QLabel("准备采集对应点")
        self.status_label.setObjectName("hint")
        top.addWidget(self.status_label)
        root.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.source_view = CalibrationView("source", "C1")
        self.target_view = CalibrationView("target", "C2")
        self.source_view.point_clicked.connect(self._on_point_clicked)
        self.target_view.point_clicked.connect(self._on_point_clicked)
        splitter.addWidget(self._wrap_view("C1 · HP60C 深度相机 RGB", self.source_view))
        splitter.addWidget(self._wrap_view("C2 · RGB 相机", self.target_view))
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)

        side = self._build_controls()
        splitter.addWidget(side)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([500, 500, 360])
        root.addWidget(splitter, 1)

    @staticmethod
    def _wrap_view(title, view):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(title)
        label.setObjectName("viewTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        layout.addWidget(view, 1)
        return widget

    def _build_controls(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        spec_group = QGroupBox("物料规格")
        spec_layout = QVBoxLayout(spec_group)
        self.spec_combo = QComboBox()
        self.spec_combo.currentIndexChanged.connect(self._on_spec_changed)
        spec_layout.addWidget(self.spec_combo)
        spec_buttons = QGridLayout()
        for text, handler, col, row in (
            ("添加", self._add_spec, 0, 0), ("编辑", self._edit_spec, 1, 0),
            ("复制", self._copy_spec, 0, 1), ("删除", self._delete_spec, 1, 1),
        ):
            button = QPushButton(text)
            button.clicked.connect(handler)
            spec_buttons.addWidget(button, row, col)
        spec_layout.addLayout(spec_buttons)
        self.spec_status = QLabel("未标定")
        self.spec_status.setWordWrap(True)
        spec_layout.addWidget(self.spec_status)
        layout.addWidget(spec_group)

        point_group = QGroupBox("对应标定点")
        point_layout = QVBoxLayout(point_group)
        self.point_table = QTableWidget(0, 3)
        self.point_table.setHorizontalHeaderLabels(["编号", "C1 坐标", "C2 坐标"])
        self.point_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.point_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.point_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        point_layout.addWidget(self.point_table, 1)
        self.point_hint = QLabel("先点 C1，再点 C2 同一实际位置")
        self.point_hint.setWordWrap(True)
        point_layout.addWidget(self.point_hint)
        row = QHBoxLayout()
        delete_button = QPushButton("删除")
        delete_button.setToolTip("删除表格中当前选中的一组 C1/C2 对应点")
        delete_button.clicked.connect(self._delete_point)
        continue_button = QPushButton("继续标定")
        continue_button.setToolTip("保留现有点，继续追加 C1/C2 对应点")
        continue_button.clicked.connect(self._continue_calibration)
        reset_button = QPushButton("重新采集")
        reset_button.clicked.connect(self._reset_calibration)
        row.addWidget(delete_button)
        row.addWidget(continue_button)
        row.addWidget(reset_button)
        point_layout.addLayout(row)
        layout.addWidget(point_group)

        calc_group = QGroupBox("标定计算")
        calc_layout = QFormLayout(calc_group)
        self.ransac_spin = QDoubleSpinBox()
        self.ransac_spin.setRange(0.5, 20.0)
        self.ransac_spin.setDecimals(1)
        self.ransac_spin.setValue(float(self.store.settings.get("ransac_threshold_px", 3.0)))
        calc_layout.addRow("RANSAC阈值", self.ransac_spin)
        self.error_spin = QDoubleSpinBox()
        self.error_spin.setRange(0.5, 50.0)
        self.error_spin.setDecimals(1)
        self.error_spin.setValue(float(self.store.settings.get("max_reprojection_error_px", 5.0)))
        calc_layout.addRow("最大误差", self.error_spin)
        self.calc_button = QPushButton("计算标定")
        self.calc_button.setObjectName("primaryBtn")
        self.calc_button.clicked.connect(self._calculate)
        calc_layout.addRow(self.calc_button)
        self.calc_result = QLabel("有效点 0 · 异常点 0 · RMS --")
        self.calc_result.setWordWrap(True)
        calc_layout.addRow(self.calc_result)
        layout.addWidget(calc_group)

        test_group = QGroupBox("映射测试")
        test_layout = QVBoxLayout(test_group)
        self.test_hint = QLabel("标定后点 C1 做正向测试，点 C2 做反向测试")
        self.test_hint.setWordWrap(True)
        test_layout.addWidget(self.test_hint)
        clear_test = QPushButton("清除测试标记")
        clear_test.clicked.connect(self._clear_tests)
        test_layout.addWidget(clear_test)
        bbox_row = QGridLayout()
        self.bbox_spins = []
        for index, label in enumerate(("X1", "Y1", "X2", "Y2")):
            spin = QDoubleSpinBox()
            spin.setRange(0, 100000)
            spin.setDecimals(1)
            bbox_row.addWidget(QLabel(label), index // 2, (index % 2) * 2)
            bbox_row.addWidget(spin, index // 2, (index % 2) * 2 + 1)
            self.bbox_spins.append(spin)
        test_layout.addLayout(bbox_row)
        load_bbox = QPushButton("载入 C1 最新检测框")
        load_bbox.clicked.connect(self._load_latest_bbox)
        map_bbox = QPushButton("测试检测框映射")
        map_bbox.clicked.connect(self._test_bbox)
        test_layout.addWidget(load_bbox)
        test_layout.addWidget(map_bbox)
        self.test_result = QLabel("映射结果：--")
        self.test_result.setWordWrap(True)
        test_layout.addWidget(self.test_result)
        layout.addWidget(test_group)

        roi_group = QGroupBox("扫码 ROI")
        roi_layout = QFormLayout(roi_group)
        self.padding_spin = QDoubleSpinBox()
        self.padding_spin.setRange(0.0, 50.0)
        self.padding_spin.setSuffix(" %")
        self.padding_spin.setValue(float(self.store.settings.get("roi_padding_percent", 10.0)))
        self.padding_spin.valueChanged.connect(self._save_settings)
        roi_layout.addRow("映射外扩", self.padding_spin)
        layout.addWidget(roi_group)
        layout.addStretch()
        scroll.setWidget(panel)
        return scroll

    def showEvent(self, event):
        super().showEvent(event)
        self._connect_cameras()

    def closeEvent(self, event):
        self._save_settings()
        self._disconnect_cameras()
        super().closeEvent(event)

    def _connect_cameras(self):
        if self.manager is None:
            return
        try:
            self.manager.slot_started.connect(self._on_slot_started)
        except TypeError:
            pass
        for slot_id in (1, 2):
            if self.manager.is_running(slot_id):
                worker = (self.manager._depth_workers[slot_id - 1]
                          or self.manager._workers[slot_id - 1])
                self._attach_worker(slot_id, worker)
            elif slot_id == 1:
                self._started_slots.add(slot_id)
                self.manager.start_slot_depth(slot_id, self._get_source_params())
            else:
                params = self._get_target_params()
                camera_index = params.get("camera_index", -1)
                if camera_index is not None and int(camera_index) >= 0:
                    self._started_slots.add(slot_id)
                    self.manager.start_slot(slot_id, int(camera_index), params)
                else:
                    self.status_label.setText("C2 未绑定摄像头")

    def _disconnect_cameras(self):
        if self.manager is not None:
            try:
                self.manager.slot_started.disconnect(self._on_slot_started)
            except TypeError:
                pass
        for signal, slot in self._attached:
            try:
                signal.disconnect(slot)
            except TypeError:
                pass
        self._attached.clear()
        self._attached_workers.clear()
        for slot_id in tuple(self._started_slots):
            if self.manager is not None and self.manager.is_running(slot_id):
                self.manager.stop_slot(slot_id)
        self._started_slots.clear()

    def _on_slot_started(self, slot_id, worker):
        if slot_id in (1, 2):
            self._attach_worker(slot_id, worker)

    def _attach_worker(self, slot_id, worker):
        if worker is None:
            return
        if any(existing is worker for existing in self._attached_workers):
            return
        target = self.source_view if slot_id == 1 else self.target_view
        update_slot = lambda frame, s=slot_id: self._on_frame(s, frame)
        worker.frame_ready.connect(target.update_frame)
        worker.frame_ready.connect(update_slot)
        self._attached.append((worker.frame_ready, target.update_frame))
        self._attached.append((worker.frame_ready, update_slot))
        self._attached_workers.append(worker)

    def _on_frame(self, slot_id, frame):
        if frame is not None:
            self._frame_sizes[slot_id] = (int(frame.shape[1]), int(frame.shape[0]))

    def _reload_specs(self):
        self.spec_combo.blockSignals(True)
        self.spec_combo.clear()
        specs = self.store.list_specs()
        for spec in specs:
            self.spec_combo.addItem(
                f"{spec.get('name', '')} · {spec.get('height_mm', 0):g}mm高",
                spec.get("id"))
        active_id = self.store.active_spec_id()
        index = next((i for i, spec in enumerate(specs)
                      if spec.get("id") == active_id), 0 if specs else -1)
        if index >= 0:
            self.spec_combo.setCurrentIndex(index)
        self.spec_combo.blockSignals(False)
        if specs:
            self._load_spec(self.spec_combo.currentData())
        else:
            self._current_spec_id = None
            self.spec_status.setText("请先添加物料规格")

    def _on_spec_changed(self, index):
        if index >= 0:
            self._load_spec(self.spec_combo.currentData())

    def _load_spec(self, spec_id):
        spec = self.store.get_spec(spec_id) if spec_id else None
        self._current_spec_id = spec_id if spec else None
        self._working_points = list((spec or {}).get("points") or [])
        self._point_validity = list((spec or {}).get("point_validity") or [])
        self._resume_point_capture = False
        self._pending = {}
        self._refresh_points()
        status = (spec or {}).get("status", "uncalibrated")
        error = (spec or {}).get("reprojection_error_px")
        self.spec_status.setText(
            f"状态：{status}" + (f" · RMS {error:.2f}px" if error is not None else ""))
        self._clear_tests()

    def _add_spec(self):
        dialog = MaterialDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, length, width, height = dialog.values()
        spec_id = self.store.add_spec(name, length, width, height)
        if not spec_id:
            QMessageBox.warning(self, "物料规格", "添加失败：名称重复或尺寸无效")
            return
        self.store.set_active_spec(spec_id)
        self._reload_specs()

    def _edit_spec(self):
        spec = self.store.get_spec(self._current_spec_id)
        if not spec:
            return
        dialog = MaterialDialog(
            self, spec["name"], spec["length_mm"], spec["width_mm"], spec["height_mm"])
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, length, width, height = dialog.values()
        if not self.store.update_spec(spec["id"], name, length, width, height):
            QMessageBox.warning(self, "物料规格", "保存失败")
        self._reload_specs()

    def _copy_spec(self):
        spec_id = self.store.copy_spec(self._current_spec_id)
        if not spec_id:
            return
        self.store.set_active_spec(spec_id)
        self._reload_specs()

    def _delete_spec(self):
        spec = self.store.get_spec(self._current_spec_id)
        if not spec:
            return
        if QMessageBox.question(
                self, "删除规格", f"确认删除“{spec['name']}”及其标定数据？"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.store.delete_spec(spec["id"])
        self._reload_specs()

    def _on_point_clicked(self, side, x, y):
        if self._current_spec_id is None:
            self.status_label.setText("请先添加并选择物料规格")
            return
        if self._test_mode_active():
            if side == "source":
                self._add_test_point(x, y)
                return
            if side == "target":
                self._add_reverse_test_point(x, y)
                return
        self._pending[side] = [round(float(x), 2), round(float(y), 2)]
        if "source" in self._pending and "target" in self._pending:
            self._working_points.append({
                "id": len(self._working_points) + 1,
                "source": self._pending["source"],
                "target": self._pending["target"],
            })
            self._pending = {}
            self._save_points()
        source = self._pending.get("source")
        target = self._pending.get("target")
        if source:
            self.status_label.setText(f"已点 C1 {source}，请点击 C2 对应位置")
        elif target:
            self.status_label.setText(f"已点 C2 {target}，请点击 C1 对应位置")

    def _test_mode_active(self):
        return bool(not self._resume_point_capture
                    and self._current_spec_id
                    and self.store.get_spec(self._current_spec_id)
                    and self.store.get_spec(self._current_spec_id).get("status") == "calibrated")

    def _save_points(self):
        self._point_validity = []
        self._refresh_points()
        source_res = self._frame_sizes.get(1)
        target_res = self._frame_sizes.get(2)
        if not source_res or not target_res:
            self.status_label.setText("等待 C1/C2 实时画面后再保存标定点")
            return
        if not self.store.set_points(
                self._current_spec_id, self._working_points,
                source_res, target_res):
            self.status_label.setText("标定点保存失败")
            return
        self.spec_status.setText("状态：uncalibrated · 修改点后需重新计算")
        self.status_label.setText(f"已保存 {len(self._working_points)} 组对应点")

    def _refresh_points(self):
        self.point_table.setRowCount(len(self._working_points))
        for row, point in enumerate(self._working_points):
            values = (
                str(point.get("id", row + 1)),
                self._format_point(point.get("source")),
                self._format_point(point.get("target")),
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if row < len(self._point_validity):
                    color = QColor("#2eaf67") if self._point_validity[row] else QColor("#e05a5a")
                    item.setForeground(QBrush(color))
                self.point_table.setItem(row, col, item)
        self.source_view.set_points(self._working_points)
        self.target_view.set_points(self._working_points)

    @staticmethod
    def _format_point(point):
        return "--" if not point else f"({point[0]:.1f}, {point[1]:.1f})"

    def _delete_point(self):
        row = self.point_table.currentRow()
        if 0 <= row < len(self._working_points):
            del self._working_points[row]
            for index, point in enumerate(self._working_points, start=1):
                point["id"] = index
            self._save_points()

    def _clear_points(self):
        self._working_points.clear()
        self._point_validity = []
        self._resume_point_capture = False
        self._pending = {}
        self._save_points()

    def _continue_calibration(self):
        """保留现有点并退出映射测试，允许继续追加对应点。"""
        self._resume_point_capture = True
        self._pending = {}
        self._clear_tests()
        self.status_label.setText("继续标定：请点击 C1/C2 新增对应点")

    def _reset_calibration(self):
        self._clear_points()
        self._clear_tests()
        self.status_label.setText("已重新采集，请覆盖完整共同视野")

    def _calculate(self):
        if not self._current_spec_id:
            return
        self._save_points()
        self.store.update_settings(
            ransac_threshold_px=self.ransac_spin.value(),
            max_reprojection_error_px=self.error_spin.value(),
        )
        result = self.store.calibrate(
            self._current_spec_id,
            ransac_threshold_px=self.ransac_spin.value(),
            max_reprojection_error_px=self.error_spin.value())
        if result.get("ok"):
            self.status_label.setText("标定有效")
            self.calibration_saved.emit(self._current_spec_id)
        else:
            self.status_label.setText(result.get("message", "标定不合格"))
            QMessageBox.warning(
                self, "标定不合格",
                f"{result.get('message', '')}\n请删除异常点或重新采集。")
        self.calc_result.setText(
            f"有效点 {result.get('inlier_count', 0)} · "
            f"异常点 {result.get('outlier_count', 0)} · "
            f"RMS {result.get('reprojection_error_px', 0):.2f}px")
        self._load_spec(self._current_spec_id)

    def _add_test_point(self, x, y):
        mapped = self.store.map_point(
            self._current_spec_id, [x, y],
            self._frame_sizes.get(1), self._frame_sizes.get(2))
        if mapped is None:
            self.status_label.setText("测试映射失败")
            return
        self._test_points.append({
            "id": len(self._test_points) + 1,
            "source": [x, y],
            "mapped": list(mapped),
        })
        self.source_view.set_test_points(self._test_points)
        self.target_view.set_test_points(self._test_points)
        self.test_result.setText(
            f"映射结果：C1({x:.1f}, {y:.1f}) → C2({mapped[0]:.1f}, {mapped[1]:.1f})")

    def _add_reverse_test_point(self, x, y):
        mapped = self.store.map_point_reverse(
            self._current_spec_id, [x, y],
            self._frame_sizes.get(1), self._frame_sizes.get(2))
        if mapped is None:
            self.status_label.setText("反向测试映射失败")
            return
        self._test_points.append({
            "id": len(self._test_points) + 1,
            "source": list(mapped),
            "mapped": [x, y],
        })
        self.source_view.set_test_points(self._test_points)
        self.target_view.set_test_points(self._test_points)
        self.test_result.setText(
            f"反向映射：C2({x:.1f}, {y:.1f}) → C1({mapped[0]:.1f}, {mapped[1]:.1f})")

    def _clear_tests(self):
        self._test_points.clear()
        self.source_view.set_test_points([])
        self.target_view.set_test_points([])
        self.source_view.set_source_bbox(None)
        self.target_view.set_mapped_quad(None)
        self.target_view.set_mapped_roi(None)
        self.test_result.setText("映射结果：--")

    def _load_latest_bbox(self):
        bbox = self._get_latest_c1_bbox() if self._get_latest_c1_bbox else None
        if not bbox or len(bbox) != 4:
            QMessageBox.information(self, "检测框测试", "当前没有 C1 最新检测框")
            return
        for spin, value in zip(self.bbox_spins, bbox):
            spin.setValue(float(value))
        self.source_view.set_source_bbox(bbox)

    def _test_bbox(self):
        bbox = [spin.value() for spin in self.bbox_spins]
        result = self.store.map_bbox(
            self._current_spec_id, bbox,
            self._frame_sizes.get(1), self._frame_sizes.get(2),
            self.padding_spin.value())
        if not result:
            self.status_label.setText("检测框映射失败")
            self.target_view.set_mapped_quad(None)
            self.target_view.set_mapped_roi(None)
            return
        self.source_view.set_source_bbox(bbox)
        self.target_view.set_mapped_quad(result["quad"])
        self.target_view.set_mapped_roi(result["roi"])
        roi = result["roi"]
        self.test_result.setText(
            f"映射ROI：({roi[0]:.1f}, {roi[1]:.1f})-"
            f"({roi[2]:.1f}, {roi[3]:.1f})")

    def _save_settings(self):
        self.store.update_settings(
            ransac_threshold_px=self.ransac_spin.value(),
            max_reprojection_error_px=self.error_spin.value(),
            roi_padding_percent=self.padding_spin.value(),
        )

    @staticmethod
    def _style():
        return """
        QDialog, QWidget { background: #171b22; color: #eeeeee; font-size: 12px; }
        QLabel#banner { color: #ffdc00; font-size: 16px; font-weight: bold; }
        QLabel#hint { color: #8f8; }
        QLabel#viewTitle { color: #ffdc00; font-weight: bold; padding: 4px; }
        QGroupBox {
            background: rgba(20,24,32,230); color: #ffdc00;
            border: 1px solid #4a5568; border-radius: 6px;
            margin-top: 8px; padding-top: 8px; font-weight: bold;
        }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
        QPushButton {
            background: #2d3748; color: #eee; border: 1px solid #4a5568;
            border-radius: 4px; padding: 6px 10px;
        }
        QPushButton:hover { background: #3d4a5c; }
        QPushButton#primaryBtn { background: #2b6cb0; border-color: #3182ce; }
        QPushButton#exitBtn { background: #c53030; border-color: #e53e3e; font-weight: bold; }
        QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTableWidget {
            background: #1a202c; color: #eee; border: 1px solid #4a5568;
            border-radius: 4px; selection-background-color: #3182ce;
        }
        QHeaderView::section { background: #252c38; color: #eee; border: 1px solid #4a5568; }
        QScrollArea { border: none; background: transparent; }
        """
