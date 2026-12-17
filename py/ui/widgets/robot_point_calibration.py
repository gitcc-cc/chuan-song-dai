"""C1 像素到机器人末端位置的标定弹窗。"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Optional

import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ui.widgets.camera_view import CameraView
from vision.color_samples import ColorSampleStore, get_color_sample_store
from vision.robot_point_calibration import RobotPointCalibrationStore


class RobotPointCalibrationDialog(QDialog):
    """采集 YOLO 像素点和机器人实际末端点，保存平面映射。"""

    def __init__(
        self,
        store: RobotPointCalibrationStore,
        color_store: ColorSampleStore = None,
        manager=None,
        get_source_params: Optional[Callable] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.store = store
        self.color_store = color_store or get_color_sample_store()
        self.manager = manager
        self._get_source_params = get_source_params or (lambda: {})
        self._started_slot = False
        self._attached_worker = None
        self._latest_detection: Optional[Dict] = None
        self._latest_frame = None
        self._frame_size: Optional[tuple] = None
        self._current_spec_name: Optional[str] = None
        self._updating_sample_table = False
        self._sample_preview_active = False
        self._setup_ui()
        self._reload_specs()

    def _setup_ui(self):
        self.setWindowTitle("机器人点位标定")
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint
        )
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setStyleSheet(self._style())
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        back = QPushButton("返回相机界面")
        back.setObjectName("exitBtn")
        back.clicked.connect(self.close)
        top.addWidget(back)
        title = QLabel("● 机器人点位标定 · C1 像素平面 → 机器人 XYZ")
        title.setObjectName("banner")
        top.addWidget(title, 1)
        self.status_label = QLabel("请启动 C1 YOLO 并采集至少 4 组样本")
        self.status_label.setObjectName("hint")
        top.addWidget(self.status_label)
        root.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view = CameraView()
        splitter.addWidget(self._wrap_view("C1 · YOLO 检测画面", self.view))
        side = self._build_controls()
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([720, 420])
        root.addWidget(splitter, 1)

    @staticmethod
    def _wrap_view(title: str, view: QWidget) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(title)
        label.setObjectName("viewTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        layout.addWidget(view, 1)
        return widget

    def _build_controls(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        spec_group = QGroupBox("物料规格与高度")
        spec_layout = QVBoxLayout(spec_group)
        self.spec_combo = QComboBox()
        self.spec_combo.currentIndexChanged.connect(self._on_spec_changed)
        spec_layout.addWidget(self.spec_combo)
        height_row = QHBoxLayout()
        height_row.addWidget(QLabel("物块高度"))
        self.height_spin = self._spin(0.0, 10000.0, 1.0)
        self.height_spin.setSuffix(" mm")
        self.height_spin.valueChanged.connect(self._on_height_changed)
        height_row.addWidget(self.height_spin, 1)
        spec_layout.addLayout(height_row)
        self.spec_status = QLabel("未标定")
        self.spec_status.setWordWrap(True)
        spec_layout.addWidget(self.spec_status)
        layout.addWidget(spec_group)

        detect_group = QGroupBox("当前 YOLO 样本")
        detect_layout = QFormLayout(detect_group)
        self.scan_button = QPushButton("扫描")
        self.scan_button.setObjectName("primaryBtn")
        self.scan_button.clicked.connect(self._scan_once)
        detect_layout.addRow(self.scan_button)
        self.pixel_label = QLabel("--")
        self.angle_label = QLabel("--")
        detect_layout.addRow("像素坐标", self.pixel_label)
        detect_layout.addRow("方块角度", self.angle_label)
        layout.addWidget(detect_group)

        robot_group = QGroupBox("机器人实际位置")
        robot_layout = QGridLayout(robot_group)
        self.robot_spins: Dict[str, QDoubleSpinBox] = {}
        for index, (key, label, suffix) in enumerate((
            ("x", "X", " mm"), ("y", "Y", " mm"),
            ("rotation", "Roll", " °"),
        )):
            spin = self._spin(-100000.0, 100000.0, 0.1)
            spin.setSuffix(suffix)
            robot_layout.addWidget(QLabel(label), index // 2, (index % 2) * 2)
            robot_layout.addWidget(spin, index // 2, (index % 2) * 2 + 1)
            self.robot_spins[key] = spin
        self.capture_button = QPushButton("采集当前样本")
        self.capture_button.setObjectName("primaryBtn")
        self.capture_button.clicked.connect(self._capture_sample)
        robot_layout.addWidget(self.capture_button, 2, 0, 1, 4)
        layout.addWidget(robot_group)

        sample_group = QGroupBox("标定样本")
        sample_layout = QVBoxLayout(sample_group)
        self.sample_table = QTableWidget(0, 7)
        self.sample_table.setHorizontalHeaderLabels(
            ["编号", "像素 X", "像素 Y", "方块角", "机器人 X", "机器人 Y", "Roll"]
        )
        self.sample_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.sample_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.sample_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.sample_table.itemSelectionChanged.connect(
            self._on_sample_selection_changed
        )
        sample_layout.addWidget(self.sample_table, 1)
        self.sample_table.itemChanged.connect(self._on_sample_item_changed)
        sample_buttons = QHBoxLayout()
        delete_button = QPushButton("删除选中")
        delete_button.clicked.connect(self._delete_sample)
        clear_button = QPushButton("重新采集")
        clear_button.clicked.connect(self._clear_samples)
        sample_buttons.addWidget(delete_button)
        sample_buttons.addWidget(clear_button)
        sample_layout.addLayout(sample_buttons)
        layout.addWidget(sample_group)

        calc_group = QGroupBox("标定计算")
        calc_layout = QFormLayout(calc_group)
        self.ransac_spin = self._spin(0.5, 50.0, 0.1)
        self.ransac_spin.setValue(5.0)
        self.ransac_spin.setSuffix(" mm")
        calc_layout.addRow("RANSAC 阈值", self.ransac_spin)
        self.error_spin = self._spin(0.5, 100.0, 0.1)
        self.error_spin.setValue(15.0)
        self.error_spin.setSuffix(" mm")
        calc_layout.addRow("最大 RMS 误差", self.error_spin)
        self.calculate_button = QPushButton("计算标定")
        self.calculate_button.setObjectName("primaryBtn")
        self.calculate_button.clicked.connect(self._calculate)
        calc_layout.addRow(self.calculate_button)
        self.calc_result = QLabel("有效样本 0 · RMS -- · 旋转映射 --")
        self.calc_result.setWordWrap(True)
        calc_layout.addRow(self.calc_result)
        self.test_button = QPushButton("测试当前检测")
        self.test_button.clicked.connect(self._test_current)
        calc_layout.addRow(self.test_button)
        self.test_result = QLabel("映射结果：--")
        self.test_result.setWordWrap(True)
        calc_layout.addRow(self.test_result)
        layout.addWidget(calc_group)
        layout.addStretch()
        scroll.setWidget(panel)
        return scroll

    @staticmethod
    def _spin(minimum: float, maximum: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(2)
        spin.setSingleStep(step)
        return spin

    def showEvent(self, event):
        super().showEvent(event)
        self._connect_camera()

    def closeEvent(self, event):
        self._disconnect_camera()
        super().closeEvent(event)

    def _connect_camera(self):
        if self.manager is None:
            return
        try:
            self.manager.slot_started.connect(self._on_slot_started)
        except TypeError:
            pass
        if self.manager.is_running(1):
            worker = (
                self.manager._depth_workers[0]
                or self.manager._workers[0]
            )
            self._attach_worker(worker)
        else:
            self._started_slot = self.manager.start_slot_depth(
                1, self._get_source_params()
            )

    def _disconnect_camera(self):
        if self.manager is not None:
            try:
                self.manager.slot_started.disconnect(self._on_slot_started)
            except TypeError:
                pass
            if self._attached_worker is not None:
                if hasattr(self._attached_worker, "disable_inference"):
                    self._attached_worker.disable_inference()
                for signal, slot in (
                    (self._attached_worker.frame_ready, self._on_frame),
                    (self._attached_worker.detections_ready, self._on_detections),
                ):
                    try:
                        signal.disconnect(slot)
                    except TypeError:
                        pass
            if self._started_slot and self.manager.is_running(1):
                self.manager.stop_slot(1)
        self._attached_worker = None
        self._started_slot = False

    def _on_slot_started(self, slot_id, worker):
        if slot_id == 1:
            self._attach_worker(worker)

    def _attach_worker(self, worker):
        if worker is None or self._attached_worker is worker:
            return
        self._attached_worker = worker
        worker.frame_ready.connect(self._on_frame)
        worker.detections_ready.connect(self._on_detections)
        if hasattr(worker, "disable_inference"):
            worker.disable_inference()
        self.scan_button.setEnabled(True)

    def _on_frame(self, frame):
        if frame is not None:
            self._latest_frame = frame.copy()
            self._frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            if not self._sample_preview_active:
                self.view.update_frame(frame)

    def _on_detections(self, detections):
        valid = [
            item for item in (detections or [])
            if item.get("bbox") and len(item.get("bbox")) == 4
        ]
        self._latest_detection = max(
            valid, key=lambda item: float(item.get("conf", 0) or 0)
        ) if valid else None
        if not self._sample_preview_active:
            self.view.update_detections(
                [self._latest_detection] if self._latest_detection else []
            )
        if self._latest_detection:
            bbox = self._latest_detection["bbox"]
            self.pixel_label.setText(
                f"({(bbox[0] + bbox[2]) / 2:.1f}, "
                f"{(bbox[1] + bbox[3]) / 2:.1f})"
            )
            self.angle_label.setText(
                f"{float(self._latest_detection.get('angle') or 0.0):.2f}°"
            )
        else:
            self.pixel_label.setText("--")
            self.angle_label.setText("--")

    def _scan_once(self):
        """只触发一次 YOLO，不开启连续推理。"""
        worker = self._attached_worker
        if worker is None or not hasattr(worker, "trigger_once"):
            self.status_label.setText("相机尚未就绪，无法扫描")
            return
        self._sample_preview_active = False
        self._latest_detection = None
        self.view.update_detections([])
        self.pixel_label.setText("--")
        self.angle_label.setText("--")
        worker.trigger_once()
        self.status_label.setText("已触发一次 YOLO 检测")

    def _reload_specs(self):
        self.spec_combo.blockSignals(True)
        self.spec_combo.clear()
        specs = self.color_store.list_specs()
        for spec in specs:
            self.spec_combo.addItem(str(spec), str(spec))
        self.spec_combo.setCurrentIndex(0 if specs else -1)
        self.spec_combo.blockSignals(False)
        if specs:
            self._load_spec(self.spec_combo.currentData())
        else:
            self._current_spec_name = None
            self.spec_status.setText("请先在颜色标定中添加大小规格")

    def _on_spec_changed(self, index):
        if index >= 0:
            self._load_spec(self.spec_combo.currentData())

    def _load_spec(self, spec_name):
        self._current_spec_name = str(spec_name or "").strip() or None
        if not self._current_spec_name:
            self.spec_status.setText("未选择规格")
            return
        self.height_spin.blockSignals(True)
        height = self.store.get_program_height(self._current_spec_name)
        self.height_spin.setValue(float(height if height is not None else 0.0))
        self.height_spin.blockSignals(False)
        self._refresh_samples()

    def _on_height_changed(self, value):
        if not self._current_spec_name:
            return
        self.store.set_program_height(self._current_spec_name, float(value))

    def _refresh_samples(self):
        samples = self.store.get_samples()
        calibration = self.store.get_calibration()
        self._updating_sample_table = True
        self.sample_table.setRowCount(len(samples))
        for row, sample in enumerate(samples):
            values = (
                str(sample.get("id", row + 1)),
                f"{sample.get('pixel_x', 0):.2f}",
                f"{sample.get('pixel_y', 0):.2f}",
                f"{sample.get('object_angle_deg', 0):.3f}",
                f"{sample.get('robot_x_mm', 0):.3f}",
                f"{sample.get('robot_y_mm', 0):.3f}",
                f"{sample.get('robot_rotation_deg', 0):.3f}",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setFlags(
                        Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    )
                validity = calibration.get("point_validity") if calibration else None
                if isinstance(validity, list) and row < len(validity) and validity[row] is False:
                    item.setForeground(QColor("#ff5c68"))
                self.sample_table.setItem(row, column, item)
        self._updating_sample_table = False
        if calibration:
            self.spec_status.setText(
                f"已标定 · RMS {calibration.get('rms_error_mm', 0):.2f} mm"
            )
            self.calc_result.setText(
                f"有效样本 {calibration.get('inlier_count', 0)} · "
                f"RMS {calibration.get('rms_error_mm', 0):.2f} mm · "
                f"Roll方向 {'同向' if calibration.get('angle_sign', 1) > 0 else '反向'}"
            )
        else:
            self.spec_status.setText(f"未标定 · 样本 {len(samples)}")
            self.calc_result.setText(f"有效样本 {len(samples)} · RMS -- · Roll映射 --")

    def _on_sample_item_changed(self, item):
        if self._updating_sample_table or item.column() == 0:
            return
        row = item.row()
        id_item = self.sample_table.item(row, 0)
        if id_item is None:
            return
        try:
            sample = {
                "pixel_x": float(self.sample_table.item(row, 1).text()),
                "pixel_y": float(self.sample_table.item(row, 2).text()),
                "object_angle_deg": float(self.sample_table.item(row, 3).text()),
                "robot_x_mm": float(self.sample_table.item(row, 4).text()),
                "robot_y_mm": float(self.sample_table.item(row, 5).text()),
                "robot_rotation_deg": float(self.sample_table.item(row, 6).text()),
            }
            self.store.update_sample(id_item.text(), sample)
        except (AttributeError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "修改样本", str(exc) or "样本数字无效")
            self._refresh_samples()
            return
        self._refresh_samples()
        self.status_label.setText("样本已更新，请重新计算标定")

    def _capture_sample(self):
        detection = self._latest_detection
        if not detection:
            QMessageBox.information(self, "采集样本", "当前没有有效 YOLO 检测框")
            return
        bbox = detection.get("bbox")
        if self._latest_frame is None:
            QMessageBox.information(self, "采集样本", "当前没有可用画面")
            return
        image_rel = self._save_sample_image(self._latest_frame)
        sample = {
            "pixel_x": (float(bbox[0]) + float(bbox[2])) / 2.0,
            "pixel_y": (float(bbox[1]) + float(bbox[3])) / 2.0,
            "object_angle_deg": float(detection.get("angle") or 0.0),
            "robot_x_mm": self.robot_spins["x"].value(),
            "robot_y_mm": self.robot_spins["y"].value(),
            "robot_rotation_deg": self.robot_spins["rotation"].value(),
            "bbox": list(bbox),
            "box_rot": detection.get("box_rot"),
            "image": image_rel,
            "frame_size": list(self._frame_size or []),
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        try:
            self.store.add_sample(sample)
        except ValueError as exc:
            if image_rel:
                self.store._delete_sample_image(image_rel)
            QMessageBox.warning(self, "采集样本", str(exc))
            return
        self._sample_preview_active = False
        self._refresh_samples()
        self.status_label.setText(f"已采集样本，共 {self.sample_table.rowCount()} 组")

    def _save_sample_image(self, frame) -> Optional[str]:
        base_dir = getattr(self.store, "_base_dir", None)
        if not base_dir:
            return None
        image_dir = os.path.join(base_dir, "robot_point_samples", "imgs")
        os.makedirs(image_dir, exist_ok=True)
        filename = f"{time.time_ns()}.png"
        path = os.path.join(image_dir, filename)
        if not cv2.imwrite(path, frame):
            return None
        return os.path.join("robot_point_samples", "imgs", filename)

    def _selected_sample_id(self) -> Optional[str]:
        row = self.sample_table.currentRow()
        if row < 0:
            return None
        item = self.sample_table.item(row, 0)
        return item.text() if item else None

    def _on_sample_selection_changed(self):
        sample_id = self._selected_sample_id()
        if not sample_id:
            return
        sample = next(
            (item for item in self.store.get_samples()
             if item.get("id") == sample_id),
            None,
        )
        if sample is None:
            return
        image_rel = sample.get("image")
        frame = None
        if image_rel:
            base_dir = getattr(self.store, "_base_dir", "")
            image_path = os.path.join(base_dir, image_rel)
            frame = cv2.imread(image_path)
        if frame is None and self._latest_frame is not None and sample.get("bbox"):
            frame = self._latest_frame.copy()
            self.status_label.setText(f"{sample_id} 未保存截图，显示最近画面")
        elif frame is not None:
            self.status_label.setText(f"{sample_id} 显示采集时画面")
        else:
            self.status_label.setText(f"{sample_id} 没有可显示的画面")
            return
        self._sample_preview_active = True
        self.view.update_frame(frame)
        detections = []
        if sample.get("bbox"):
            detections.append({
                "bbox": sample["bbox"],
                "box_rot": sample.get("box_rot"),
                "conf": 1.0,
                "cls_name": "标定样本",
            })
        self.view.update_detections(detections)

    def _delete_sample(self):
        sample_id = self._selected_sample_id()
        if not sample_id:
            return
        try:
            self.store.delete_sample(sample_id)
        except ValueError as exc:
            QMessageBox.warning(self, "删除样本", str(exc))
            return
        self._refresh_samples()

    def _clear_samples(self):
        if QMessageBox.question(
            self,
            "重新采集",
            "确认清空全部机器人标定样本？",
        ) != QMessageBox.StandardButton.Yes:
            return
        self.store.clear_samples()
        self._refresh_samples()

    def _calculate(self):
        try:
            self.store.calculate(
                max_error_mm=self.error_spin.value(),
                ransac_threshold_mm=self.ransac_spin.value(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "计算标定", str(exc))
            return
        self._refresh_samples()
        self.status_label.setText("机器人点位标定完成")

    def _test_current(self):
        detection = self._latest_detection
        if not detection or not self._current_spec_name:
            self.test_result.setText("映射结果：缺少检测或颜色大小规格")
            return
        bbox = detection.get("bbox")
        target = self.store.map_target(
            self._current_spec_name,
            (float(bbox[0]) + float(bbox[2])) / 2.0,
            (float(bbox[1]) + float(bbox[3])) / 2.0,
            float(detection.get("angle") or 0.0),
        )
        if not target:
            self.test_result.setText("映射结果：未标定或映射失败")
            return
        self.test_result.setText(
            "映射结果："
            f"X {target['x']:.2f} mm · Y {target['y']:.2f} mm · "
            f"Z {target['z']:.2f} mm · Roll {target['rotation_deg']:.2f}°"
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
        QComboBox, QDoubleSpinBox, QTableWidget {
            background: #1a202c; color: #eee; border: 1px solid #4a5568;
            border-radius: 4px; selection-background-color: #3182ce;
        }
        QHeaderView::section { background: #252c38; color: #eee; border: 1px solid #4a5568; }
        QScrollArea { border: none; background: transparent; }
        """
