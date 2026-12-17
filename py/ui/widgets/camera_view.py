"""
摄像头预览视图组件
==================
职责：基于 QLabel 实现摄像头画面的实时显示，支持以下功能：
- 保持比例的画面缩放显示
- YOLO 目标检测框的彩色绘制（按类别着色）
- 二维码/条形码检测框的白色绘制
- 二维码内容与 YOLO 检测结果的自动绑定显示
- 实时 FPS 信息叠加显示
- 支持显示标签、坐标、FPS 等信息的开关控制
"""
from typing import List, Dict, Any, Optional

import time
import numpy as np
from PyQt6.QtWidgets import QLabel, QSizePolicy
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QBrush, QPolygonF

from vision.qr_decoder import match_qr_to_detections
from vision.binary_preview_thread import BinaryPreviewThread


class CameraView(QLabel):
    """
    摄像头画面显示组件
    继承自 QLabel，用于实时显示摄像头画面并叠加检测结果
    """
    # 标定模式下点中检测框（携带检测列表索引）；普通模式永不发射
    det_clicked = pyqtSignal(int)
    sample_rect_drawn = pyqtSignal(object, list)
    sample_rect_failed = pyqtSignal(str)
    # 画框完成：发射归一化区域 [x1,y1,x2,y2]（0~1，相对整帧）
    region_drawn = pyqtSignal(list)

    def __init__(self, parent=None):
        """初始化摄像头视图组件"""
        super().__init__(parent)

        # 设置居中对齐和自适应大小策略
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)  # 最小尺寸限制
        # 设置深色背景和边框样式
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #333; border-radius: 4px;")

        # 当前帧数据（BGR格式的numpy数组）
        self._frame: Optional[np.ndarray] = None
        # 预览显示旋转角：只影响显示层，不影响 Worker 原始帧和识别坐标。
        self._rotation = 0
        # YOLO检测结果列表，每个元素包含bbox、conf、cls等信息
        self._detections: List[Dict[str, Any]] = []
        # 二维码解码结果列表，每个元素包含content、bbox、type等信息
        self._qr_results: List[Dict[str, Any]] = []
        # 二维码绑定映射：{YOLO检测索引: 二维码内容}，用于将二维码与检测框关联
        self._qr_bindings: Dict[int, str] = {}
        # 类别颜色缓存：{类别ID: 颜色}，确保同一类别显示相同颜色
        self._cls_colors: Dict[int, QColor] = {}
        # 显示选项控制
        self._show_fps = True      # 是否显示FPS
        self._show_labels = True   # 是否显示检测标签
        self._show_coords = False  # 是否显示坐标信息
        self._display_mode = "yolo"
        self._box_mode = "refined"   # refined=精测旋转框；yolo=YOLO原始AABB
        self._source_frames: Dict[str, Optional[np.ndarray]] = {
            "yolo": None,
            "binary": None,
            "highlight": None,
            "calibration_binary": None,
            "depth": None,
        }
        self._binary_preview_store = None
        self._binary_preview_thread = None
        self._binary_preview_generation = 0
        self._sample_rect_mode = False
        self._sample_rect_marker = None
        self._sample_rect_drag_start = QPointF(0.0, 0.0)
        self._sample_rect_rubber = None
        self._current_fps = 0.0    # 当前帧率
        self._frame_count = 0      # 累计拍摄帧数（内部计数，不显示）
        self._decode_count = 0     # 解码累计次数（worker 上报）
        self._decode_rate = 0.0    # 解码频率（次/秒，由上报间隔差值算出）
        self._decode_last = 0      # 上次上报的解码计数
        self._decode_last_t = 0.0  # 上次上报时间

        # 画面缩放/平移（数字变焦：滚轮缩放 1~4x，左键拖拽平移）
        self._last_target_rect = None  # 上次绘制的画面矩形（鼠标换算锚点）
        self._zoom = 1.0           # 缩放倍数（1.0=整幅画面）
        self._pan = QPointF(0.0, 0.0)  # 拖拽偏移（widget 像素，相对画面居中位置）
        self._dragging = False     # 左键拖拽进行中
        self._drag_start = QPointF(0.0, 0.0)  # 拖拽起始 widget 坐标

        # 颜色标定模式（默认关 = 普通预览零影响）：
        # 开启后左键点选检测框（不平移），选中框黄色高亮
        self._calib_mode = False
        self._calib_selected = -1  # 选中的检测列表索引，-1=无
        # 标定面板：view 的子控件（悬浮右上），随 resize 重定位
        self._calib_panel = None
        self._binary_calib_panel = None
        # 设置侧板：同款挂 view 右缘（与标定同坐标系，避免贴 page 右缘错位）
        self._settings_panel = None

        # 检测区域（归一化 [x1,y1,x2,y2] 0~1，None=默认全画面）：
        # 画框模式开启后左键拖拽绘制；已设区域用浅蓝框常显
        self._region_draw_mode = False
        self._detect_region: Optional[list] = None
        self._region_drag_start = QPointF(0.0, 0.0)
        self._region_rubber: Optional[QRectF] = None  # 拖拽中的橡皮筋（widget 坐标）

        # C1→C2 自动映射生成的扫码 ROI（C2 原始图像像素 xyxy）。
        # 只做预览叠加，不参与检测或扫码算法。
        self._mapped_scan_roi: Optional[list] = None

        # 绘图工具初始化
        self._box_pen = QPen(QColor(0, 255, 0), 2)  # 检测框画笔（绿色，2像素宽）
        self._qr_pen = QPen(QColor(255, 255, 255), 2)  # 二维码框画笔（白色，2像素宽）
        self._text_font = QFont("Noto Sans CJK SC", 14, QFont.Weight.Bold)  # 检测标签（ID+类别+置信度，14pt 中文）
        self._qr_font = QFont("", 9, QFont.Weight.Bold)     # 二维码标签字体
        self._fps_font = QFont("", 11, QFont.Weight.Bold)   # FPS显示字体

    # ============ 公共接口 ============
    def update_frame(self, frame: np.ndarray):
        """
        更新摄像头帧数据
        frame: BGR格式的numpy数组，来自OpenCV的VideoCapture.read()
        """
        self._source_frames["yolo"] = frame
        self._refresh_calibration_preview(frame)
        self._frame_count += 1  # 累计拍摄帧数（FPS 下方显示）
        self._refresh_display_frame()

    def update_rgb_frame(self, frame: np.ndarray):
        """缓存 YOLO 原图；当前模式为 yolo 时同步刷新显示。"""
        self.update_frame(frame)

    def update_binary_frame(self, frame: np.ndarray):
        """缓存 Otsu 二值化结果（黑/白 BGR 图）；不影响检测数值。"""
        self._source_frames["binary"] = frame
        self._refresh_display_frame()

    def update_depth_frame(self, depth_frame: np.ndarray):
        """缓存深度伪彩预览；深度值计算仍使用原始 uint16 深度帧。"""
        self._source_frames["depth"] = depth_frame
        self._refresh_display_frame()

    def update_depth_preview(self, depth_frame: np.ndarray):
        """原始 16UC1 深度帧 → 与 RGB 对齐的伪彩 BGR 预览帧。"""
        import cv2

        if depth_frame is None or getattr(depth_frame, "size", 0) == 0:
            return
        target = self._source_frames.get("yolo")
        target_size = (
            (int(target.shape[1]), int(target.shape[0]))
            if target is not None and target.ndim >= 2
            else (int(depth_frame.shape[1]), int(depth_frame.shape[0]))
        )
        depth = depth_frame
        if depth.ndim > 2:
            depth = depth[..., 0]
        valid = depth > 0
        scaled = np.zeros(depth.shape, dtype=np.uint8)
        if np.any(valid):
            clipped = np.clip(depth[valid].astype(np.float32), 0.0, 1500.0)
            scaled[valid] = np.clip(
                clipped / 1500.0 * 255.0, 0, 255).astype(np.uint8)
        preview = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
        preview[~valid] = 0
        if (preview.shape[1], preview.shape[0]) != target_size:
            preview = cv2.resize(
                preview, target_size, interpolation=cv2.INTER_NEAREST)
        self.update_depth_frame(preview)

    def set_display_mode(self, mode: str):
        """切换预览结果。"""
        if mode not in self._source_frames:
            return
        self._display_mode = mode
        self._box_mode = (
            "refined"
            if mode in (
                "binary", "original", "highlight", "calibration_binary")
            else "yolo"
        )
        self._refresh_display_frame()

    def set_detection_box_mode(self, mode: str):
        """独立设置检测框样式：refined=旋转框，yolo=原始AABB。"""
        self._box_mode = "refined" if mode == "refined" else "yolo"
        self.update()

    def set_rotation(self, degrees: int):
        """设置预览顺时针旋转角，仅支持 0/90/180/270。"""
        try:
            degrees = int(degrees) % 360
        except (TypeError, ValueError):
            degrees = 0
        if degrees not in (0, 90, 180, 270):
            degrees = 0
        if self._rotation == degrees:
            return
        self._rotation = degrees
        self._pan = QPointF(0.0, 0.0)
        self._refresh_display_frame()

    def rotation(self) -> int:
        return self._rotation

    def _refresh_display_frame(self):
        source_mode = "yolo" if self._display_mode == "original" else self._display_mode
        frame = self._source_frames.get(source_mode)
        if frame is None:
            self._frame = None
        else:
            self._frame = self._rotate_display_frame(frame)
        self.update()

    def _rotate_display_frame(self, frame: np.ndarray) -> np.ndarray:
        """生成仅供显示的顺时针旋转帧，原始 source frame 保持不变。"""
        if self._rotation == 0:
            return frame
        turns = self._rotation // 90
        return np.ascontiguousarray(np.rot90(frame, k=-turns))

    def set_binary_calibration_preview(self, store, enabled: bool):
        self._binary_preview_generation += 1
        self._binary_preview_store = store if enabled else None
        if enabled:
            if self._binary_preview_thread is None:
                self._binary_preview_thread = BinaryPreviewThread(parent=self)
                self._binary_preview_thread.preview_ready.connect(
                    self._on_binary_preview_ready)
                self._binary_preview_thread.start()
            self._binary_preview_thread.set_enabled(True)
        elif self._binary_preview_thread is not None:
            self._binary_preview_thread.set_enabled(False)
            self._binary_preview_thread.clear_pending()
        frame = self._source_frames.get("yolo")
        if frame is not None:
            self._refresh_calibration_preview(frame)

    def _refresh_calibration_preview(self, frame: np.ndarray):
        if self._binary_preview_store is None or self._binary_preview_thread is None:
            return
        self._binary_preview_thread.submit(
            frame, self._binary_preview_store, self._binary_preview_generation)

    def _on_binary_preview_ready(self, binary, highlight, generation: int):
        if generation != self._binary_preview_generation \
                or self._binary_preview_store is None:
            return
        self._source_frames["calibration_binary"] = binary
        self._source_frames["highlight"] = highlight
        self._refresh_display_frame()

    def stop_binary_preview(self):
        if self._binary_preview_thread is not None:
            self._binary_preview_thread.stop()
            self._binary_preview_thread = None
        self._binary_preview_store = None
        self._binary_preview_generation += 1

    def set_sample_rect_mode(self, enabled: bool):
        self._sample_rect_mode = bool(enabled)
        self.setCursor(
            Qt.CursorShape.CrossCursor
            if self._sample_rect_mode else Qt.CursorShape.ArrowCursor)
        if self._sample_rect_mode:
            self._sample_rect_rubber = None
        self.update()

    def clear_sample_rect_marker(self):
        """清除样本矩形标记（退出标定或清空画面时调用）。"""
        self._sample_rect_marker = None
        self._sample_rect_rubber = None
        self.update()

    def crop_frame_rect(self, x1: float, y1: float,
                        x2: float, y2: float):
        """截取原图矩形样本。"""
        frame = self._source_frames.get("yolo")
        if frame is None:
            return None
        h, w = frame.shape[:2]
        ix1 = max(0, min(w - 1, int(round(min(x1, x2)))))
        iy1 = max(0, min(h - 1, int(round(min(y1, y2)))))
        ix2 = max(ix1 + 1, min(w, int(round(max(x1, x2))) + 1))
        iy2 = max(iy1 + 1, min(h, int(round(max(y1, y2))) + 1))
        patch = frame[iy1:iy2, ix1:ix2]
        return patch.copy() if patch.size else None

    def reset_frame_count(self):
        """帧数/解码计数清零（切换槽位/相机时用）。"""
        self._frame_count = 0
        self._decode_count = 0
        self._decode_rate = 0.0
        self._decode_last = 0
        self._decode_last_t = time.time()
        self.update()

    def update_decode_count(self, count: int):
        """解码累计计数上报（worker 每 0.5s 发一次），顺带算出解码频率。"""
        now = time.time()
        dt = now - self._decode_last_t
        if dt > 0:
            self._decode_rate = (count - self._decode_last) / dt
        self._decode_last = count
        self._decode_last_t = now
        self._decode_count = count
        self.update()

    def update_detections(self, detections: List[Dict[str, Any]]):
        """
        更新YOLO检测结果
        detections: 检测结果列表，每个元素包含：
            - bbox: [x1, y1, x2, y2] 边界框坐标
            - conf: 置信度分数
            - cls: 类别ID
            - cls_name: 类别名称
        """
        self._detections = detections
        # 为新出现的类别生成颜色（缓存避免重复计算）
        for det in detections:
            cls_id = det.get("cls", 0)
            if cls_id not in self._cls_colors:
                self._cls_colors[cls_id] = self._color_for_class(cls_id)
        # 重新计算二维码与检测框的绑定关系
        self._qr_bindings = match_qr_to_detections(self._qr_results, self._detections)

    def update_qr_results(self, qr_results: List[Dict[str, Any]]):
        """
        更新二维码解码结果
        qr_results: 二维码结果列表，每个元素包含：
            - content: 解码内容
            - bbox: [x1, y1, x2, y2] 边界框坐标
            - type: 二维码类型（如"QR", "CODE128"等）
        """
        self._qr_results = qr_results
        # 重新计算绑定关系（二维码位置可能变化）
        self._qr_bindings = match_qr_to_detections(self._qr_results, self._detections)

    def update_fps(self, fps: float):
        """更新当前帧率显示"""
        self._current_fps = fps

    def set_show_fps(self, show: bool):
        """设置是否显示FPS信息"""
        self._show_fps = show

    def set_show_labels(self, show: bool):
        """设置是否显示检测标签"""
        self._show_labels = show

    def set_show_coords(self, show: bool):
        """设置是否显示坐标信息"""
        self._show_coords = show

    def clear(self):
        """清空所有数据并重置显示"""
        self._frame = None
        self._source_frames = {
            "yolo": None,
            "binary": None,
            "highlight": None,
            "calibration_binary": None,
            "depth": None,
        }
        self._binary_preview_store = None
        self.clear_sample_rect_marker()
        self.set_sample_rect_mode(False)
        self._detections = []
        self._qr_results = []
        self._qr_bindings = {}
        self._mapped_scan_roi = None
        self._calib_selected = -1
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        super().clear()  # 清空QLabel内容

    # ============ 颜色标定：模式开关 / 点选 ============
    def set_calib_mode(self, on: bool):
        """开/关颜色标定模式。关模式时同时清空选中（防残留高亮）。"""
        self._calib_mode = bool(on)
        if not self._calib_mode:
            self._calib_selected = -1
        self.update()

    def is_calib_mode(self) -> bool:
        return self._calib_mode

    # ============ 检测区域：画框 / 显示 ============
    def set_region_draw_mode(self, on: bool):
        """开启/关闭画框模式。开启后左键拖拽画检测区域（优先于标定/平移）。"""
        self._region_draw_mode = bool(on)
        if self._region_draw_mode:
            self._region_rubber = None
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def is_region_draw_mode(self) -> bool:
        return self._region_draw_mode

    def set_detect_region(self, region):
        """设置要显示的检测区域（归一化 [x1,y1,x2,y2] 或 None=清除）。"""
        if region:
            self._detect_region = [float(v) for v in region]
        else:
            self._detect_region = None
        self.update()

    def set_mapped_scan_roi(self, roi_xyxy):
        """设置 C1→C2 自动映射扫码 ROI 预览框。"""
        self._mapped_scan_roi = list(roi_xyxy) if roi_xyxy else None
        self.update()

    def set_calib_selected(self, idx: int):
        """设置选中检测框索引（-1=清除）。仅标定模式下有视觉效果。"""
        self._calib_selected = int(idx)
        self.update()

    def calib_selected(self) -> int:
        return self._calib_selected

    def set_calib_panel(self, panel):
        """挂接标定面板（parent 已是本 view；仅负责随 resize 钉右上角）。"""
        self._calib_panel = panel
        self._position_calib_panel()

    def set_binary_calib_panel(self, panel):
        self._binary_calib_panel = panel
        self._position_binary_calib_panel()

    def set_settings_panel(self, panel):
        """挂接设置侧板（parent 已是本 view；贴 view 右缘，与标定同款）。"""
        self._settings_panel = panel
        self._position_settings_panel()

    def _position_calib_panel(self):
        """面板固定宽贴 view 右缘，上下铺满预览窗口高度。"""
        self._dock_panel_right(self._calib_panel)

    def _position_binary_calib_panel(self):
        self._dock_panel_right(self._binary_calib_panel)

    def _position_settings_panel(self):
        """设置侧板贴 view 右缘，上下铺满预览窗口高度。"""
        self._dock_panel_right(self._settings_panel)

    def _dock_panel_right(self, p):
        """悬浮面板钉 view 右缘：固定宽、上下铺满预览窗口。"""
        if p is None:
            return
        # 不能用 isVisible()：父 view 未 show 时它恒 False，定位会被吞掉
        if p.isHidden():
            return
        vw, vh = max(1, self.width()), max(1, self.height())
        w = p.width()  # setFixedWidth 后恒定
        if p.height() != vh:
            p.resize(w, vh)
        p.move(max(0, vw - w), 0)
        p.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_calib_panel()
        self._position_binary_calib_panel()
        self._position_settings_panel()

    def showEvent(self, event):
        super().showEvent(event)
        self._position_calib_panel()
        self._position_binary_calib_panel()
        self._position_settings_panel()

    def _original_frame_shape(self) -> tuple:
        """返回原始未旋转帧的 (width, height)。"""
        source = self._source_frames.get("yolo")
        if source is not None and getattr(source, "ndim", 0) >= 2:
            return int(source.shape[1]), int(source.shape[0])
        if self._frame is None:
            return 0, 0
        display_h, display_w = self._frame.shape[:2]
        if self._rotation in (90, 270):
            return int(display_h), int(display_w)
        return int(display_w), int(display_h)

    def _display_frame_shape(self) -> tuple:
        """返回当前显示帧的 (width, height)。"""
        if self._frame is None:
            return 0, 0
        return int(self._frame.shape[1]), int(self._frame.shape[0])

    def _map_point_to_display(self, x: float, y: float,
                              source_w: int, source_h: int) -> tuple:
        """原始帧坐标 → 当前旋转显示帧坐标。"""
        x = float(x)
        y = float(y)
        if self._rotation == 90:
            return float(source_h) - y, x
        if self._rotation == 180:
            return float(source_w) - x, float(source_h) - y
        if self._rotation == 270:
            return y, float(source_w) - x
        return x, y

    def _map_bbox_to_display(self, bbox, source_w: int, source_h: int):
        """原始 AABB → 旋转后的显示 AABB。"""
        x1, y1, x2, y2 = bbox
        points = [
            self._map_point_to_display(x1, y1, source_w, source_h),
            self._map_point_to_display(x2, y1, source_w, source_h),
            self._map_point_to_display(x2, y2, source_w, source_h),
            self._map_point_to_display(x1, y2, source_w, source_h),
        ]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    def _map_points_to_display(self, points, source_w: int, source_h: int):
        """原始点集 → 当前旋转显示帧点集。"""
        return [
            self._map_point_to_display(px, py, source_w, source_h)
            for px, py in points
        ]

    def _map_point_to_original(self, x: float, y: float) -> Optional[tuple]:
        """当前旋转显示帧坐标 → 原始帧坐标。"""
        source_w, source_h = self._original_frame_shape()
        if source_w <= 0 or source_h <= 0:
            return None
        if self._rotation == 90:
            return float(y), float(source_h) - float(x)
        if self._rotation == 180:
            return float(source_w) - float(x), float(source_h) - float(y)
        if self._rotation == 270:
            return float(source_w) - float(y), float(x)
        return float(x), float(y)

    def widget_to_frame(self, pos) -> Optional[tuple]:
        """
        widget 坐标 → 原始帧像素坐标。
        显示矩形 _last_target_rect 已含 zoom/居中/拖拽偏移，直接按比例反算。
        超出画面范围返回 None。与 _draw_detections 的正向映射互逆。
        """
        if self._frame is None:
            return None
        h, w = self._frame.shape[:2]
        rect = self._last_target_rect
        if rect is None or rect.width() <= 1 or rect.height() <= 1:
            rect = self._compute_display_rect()
            self._last_target_rect = QRectF(rect)
        scale_x = rect.width() / w
        scale_y = rect.height() / h
        if scale_x <= 0 or scale_y <= 0:
            return None
        display_x = (pos.x() - rect.left()) / scale_x
        display_y = (pos.y() - rect.top()) / scale_y
        if not (0 <= display_x < w and 0 <= display_y < h):
            return None
        return self._map_point_to_original(display_x, display_y)

    def hit_test_detections(self, pos) -> int:
        """点选检测框：返回命中的检测索引，未命中 -1（帧坐标系命中测试）。"""
        pt = self.widget_to_frame(pos)
        if pt is None:
            return -1
        fx, fy = pt
        # 从后往前找（后画的在上层，优先选中）
        for i in range(len(self._detections) - 1, -1, -1):
            bbox = self._detections[i].get("bbox") or []
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            # 容差 4px：框线细，方便点中边缘
            if (x1 - 4) <= fx <= (x2 + 4) and (y1 - 4) <= fy <= (y2 + 4):
                return i
        return -1

    # ============ 绘制 ============
    def paintEvent(self, event):
        """
        重写QLabel的绘制事件，绘制摄像头画面和检测结果
        按顺序绘制：背景 → 画面 → YOLO检测框 → 二维码框 → FPS信息
        """
        painter = QPainter(self)
        # 视频预览不需要抗锯齿（只会增加每帧开销），只保留像素平滑缩放
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # 绘制深色背景（RGB 26,26,26）
        painter.fillRect(self.rect(), QColor(26, 26, 26))

        # 如果没有帧数据，显示等待提示
        if self._frame is None:
            painter.setPen(QColor(128, 128, 128))  # 灰色文字
            painter.setFont(QFont("", 14))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           "等待摄像头画面...")
            return

        # 1) BGR → RGB：用 cv2（C 实现）比 numpy 切片 + copy 快
        #    QImage 只在本次 paint 中引用数据，QPixmap.fromImage 会立即拷贝，无需额外 copy
        import cv2
        rgb_frame = cv2.cvtColor(self._frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        # 2) 显示矩形：fit×zoom + 居中 + 拖拽偏移，夹在窗口内（图不超边界）
        target_rect = self._compute_display_rect()
        self._last_target_rect = QRectF(target_rect)  # 缓存给滚轮/拖拽/点选换算用

        # 3) 绘制摄像头画面到目标矩形（超出窗口部分由 widget 自动裁剪）
        painter.drawPixmap(target_rect.toRect(), pixmap)

        # 4) 样本框选区域：显示最终矩形或拖拽中的橡皮筋
        self._draw_sample_rect_marker(painter, target_rect)

        # 5) 绘制YOLO检测框（整幅映射，rect 已含拖拽偏移）
        source_w, source_h = self._original_frame_shape()
        if self._detections:
            self._draw_detections(
                painter, target_rect, source_w, source_h, 0.0, 0.0)

        # 6) 绘制未匹配到YOLO框的独立二维码框（白色）
        if self._qr_results:
            self._draw_qr_boxes(
                painter, target_rect, source_w, source_h, 0.0, 0.0)

        # 7) 检测区域：已设区域浅蓝常显；画框中显示橡皮筋
        self._draw_detect_region(painter, target_rect)

        # 8) C1→C2 自动映射扫码 ROI：与双相机标定测试的映射框同款
        self._draw_mapped_scan_roi(painter, target_rect)

        # 9) 绘制FPS信息（右上角）
        if self._show_fps:
            self._draw_fps(painter)

    def _draw_sample_rect_marker(self, painter: QPainter, target_rect: QRectF):
        """绘制样本框选结果或拖拽中的矩形。"""
        if self._frame is None:
            return
        marker = self._sample_rect_marker
        if marker is not None:
            source_w, source_h = self._original_frame_shape()
            display_w, display_h = self._display_frame_shape()
            sx = target_rect.width() / max(1, display_w)
            sy = target_rect.height() / max(1, display_h)
            x1, y1, x2, y2 = self._map_bbox_to_display(
                marker, source_w, source_h)
            rect = QRectF(
                target_rect.left() + float(x1) * sx,
                target_rect.top() + float(y1) * sy,
                float(x2 - x1) * sx,
                float(y2 - y1) * sy,
            )
            painter.setPen(QPen(QColor("#ff2d95"), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            label = f"样本 {int(abs(x2 - x1))}×{int(abs(y2 - y1))}"
            painter.setFont(self._qr_font)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(
                QRectF(rect.left() + 4, rect.top() + 4, 120, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label)
        if self._sample_rect_rubber is not None:
            painter.setPen(QPen(QColor("#ff2d95"), 2, Qt.PenStyle.DashLine))
            fill = QColor("#ff2d95")
            fill.setAlpha(38)
            painter.setBrush(fill)
            painter.drawRect(self._sample_rect_rubber.normalized())

    def _draw_mapped_scan_roi(self, painter: QPainter, target_rect: QRectF):
        """绘制 C1→C2 自动映射扫码 ROI（蓝色虚线框 + 半透明填充）。"""
        if not self._mapped_scan_roi or self._frame is None:
            return
        if len(self._mapped_scan_roi) != 4:
            return
        source_w, source_h = self._original_frame_shape()
        display_w, display_h = self._display_frame_shape()
        sx = target_rect.width() / max(1, display_w)
        sy = target_rect.height() / max(1, display_h)
        x1, y1, x2, y2 = self._map_bbox_to_display(
            self._mapped_scan_roi, source_w, source_h)
        rect = QRectF(
            target_rect.left() + float(x1) * sx,
            target_rect.top() + float(y1) * sy,
            float(x2 - x1) * sx,
            float(y2 - y1) * sy,
        )
        color = QColor(0, 220, 255)
        painter.setPen(QPen(color, 3, Qt.PenStyle.DashLine))
        fill = QColor(color)
        fill.setAlpha(42)
        painter.setBrush(fill)
        painter.drawRect(rect)
        painter.setPen(QColor("#ffffff"))
        painter.setFont(self._qr_font)
        painter.drawText(
            QRectF(rect.left() + 4, rect.top() + 4, 80, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "扫码 ROI",
        )

    def _draw_detect_region(self, painter: QPainter, target_rect: QRectF):
        """浅蓝框画检测区域（归一化 → 显示矩形）；画框中另画橡皮筋。"""
        light_blue = QColor(102, 204, 255)  # 浅蓝 #66ccff
        if self._detect_region:
            r = self._detect_region
            source_w, source_h = self._original_frame_shape()
            display_w, display_h = self._display_frame_shape()
            mapped = self._map_bbox_to_display(
                (r[0] * source_w, r[1] * source_h,
                 r[2] * source_w, r[3] * source_h),
                source_w, source_h)
            x1n, y1n, x2n, y2n = (
                mapped[0] / max(1, display_w),
                mapped[1] / max(1, display_h),
                mapped[2] / max(1, display_w),
                mapped[3] / max(1, display_h),
            )
            x1 = target_rect.left() + x1n * target_rect.width()
            y1 = target_rect.top() + y1n * target_rect.height()
            x2 = target_rect.left() + x2n * target_rect.width()
            y2 = target_rect.top() + y2n * target_rect.height()
            pen = QPen(light_blue, 3)
            painter.setPen(pen)
            painter.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
            # 半透明填充，区域更醒目
            fill = QColor(light_blue)
            fill.setAlpha(36)
            painter.fillRect(QRectF(x1, y1, x2 - x1, y2 - y1), fill)
        # 拖拽画框中的橡皮筋（widget 坐标，不随 target_rect）
        if self._region_rubber is not None and not self._region_rubber.isNull():
            pen = QPen(light_blue, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            fill = QColor(light_blue)
            fill.setAlpha(48)
            painter.fillRect(self._region_rubber, fill)
            painter.drawRect(self._region_rubber)

    def _compute_display_rect(self) -> QRectF:
        """整幅画面的显示矩形：按比例 fit×zoom，居中后加 _pan 拖拽偏移。

        约束（图不超预览窗口边界）：
        - 图 ≤ 窗口：整幅留在窗口内（黑边画布上自由拖）
        - 图 > 窗口：铺满窗口，pan 变成视口平移（拖着看不同区域）
        返回的矩形可能部分在窗口外（图比窗口大时），绘制会被 widget 裁剪。
        """
        W, H = float(max(1, self.width())), float(max(1, self.height()))
        if self._frame is None:
            return QRectF(0, 0, W, H)
        h, w = self._frame.shape[:2]
        if w <= 0 or h <= 0:
            return QRectF(0, 0, W, H)
        fit = min(W / w, H / h)
        dw, dh = w * fit * self._zoom, h * fit * self._zoom
        x = (W - dw) / 2 + self._pan.x()
        y = (H - dh) / 2 + self._pan.y()
        if dw <= W:
            x = min(max(x, 0.0), W - dw)
        else:
            x = min(max(x, W - dw), 0.0)
        if dh <= H:
            y = min(max(y, 0.0), H - dh)
        else:
            y = min(max(y, H - dh), 0.0)
        # 把夹过的值写回 pan（保持 pan 语义 = 相对居中的偏移）
        self._pan = QPointF(x - (W - dw) / 2, y - (H - dh) / 2)
        return QRectF(x, y, dw, dh)

    @staticmethod
    def _clamp_into_rect(r: QRectF, area: QRectF) -> QRectF:
        """把 r 整体平移进 area（画面内），保证标签文字完整可见；尺寸超限则靠左上对齐"""
        r = QRectF(r)
        if r.width() <= area.width():
            if r.left() < area.left():
                r.moveLeft(area.left())
            elif r.right() > area.right():
                r.moveRight(area.right())
        else:
            r.moveLeft(area.left())
        if r.height() <= area.height():
            if r.top() < area.top():
                r.moveTop(area.top())
            elif r.bottom() > area.bottom():
                r.moveBottom(area.bottom())
        else:
            r.moveTop(area.top())
        return r

    @staticmethod
    def _label_pen(a: QRectF, b: QRectF) -> float:
        """标签与障碍的排斥值：隔 2px 视为不碰(0)；相碰返回相交面积（越小越好）"""
        inter = a.adjusted(-2, -2, 2, 2).intersected(b)
        return inter.width() * inter.height()

    def _pick_label_rect(self, w: float, h: float, box_rect: QRectF,
                         own_idx: int, box_rects: list,
                         placed: list, area: QRectF) -> QRectF:
        """
        挑一个不遮挡其它框/其它标签、且完整落在画面内的标签位置。
        按优先级试 8 个锚点：框上/下 方左右 → 框内四角；同分优先未被平移的锚点。
        全都有冲突时取相交面积最小的（保证字完整显示是硬约束，避让是软约束）。
        """
        m = 4.0
        l, t = box_rect.left(), box_rect.top()
        r, b = box_rect.right(), box_rect.bottom()
        cands = [
            QRectF(l, t - h - m, w, h),          # 框上方·左
            QRectF(r - w, t - h - m, w, h),      # 框上方·右
            QRectF(l, b + m, w, h),              # 框下方·左
            QRectF(r - w, b + m, w, h),          # 框下方·右
            QRectF(l + 2, t + 2, w, h),          # 框内·左上
            QRectF(r - w - 2, t + 2, w, h),      # 框内·右上
            QRectF(l + 2, b - h - 2, w, h),      # 框内·左下
            QRectF(r - w - 2, b - h - 2, w, h),  # 框内·右下
        ]
        best, best_pen = None, float("inf")
        for c0 in cands:
            c = self._clamp_into_rect(c0, area)
            pen = 0.0
            for j, br in enumerate(box_rects):
                if br is not None and j != own_idx:
                    pen += self._label_pen(c, br)
            for lr in placed:
                pen += self._label_pen(c, lr)
            if c != c0:
                pen += 1.0  # 被平移出原位的惩罚：同分优先选本来就在画面内的锚点
            if pen <= 0.0:
                return c
            if pen < best_pen:
                best_pen, best = pen, c
        return best

    def _draw_detections(self, painter: QPainter, target_rect: QRectF,
                         orig_w: int, orig_h: int,
                         pan_x: float = 0.0, pan_y: float = 0.0):
        """
        绘制YOLO检测框和标签（包含绑定的二维码内容）
        painter: QPainter对象
        target_rect: 画面显示的目标矩形
        orig_w, orig_h: 可见区域宽高（zoom=1 时=原始帧；zoom>1 时=裁剪窗口）
        pan_x, pan_y: 可见窗口在原始帧中的左上角（框坐标要减掉它）
        """
        display_w, display_h = self._display_frame_shape()
        # 计算坐标缩放比例（从旋转后的显示帧坐标到 widget 坐标）
        scale_x = target_rect.width() / max(1, display_w)
        scale_y = target_rect.height() / max(1, display_h)
        # 计算坐标偏移量（画面在组件中的起始位置）
        offset_x = target_rect.left()
        offset_y = target_rect.top()

        dets = self._detections

        # 预计算每个检测的显示坐标（旋转框取外接矩形），画框与标签避让共用
        disp = []  # 每项 (rx1, ry1, rx2, ry2, box_rect) 或 None
        for det in dets:
            bbox = det.get("bbox", [])
            if len(bbox) != 4:
                disp.append(None)
                continue
            x1, y1, x2, y2 = self._map_bbox_to_display(
                bbox, orig_w, orig_h)
            rx1 = offset_x + (x1 - pan_x) * scale_x
            ry1 = offset_y + (y1 - pan_y) * scale_y
            rx2 = offset_x + (x2 - pan_x) * scale_x
            ry2 = offset_y + (y2 - pan_y) * scale_y
            rot = det.get("box_rot")
            use_rot = self._box_mode == "refined" and rot and len(rot) == 4
            if use_rot:
                rot_display = self._map_points_to_display(
                    rot, orig_w, orig_h)
                xs = [offset_x + (px - pan_x) * scale_x
                      for px, py in rot_display]
                ys = [offset_y + (py - pan_y) * scale_y
                      for px, py in rot_display]
                rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            else:
                rect = QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1)
            disp.append((rx1, ry1, rx2, ry2, rect))

        box_rects = [None if d is None else d[4] for d in disp]
        placed_labels = []  # 已放置的标签矩形（后续标签避让用）

        # 遍历所有检测结果
        for i, det in enumerate(dets):
            if disp[i] is None:
                continue  # 跳过无效的边界框
            x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])  # 原始帧坐标
            rx1, ry1, rx2, ry2, _ = disp[i]
            conf = det.get("conf", 0)  # 置信度
            cls_id = det.get("cls", 0)  # 类别ID
            cls_name = det.get("cls_name", str(cls_id))  # 类别名称

            # 获取类别对应的颜色（缓存中不存在则使用默认绿色）
            # 标定模式选中框：黄色加粗（明确当前选中的是哪个框）
            if self._calib_mode and i == self._calib_selected:
                color = QColor(255, 220, 0)
                pen_w = 4
            else:
                color = self._cls_colors.get(cls_id, QColor(0, 255, 0))
                pen_w = 2
            self._box_pen.setColor(color)
            self._box_pen.setWidth(pen_w)
            painter.setPen(self._box_pen)

            box_rot = det.get("box_rot")  # 旋转矩形4顶点 [[x,y]×4]（贴合斜放物体）
            use_rot_i = self._box_mode == "refined" and box_rot and len(box_rot) == 4
            if use_rot_i:
                # 精测框存在：画旋转矩形（贴合物体角度），顶点同样按显示比例映射
                box_rot = self._map_points_to_display(
                    box_rot, orig_w, orig_h)
                poly = QPolygonF([QPointF(offset_x + (px - pan_x) * scale_x,
                                          offset_y + (py - pan_y) * scale_y)
                                  for px, py in box_rot])
                painter.drawPolygon(poly)
            else:
                # 无精测框（RGB模式或分割失败）：画轴对齐矩形（AABB）
                painter.drawRect(QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1))

            # 绘制标签（如果启用）
            if self._show_labels:
                # 标签文本：ID（seq=与列表序号同源）+ 类别 + 置信度
                seq = det.get("seq", i + 1)
                label_text = f"{seq} {cls_name} {conf:.2f}"
                # 如果启用坐标显示，追加中心点坐标
                if self._show_coords:
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    label_text += f" ({cx},{cy})"

                # 如果有绑定的二维码内容，追加到标签
                qr_content = self._qr_bindings.get(i, "")
                if qr_content:
                    label_text += f" | {qr_content}"

                # 设置字体并计算标签尺寸
                painter.setFont(self._text_font)
                fm = painter.fontMetrics()
                text_w = fm.horizontalAdvance(label_text) + 8  # 文本宽度+边距
                text_h = fm.height() + 4  # 文本高度+边距

                # 定位标签：完整落在画面内，且尽量不遮挡其它框/标签
                label_rect = self._pick_label_rect(
                    text_w, text_h, disp[i][4], i, box_rects,
                    placed_labels, target_rect)
                placed_labels.append(QRectF(label_rect))

                # 绘制标签背景（类别颜色/选中黄）和黑色文字
                painter.fillRect(label_rect, QBrush(color))
                painter.setPen(QColor(0, 0, 0))
                painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label_text)

    def _draw_qr_boxes(self, painter: QPainter, target_rect: QRectF,
                       orig_w: int, orig_h: int,
                       pan_x: float = 0.0, pan_y: float = 0.0):
        """
        绘制扫码结果框（白色框）。即使结果已经绑定到 YOLO 框，也保留
        独立的扫码框，避免只显示 YOLO 框导致用户误以为扫码框不准。
        orig_w/h/pan 同 _draw_detections（可见区域坐标系）
        """
        display_w, display_h = self._display_frame_shape()
        # 计算坐标缩放比例
        scale_x = target_rect.width() / max(1, display_w)
        scale_y = target_rect.height() / max(1, display_h)
        offset_x = target_rect.left()
        offset_y = target_rect.top()

        # 遍历所有二维码结果
        for qr in self._qr_results:
            content = qr.get("content", "")

            bbox = qr.get("bbox", [])
            if len(bbox) != 4:
                continue
            # 使用解码器返回的实际结果边界，不再人为外扩。
            x1, y1, x2, y2 = self._map_bbox_to_display(
                bbox, orig_w, orig_h)

            # 将原始坐标映射到显示坐标
            rx1 = offset_x + (x1 - pan_x) * scale_x
            ry1 = offset_y + (y1 - pan_y) * scale_y
            rx2 = offset_x + (x2 - pan_x) * scale_x
            ry2 = offset_y + (y2 - pan_y) * scale_y

            # 画笔逐码重设（白色）——历史 bug：画笔只在循环外设一次，标签
            # 黑字笔泄漏给下一个码的框，第 2 个起全画成纯黑框（18:03 实机
            # 截图实锤：首码白框隐形，其余全黑，空纸上也画黑框）
            self._qr_pen.setColor(QColor(255, 255, 255))
            painter.setPen(self._qr_pen)

            # 优先画解码器保存的真实四角；只有旧结果没有 quad 时退回矩形。
            quad = qr.get("quad")
            if isinstance(quad, list) and len(quad) == 4:
                quad = self._map_points_to_display(quad, orig_w, orig_h)
                points = [
                    QPointF(
                        offset_x + (float(px) - pan_x) * scale_x,
                        offset_y + (float(py) - pan_y) * scale_y,
                    )
                    for px, py in quad
                ]
                painter.drawPolygon(QPolygonF(points))
            else:
                painter.drawRect(QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1))

            # 绘制二维码标签（类型 + 内容）：框下方，白底黑字
            qr_type = qr.get("type", "QR")  # 二维码类型（默认QR）
            label_text = f"[{qr_type}] {content}"
            painter.setFont(self._qr_font)
            fm = painter.fontMetrics()
            text_w = fm.horizontalAdvance(label_text) + 8
            text_h = fm.height() + 4

            # 标签位置：默认在框下方
            label_rect = QRectF(rx1, ry2 + 2, text_w, text_h)
            # 如果超出画面下边界，则移到框上方
            if label_rect.bottom() > target_rect.bottom():
                label_rect.moveBottom(ry2 - 2)

            # 绘制半透明白色背景和黑色文字
            painter.fillRect(label_rect, QBrush(QColor(255, 255, 255, 200)))
            painter.setPen(QColor(0, 0, 0))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label_text)

    def _draw_fps(self, painter: QPainter):
        """在画面右上角绘制FPS + 累计拍摄帧数（绿色文字+半透明黑色背景）"""
        painter.setFont(self._fps_font)
        painter.setPen(QColor(0, 255, 0))  # 绿色文字
        fps_text = f"FPS: {self._current_fps:.1f}"  # 保留一位小数
        count_text = self._frame_text()
        fm = painter.fontMetrics()
        text_w = max(fm.horizontalAdvance(fps_text), fm.horizontalAdvance(count_text)) + 10
        text_h = fm.height() * 2 + 9  # 两行文字
        # 定位在右上角，距边缘10像素
        rect = QRectF(self.width() - text_w - 10, 10, text_w, text_h)
        # 绘制半透明黑色背景（alpha=180）
        painter.fillRect(rect, QBrush(QColor(0, 0, 0, 180)))
        # FPS 行
        painter.drawText(QRectF(rect.left(), rect.top() + 3, text_w, fm.height()),
                         Qt.AlignmentFlag.AlignCenter, fps_text)
        # 拍摄帧数行
        painter.drawText(QRectF(rect.left(), rect.top() + fm.height() + 6, text_w, fm.height()),
                         Qt.AlignmentFlag.AlignCenter, count_text)

    # ============ 画面缩放/平移（数字变焦） ============

    def wheelEvent(self, event):
        """滚轮缩放 1.0~4.0x，以鼠标位置为锚（新的整幅平移模型下重算 pan）。

        标定模式下不吃滚轮——面板自己滚，预览不缩放（防止面板滚动连带放大）。
        """
        if self._calib_mode:
            event.ignore()
            return
        if self._frame is None:
            return
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 1 / 1.15
        new_zoom = min(4.0, max(1.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        # 鼠标下的帧坐标（用当前显示矩形反算）
        pos = QPointF(event.position())
        h, w = self._frame.shape[:2]
        rect = self._compute_display_rect()
        self._last_target_rect = QRectF(rect)
        scale_old = rect.width() / w
        if scale_old <= 0:
            return
        fx = (pos.x() - rect.left()) / scale_old
        fy = (pos.y() - rect.top()) / scale_old
        # 新 zoom：让 fx,fy 仍落在鼠标位置 → 反推新的拖拽偏移
        W, H = float(max(1, self.width())), float(max(1, self.height()))
        fit = min(W / w, H / h)
        scale_new = fit * new_zoom
        dw, dh = w * scale_new, h * scale_new
        x_new = pos.x() - fx * scale_new
        y_new = pos.y() - fy * scale_new
        self._zoom = new_zoom
        self._pan = QPointF(x_new - (W - dw) / 2, y_new - (H - dh) / 2)
        self.update()

    def mousePressEvent(self, event):
        """左键按下：样本框选 > 画框 > 标定点选 > 平移拖拽。"""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._sample_rect_mode and self._frame is not None:
                self._sample_rect_drag_start = event.position()
                self._sample_rect_rubber = QRectF(
                    event.position().x(), event.position().y(), 0, 0)
                self.update()
                return
            # 画框模式优先：开始橡皮筋（不平移、不点选）
            if self._region_draw_mode and self._frame is not None:
                self._region_drag_start = event.position()
                self._region_rubber = QRectF(
                    event.position().x(), event.position().y(), 0, 0)
                self.update()
                return
            if self._calib_mode:
                # 标定模式：点选优先，不启动拖拽（滚轮缩放仍可用）
                idx = self.hit_test_detections(event.position())
                if idx >= 0:
                    self._calib_selected = idx
                    self.update()
                    self.det_clicked.emit(idx)
                else:
                    # 点空白：清除选中
                    if self._calib_selected != -1:
                        self._calib_selected = -1
                        self.update()
                return
            if self._frame is not None:
                self._dragging = True
                self._drag_start = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """样本框选 / 画框橡皮筋 / 拖拽平移。"""
        if self._sample_rect_mode and self._sample_rect_rubber is not None:
            self._sample_rect_rubber.setTopLeft(self._sample_rect_drag_start)
            self._sample_rect_rubber.setBottomRight(event.position())
            self.update()
            return
        if self._region_draw_mode and self._region_rubber is not None:
            self._region_rubber.setBottomRight(event.position())
            self.update()
            return
        if self._dragging and self._frame is not None:
            d = event.position() - self._drag_start
            self._pan = QPointF(self._pan.x() + d.x(), self._pan.y() + d.y())
            self._drag_start = event.position()
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """左键释放：提交样本矩形或检测区域；否则结束拖拽。"""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._sample_rect_mode and self._sample_rect_rubber is not None:
                rubber = self._sample_rect_rubber.normalized()
                self._sample_rect_rubber = None
                if rubber.width() < 4 or rubber.height() < 4:
                    self.sample_rect_failed.emit("样本框太小，请框选更大区域")
                    self.set_sample_rect_mode(False)
                    return
                start = self.widget_to_frame(rubber.topLeft())
                end = self.widget_to_frame(rubber.bottomRight())
                if start is None or end is None:
                    self.sample_rect_failed.emit("样本框必须完全画在画面内")
                    self.set_sample_rect_mode(False)
                    return
                patch = self.crop_frame_rect(
                    start[0], start[1], end[0], end[1])
                if patch is None:
                    self.sample_rect_failed.emit("样本截图失败")
                    self.set_sample_rect_mode(False)
                    return
                self._sample_rect_marker = [
                    float(start[0]), float(start[1]),
                    float(end[0]), float(end[1]),
                ]
                self.sample_rect_drawn.emit(patch, list(self._sample_rect_marker))
                self.set_sample_rect_mode(False)
                return
            if self._region_draw_mode and self._region_rubber is not None:
                rubber = self._region_rubber.normalized()
                self._region_rubber = None
                # 太小的框当误点，不提交
                if rubber.width() >= 8 and rubber.height() >= 8 and \
                        self._frame is not None:
                    # widget 坐标 → 原始帧归一化坐标（旋转显示也回到原坐标）
                    start = self.widget_to_frame(rubber.topLeft())
                    end = self.widget_to_frame(rubber.bottomRight())
                    if start is None or end is None:
                        self.update()
                        return
                    source_w, source_h = self._original_frame_shape()
                    if source_w <= 0 or source_h <= 0:
                        self.update()
                        return
                    x1n = min(max(start[0] / source_w, 0.0), 1.0)
                    y1n = min(max(start[1] / source_h, 0.0), 1.0)
                    x2n = min(max(end[0] / source_w, 0.0), 1.0)
                    y2n = min(max(end[1] / source_h, 0.0), 1.0)
                    if x2n - x1n > 0.01 and y2n - y1n > 0.01:
                        self.region_drawn.emit(
                            [x1n, y1n, x2n, y2n])
                self.update()
                return
            self._dragging = False
            if not self._region_draw_mode:
                self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def _frame_text(self) -> str:
        """FPS 下方第二行：解码累计次数 + 频率（验证解码在跑）。"""
        return f"解码: {self._decode_count} ({self._decode_rate:.1f}次/s)"

    def _color_for_class(self, cls_id: int) -> QColor:
        """
        根据类别ID生成固定的HSV颜色
        使用黄金分割角度（137.5度）确保相邻类别颜色差异明显
        """
        hue = (cls_id * 137) % 360  # 色相角度，模360确保在0-359范围内
        return QColor.fromHsv(hue, 220, 255)  # 饱和度220，亮度255
