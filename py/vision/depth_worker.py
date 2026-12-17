"""
深度相机工作线程 (DepthWorker)
==============================

文件职责：
    本文件实现了一个基于 QThread 的深度相机工作线程，用于在后台处理 ROS2 深度相机数据。
    主要功能：
    1. 订阅 HP60C 深度相机的 RGB 彩色图像和深度图像话题
    2. 使用 YOLO 目标检测模型对 RGB 图像进行推理
    3. 对检测到的目标读取中心点的深度值（毫米）
    4. 支持二维码解码功能
    5. 通过 Qt 信号将处理结果（帧、检测结果、深度值等）发送给主线程

技术栈：
    - QThread: PyQt6 的线程类，用于在后台运行耗时的 ROS2 处理循环
    - ROS2 (rclpy): 机器人操作系统，用于订阅深度相机的话题
    - OpenCV (cv_bridge): 用于将 ROS2 图像消息转换为 OpenCV 格式
    - NumPy: 用于深度图像数据的处理

工作流程：
    1. 启动线程 -> 初始化 ROS2 节点 -> 订阅 RGB 和深度话题
    2. 主循环：spin_once 触发回调 -> 获取最新帧 -> YOLO 推理 -> 读取深度值
    3. 通过 Qt 信号将 RGB 帧、深度帧、检测结果（含深度值）发送给 GUI

注意：
    - 深度图像是 uint16 格式，单位是毫米（mm），最大范围约 1.5 米
    - RGB 图像是 BGR8 格式（OpenCV 默认格式）
    - 线程安全通过 QMutex 实现，多个线程可以安全访问共享数据
"""
import time
from typing import Optional

import numpy as np
import cv2
from PyQt6.QtCore import QThread, pyqtSignal, QMutex

from vision.detector import Detector
from vision.qr_decoder import QRDecoder
from vision.decode_thread import DecodeThread


class DepthWorker(QThread):
    """
    深度相机工作线程：ROS2 订阅 + YOLO + 深度值

    本类继承自 QThread，是一个独立的后台工作线程，负责：
    1. 通过 ROS2 订阅深度相机的 RGB 和深度图像
    2. 执行 YOLO 目标检测
    3. 读取检测框中心点的深度值
    4. 通过 Qt 信号将结果发送给主线程（GUI）

    主要属性：
        RGB_TOPIC: RGB 图像的 ROS2 话题名称
        DEPTH_TOPIC: 深度图像的 ROS2 话题名称
        frame_ready: 当 RGB 帧准备好时发射的信号
        depth_frame_ready: 当深度帧准备好时发射的信号
        detections_ready: 当 YOLO 检测完成时发射的信号（包含深度值）
        qr_results_ready: 当二维码解码完成时发射的信号
        fps_updated: 定期更新 FPS 的信号
        error_occurred: 发生错误时发射的信号
    """

    # Qt 信号定义：用于线程间通信
    # 注意：信号必须定义为类属性，不能在 __init__ 中定义
    frame_ready = pyqtSignal(np.ndarray)              # RGB BGR 帧：当有新的 RGB 图像帧时发射
    depth_frame_ready = pyqtSignal(np.ndarray)        # 深度帧（16UC1 mm）：当有新的深度图像帧时发射
    binary_frame_ready = pyqtSignal(np.ndarray)       # YOLO框内 Otsu 黑白结果（仅预览）
    detections_ready = pyqtSignal(list)               # YOLO 检测结果（含 depth_mm）：当检测完成后发射
    qr_results_ready = pyqtSignal(list)               # 二维码解码结果：当二维码解码完成后发射
    fps_updated = pyqtSignal(float)                   # 实时 FPS：定期发射当前帧率
    decode_stats_ready = pyqtSignal(int)              # 解码尝试累计次数：定期发射（UI 验证解码在跑）
    delivered_ready = pyqtSignal(list)              # 本场景已交付码快照（列表/预览框显示源）
    scan_task_expired = pyqtSignal(str)             # 任务级扫码 ROI 超时（task_id）
    error_occurred = pyqtSignal(str)                  # 错误信息：当发生错误时发射

    # ROS2 话题常量：定义要订阅的深度相机话题
    # HP60C 相机发布的话题格式：/ascamera_hp60c/camera_publisher/<类型>/<编号>
    RGB_TOPIC = "/ascamera_hp60c/camera_publisher/rgb0/image"  # RGB 彩色图像话题（BGR8格式）
    DEPTH_TOPIC = "/ascamera_hp60c/camera_publisher/depth0/image_raw"  # 深度图像话题（16UC1格式，单位毫米）

    def __init__(self, parent=None):
        """
        初始化深度相机工作线程

        参数：
            parent: 父对象，用于 Qt 对象树管理（通常传 None）

        注意：
            此时不会启动 ROS2 或开始处理，只是初始化属性。
            实际的 ROS2 订阅和处理循环在 start_worker() 和 run() 中启动。
        """
        super().__init__(parent)

        # YOLO 检测器：用于目标检测（延迟初始化，由外部设置）
        self._detector: Optional[Detector] = None
        # 二维码解码器：用于识别二维码（QRDecoder 类）
        self._qr_decoder = QRDecoder()

        # ROS2 相关变量
        self._node = None          # ROS2 节点对象
        self._rgb_sub = None       # RGB 图像订阅器
        self._depth_sub = None     # 深度图像订阅器
        self._bridge = None        # CvBridge 对象：用于将 ROS2 图像消息转换为 OpenCV 格式

        # 帧缓存（线程安全）
        # ROS2 回调在 spin_once 中触发，会更新这些变量
        # 主循环读取这些变量进行处理
        self._rgb_frame = None     # 最新的 RGB 帧（OpenCV BGR 格式）
        self._depth_frame = None   # 最新的深度帧（NumPy uint16，单位毫米）
        self._frame_lock = QMutex()  # 帧缓存锁：防止同时读写导致的数据竞争
        self._rgb_seq = 0          # RGB 帧序号：回调每收到新帧 +1，主循环据此判断是否有新帧
        self._last_emit_ts = 0.0   # 上次发射预览帧的时间：用于节流，避免淹没 GUI

        # YOLO 推理参数
        self._conf_threshold = 0.5    # 置信度阈值：低于此值的检测结果会被过滤
        self._iou_threshold = 0.45    # IoU 阈值：用于非极大值抑制（NMS），去除重叠框
        self._inference_enabled = False  # 是否启用 YOLO 推理（默认关闭，由外部开启）
        self._one_shot = False          # 单次推理请求：机器人标定按按钮触发
        self._qr_enabled = False      # 是否启用二维码解码（默认关闭）
        self._inference_interval = 1  # 推理间隔：每隔几帧进行一次推理（1=每帧都推理）
        self._qr_interval = 1         # 二维码解码间隔：每隔几帧解码一次
        self._frame_count = 0         # 帧计数器：记录已处理的帧数
        self._last_detections = []    # 最近一次检测结果：供 QR 解码匹配使用
        self._last_infer_frame = None  # 与 _last_detections 同一次推理的帧引用（颜色标定裁剪用）
        self._detect_region = None    # 检测区域归一化 [x1,y1,x2,y2]，None=全画面
        self._scan_default_region = None  # 默认扫码区域；None 时跟随检测区域
        self._scan_task_id = None         # 当前动态扫码任务编号
        self._scan_task_mode = "dynamic"  # 任务模式：dynamic/default
        self._scan_roi_px = None          # 动态扫码区域（原始图像像素 xyxy）
        self._scan_deadline = None        # 动态扫码任务单调时钟截止时间
        self._auto_scan_roi_px = None     # C1检测映射生成的自动扫码区域
        self._auto_scan_token = None      # 自动 ROI 代次
        self._last_frame_size = None      # 最近 RGB 帧尺寸 (width, height)

        # 解码独立线程（submit 帧给 DecodeThread；信号中继保持外部连接不变）
        self._decode_thread = DecodeThread(self._qr_decoder)
        self._decode_thread.qr_results_ready.connect(self.qr_results_ready)
        self._decode_thread.decode_stats_ready.connect(self.decode_stats_ready)
        self._decode_thread.delivered_ready.connect(self.delivered_ready)

        # 运行控制
        self._running = False     # 线程运行标志：False=停止，True=运行中
        self._mutex = QMutex()    # 互斥锁：保护配置参数的线程安全访问

        # FPS 计算
        self._frame_times = []        # 帧时间戳列表：用于计算过去 1 秒内的帧数
        self._last_fps_emit = 0       # 上次发射 FPS 信号的时间：防止频繁发射

    # ============ 配置方法 ============
    # 这些方法用于在运行前或运行中修改参数
    # 注意：多线程环境下修改共享变量需要加锁（QMutex）

    def set_detector(self, detector: Detector):
        """
        设置 YOLO 检测器实例

        参数：
            detector: Detector 对象，已加载 YOLO 模型

        用途：
            在启动线程前调用，将外部加载好的 YOLO 检测器设置到本线程中。
        """
        self._detector = detector

    def set_params(self, conf: float = None, iou: float = None):
        """
        设置 YOLO 推理参数

        参数：
            conf: 置信度阈值（0-1），低于此值的检测结果会被过滤
            iou: IoU 阈值（0-1），用于非极大值抑制，去除重叠的检测框

        用途：
            调整 YOLO 检测的灵敏度。conf 越高，检测越严格；iou 越高，去重越严格。
        """
        if conf is not None:
            self._conf_threshold = conf
        if iou is not None:
            self._iou_threshold = iou

    def set_inference_interval(self, interval: int):
        """
        设置 YOLO 推理间隔

        参数：
            interval: 推理间隔（帧数），例如 3 表示每 3 帧推理一次

        用途：
            降低推理频率以节省 CPU/GPU 资源。interval=1 表示每帧都推理。
        """
        self._mutex.lock()
        self._inference_interval = max(1, interval)  # 至少为 1
        self._mutex.unlock()

    def set_detect_region(self, region):
        """检测区域（归一化 [x1,y1,x2,y2]，None=全画面）。"""
        self._mutex.lock()
        self._detect_region = list(region) if region else None
        self._mutex.unlock()

    def set_default_scan_region(self, region):
        """设置本相机默认扫码区域；None 表示跟随检测区域。"""
        self._mutex.lock()
        self._scan_default_region = list(region) if region else None
        self._mutex.unlock()

    def set_scan_task(self, task_id: str, roi_xyxy=None, deadline=None,
                      roi_mode: str = "dynamic"):
        """绑定任务级扫码 ROI；None 表示使用本相机默认扫码区域。"""
        self._mutex.lock()
        self._scan_task_id = str(task_id) if task_id else None
        self._scan_task_mode = roi_mode if roi_mode in ("dynamic", "default") else "dynamic"
        self._scan_roi_px = list(roi_xyxy) if roi_xyxy else None
        self._scan_deadline = deadline
        self._mutex.unlock()

    def clear_scan_task(self, task_id=None):
        """任务结束后清理动态 ROI；task_id 匹配时才清理，避免串任务。"""
        self._mutex.lock()
        if task_id is None or self._scan_task_id == str(task_id):
            self._scan_task_id = None
            self._scan_task_mode = "dynamic"
            self._scan_roi_px = None
            self._scan_deadline = None
        self._mutex.unlock()

    def set_auto_scan_roi(self, roi_xyxy, token=None):
        """设置 C1 检测映射生成的扫码区域，不覆盖手动默认区域。"""
        self._mutex.lock()
        self._auto_scan_roi_px = list(roi_xyxy) if roi_xyxy else None
        self._auto_scan_token = token
        self._mutex.unlock()

    def clear_auto_scan_roi(self, token=None):
        """清除自动映射 ROI；token 匹配时才清除。"""
        self._mutex.lock()
        if token is None or self._auto_scan_token == token:
            self._auto_scan_roi_px = None
            self._auto_scan_token = None
        self._mutex.unlock()

    def frame_size(self):
        """返回最近 RGB 帧尺寸 (width, height)，尚无帧时返回 None。"""
        self._mutex.lock()
        size = self._last_frame_size
        self._mutex.unlock()
        return size

    def set_qr_enabled(self, enabled: bool):
        """
        启用/禁用二维码解码功能

        参数：
            enabled: True=启用，False=禁用

        用途：
            控制是否在检测结果上进行二维码解码（需要先启用推理）。
        """
        self._mutex.lock()
        self._qr_enabled = enabled
        self._mutex.unlock()
        self._decode_thread.set_enabled(enabled)

    def set_qr_interval(self, interval: int):
        """
        设置二维码解码间隔

        参数：
            interval: 解码间隔（帧数），例如 5 表示每 5 帧解码一次

        用途：
            降低二维码解码频率，因为解码比推理更耗时。
        """
        self._mutex.lock()
        self._qr_interval = max(1, interval)  # 至少为 1

    def set_qr_slice(self, slice_ms: int, fp_thresh: float = None):
        """
        设置 v1.2 渐进式搜索的时间片（v1.2 已并入 QRDecoder）

        参数：
            slice_ms: 时间片毫秒数。0=关闭（v1.1 原行为）；600=启用时间片+
                      搜索游标+帧指纹门（单次最坏 ~1s，跨帧续搜）
            fp_thresh: 指纹门阈值（仅 slice_ms>0 生效），None=保持当前值
        """
        self._qr_decoder.set_slice(slice_ms, fp_thresh)
        self._mutex.unlock()

    def enable_inference(self):
        """
        启用 YOLO 推理

        用途：
            开启目标检测功能，线程会开始执行 YOLO 推理。
        """
        self._mutex.lock()
        self._inference_enabled = True
        self._one_shot = False
        self._mutex.unlock()

    def disable_inference(self):
        """
        禁用 YOLO 推理

        用途：
            关闭目标检测功能，线程只输出 RGB/深度帧，不进行推理。
        """
        self._mutex.lock()
        self._inference_enabled = False
        self._mutex.unlock()

    def trigger_once(self):
        """只对下一帧执行一次 YOLO 推理，不开启连续检测。"""
        self._mutex.lock()
        self._one_shot = True
        self._mutex.unlock()

    def last_infer_data(self):
        """
        最近一次推理的 (frame, detections)——两者来自同一次推理调用。

        用途：颜色标定存样本时保证裁剪帧与检测框同源，避免错位。
        未做过推理时返回 (None, [])。
        """
        return self._last_infer_frame, list(self._last_detections or [])

    # ============ ROS2 回调函数 ============
    # ROS2 使用发布-订阅模型：
    # - 相机节点发布图像消息到话题（Topic）
    # - 本线程订阅话题，收到消息时调用回调函数
    # - 回调函数在 spin_once() 中被触发，不是实时触发

    def _rgb_callback(self, msg):
        """
        RGB 图像回调函数

        参数：
            msg: sensor_msgs/Image 消息，包含 ROS2 格式的 RGB 图像数据

        工作流程：
            1. 使用 CvBridge 将 ROS2 图像消息转换为 OpenCV 格式
            2. 转换为 BGR8 格式（OpenCV 默认颜色顺序）
            3. 将帧存入缓存（线程安全）

        注意：
            - 此函数在 spin_once() 中被调用，不是实时触发
            - 异常会被静默忽略（可能导致帧丢失，但不会崩溃）
        """
        try:
            # imgmsg_to_cv2: 将 ROS2 Image 消息转换为 OpenCV 图像
            # "bgr8" 表示目标格式：8位 BGR 颜色（OpenCV 默认）
            frame = self._bridge.imgmsg_to_cv2(msg, "bgr8")
            self._frame_lock.lock()
            self._rgb_frame = frame  # 更新 RGB 帧缓存
            self._rgb_seq += 1       # 帧序号 +1：主循环据此判断是否收到新帧
            self._frame_lock.unlock()
        except Exception:
            pass  # 转换失败时静默处理，可能帧格式不匹配

    def _depth_callback(self, msg):
        """
        深度图像回调函数

        参数：
            msg: sensor_msgs/Image 消息，包含 ROS2 格式的深度图像数据

        工作流程：
            1. 使用 CvBridge 将 ROS2 图像消息转换为 NumPy 数组
            2. 使用 "passthrough" 保持原始数据格式（uint16，单位毫米）
            3. 将深度帧存入缓存（线程安全）

        深度值说明：
            - 数据类型：uint16（无符号16位整数）
            - 单位：毫米（mm）
            - 有效范围：约 0-1500mm（0-1.5米）
            - 0 表示无效/超出范围
            - 像素值 = 实际距离（毫米），例如 500 表示 0.5 米

        注意：
            - "passthrough" 保持原始格式，不做任何转换
            - 深度图像通常是灰度图，但值代表距离而不是亮度
        """
        try:
            # imgmsg_to_cv2: 将 ROS2 Image 消息转换为 OpenCV 图像
            # "passthrough" 表示保持原始数据格式，不做颜色转换
            depth = self._bridge.imgmsg_to_cv2(msg, "passthrough")
            self._frame_lock.lock()
            self._depth_frame = depth  # 更新深度帧缓存
            self._frame_lock.unlock()
        except Exception:
            pass  # 转换失败时静默处理

    # ============ 框内精测（贴合斜放物体的旋转矩形） ============

    @staticmethod
    def _refine_box(roi: "np.ndarray"):
        """
        在 YOLO bbox 内用 HSV 标定前景精测物体；未配置时回退 Otsu。

        返回：
            (boxPoints 或 None, 旋转矩形面积或 None, 主轴角或 None, 黑白前景图)。
            黑白前景图始终返回，供 GUI 二值化结果预览；精测失败不影响预览。
        """
        from vision.binary_calibration import get_binary_calibration_store

        box_area = roi.shape[0] * roi.shape[1]
        store = get_binary_calibration_store()
        fg, _source = store.build_mask(roi)
        if fg is None:
            return None, None, None, np.zeros(roi.shape[:2], dtype=np.uint8)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, None, fg
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area <= 64:
            return None, None, None, fg

        # 主轮廓之外还有方块边缘的零散白点：把与主轮廓足够接近的碎片
        # 一并交给 minAreaRect，避免旋转框只框住中间连续区域。
        main_rect = cv2.minAreaRect(c)
        if main_rect[1][0] <= 1 or main_rect[1][1] <= 1:
            return None, None, None, fg
        main_points = c.reshape(-1, 2).astype(np.float32)
        gap_limit = float(store.get_connect_gap_px())
        merged_points = [main_points]
        if gap_limit > 0:
            for other in contours:
                if other is c:
                    continue
                other_points = other.reshape(-1, 2).astype(np.float32)
                if other_points.size == 0:
                    continue
                step = max(1, len(other_points) // 64)
                sampled = other_points[::step]
                distances = [
                    abs(float(cv2.pointPolygonTest(
                        c, (float(x), float(y)), True)))
                    for x, y in sampled
                ]
                if distances and min(distances) <= gap_limit:
                    merged_points.append(other_points)

        rect = cv2.minAreaRect(np.vstack(merged_points))
        if rect[1][0] > 1 and rect[1][1] > 1:
            pts = cv2.boxPoints(rect)
            # 主轴角归一化 0~90：cv2 角度域 [-90,0)，取长轴与 X 轴夹角
            w_r, h_r = rect[1]
            ang = abs(rect[2])
            if w_r < h_r:  # 短边做首边时，主轴=另一边，角差 90
                ang = 90.0 - ang
            ang = ang % 90.0  # 方块无方向性：0~90 足够
            return pts, rect[1][0] * rect[1][1], ang, fg
        return None, None, None, fg

    # ============ 深度值读取 ============

    @staticmethod
    def read_depth_center(depth_frame: np.ndarray, bbox: list,
                          rgb_shape=None) -> int:
        """
        读取检测框中心点的深度值（毫米）

        原理：
            YOLO 检测返回的边界框 (bbox) 定义了目标在 RGB 图像中的位置。
            深度图和 RGB 图分辨率可能不同（如 RGB 1920x1080、深度 640x480），
            需要把 RGB 坐标按比例缩放到深度图坐标后再取值。

        参数：
            depth_frame: 深度图像（NumPy 数组，uint16 格式，单位毫米）
            bbox: 边界框坐标 [x1, y1, x2, y2]（RGB 图坐标系）
            rgb_shape: RGB 图的 shape (H, W, C) 或 (H, W)；
                       为 None 时认为与深度图同分辨率（旧行为）

        返回值：
            int: 深度值（毫米），有效范围约 0-1500mm
            int: -1 表示无效（深度帧为空、边界框无效、坐标越界、深度值为0）
        """
        # 检查输入有效性
        if depth_frame is None or len(bbox) != 4:
            return -1  # 深度帧为空或边界框格式错误

        # 解析边界框坐标并转换为整数（像素坐标必须是整数）
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # 计算边界框中心点坐标（RGB 图坐标系）
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # 获取深度图像尺寸（高度 h，宽度 w）
        h, w = depth_frame.shape[:2]

        # RGB 与深度分辨率不同时，按比例缩放坐标
        # 例：RGB 1920x1080、深度 640x480 → cx *= 640/1920, cy *= 480/1080
        if rgb_shape is not None:
            rh, rw = int(rgb_shape[0]), int(rgb_shape[1])
            if rw > 0 and rh > 0 and (rw != w or rh != h):
                cx = int(cx * w / rw)
                cy = int(cy * h / rh)

        # 边界检查：确保中心点在深度图像范围内
        if not (0 <= cy < h and 0 <= cx < w):
            return -1  # 坐标越界，无法读取深度值

        # 读取中心点的深度值
        raw = depth_frame[cy, cx]  # NumPy 索引：[行, 列] = [y, x]

        # 根据深度图像数据类型处理
        if depth_frame.dtype == np.uint16:
            # uint16 格式：值已经是毫米，直接返回
            # 0 表示无效/超出量程
            return int(raw) if raw > 0 else -1
        else:
            # float 格式：值单位是米，需要转换为毫米
            # 例如：0.5（米）-> 500（毫米）
            mm = int(raw * 1000)
            return mm if mm > 0 else -1

    # ============ 线程控制方法 ============

    def start_worker(self):
        """
        启动深度相机工作线程

        用途：
            外部调用此方法启动后台处理线程。
            线程启动后会执行 run() 方法中的主循环。

        注意：
            - 只有在 _running 为 False 时才能启动
            - 启动后 _running 会被设为 True
            - 帧计数器会被重置为 0
        """
        if not self._running:
            self._running = True
            self._frame_count = 0
            self.start()  # 调用 QThread.start()，启动线程并执行 run()

    def stop(self):
        """
        停止深度相机工作线程并释放资源

        用途：
            停止后台处理线程，释放 ROS2 节点等资源。
            通常在页面关闭或切换时调用。

        工作流程：
            1. 先停解码线程（它还持着 decoder 在烧时间片）
            2. 设置 _running = False，通知主循环退出
            3. 等待线程结束（最多等待 3 秒）
            4. 销毁 ROS2 节点，释放资源

        注意：
            - 使用 wait(3000) 等待线程结束，避免资源泄漏
            - 如果线程在 3 秒内未结束，会强制继续执行（可能有问题）
        """
        self._decode_thread.stop()  # 解码线程先行退出（幂等）
        self._mutex.lock()
        self._running = False  # 通知主循环退出
        self._mutex.unlock()

        # 等待线程结束（最多 3 秒）
        # wait() 是 QThread 的方法，会阻塞当前线程直到目标线程结束
        self.wait(3000)

        # 销毁 ROS2 节点，释放 ROS2 资源
        if self._node:
            self._node.destroy_node()  # 销毁节点，取消所有订阅
            self._node = None

    # ============ 主循环 ============

    def run(self):
        """
        线程主循环：初始化 ROS2 → 订阅话题 → 处理帧

        这是 QThread 的核心方法，线程启动后自动执行。
        主循环会持续运行，直到 _running 被设为 False。

        工作流程：
            1. 导入 ROS2 依赖（延迟导入，避免未安装时崩溃）
            2. 初始化 ROS2 节点
            3. 创建 CvBridge（用于图像格式转换）
            4. 订阅 RGB 和深度话题
            5. 主循环：
               - 检查运行标志
               - spin_once 触发回调，更新帧缓存
               - 获取最新帧
               - 执行 YOLO 推理（如果启用）
               - 读取深度值
               - 计算 FPS
               - 发射信号到主线程
            6. 退出时销毁 ROS2 节点
        """
        # 延迟导入 ROS2 依赖（避免未安装时导入失败）
        try:
            import rclpy
            from rclpy.node import Node
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
            from sensor_msgs.msg import Image
            from cv_bridge import CvBridge
        except ImportError as e:
            # ROS2 依赖缺失时，发射错误信号并退出
            self.error_occurred.emit(f"ROS2 依赖缺失: {e}")
            return

        # 初始化 ROS2
        # rclpy.init() 只能调用一次，如果已初始化会抛出异常
        try:
            if not rclpy.ok():  # 检查 ROS2 是否已初始化
                rclpy.init()    # 初始化 ROS2 客户端
        except Exception:
            pass  # 可能已初始化，忽略异常

        # 创建 ROS2 节点
        # 节点是 ROS2 的基本通信单元，每个节点可以发布/订阅话题
        self._node = Node("depth_worker_node")  # 节点名称：depth_worker_node
        self._decode_thread.start()   # 解码独立线程随 worker 一起启动（重复 start 无害）

        # 创建 CvBridge 对象
        # CvBridge 用于在 ROS2 Image 消息和 OpenCV 图像之间转换
        self._bridge = CvBridge()

        # 创建 QoS（Quality of Service）配置
        # 必须 RELIABLE：HP60C 发布者是 RELIABLE，订成 BEST_EFFORT
        # 实测 6s 只收到 1 帧（0.17fps），RELIABLE 则稳定 13.5fps
        qos = QoSProfile(
            depth=10,  # 队列深度：与 cs.py 实测一致
            reliability=ReliabilityPolicy.RELIABLE,  # 与发布者匹配，否则几乎收不到帧
            durability=DurabilityPolicy.VOLATILE,  # 易失性：新订阅者不会收到历史消息
        )

        # 订阅 RGB 图像话题
        # 当相机发布 RGB 图像时，会调用 _rgb_callback 函数
        self._rgb_sub = self._node.create_subscription(
            Image,              # 消息类型：sensor_msgs/Image
            self.RGB_TOPIC,     # 话题名称：/ascamera_hp60c/camera_publisher/rgb0/image
            self._rgb_callback, # 回调函数：收到消息时调用
            qos                 # QoS 配置
        )

        # 订阅深度图像话题
        # 当相机发布深度图像时，会调用 _depth_callback 函数
        self._depth_sub = self._node.create_subscription(
            Image,              # 消息类型：sensor_msgs/Image
            self.DEPTH_TOPIC,   # 话题名称：/ascamera_hp60c/camera_publisher/depth0/image_raw
            self._depth_callback, # 回调函数：收到消息时调用
            qos                 # QoS 配置
        )

        print("[DepthWorker] ROS2 节点已启动，等待图像...")
        self._node.get_logger().info("DepthWorker 订阅已建立")

        # 终端不再每秒刷帧日志（用户要求：只显示关键事件如启停/MQTT/操作）
        last_rgb_seq = -1  # 上次处理的 RGB 帧序号：用于跳过重复帧

        # 主循环：持续处理帧，直到 _running 被设为 False
        while True:
            # 读取配置参数（线程安全）
            # 使用互斥锁保护，防止在读取时被其他线程修改
            self._mutex.lock()
            running = self._running
            inference_enabled = self._inference_enabled
            one_shot = self._one_shot
            qr_enabled = self._qr_enabled
            inf_interval = self._inference_interval
            qr_interval = self._qr_interval
            region = self._detect_region
            default_scan_region = self._scan_default_region
            scan_task_id = self._scan_task_id
            scan_task_mode = self._scan_task_mode
            scan_roi_px = self._scan_roi_px
            scan_deadline = self._scan_deadline
            auto_scan_roi_px = self._auto_scan_roi_px
            self._mutex.unlock()
            # 检查运行标志，如果为 False 则退出循环
            if not running:
                break

            # spin_once：触发一次 ROS2 回调
            # 这会检查所有订阅的话题，如果有新消息就调用对应的回调函数
            # timeout_sec=0.001 表示最多等待 1 毫秒（避免阻塞）
            rclpy.spin_once(self._node, timeout_sec=0.001)

            # 获取最新的 RGB 和深度帧（线程安全）
            # 只取引用不 copy：回调是整体替换 self._rgb_frame（新对象），
            # 旧帧对象不会被原地修改，持有引用是安全的
            self._frame_lock.lock()
            rgb = self._rgb_frame
            depth = self._depth_frame
            rgb_seq = self._rgb_seq
            self._frame_lock.unlock()

            # 如果还没有收到帧，等待一段时间再重试
            if rgb is None or depth is None:
                time.sleep(0.01)  # 等待 10 毫秒
                continue  # 跳过本次循环，继续下一次

            # 关键优化：没有新帧就跳过（否则会把同一帧反复 emit，淹没 GUI 事件队列）
            if rgb_seq == last_rgb_seq:
                time.sleep(0.005)  # 等 5ms 再查，避免空转
                continue
            last_rgb_seq = rgb_seq

            # 帧计数器加 1
            self._frame_count += 1
            self._mutex.lock()
            self._last_frame_size = (rgb.shape[1], rgb.shape[0])
            self._mutex.unlock()

            # 发射 RGB 和深度帧到主线程（节流：最多 ~20 FPS，避免 GUI 事件队列堆积）
            now_ts = time.perf_counter()
            if now_ts - self._last_emit_ts >= 0.05:  # 50ms = 20fps 上限
                self.frame_ready.emit(rgb)
                self.depth_frame_ready.emit(depth)
                self._last_emit_ts = now_ts

            # YOLO 推理逻辑
            # should_infer: 是否应该在这一帧进行推理
            # 条件：推理已启用 且 帧计数是推理间隔的倍数
            should_infer = (
                one_shot
                or (inference_enabled and self._frame_count % inf_interval == 0)
            )
            if one_shot:
                self._mutex.lock()
                self._one_shot = False
                self._mutex.unlock()
            detections = []

            # 检测区域（归一化 → 像素框）：整帧推理后只保留中心点在区域内的框。
            # 不能裁剪后推理——板上实测 BPU 模型对裁剪视图 0 输出（详见 worker.py 注释）。
            region_px = None
            if region:
                fh, fw = rgb.shape[:2]
                rx1 = max(0, min(fw - 2, int(region[0] * fw)))
                ry1 = max(0, min(fh - 2, int(region[1] * fh)))
                rx2 = max(rx1 + 1, min(fw, int(region[2] * fw)))
                ry2 = max(ry1 + 1, min(fh, int(region[3] * fh)))
                region_px = (rx1, ry1, rx2, ry2)

            scan_bounds = None
            if scan_task_id and scan_deadline and time.monotonic() >= scan_deadline:
                self.clear_scan_task(scan_task_id)
                self.scan_task_expired.emit(str(scan_task_id))
                scan_task_id = None
                scan_roi_px = None
            if scan_task_id and scan_task_mode == "dynamic" and scan_roi_px:
                fh, fw = rgb.shape[:2]
                sx1, sy1, sx2, sy2 = [int(v) for v in scan_roi_px]
                sx1 = max(0, min(sx1, fw - 1))
                sy1 = max(0, min(sy1, fh - 1))
                sx2 = max(sx1 + 1, min(sx2, fw))
                sy2 = max(sy1 + 1, min(sy2, fh))
                scan_bounds = (sx1, sy1, sx2, sy2)
            elif auto_scan_roi_px:
                fh, fw = rgb.shape[:2]
                sx1, sy1, sx2, sy2 = [int(v) for v in auto_scan_roi_px]
                sx1 = max(0, min(sx1, fw - 1))
                sy1 = max(0, min(sy1, fh - 1))
                sx2 = max(sx1 + 1, min(sx2, fw))
                sy2 = max(sy1 + 1, min(sy2, fh))
                scan_bounds = (sx1, sy1, sx2, sy2)
            if scan_bounds is None and default_scan_region:
                fh, fw = rgb.shape[:2]
                sx1 = max(0, min(fw - 2, int(default_scan_region[0] * fw)))
                sy1 = max(0, min(fh - 2, int(default_scan_region[1] * fh)))
                sx2 = max(sx1 + 1, min(fw, int(default_scan_region[2] * fw)))
                sy2 = max(sy1 + 1, min(fh, int(default_scan_region[3] * fh)))
                scan_bounds = (sx1, sy1, sx2, sy2)

            if should_infer and self._detector:
                # 执行 YOLO 推理（整帧；区域只做结果过滤）
                detections = self._detector.infer(
                    rgb,
                    conf_threshold=self._conf_threshold,
                    iou_threshold=self._iou_threshold,
                )
                # 区域过滤：框中心在区域内才保留（框边可越界，中心出界即丢）
                if region_px:
                    rx1, ry1, rx2, ry2 = region_px
                    detections = [
                        d for d in detections
                        if d.get("bbox") and len(d["bbox"]) == 4
                        and rx1 <= (d["bbox"][0] + d["bbox"][2]) / 2 <= rx2
                        and ry1 <= (d["bbox"][1] + d["bbox"][3]) / 2 <= ry2
                    ]

                # 为每个检测结果添加深度值
                # YOLO 只检测 RGB 图像，不包含深度信息
                # bbox 在 RGB 坐标系，read_depth_center 会按 RGB/深度分辨率比例缩放
                binary_frame = np.zeros_like(rgb)
                for det in detections:
                    bbox = det.get("bbox", [])  # 获取边界框坐标 [x1, y1, x2, y2]
                    det["depth_mm"] = self.read_depth_center(depth, bbox, rgb.shape)
                    # 深度模式专属：框内 HSV 中位数（颜色判断依据）+ 框像素面积
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    h, w = rgb.shape[:2]
                    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
                    x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
                    roi = rgb[y1:y2, x1:x2]
                    if roi.size:
                        # 帧是 bgr8 → 用 BGR2HSV（与样本 extract_hsv 同口径，
                        # 否则色相偏移导致颜色分类对不上）
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        hm, sm, vm = np.median(hsv_roi[..., 0]), np.median(hsv_roi[..., 1]), np.median(hsv_roi[..., 2])
                        det["hsv"] = f"{int(hm)},{int(sm)},{int(vm)}"
                        det["px_area"] = (x2 - x1) * (y2 - y1)
                        # 精测：框内 Otsu + 最大轮廓 + minAreaRect（贴合斜放物体）
                        # 成功时 box_rot=全帧坐标4顶点、px_area=旋转矩形面积；
                        # 分割失败（轮廓≈整框）时保持 AABB 面积、无 box_rot
                        rot, area, ang, binary_roi = self._refine_box(roi)
                        if binary_roi is not None:
                            binary_frame[y1:y2, x1:x2] = cv2.cvtColor(
                                binary_roi, cv2.COLOR_GRAY2BGR)
                        if rot is not None:
                            det["box_rot"] = (rot + [x1, y1]).astype(int).tolist()
                            det["px_area"] = int(area)
                            det["angle"] = ang  # 归一化主轴角 0~90（0=正放）
                    else:
                        det["hsv"] = "N/A"
                        det["px_area"] = 0

                # 保存最近一次检测结果（供 QR 解码匹配使用）
                self._last_detections = detections
                # 同一次推理的帧引用一并冻结：标定存样本时框+帧同源
                # （帧对象由回调整体替换、不会原地改，持引用安全）
                self._last_infer_frame = rgb

                # 发射检测结果到主线程
                self.detections_ready.emit(detections)
                self.binary_frame_ready.emit(binary_frame)

            # 二维码解码（与推理完全分开——检测关着照样解码）：有检测框时优先 ROI，失败再整帧
            # 解码在独立线程跑（DecodeThread）：预览满帧率，不再被 600ms 时间片拖累
            if qr_enabled and self._frame_count % qr_interval == 0:
                rois = []
                for det in detections:
                    bbox = det.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    if scan_bounds and not (
                        scan_bounds[0] <= cx <= scan_bounds[2]
                        and scan_bounds[1] <= cy <= scan_bounds[3]
                    ):
                        continue
                    rois.append(list(bbox))
                if scan_bounds and not rois:
                    rois = [list(scan_bounds)]
                self._decode_thread.submit(
                    rgb.copy(), rois, scan_bounds, scan_task_id)

            # 计算 FPS（每秒帧数）
            # 使用最近 1 秒内的时间戳数量来估算 FPS
            self._frame_times.append(time.perf_counter())  # 记录当前时间戳
            cutoff = self._frame_times[-1] - 1.0  # 1 秒前的时间点
            # 过滤掉超过 1 秒的时间戳
            self._frame_times = [t for t in self._frame_times if t > cutoff]
            fps = len(self._frame_times)  # 剩余时间戳数量就是 FPS

            # 定期发射 FPS 信号（每 0.5 秒一次）
            now = time.time()
            if now - self._last_fps_emit > 0.5:
                self.fps_updated.emit(fps)  # 发射 FPS 到主线程
                self._last_fps_emit = now

            # 终端不再每秒刷帧日志（用户要求：只显示关键事件）

        # 循环退出后的清理工作
        self._decode_thread.stop()   # 解码线程一起收工（幂等）
        if self._node:
            self._node.destroy_node()  # 销毁 ROS2 节点
            self._node = None
        print("[DepthWorker] 已停止")
