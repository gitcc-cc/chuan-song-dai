"""
产线管理器 (ProductionManager)
============================
本文件是产线控制系统的核心管理器，负责：
1. 模型单例管理：一个 YOLO 模型实例，四个槽位共享使用
2. Worker 生命周期：管理四个检测 Worker（普通摄像头或深度相机）的启动、停止、参数更新
3. 槽位管理：支持普通摄像头模式（OpenCVCamera）和深度相机模式（HP60C ROS2）
4. MQTT 指令解析：接收并执行来自 ht/cmd/2 的控制指令
5. 检测结果发送：将检测结果通过 MQTT 发送到 ht/status/2

核心设计思想：
- 模型单例：避免重复加载模型，节省内存和 GPU 资源
- 槽位独立：每个槽位可以独立启停，互不影响
- 异步操作：摄像头打开等耗时操作在后台线程执行，不阻塞 UI
- 深度模式：1号槽位支持深度相机，通过 ROS2 获取深度信息

使用方式：
- 先调用 load_model() 加载模型
- 调用 start_slot() 或 start_slot_depth() 启动槽位
- 通过 MQTT 指令或 UI 按钮控制检测开关
- 调用 send_detection_result() 发送检测结果
- 结束时调用 cleanup() 释放所有资源
"""
import os
import subprocess
import time
import json
import math
from typing import Optional, Callable

from PyQt6.QtCore import QObject, pyqtSignal, QThread, QTimer

from vision.detector import Detector          # 检测器：封装 YOLO 模型进行推理
from vision.worker import InferenceWorker    # 推理 Worker：普通摄像头模式下的检测线程
from vision.depth_worker import DepthWorker  # 深度 Worker：深度相机模式下的检测线程
from vision.camera import OpenCVCamera, BaseCamera  # 摄像头：OpenCVCamera 为普通摄像头，BaseCamera 为基类
from core.mqtt_client import MqttClient       # 主控通信库：用于 MQTT 通信

# 相机 ROS2 launch 包/文件名（写死，避免拼接注入）
_CAM_PKG = "ascamera"
_CAM_LAUNCH = "hp60c.launch.py"
_CAM_LOG = "/tmp/hp60c_camera.log"
_ROS_SETUP = "/opt/ros/humble/setup.bash"
_IDLE_TIMEOUT_SECONDS = 10 * 60
_IDLE_CHECK_INTERVAL_MS = 30 * 1000
_DEFAULT_CAMERA_RESOLUTION = (1280, 720)
_YOLO_STABLE_MIN_IOU = 0.85
_YOLO_STABLE_MIN_CENTER_PX = 8.0
_YOLO_STABLE_CENTER_RATIO = 0.05


def parse_camera_resolution(value) -> tuple[int, int]:
    """把配置里的分辨率转换成 OpenCV 请求值；空值表示摄像头默认格式。"""
    if value in (None, "", "default", "camera_default", "driver"):
        return 0, 0
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            width, height = int(value[0]), int(value[1])
            return (width, height) if width > 0 and height > 0 else (0, 0)
        except (TypeError, ValueError):
            return _DEFAULT_CAMERA_RESOLUTION
    try:
        width_text, height_text = str(value).lower().split("x", 1)
        width, height = int(width_text), int(height_text)
        return (width, height) if width > 0 and height > 0 else (0, 0)
    except (TypeError, ValueError):
        return _DEFAULT_CAMERA_RESOLUTION


def is_yolo_bbox_stable(previous_bbox, current_bbox) -> bool:
    """判断相邻两次 YOLO 框是否已经基本保持不动。"""
    try:
        previous = [float(value) for value in previous_bbox]
        current = [float(value) for value in current_bbox]
    except (TypeError, ValueError):
        return False
    if len(previous) != 4 or len(current) != 4:
        return False
    if not all(math.isfinite(value) for value in previous + current):
        return False

    px1, py1, px2, py2 = previous
    cx1, cy1, cx2, cy2 = current
    previous_width, previous_height = px2 - px1, py2 - py1
    current_width, current_height = cx2 - cx1, cy2 - cy1
    if previous_width <= 0 or previous_height <= 0 or \
            current_width <= 0 or current_height <= 0:
        return False

    intersection_width = max(0.0, min(px2, cx2) - max(px1, cx1))
    intersection_height = max(0.0, min(py2, cy2) - max(py1, cy1))
    intersection_area = intersection_width * intersection_height
    union_area = (
        previous_width * previous_height
        + current_width * current_height
        - intersection_area
    )
    iou = intersection_area / union_area if union_area > 0 else 0.0
    if iou < _YOLO_STABLE_MIN_IOU:
        return False

    previous_center_x = (px1 + px2) / 2.0
    previous_center_y = (py1 + py2) / 2.0
    current_center_x = (cx1 + cx2) / 2.0
    current_center_y = (cy1 + cy2) / 2.0
    center_distance = math.hypot(
        current_center_x - previous_center_x,
        current_center_y - previous_center_y,
    )
    reference_size = max(
        previous_width, previous_height, current_width, current_height
    )
    center_tolerance = max(
        _YOLO_STABLE_MIN_CENTER_PX,
        reference_size * _YOLO_STABLE_CENTER_RATIO,
    )
    return center_distance <= center_tolerance


def restart_camera_node() -> None:
    """
    手动重启深度相机 ROS2 节点（拔插相机后用）。
    流程：杀 launch/node → 等 3s 释放 UVC → 重新 launch → 等 8s 出流。
    同步阻塞约 11 秒，调用方应在 QThread 里执行。
    """
    # 杀干净旧进程（只杀 launch 会残留 ascamera_node 占着 UVC）
    subprocess.run(["pkill", "-f", "hp60c.launch.py"],
                   capture_output=True, check=False)
    subprocess.run(["pkill", "-f", "ascamera_node"],
                   capture_output=True, check=False)
    time.sleep(3)  # 等 UVC 设备释放

    # 重新启动（source ROS + ascam 工作区 + SDK lib 后后台拉起，日志追加）
    # 缺工作区/lib 路径 → 节点找不到 libAngstrongCameraSdk.so（exit 127）
    cmd = (
        f'source {_ROS_SETUP} && '
        f'source ~/ascam_ros2_ws/install/setup.bash && '
        f'export LD_LIBRARY_PATH=~/ascam_ros2_ws/src/ascamera/libs/lib/'
        f'aarch64-linux-gnu:~/ascam_ros2_ws/src/ascamera/libs/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH && '
        f'setsid ros2 launch {_CAM_PKG} {_CAM_LAUNCH} >> {_CAM_LOG} 2>&1 &'
    )
    subprocess.Popen(cmd, shell=True, executable="/bin/bash",
                     start_new_session=True)
    time.sleep(8)  # 等相机初始化出流


class RestartCameraThread(QThread):
    """后台重启相机节点，不阻塞 UI。"""
    done = pyqtSignal(bool, str)  # (success, message)

    def run(self):
        try:
            restart_camera_node()
            self.done.emit(True, "已重启")
        except Exception as e:
            self.done.emit(False, f"失败: {e}")


class SlotCameraOpenThread(QThread):
    """
    后台线程打开摄像头，不阻塞 UI
    为什么需要这个线程？
    - 摄像头打开可能耗时（特别是 USB 摄像头）
    - 如果在主线程打开，会卡住界面
    - 使用 QThread 在后台打开，完成后通过信号通知主线程
    """
    # 信号定义：打开成功或失败时发射
    opened = pyqtSignal(int, object)  # (slot_id, camera) - 成功时发射，传递槽位ID和摄像头对象
    failed = pyqtSignal(int, str)     # (slot_id, error)  - 失败时发射，传递槽位ID和错误信息

    def __init__(self, slot_id: int, camera: OpenCVCamera, camera_index: int,
                 resolution: tuple[int, int] = _DEFAULT_CAMERA_RESOLUTION,
                 parent=None):
        """
        初始化线程
        参数：
            slot_id: 槽位ID（1, 2, 3）
            camera: 摄像头对象（OpenCVCamera 实例）
            camera_index: 摄像头设备索引（如 0, 1, 2...）
            parent: 父对象（Qt 对象树）
        """
        super().__init__(parent)
        self._slot_id = slot_id
        self._camera = camera
        self._camera_index = camera_index
        self._width, self._height = resolution

    def run(self):
        """
        线程执行体：尝试打开摄像头
        这个方法在新线程中执行，不会阻塞主线程
        """
        # 指定分辨率失败时，OpenCVCamera.open() 内部回退设备默认分辨率。
        ok = self._camera.open(
            self._camera_index, width=self._width, height=self._height, fps=30)
        if ok:
            # 打开成功，发射 opened 信号，传递槽位ID和摄像头对象
            self.opened.emit(self._slot_id, self._camera)
        else:
            # 打开失败，发射 failed 信号，传递槽位ID和错误信息
            self.failed.emit(self._slot_id, f"摄像头 {self._camera_index} 打开失败")


class ProductionModelLoadThread(QThread):
    """后台加载模型，加载完成后由 Manager 注册到所有检测器。"""

    loaded = pyqtSignal(bool, str, object, str)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self._path = path

    def run(self):
        try:
            if self._path.endswith(".bin"):
                from vision.bpu_model import BpuModel
                model = BpuModel(self._path)
                self.loaded.emit(True, "BPU 模型加载完成", model, self._path)
                return
            from ultralytics import YOLO
            model = YOLO(self._path)
            names = model.names if hasattr(model, "names") else {}
            self.loaded.emit(True, f"已加载 {len(names)} 个类别", model, self._path)
        except Exception as exc:
            self.loaded.emit(False, str(exc), None, self._path)


class ProductionManager(QObject):
    """
    产线管理器：模型单例 + 3 Worker + MQTT
    
    核心职责：
    1. 管理 YOLO 模型单例，四个槽位共享
    2. 管理四个槽位的 Worker 生命周期（启动、停止、参数更新）
    3. 支持普通摄像头和深度相机两种模式
    4. 解析 MQTT 指令，控制槽位的检测和扫码开关
    5. 发送检测结果到 MQTT
    
    信号说明：
    - slot_started: 槽位启动成功时发射，传递槽位ID和Worker对象
    - mqtt_cmd_received: 收到MQTT指令时发射，传递指令原文
    - detection_toggled: 检测开关变化时发射，传递槽位ID和开关状态
    - qr_toggled: 扫码开关变化时发射，传递槽位ID和开关状态
    """
    
    # Qt信号定义：用于与其他组件通信
    slot_started = pyqtSignal(int, object)  # (slot_id, worker) - 槽位启动成功
    mqtt_cmd_received = pyqtSignal(str)     # 收到MQTT指令时发射，传递指令原文
    slot_activated = pyqtSignal(int)        # MQTT指令指定槽位 → UI 预览切到该槽
    detection_toggled = pyqtSignal(int, bool)  # (slot_id, enabled) - 检测开关变化
    qr_toggled = pyqtSignal(int, bool)         # (slot_id, enabled) - 扫码开关变化
    model_load_finished = pyqtSignal(bool, str, str)
    task_state_changed = pyqtSignal(dict)
    mapped_roi_changed = pyqtSignal(int, object)
    _mqtt_payload_received = pyqtSignal(str)   # MQTT线程 → 管理器线程安全转发

    SLOT_COUNT = 4  # 总槽位数
    SLOT_MAP = {"c1": 0, "c2": 1, "c3": 2, "c4": 3}

    def __init__(self, mqtt_client: Optional[MqttClient] = None):
        """
        初始化产线管理器
        参数：
            mqtt_client: MqttClient 实例，用于接收指令和发送结果
                       如果为None，则不处理MQTT通信
        """
        super().__init__()
        self._mqtt: Optional[MqttClient] = mqtt_client  # MQTT客户端引用
        self._model = None          # YOLO model 实例（共享）- 四个槽位共用同一个模型
        self._model_loaded = False  # 模型是否已加载
        self._model_path = ""       # 模型文件路径

        # 以下列表用于管理四个槽位的资源，索引0对应槽位1
        self._workers: list[InferenceWorker] = [None] * self.SLOT_COUNT  # 普通Worker列表
        self._depth_workers: list[Optional[DepthWorker]] = [None] * self.SLOT_COUNT  # 深度Worker列表
        self._cameras: list[Optional[BaseCamera]] = [None] * self.SLOT_COUNT  # 摄像头对象列表
        self._detectors: list[Optional[Detector]] = [None] * self.SLOT_COUNT  # 检测器列表
        self._running = [False] * self.SLOT_COUNT  # 槽位是否运行中
        self._depth_mode = [False] * self.SLOT_COUNT  # 槽位是否为深度模式
        self._pending_params: list[dict] = [{}] * self.SLOT_COUNT  # 待处理的参数（摄像头打开后使用）
        self._open_threads: list = [None] * self.SLOT_COUNT  # 摄像头打开线程列表
        self._detect_regions: list = [None] * self.SLOT_COUNT
        self._default_scan_regions: list = [None] * self.SLOT_COUNT
        self._auto_scan_tokens: list = [None] * self.SLOT_COUNT
        self._pending_auto_scan_rois: list[Optional[dict]] = [None] * self.SLOT_COUNT
        self._active_task: Optional[dict] = None
        self._model_load_thread: Optional[ProductionModelLoadThread] = None
        self._last_activity = time.monotonic()
        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(_IDLE_CHECK_INTERVAL_MS)
        self._idle_timer.timeout.connect(self._check_idle_timeout)
        self._idle_timer.start()

        # 回调函数：当检测结果准备好时调用
        self.on_detections: Optional[Callable] = None  # (slot_id, detections, qr_bindings)

        # 注册 MQTT 指令回调：当收到 ht/cmd/2 消息时调用 _parse_mqtt_cmd
        if self._mqtt:
            self._mqtt.set_prod_cmd_callback(self._parse_mqtt_cmd)
        self._mqtt_payload_received.connect(self._handle_mqtt_payload)

    def bind_mqtt(self, mqtt_client: Optional[MqttClient]) -> None:
        """绑定应用级共享 MQTT；页面切换不影响该回调。"""
        self._mqtt = mqtt_client
        if mqtt_client:
            mqtt_client.set_prod_cmd_callback(self._parse_mqtt_cmd)

    def touch_activity(self) -> None:
        """记录一次有效操作，并重新计算 10 分钟空闲关闭时间。"""
        self._last_activity = time.monotonic()

    def mark_idle(self) -> None:
        """页面离开后从当前时间开始计算空闲，而不是立即关闭相机。"""
        self._last_activity = time.monotonic()

    def _manual_visual_running(self) -> bool:
        for worker in self._workers + self._depth_workers:
            if worker and (getattr(worker, "_inference_enabled", False)
                           or getattr(worker, "_qr_enabled", False)):
                return True
        return False

    def _check_idle_timeout(self) -> None:
        if self._active_task or self._manual_visual_running():
            self._last_activity = time.monotonic()
            return
        if not any(self._running):
            return
        if time.monotonic() - self._last_activity < _IDLE_TIMEOUT_SECONDS:
            return
        self.stop_all()
        self._last_activity = time.monotonic()
        print("[ProductionManager] 相机空闲 10 分钟，已关闭槽位相机")

    def load_model_async(self, model_path: str) -> bool:
        """应用启动或用户选择模型时后台加载模型。"""
        if not model_path or not os.path.exists(model_path):
            self.model_load_finished.emit(False, f"模型文件不存在: {model_path}", model_path)
            return False
        if self._model_loaded and self._model_path == model_path:
            self.model_load_finished.emit(True, "模型已加载", model_path)
            return True
        if self._model_load_thread and self._model_load_thread.isRunning():
            return True
        self._model_load_thread = ProductionModelLoadThread(model_path)
        self._model_load_thread.loaded.connect(self._on_model_load_finished)
        self._model_load_thread.start()
        return True

    def _on_model_load_finished(self, ok: bool, message: str, model, path: str) -> None:
        if ok and model is not None:
            self.set_loaded_model(model, path)
        self.model_load_finished.emit(ok, message, path)
        if ok:
            self._try_begin_active_task()

    # ============ 模型管理 ============
    def load_model(self, model_path: str) -> bool:
        """
        加载 YOLO 模型（单例模式）
        为什么是单例？
        - YOLO 模型通常很大（几十MB到几百MB）
        - 四个槽位共享一个模型可以节省内存和GPU显卡显存
        - 避免重复加载，提高启动速度
        
        参数：
            model_path: 模型文件路径（.pt格式）
        
        返回：
            bool: 加载成功返回True，失败返回False
        
        异常：
            FileNotFoundError: 模型文件不存在时抛出
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        try:
            # .bin → BPU 模型（RDK 板上 hbm_runtime）；.pt → ultralytics
            if model_path.endswith(".bin"):
                from vision.bpu_model import BpuModel
                self._model = BpuModel(model_path)
                print("[ProductionManager] BPU 模型已加载（hbm_runtime）")
            else:
                from ultralytics import YOLO
                self._model = YOLO(model_path)  # 加载YOLO模型

                # 强制使用 GPU（如果可用），避免静默回退到 CPU
                import torch
                if torch.cuda.is_available():
                    self._model.to("cuda:0")
                    print("[ProductionManager] YOLO 已加载到 GPU: cuda:0")
                else:
                    print("[ProductionManager] 警告: CUDA 不可用，YOLO 使用 CPU")

            self._model_path = model_path
            self._model_loaded = True

            # 更新已有的检测器：如果槽位已经创建了检测器，需要更新它们的模型引用
            for det in self._detectors:
                if det is not None:
                    # set_model 更新检测器的模型和类别名称
                    det.set_model(self._model, self._model.names if hasattr(self._model, 'names') else {})
            return True
        except Exception as e:
            print(f"[ProductionManager] 模型加载失败: {e}")
            return False

    def set_loaded_model(self, model, model_path: str) -> None:
        """
        注册后台线程（ModelLoadThread）已加载好的模型实例。

        为什么不直接调 load_model？
        - 后台线程已经完成加载（BpuModel/YOLO 实例化），这里再 load 一遍
          等于双倍加载耗时，且发生在 GUI 线程会冻结界面数秒
          （扫码"启动慢"的真凶之一）。

        参数：
            model: 已加载好的模型实例（BpuModel 或 YOLO）
            model_path: 模型文件路径（.pt 需补一次 GPU 搬运）
        """
        self._model = model
        self._model_path = model_path
        self._model_loaded = True
        # .pt 模型强制 GPU（与 load_model 行为一致）；失败静默回退 CPU
        if model_path.endswith(".pt"):
            try:
                import torch
                if torch.cuda.is_available():
                    self._model.to("cuda:0")
            except Exception:
                pass
        # 更新已有检测器的模型引用（同 load_model 尾部逻辑）
        for det in self._detectors:
            if det is not None:
                det.set_model(self._model, self._model.names if hasattr(self._model, 'names') else {})
        print(f"[ProductionManager] 模型已注册: {model_path}")

    @property
    def model_loaded(self) -> bool:
        """模型是否已加载的属性，只读"""
        return self._model_loaded

    @property
    def model_path(self) -> str:
        """模型文件路径的属性，只读"""
        return self._model_path

    # ============ 槽位管理 ============
    def start_slot(self, slot_id: int, camera_index: int, params: dict) -> bool:
        """
        启动指定槽位（普通摄像头模式）
        这是一个异步操作：摄像头在后台线程打开，不会阻塞UI
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            camera_index: 摄像头设备索引（如0, 1, 2...）
            params: 检测参数字典，包含：
                - conf: 置信度阈值（0-1），默认0.5
                - iou: IOU阈值（0-1），默认0.45
                - inference_interval: 推理间隔（帧），默认1
                - qr_interval: 扫码间隔（帧），默认1
        
        返回：
            bool: 启动成功返回True，失败返回False
        
        工作流程：
        1. 检查槽位是否已运行，如果运行则先停止
        2. 检查模型是否已加载
        3. 保存参数到待处理列表
        4. 创建摄像头对象和打开线程
        5. 启动线程，线程完成后会调用 _on_slot_camera_opened 或 _on_slot_camera_failed
        """
        idx = slot_id - 1  # 转换为0-based索引
        if idx < 0 or idx >= self.SLOT_COUNT:
            return False
        self.touch_activity()

        if self._running[idx]:
            self.stop_slot(slot_id)  # 如果槽位已运行，先停止

        if not self._model_loaded:
            # 预览/扫码不需要模型（infer 对 model=None 返回空），不再拦启动
            print(f"[ProductionManager] 槽位{slot_id}: 模型未加载（仅预览/扫码可用，检测无结果）")

        # 保存参数，等摄像头打开后使用（因为摄像头打开是异步的）
        self._pending_params[idx] = params

        # 异步打开摄像头：创建摄像头对象和线程
        camera = OpenCVCamera()
        width, height = parse_camera_resolution(
            params.get("resolution", "1280x720"))
        thread = SlotCameraOpenThread(
            slot_id, camera, camera_index, resolution=(width, height))
        # 连接信号：线程完成时调用对应的处理函数
        thread.opened.connect(self._on_slot_camera_opened)
        thread.failed.connect(self._on_slot_camera_failed)
        self._open_threads[idx] = thread
        thread.start()  # 启动线程，开始异步打开摄像头
        print(f"[ProductionManager] 槽位{slot_id}: 正在打开摄像头 {camera_index}...")
        return True

    def _on_slot_camera_opened(self, slot_id: int, camera):
        """
        摄像头打开成功后的处理
        这个方法由 SlotCameraOpenThread 的 opened 信号触发
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            camera: 已打开的摄像头对象
        
        工作流程：
        1. 保存摄像头对象到列表
        2. 创建检测器（共享YOLO模型）
        3. 创建Worker（用于视频预览和检测）
        4. 配置Worker参数（置信度、IOU、间隔等）
        5. 连接信号（检测结果、扫码结果）
        6. 启动预览（仅显示视频，不进行检测）
        7. 发射槽位启动信号
        """
        idx = slot_id - 1
        params = self._pending_params[idx]
        self._cameras[idx] = camera  # 保存摄像头对象

        # 创建检测器：共享YOLO模型，但每个槽位有自己的检测器实例
        # 为什么需要独立检测器？因为每个槽位可能有不同的检测参数
        detector = Detector(external_model=self._model)
        self._detectors[idx] = detector

        # 创建Worker：用于视频预览和检测
        worker = InferenceWorker()
        worker.set_camera(camera)           # 设置摄像头
        worker.set_detector(detector)       # 设置检测器
        worker.set_params(
            conf=params.get("conf", 0.5),           # 置信度阈值
            iou=params.get("iou", 0.45)              # IOU阈值
        )
        worker.set_inference_interval(params.get("inference_interval", 1))  # 推理间隔
        worker.set_qr_interval(params.get("qr_interval", 1))                # 扫码间隔
        worker.set_qr_slice(params.get("qr_slice_ms", 600))   # v1.2 时间片(缺省600=qr_decoder._DEFAULT_SLICE_MS；配置显式 0=旧行为)
        worker.set_qr_enabled(False)         # 初始禁用扫码
        worker.disable_inference()           # 初始禁用检测，只显示预览
        worker.set_detect_region(self._detect_regions[idx])  # 应用本槽位区域
        worker.set_default_scan_region(self._default_scan_regions[idx])

        # 连接信号：当Worker有检测结果或扫码结果时，调用对应的处理函数
        # 使用lambda和默认参数s=slot_id是为了在回调中传递槽位ID
        worker.detections_ready.connect(
            lambda dets, s=slot_id: self._on_slot_detections(s, dets))
        worker.qr_results_ready.connect(
            lambda qrs, s=slot_id: self._on_slot_qr(s, qrs))
        worker.scan_task_expired.connect(
            lambda task_id, s=slot_id: self._on_scan_task_expired(s, task_id))

        self._workers[idx] = worker
        actual_width, actual_height = camera.get_resolution()
        print(f"[ProductionManager] 槽位{slot_id}: 实际输出分辨率 "
              f"{actual_width}x{actual_height}")
        self._running[idx] = True
        self._apply_pending_auto_scan_roi(slot_id, worker)
        worker.start_preview()  # 启动预览，开始显示视频流
        self.slot_started.emit(slot_id, worker)  # 发射信号，通知UI槽位已启动
        self._try_begin_active_task()
        print(f"[ProductionManager] 槽位{slot_id}: 预览已启动")

    def _on_slot_camera_failed(self, slot_id: int, error: str):
        """
        摄像头打开失败后的处理
        这个方法由 SlotCameraOpenThread 的 failed 信号触发
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            error: 错误信息
        """
        print(f"[ProductionManager] 槽位{slot_id}: {error}")
        if self._active_task and self._active_task.get("slot_id") == slot_id:
            task = self._active_task
            self._active_task = None
            self._send_task_status(task, "空闲")

    def start_slot_depth(self, slot_id: int, params: dict) -> bool:
        """
        以深度相机模式启动指定槽位（仅1号槽位）
        深度相机模式使用HP60C相机，通过ROS2获取RGB和深度图像
        
        参数：
            slot_id: 槽位ID（必须为1）
            params: 检测参数字典，包含：
                - conf: 置信度阈值（0-1），默认0.5
                - iou: IOU阈值（0-1），默认0.45
                - inference_interval: 推理间隔（帧），默认1
                - qr_interval: 扫码间隔（帧），默认1
        
        返回：
            bool: 启动成功返回True，失败返回False
        
        与普通模式的区别：
        - 不需要OpenCVCamera，使用ROS2订阅获取图像
        - 使用DepthWorker代替InferenceWorker
        - 可以获取深度信息（毫米单位）
        - 目前只支持1号槽位
        """
        idx = slot_id - 1
        if idx != 0:
            print(f"[ProductionManager] 深度模式仅支持槽位1")
            return False
        self.touch_activity()

        if self._running[idx]:
            self.stop_slot(slot_id)  # 如果槽位已运行，先停止

        if not self._model_loaded:
            # 深度预览/扫码不需要模型（infer 对 model=None 返回空），不再拦启动
            print(f"[ProductionManager] 槽位{slot_id}: 模型未加载（仅预览/扫码可用，检测无结果）")

        # 创建检测器：共享YOLO模型
        detector = Detector(external_model=self._model)
        self._detectors[idx] = detector

        # 创建深度Worker：专门处理深度相机
        worker = DepthWorker()
        worker.set_detector(detector)
        worker.set_params(
            conf=params.get("conf", 0.5),           # 置信度阈值
            iou=params.get("iou", 0.45)              # IOU阈值
        )
        worker.set_inference_interval(params.get("inference_interval", 1))  # 推理间隔
        worker.set_qr_interval(params.get("qr_interval", 1))                # 扫码间隔
        worker.set_qr_slice(params.get("qr_slice_ms", 600))   # v1.2 时间片(缺省600=qr_decoder._DEFAULT_SLICE_MS；配置显式 0=旧行为)
        worker.set_qr_enabled(False)         # 初始禁用扫码
        worker.disable_inference()           # 初始禁用检测
        worker.set_detect_region(self._detect_regions[idx])  # 应用本槽位区域
        worker.set_default_scan_region(self._default_scan_regions[idx])

        # 连接信号：当Worker有检测结果或扫码结果时，调用对应的处理函数
        worker.detections_ready.connect(
            lambda dets, s=slot_id: self._on_slot_detections(s, dets))
        worker.qr_results_ready.connect(
            lambda qrs, s=slot_id: self._on_slot_qr(s, qrs))
        worker.scan_task_expired.connect(
            lambda task_id, s=slot_id: self._on_scan_task_expired(s, task_id))

        self._depth_workers[idx] = worker
        self._depth_mode[idx] = True         # 标记为深度模式
        self._running[idx] = True
        self._apply_pending_auto_scan_roi(slot_id, worker)
        worker.start_worker()                # 启动深度Worker
        self.slot_started.emit(slot_id, worker)  # 发射信号，通知UI槽位已启动
        self._try_begin_active_task()
        print(f"[ProductionManager] 槽位{slot_id}: 深度相机模式已启动")
        return True

    def set_detect_region(self, region):
        """兼容接口：将同一区域应用到所有槽位。"""
        for slot_id in range(1, self.SLOT_COUNT + 1):
            self.set_slot_detect_region(slot_id, region)

    def set_slot_detect_region(self, slot_id: int, region):
        """设置单槽位检测/扫码区域；各槽位互不影响。"""
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT:
            return False
        self._detect_regions[idx] = list(region) if region else None
        worker = self._worker_for_slot(slot_id)
        if worker is not None:
            worker.set_detect_region(self._detect_regions[idx])
        return True

    def set_default_scan_region(self, slot_id: int, region):
        """设置单相机默认扫码区域；动态任务 ROI 不会修改此配置。"""
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT:
            return False
        self._default_scan_regions[idx] = list(region) if region else None
        worker = self._worker_for_slot(slot_id)
        if worker is not None:
            worker.set_default_scan_region(self._default_scan_regions[idx])
        return True

    def set_auto_scan_roi(self, slot_id: int, roi_xyxy, token=None) -> bool:
        """设置检测映射生成的扫码 ROI；不会写入默认 ROI 配置。"""
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT or not roi_xyxy or len(roi_xyxy) != 4:
            return False
        worker = self._worker_for_slot(slot_id)
        try:
            roi = [float(value) for value in roi_xyxy]
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in roi):
            return False
        self._auto_scan_tokens[idx] = token
        if worker is not None:
            self._pending_auto_scan_rois[idx] = None
            worker.set_auto_scan_roi(roi, token=token)
        else:
            self._pending_auto_scan_rois[idx] = {
                "roi": roi,
                "token": token,
            }
        return True

    def clear_auto_scan_roi(self, slot_id: int, token=None) -> bool:
        """清除自动映射扫码 ROI，恢复使用手动默认 ROI。"""
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT:
            return False
        pending = self._pending_auto_scan_rois[idx]
        if token is None or not pending or pending.get("token") == token:
            self._pending_auto_scan_rois[idx] = None
        worker = self._worker_for_slot(slot_id)
        if worker is not None:
            worker.clear_auto_scan_roi(token=token)
        if token is None or self._auto_scan_tokens[idx] == token:
            self._auto_scan_tokens[idx] = None
        return True

    def _apply_pending_auto_scan_roi(self, slot_id: int, worker) -> None:
        """目标相机启动后，补发之前映射得到的扫码 ROI。"""
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT or worker is None:
            return
        pending = self._pending_auto_scan_rois[idx]
        if not pending:
            return
        worker.set_auto_scan_roi(pending["roi"], token=pending.get("token"))
        self._pending_auto_scan_rois[idx] = None

    def enable_detection(self, slot_id: int):
        """
        开启指定槽位的检测功能（YOLO检测 + 二维码扫描）
        这个方法同时开启检测和扫码功能
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
        
        工作流程：
        1. 检查槽位是否在运行
        2. 根据槽位模式（普通或深度）调用对应Worker的方法
        3. 启用推理（YOLO检测）
        4. 启用扫码功能
        5. 发射检测开关变化信号
        """
        idx = slot_id - 1
        if 0 <= idx < self.SLOT_COUNT:
            self.touch_activity()
            # 根据槽位模式选择不同的Worker
            if self._depth_mode[idx] and self._depth_workers[idx]:
                # 深度模式：使用DepthWorker
                self._depth_workers[idx].enable_inference()  # 启用YOLO检测
                # 检测/扫码完全分开：不多动扫码开关
            elif self._workers[idx]:
                # 普通模式：使用InferenceWorker
                self._workers[idx].enable_inference()  # 启用YOLO检测
            self.detection_toggled.emit(slot_id, True)  # 发射信号，通知UI检测已开启
            print(f"[ProductionManager] 槽位{slot_id}: 检测已开启")

    def disable_detection(self, slot_id: int):
        """
        关闭指定槽位的检测功能（预览继续）
        这个方法同时关闭检测和扫码功能，但视频预览继续显示
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
        
        工作流程：
        1. 检查槽位是否在运行
        2. 根据槽位模式（普通或深度）调用对应Worker的方法
        3. 禁用推理（YOLO检测）
        4. 禁用扫码功能
        5. 发射检测开关变化信号
        """
        idx = slot_id - 1
        if 0 <= idx < self.SLOT_COUNT:
            self.touch_activity()
            # 根据槽位模式选择不同的Worker
            if self._depth_mode[idx] and self._depth_workers[idx]:
                # 深度模式：使用DepthWorker
                self._depth_workers[idx].disable_inference()  # 禁用YOLO检测
                # 检测/扫码完全分开：不多动扫码开关
            elif self._workers[idx]:
                # 普通模式：使用InferenceWorker
                self._workers[idx].disable_inference()  # 禁用YOLO检测
            self.detection_toggled.emit(slot_id, False)  # 发射信号，通知UI检测已关闭
            print(f"[ProductionManager] 槽位{slot_id}: 检测已关闭")

    def stop_slot(self, slot_id: int):
        """
        停止指定槽位，释放所有资源
        这个方法会停止Worker、关闭摄像头、清理检测器
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
        
        工作流程：
        1. 停止普通Worker（如果存在）
        2. 停止深度Worker（如果存在）
        3. 关闭摄像头（如果存在）
        4. 清理检测器引用
        5. 重置运行状态和深度模式标志
        """
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT:
            return
        self.touch_activity()

        if self._active_task and self._active_task.get("slot_id") == slot_id:
            task = self._active_task
            self._active_task = None
            self._disable_task_controls(task)
            self._send_task_status(task, "空闲")
        self.clear_auto_scan_roi(slot_id)
        print(f"[ProductionManager] 槽位{slot_id} 停止")

        # 停止普通Worker：调用stop方法，然后置为None释放资源
        if self._workers[idx]:
            self._workers[idx].stop()
            self._workers[idx] = None

        # 停止深度Worker：调用stop方法，然后置为None释放资源
        if self._depth_workers[idx]:
            self._depth_workers[idx].stop()
            self._depth_workers[idx] = None

        # 关闭摄像头：调用close方法释放设备资源
        if self._cameras[idx]:
            self._cameras[idx].close()
            self._cameras[idx] = None

        self._detectors[idx] = None  # 清理检测器引用
        self._running[idx] = False   # 标记为未运行
        self._depth_mode[idx] = False  # 重置深度模式标志
        print(f"[ProductionManager] 槽位 {slot_id} 停止")

    def stop_all(self):
        """停止所有槽位，遍历调用 stop_slot"""
        for i in range(1, self.SLOT_COUNT + 1):
            self.stop_slot(i)

    def is_running(self, slot_id: int) -> bool:
        """
        检查指定槽位是否正在运行
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
        
        返回：
            bool: 槽位运行中返回True，否则返回False
        """
        idx = slot_id - 1
        if 0 <= idx < self.SLOT_COUNT:
            return self._running[idx]
        return False

    def update_slot_params(self, slot_id: int, params: dict):
        """
        更新运行中槽位的检测参数
        这个方法可以在槽位运行时动态调整参数
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            params: 要更新的参数字典，包含以下可选键：
                - conf: 置信度阈值（0-1）
                - iou: IOU阈值（0-1）
                - inference_interval: 推理间隔（帧）
                - qr_interval: 扫码间隔（帧）

        注意：只更新params中包含的参数，其他参数保持不变
        """
        idx = slot_id - 1
        if idx < 0 or idx >= self.SLOT_COUNT:
            return
        self.touch_activity()

        # 更新普通Worker的参数
        worker = self._workers[idx]
        if worker and self._running[idx]:
            if "conf" in params:
                worker.set_params(conf=params["conf"])  # 更新置信度阈值
            if "iou" in params:
                worker.set_params(iou=params["iou"])    # 更新IOU阈值
            if "inference_interval" in params:
                worker.set_inference_interval(int(params["inference_interval"]))  # 更新推理间隔
            if "qr_interval" in params:
                worker.set_qr_interval(int(params["qr_interval"]))  # 更新扫码间隔
            if "qr_slice_ms" in params:
                worker.set_qr_slice(int(params["qr_slice_ms"]))  # 更新 v1.2 时间片

        # 更新深度Worker的参数
        depth_worker = self._depth_workers[idx]
        if depth_worker and self._running[idx]:
            if "conf" in params:
                depth_worker.set_params(conf=params["conf"])  # 更新置信度阈值
            if "iou" in params:
                depth_worker.set_params(iou=params["iou"])    # 更新IOU阈值
            if "inference_interval" in params:
                depth_worker.set_inference_interval(int(params["inference_interval"]))  # 更新推理间隔
            if "qr_interval" in params:
                depth_worker.set_qr_interval(int(params["qr_interval"]))  # 更新扫码间隔
            if "qr_slice_ms" in params:
                depth_worker.set_qr_slice(int(params["qr_slice_ms"]))  # 更新 v1.2 时间片

    # ============ 检测结果处理 ============
    def _on_slot_detections(self, slot_id: int, detections: list):
        """
        某槽位检测结果回调
        这个方法由Worker的detections_ready信号触发
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            detections: 检测结果列表，每个元素包含：
                - bbox: 边界框 [x1, y1, x2, y2]
                - cls: 类别ID
                - cls_name: 类别名称
                - conf: 置信度
                - depth_mm: 深度值（仅深度模式）
        
        注意：这个方法目前为空，实际MQTT发送在帧级处理
        """
        pass

    def _on_slot_qr(self, slot_id: int, qr_results: list):
        """
        某槽位二维码结果回调
        这个方法由Worker的qr_results_ready信号触发
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            qr_results: 二维码结果列表
        
        动态扫码任务收到第一条有效码即视为完成，并立即清理任务 ROI。
        """
        if not qr_results:
            return

        task = self._active_scan_tasks.get(slot_id)
        if task:
            valid_items = [
                item for item in qr_results
                if item.get("content")
                and item.get("task_id") == task["task_id"]
            ]
        else:
            valid_items = [item for item in qr_results if item.get("content")]
        if not valid_items:
            return

        codes = [
            {
                "content": item.get("content", ""),
                "type": item.get("type", ""),
                "bbox": item.get("bbox", [])
            }
            for item in valid_items
        ]

        # 统一行为：扫码成功即停止本轮扫码，结果框由 delivered_ready 冻结显示。
        worker = self._worker_for_slot(slot_id)
        if worker is not None:
            worker.set_qr_enabled(False)
        self.qr_toggled.emit(slot_id, False)

        if task:
            self._finish_scan_task(
                slot_id, status="completed", codes=codes,
                message="扫码完成")

    def send_detection_result(self, slot_id: int, detections: list, qr_bindings: dict):
        """
        发送检测结果到 MQTT ht/status/2
        这个方法将检测结果格式化并发送到MQTT，供其他系统使用
        
        参数：
            slot_id: 槽位ID（1, 2, 3）
            detections: 检测结果列表，每个元素包含：
                - bbox: 边界框 [x1, y1, x2, y2]
                - cls: 类别ID
                - cls_name: 类别名称
                - conf: 置信度
                - depth_mm: 深度值（仅深度模式）
            qr_bindings: 二维码绑定字典，键为检测结果索引，值为二维码内容
        
        发送格式：
        {
            "slot_id": 1,
            "detections": [
                {
                    "cls": "纸盒",
                    "center": [200, 150],
                    "qr": "QR123",
                    "depth_mm": 500  // 仅深度模式
                }
            ]
        }
        
        注意：最多发送10个检测结果，按置信度从高到低排序
        """
        # 检查MQTT连接状态
        if not self._mqtt or not self._mqtt.is_connected():
            return

        # 按置信度排序，最多10个：保留最可靠的检测结果
        sorted_dets = sorted(detections, key=lambda d: d.get("conf", 0), reverse=True)[:10]

        result_list = []
        for i, det in enumerate(sorted_dets):
            # 计算边界框中心点坐标
            bbox = det.get("bbox", [0, 0, 0, 0])
            cx = int((bbox[0] + bbox[2]) / 2)  # 中心点X坐标
            cy = int((bbox[1] + bbox[3]) / 2)  # 中心点Y坐标
            
            # 获取类别名称：优先使用cls_name，否则使用cls
            cls_name = det.get("cls_name", str(det.get("cls", "")))
            
            # 获取二维码内容：从绑定字典中获取
            qr = qr_bindings.get(i, "")
            
            # 获取深度值：仅深度模式有效
            depth = det.get("depth_mm", -1)
            
            # 构建结果项
            item = {"cls": cls_name, "center": [cx, cy], "qr": qr}
            if depth > 0:
                item["depth_mm"] = depth  # 只有有效深度值才添加
            result_list.append(item)

        # 发送结果到MQTT
        if result_list:
            self._mqtt.send_prod_result(slot_id, result_list)

    # ============ MQTT 指令解析 ============
    def _parse_mqtt_cmd(self, payload: str):
        """MQTT 网络线程入口：转发到管理器线程，避免跨线程操作 Worker/QTimer。"""
        self._mqtt_payload_received.emit(payload)

    def _handle_mqtt_payload(self, payload: str):
        """兼容旧文本协议，并解析新增 JSON 扫码任务协议。"""
        self.mqtt_cmd_received.emit(payload)
        text = (payload or "").strip()
        if not text:
            self._send_error(None, "EMPTY_COMMAND", "指令为空")
            return
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except (TypeError, ValueError) as exc:
                self._send_error(None, "INVALID_JSON", f"JSON解析失败: {exc}")
                return
            if not isinstance(data, dict):
                self._send_error(None, "INVALID_COMMAND", "JSON指令必须是对象")
                return
            self._handle_json_command(data)
            return
        self._handle_legacy_command(text)

    def _handle_legacy_command(self, payload: str):
        """旧协议：\"<槽位> <检测开关> <扫码开关>\"。"""
        parts = payload.split()
        if len(parts) != 3:
            self._send_error(None, "INVALID_COMMAND", "旧协议格式应为 xj1 1 1")
            return
        slot_cmd, detect_str, qr_str = parts
        try:
            detect_on = int(detect_str)
            qr_on = int(qr_str)
        except ValueError:
            self._send_error(None, "INVALID_COMMAND", "检测/扫码开关必须是0或1")
            return
        if detect_on not in (0, 1) or qr_on not in (0, 1):
            self._send_error(None, "INVALID_COMMAND", "检测/扫码开关必须是0或1")
            return
        if slot_cmd == "all":
            slots = list(range(1, self.SLOT_COUNT + 1))
        elif slot_cmd in self.SLOT_MAP:
            slots = [self.SLOT_MAP[slot_cmd] + 1]
        else:
            self._send_error(None, "UNKNOWN_CAMERA", f"未知槽位: {slot_cmd}")
            return
        self.slot_activated.emit(slots[0])
        for slot_id in slots:
            self._apply_slot_controls(slot_id, detect_on, qr_on)

    def _handle_json_command(self, data: dict):
        command = str(data.get("command", "scan")).strip().lower()
        if command in ("scan", "scan_task", "scan_start"):
            self._handle_scan_task(data)
        elif command in ("scan_end", "scan_stop", "task_end"):
            self._handle_scan_end(data)
        else:
            self._send_error(data, "UNKNOWN_COMMAND", f"未知指令: {command}")

    def _handle_scan_task(self, data: dict):
        """启动扫码任务；MQTT 只控制任务启停，不设置扫码 ROI。"""
        task_id = self._task_id(data.get("task_id"))
        if not task_id:
            self._send_error(data, "INVALID_TASK_ID", "task_id不能为空")
            return
        if task_id in self._active_task_ids:
            self._send_error(data, "TASK_ID_ALREADY_ACTIVE", "task_id已存在")
            return
        camera_id = str(data.get("camera_id", "")).strip().lower()
        if camera_id not in self.SLOT_MAP:
            self._send_error(data, "UNKNOWN_CAMERA", f"未知相机: {camera_id}")
            return
        slot_id = self.SLOT_MAP[camera_id] + 1
        if slot_id in self._active_scan_tasks:
            self._send_error(data, "CAMERA_TASK_ALREADY_ACTIVE",
                             "该相机已有扫码任务，必须先结束")
            return
        worker = self._worker_for_slot(slot_id)
        if worker is None or not self._running[slot_id - 1]:
            self._send_error(data, "CAMERA_NOT_STARTED", "指定相机不存在或未启动")
            return

        timeout_ms = data.get("timeout_ms", 30000)
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) \
                or not 100 <= timeout_ms <= 300000:
            self._send_error(data, "INVALID_TIMEOUT", "timeout_ms必须是100到300000整数")
            return

        detect_on = data.get("detect")
        qr_on = data.get("qr", 1)
        if detect_on is not None and detect_on not in (0, 1, True, False):
            self._send_error(data, "INVALID_DETECT", "detect必须是0或1")
            return
        if qr_on not in (0, 1, True, False):
            self._send_error(data, "INVALID_QR", "qr必须是0或1")
            return

        deadline = time.monotonic() + timeout_ms / 1000.0
        # MQTT 的 roi/roi_mode 字段保留兼容解析，但不再生效。
        # 任务期间始终使用当前槽位默认扫码区域，或 C1→C2 自动映射区域。
        worker.set_scan_task(task_id, None, deadline, roi_mode="default")
        task = {
            "task_id": task_id,
            "camera_id": camera_id,
            "slot_id": slot_id,
            "roi_mode": "default",
            "roi": None,
            "deadline": deadline,
        }
        self._active_scan_tasks[slot_id] = task
        self._active_task_ids.add(task_id)
        if detect_on is not None:
            self._apply_slot_controls(slot_id, int(detect_on), int(bool(qr_on)))
        else:
            self._apply_slot_controls(slot_id, None, int(bool(qr_on)))
        self._start_scan_timer(slot_id, task_id, timeout_ms)
        self._send_task_status(task, "accepted", message="扫码任务已启动")

    def _handle_scan_end(self, data: dict):
        """显式结束任务并恢复使用默认扫码区域。"""
        task_id = self._task_id(data.get("task_id"))
        camera_id = str(data.get("camera_id", "")).strip().lower()
        if not task_id:
            self._send_error(data, "INVALID_TASK_ID", "task_id不能为空")
            return
        slot_id = self.SLOT_MAP.get(camera_id)
        if slot_id is None:
            self._send_error(data, "UNKNOWN_CAMERA", f"未知相机: {camera_id}")
            return
        slot_id += 1
        task = self._active_scan_tasks.get(slot_id)
        if not task or task["task_id"] != task_id:
            self._send_error(data, "TASK_NOT_FOUND", "任务不存在或已结束")
            return
        self._finish_scan_task(
            slot_id, task_id=task_id, status="ended", code="SCAN_ENDED",
            message=str(data.get("reason", "任务已显式结束")))

    def _start_scan_timer(self, slot_id: int, task_id: str, timeout_ms: int):
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(timeout_ms)
        timer.timeout.connect(
            lambda s=slot_id, t=task_id: self._finish_scan_task(
                s, task_id=t, status="timeout", code="TASK_TIMEOUT",
                message="扫码任务超时"))
        old = self._scan_task_timers.pop(slot_id, None)
        if old:
            old.stop()
        self._scan_task_timers[slot_id] = timer
        timer.start()

    def _finish_scan_task(self, slot_id: int, task_id: str = None,
                          status: str = "completed", code: str = None,
                          message: str = "", codes: list = None) -> bool:
        task = self._active_scan_tasks.get(slot_id)
        if not task or (task_id is not None and task["task_id"] != task_id):
            return False
        self._active_scan_tasks.pop(slot_id, None)
        self._active_task_ids.discard(task["task_id"])
        timer = self._scan_task_timers.pop(slot_id, None)
        if timer:
            timer.stop()
        worker = self._worker_for_slot(slot_id)
        if worker is not None:
            worker.clear_scan_task(task["task_id"])
        self._send_task_status(
            task, status, code=code, message=message, codes=codes)
        return True

    def _on_scan_task_expired(self, slot_id: int, task_id: str):
        self._finish_scan_task(
            slot_id, task_id=task_id, status="timeout", code="TASK_TIMEOUT",
            message="扫码任务超时")

    def _worker_for_slot(self, slot_id: int):
        idx = slot_id - 1
        if not 0 <= idx < self.SLOT_COUNT:
            return None
        return self._depth_workers[idx] or self._workers[idx]

    def _apply_slot_controls(self, slot_id: int, detect_on, qr_on):
        if detect_on is not None:
            if detect_on:
                self.enable_detection(slot_id)
            else:
                self.disable_detection(slot_id)
        worker = self._worker_for_slot(slot_id)
        if worker is not None and self._running[slot_id - 1]:
            worker.set_qr_enabled(bool(qr_on))
            self.qr_toggled.emit(slot_id, bool(qr_on))

    def _task_id(self, value):
        if isinstance(value, bool) or value is None:
            return None
        text = str(value).strip()
        return text if 1 <= len(text) <= 128 else None

    def _send_error(self, data: dict, code: str, message: str):
        self._send_task_status(data or {}, "error", code=code, message=message)

    def _send_task_status(self, task: dict, status: str, code: str = None,
                          message: str = "", codes: list = None,
                          result: dict = None):
        if not self._mqtt:
            return
        payload = {
            "type": "scan_task",
            "task_id": task.get("task_id"),
            "camera_id": task.get("camera_id"),
            "slot_id": task.get("slot_id"),
            "status": status,
        }
        if task.get("roi_mode"):
            payload["roi_mode"] = task["roi_mode"]
        if task.get("roi"):
            payload["roi"] = task["roi"]
        if code:
            payload["code"] = code
        if message:
            payload["message"] = message
        if codes is not None:
            payload["codes"] = codes
        if result:
            payload.update(result)
        self._mqtt.send_prod_status(payload)

    # ============ 正式 JSON MQTT 任务状态机 ============
    @property
    def active_task(self) -> Optional[dict]:
        return dict(self._active_task) if self._active_task else None

    @property
    def has_active_task(self) -> bool:
        return self._active_task is not None

    def _camera_slot(self, value) -> Optional[int]:
        camera_id = str(value or "").strip().lower()
        aliases = {"xj1": "c1", "xj2": "c2", "xj3": "c3", "xj4": "c4"}
        camera_id = aliases.get(camera_id, camera_id)
        index = self.SLOT_MAP.get(camera_id)
        return index + 1 if index is not None else None

    def _handle_json_command(self, data: dict) -> None:
        task_id = self._task_id(data.get("task_id"))
        camera_id = str(data.get("camera_id", "")).strip().lower()
        slot_id = self._camera_slot(camera_id)
        command = str(data.get("command", "")).strip().lower()
        en = str(data.get("EN", "")).strip().lower()
        is_stop = command in ("0", "stop", "end", "scan_end", "task_end") or en in ("0", "off")
        is_start = en == "1" or command in ("1", "start", "yolo", "scan")
        if is_stop:
            self._handle_task_stop(task_id, camera_id, slot_id)
            return
        if not is_start:
            self._send_task_status({}, "空闲")
            return
        if not task_id or slot_id is None:
            self._send_task_status(data, "空闲")
            return
        if self._active_task:
            self._send_task_status(self._active_task, "任务执行中")
            return
        task = {
            "task_id": task_id,
            "camera_id": f"c{slot_id}",
            "slot_id": slot_id,
            "task_type": "yolo" if slot_id == 1 else "scan",
            "state": "starting",
            "previous_yolo_bbox": None,
        }
        self._active_task = task
        self.touch_activity()
        self.task_state_changed.emit(dict(task))
        self.slot_activated.emit(slot_id)
        self._send_task_status(task, "任务执行中")
        self._start_task_camera(task)

    def _handle_task_stop(self, task_id: str, camera_id: str, slot_id: Optional[int]) -> None:
        self.touch_activity()
        task = self._active_task
        if not task:
            self._send_task_status({"task_id": task_id, "camera_id": camera_id}, "空闲")
            return
        expected_camera = f"c{slot_id}" if slot_id else camera_id
        if (task_id and task.get("task_id") != task_id) or \
                (camera_id and task.get("camera_id") != expected_camera):
            self._send_task_status(task, "任务执行中")
            return
        self._disable_task_controls(task)
        self._active_task = None
        self.task_state_changed.emit({"state": "idle"})
        self._send_task_status(task, "空闲")

    def _start_task_camera(self, task: dict) -> None:
        slot_id = task["slot_id"]
        for other in range(1, self.SLOT_COUNT + 1):
            if other != slot_id and self.is_running(other):
                self.stop_slot(other)
        if self.is_running(slot_id):
            self._try_begin_active_task()
            return
        from core.config import get_production_config
        params = get_production_config().get(f"slot_{slot_id}", {}) or {}
        try:
            if slot_id == 1:
                ok = self.start_slot_depth(slot_id, params)
            else:
                camera_index = int(params.get("camera_index", -1))
                ok = camera_index >= 0 and self.start_slot(slot_id, camera_index, params)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            current = self._active_task
            self._active_task = None
            self.task_state_changed.emit({"state": "idle"})
            self._send_task_status(current or task, "空闲")

    def _try_begin_active_task(self) -> None:
        task = self._active_task
        if not task or not self.is_running(task["slot_id"]):
            return
        if task["task_type"] == "yolo" and not self._model_loaded:
            return
        worker = self._worker_for_slot(task["slot_id"])
        if worker is None:
            return
        self.touch_activity()
        self._disable_task_controls(task)
        if task["task_type"] == "scan":
            worker.set_scan_task(task["task_id"], None, None, roi_mode="default")
            worker.set_qr_enabled(True)
            self.qr_toggled.emit(task["slot_id"], True)
        else:
            worker.enable_inference()
            self.detection_toggled.emit(task["slot_id"], True)
        task["state"] = "running"
        self.task_state_changed.emit(dict(task))

    def _disable_task_controls(self, task: dict) -> None:
        worker = self._worker_for_slot(task.get("slot_id", -1))
        if worker is None:
            return
        if task.get("task_type") == "scan":
            worker.set_qr_enabled(False)
            worker.clear_scan_task(task.get("task_id"))
            self.qr_toggled.emit(task["slot_id"], False)
        else:
            worker.disable_inference()
            self.detection_toggled.emit(task["slot_id"], False)

    def _finish_task(self, task: dict, result: dict) -> None:
        if self._active_task is not task and (
                not self._active_task or self._active_task.get("task_id") != task.get("task_id")):
            return
        self.touch_activity()
        self._disable_task_controls(task)
        self._active_task = None
        self.task_state_changed.emit({"state": "idle"})
        self._send_task_status(task, "任务完成", result=result)

    def _on_slot_detections(self, slot_id: int, detections: list) -> None:
        if slot_id == 1:
            self._update_mapped_roi(detections)
        task = self._active_task
        if not task or task.get("slot_id") != slot_id or task.get("task_type") != "yolo":
            return
        valid = [d for d in detections if d.get("bbox") and len(d["bbox"]) == 4]
        if not valid:
            task["previous_yolo_bbox"] = None
            return
        best = max(valid, key=lambda d: float(d.get("conf", 0) or 0))
        bbox = best["bbox"]
        previous_bbox = task.get("previous_yolo_bbox")
        task["previous_yolo_bbox"] = list(bbox)
        if previous_bbox is None or not is_yolo_bbox_stable(previous_bbox, bbox):
            return
        from vision.color_samples import get_color_sample_store
        store = get_color_sample_store()
        color = store.classify_color(best.get("hsv"))
        area = best.get("px_area")
        if not area:
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        size = store.classify_spec(
            color, area=area, depth_mm=best.get("depth_mm"))
        angle = best.get("angle")
        try:
            angle = round(float(angle), 2) if angle is not None else 0.0
        except (TypeError, ValueError):
            angle = 0.0
        result = {
            "color": color,
            "size": size,
            "position": {
                "coordinate_type": "pixel",
                "x": int((bbox[0] + bbox[2]) / 2),
                "y": int((bbox[1] + bbox[3]) / 2),
            },
            "angle": angle,
        }
        try:
            from vision.robot_point_calibration import (
                get_robot_point_calibration_store,
            )
            robot_store = get_robot_point_calibration_store()
            target = robot_store.map_target(
                best.get("spec") or size or "",
                result["position"]["x"],
                result["position"]["y"],
                angle,
            )
            result["robot_target"] = (
                {
                    "coordinate_type": "millimeter",
                    **target,
                }
                if target
                else None
            )
        except Exception as exc:
            print(f"[机器人点位标定] 映射失败: {exc}")
            result["robot_target"] = None
        self._finish_task(task, result)

    def _on_slot_qr(self, slot_id: int, qr_results: list) -> None:
        task = self._active_task
        if not task or task.get("slot_id") != slot_id or task.get("task_type") != "scan":
            return
        codes = []
        for item in qr_results:
            if item.get("task_id") and item.get("task_id") != task.get("task_id"):
                continue
            content = item.get("content")
            if content:
                codes.append(content)
        if codes:
            self._finish_task(task, {"codes": codes})

    def _update_mapped_roi(self, detections: list) -> None:
        if not detections:
            self.clear_auto_scan_roi(2)
            self.mapped_roi_changed.emit(2, None)
            return
        det = max(detections, key=lambda d: float(d.get("conf", 0) or 0))
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            self.clear_auto_scan_roi(2)
            self.mapped_roi_changed.emit(2, None)
            return
        from vision.color_samples import get_color_sample_store
        from vision.dual_calibration import get_dual_calibration_store
        color_store = get_color_sample_store()
        if not det.get("spec"):
            area = det.get("px_area") or (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            det["spec"] = color_store.classify_spec(
                color_store.classify_color(det.get("hsv")),
                area=area,
                depth_mm=det.get("depth_mm"))
        dual_store = get_dual_calibration_store()
        calibration = dual_store.get_calibration()
        if calibration.get("status") != "calibrated":
            self.clear_auto_scan_roi(2)
            self.mapped_roi_changed.emit(2, None)
            return
        source = self._worker_for_slot(1)
        target = self._worker_for_slot(2)
        result = dual_store.map_bbox(
            bbox,
            source.frame_size() if source else None,
            target.frame_size() if target else None)
        if not result:
            self.clear_auto_scan_roi(2)
            self.mapped_roi_changed.emit(2, None)
            return
        self._mapping_seq = getattr(self, "_mapping_seq", 0) + 1
        token = f"c1-map-{self._mapping_seq}"
        if self.set_auto_scan_roi(2, result["roi"], token):
            self.mapped_roi_changed.emit(2, list(result["roi"]))
        else:
            self.clear_auto_scan_roi(2)
            self.mapped_roi_changed.emit(2, None)

    def _handle_mqtt_payload(self, payload: str) -> None:
        self.mqtt_cmd_received.emit(payload)
        text = (payload or "").strip()
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            self._send_task_status({}, "空闲")
            return
        if not isinstance(data, dict):
            self._send_task_status({}, "空闲")
            return
        self._handle_json_command(data)

    def _send_task_status(self, task: dict, status: str, result: dict = None) -> None:
        if not self._mqtt:
            return
        payload = {
            "status": status,
            "task_id": task.get("task_id"),
            "camera_id": task.get("camera_id"),
        }
        if result:
            payload.update(result)
        self._mqtt.send_prod_status(payload)

    def _task_id(self, value):
        if isinstance(value, bool) or value is None:
            return None
        text = str(value).strip()
        return text if 1 <= len(text) <= 128 else None

    # ============ 清理 ============
    def cleanup(self):
        """
        清理所有资源
        这个方法在程序退出或产线控制页面关闭时调用
        
        工作流程：
        1. 停止所有槽位（释放Worker、摄像头等资源）
        2. 清空模型引用（让Python垃圾回收器回收）
        3. 重置所有状态标志
        
        注意：调用cleanup后，需要重新load_model才能再次使用
        """
        self.stop_all()  # 停止所有槽位，释放所有资源
        self._model = None  # 释放模型引用
        self._model_loaded = False  # 重置模型加载状态
        self._depth_workers = [None] * self.SLOT_COUNT  # 清空深度Worker列表


_production_manager: Optional[ProductionManager] = None


def get_production_manager() -> ProductionManager:
    """应用级产线服务单例；页面共享同一个任务状态机。"""
    global _production_manager
    if _production_manager is None:
        _production_manager = ProductionManager()
    return _production_manager
