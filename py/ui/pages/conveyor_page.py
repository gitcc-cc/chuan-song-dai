"""
传送带控制页面
==============
职责：传送带控制页面，包含 MQTT 连接管理和设备控制功能
功能：
1. MQTT 连接管理：连接/断开 broker，顶栏显示软件连接状态
2. 传送带控制：停止 / 自动（传感器联动）两个按钮
3. 转盘控制：正转 / 反转 / 停止 三个按钮 + 0-100% 速度
4. 状态监控：左侧按站号 0～3 显示主控、传送带、相机和机器人状态卡片；
   每站显示在线状态和 CMD/STATUS 日志
5. 状态获取：主控变化即发 push（QoS1+retain），GUI 收到即显示，无轮询
6. 日志记录：显示通信日志，便于调试

技术栈：PyQt6 + MQTT + 传送带控制板
"""
from datetime import datetime
import threading

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QLineEdit, QFrame, QGroupBox, QMessageBox, QSplitter,
    QTextEdit, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QTimer

from core.mqtt_shared import get_shared_mqtt, connect_shared, disconnect_shared
from core.config import get_production_config
from core.controller import Controller
from ui.pages.base_page import BasePage
from ui import theme
from vision.production_manager import get_production_manager


class HoverLogView(QTextEdit):
    """默认显示三行的通信日志，鼠标悬停时展开查看完整历史。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.document().setMaximumBlockCount(2000)
        self.setToolTip("鼠标悬停展开，移出后恢复三行")
        self._collapsed_height = self.fontMetrics().lineSpacing() * 3 + 16
        self._expanded_height = 190
        self.setFixedHeight(self._collapsed_height)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def enterEvent(self, event):
        self.setFixedHeight(self._expanded_height)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.setFixedHeight(self._collapsed_height)
        super().leaveEvent(event)

    def append_line(self, text: str):
        self.append(text)
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())


class WorkerSignals(QObject):
    """
    Qt 信号集合：用于后台线程与主线程之间的通信
    
    为什么需要这个类？
    - PyQt6 中，只有主线程才能更新 UI
    - MQTT 连接、数据收发等操作在后台线程执行
    - 通过信号机制，后台线程可以安全地通知主线程更新 UI
    
    信号说明：
    - connected: 连接成功时发射
    - disconnected: 连接断开时发射
    - connect_failed: 连接失败时发射，携带错误信息
    - status_update: 收到设备状态更新时发射，携带状态数据
    - avail_update: 收到设备存活状态时发射（MQTT 网络线程 → 主线程）
    - msg_log: 收到任意订阅话题消息时发射（话题最新一条 → 日志行）
    - log_message: 需要记录日志时发射，携带日志消息
    """
    connected = pyqtSignal()           # 连接成功信号
    disconnected = pyqtSignal()        # 连接断开信号
    connect_failed = pyqtSignal(str)   # 连接失败信号，参数：错误信息
    status_update = pyqtSignal(dict)   # 状态更新信号，参数：状态字典
    avail_update = pyqtSignal(str, str)  # 设备存活信号，参数：设备号, online/offline
    msg_log = pyqtSignal(str, str)     # 消息日志信号，参数：话题, 内容
    log_message = pyqtSignal(str)      # 日志消息信号，参数：消息内容


class ConveyorPage(BasePage):
    """
    传送带控制页面
    
    主要功能：
    1. 连接主控（通过 MQTT）
    2. 控制传送带电机（正转、反转、停止、自动）
    3. 调整电机速度（滑块或输入框）
    4. 显示设备实时状态
    5. 记录通信日志
    """

    def __init__(self, parent=None):
        """
        初始化传送带控制页面
        
        参数：
            parent: 父 QWidget，默认为 None
        
        初始化流程：
        1. 调用父类构造函数
        2. 初始化通信客户端（MQTT）
        3. 初始化控制器（业务逻辑）
        4. 初始化信号对象（线程间通信）
        5. 初始化状态数据缓存
        6. 设置页面样式
        7. 创建界面布局
        8. 连接信号与槽函数
        """
        super().__init__(parent)

        # 通信层 & 逻辑层
        # client: MQTT 客户端，负责与主控通信
        # controller: 控制器，封装业务逻辑（如状态文本转换）
        # signals: 信号对象，用于后台线程安全地更新 UI
        self.client = get_shared_mqtt()
        self.controller = Controller()
        self.signals = WorkerSignals()

        # 当前缓存数据
        # 存储从设备收到的最新状态，用于对比更新
        self.current_data = {
            "belt": 0,    # 传送带：0=停止, 1=自动
            "tt": 0,      # 转盘：0=停止, 1=正转, 2=反转
            "speed": 0,   # 转盘速度：0-100（%）
            "sensor": 0,  # 光纤传感器：0=检测到, 1=未检测
        }

        # 传送带控制板的设备号（ht/avail/1 存活话题）
        self.AVAIL_DEVICE = "1"

        # 滑块更新标志：防止循环触发
        # 当程序更新滑块值时，会触发 valueChanged 信号
        # 设置此标志为 True 可以跳过信号处理，避免循环
        self.slider_updating = False

        # 页面标题
        self.setWindowTitle("传送带控制")
        self.setStyleSheet(theme.page_qss())

        # 创建界面
        self._create_ui()

        # 绑定信号与槽函数
        # 当后台线程发射信号时，对应的槽函数会被调用
        self.signals.connected.connect(self._on_connected)
        self.signals.disconnected.connect(self._on_disconnected)
        self.signals.connect_failed.connect(self._on_connect_failed)
        self.signals.status_update.connect(self._update_display)
        self.signals.avail_update.connect(self._on_avail_update)
        self.signals.msg_log.connect(self._on_msg_log_update)

        # 注册存活回调：MQTT 网络线程收到 ht/avail/+ 时 → 转发 Qt 信号进主线程
        self.client.set_avail_callback(self._on_avail)

        # 注册状态推送回调：主控变化即发 topic_sta，收到即转发显示（无轮询）
        self.client.set_status_callback(self._on_status)

        # 注册消息日志回调：三个订阅话题的最新一条 → 系统状态面板日志行
        self.client.set_msg_log_callback(self._on_msg_log)
        self.client.set_tx_log_callback(self._on_tx_log)

    # ============ 创建界面 ============
    def _create_ui(self):
        """
        创建完整界面布局
        
        布局结构：
        ┌─────────────────────────────────────┐
        │              顶栏                   │
        │  (标题、IP输入、端口、连接按钮、时钟)  │
        ├──────────────┬──────────────────────┤
        │              │   传送带控制（上）     │
        │   系统状态   │  [停止] [自动]        │
        │   (左侧)     ├──────────────────────┤
        │              │   转盘控制（下）       │
        │              │  [正转][反转][停止]   │
        │              │  [滑块 0-100%] [输入] │
        ├──────────────┴──────────────────────┤
        │           指令输入 + 日志            │
        └─────────────────────────────────────┘
        
        使用 QSplitter 实现可拖拽分割，用户可以调整各区域大小
        """
        # 主布局：垂直布局
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(8)                    # 控件间距 8px
        main_layout.setContentsMargins(10, 10, 10, 10)  # 边距 10px

        # 顶栏：标题、连接设置、时钟
        header = self._create_header()
        main_layout.addWidget(header)

        # 中间区域：左右分割（系统状态 + 控制面板）
        # QSplitter 允许用户拖拽调整左右区域大小
        horizontal_splitter = QSplitter(Qt.Orientation.Horizontal)
        horizontal_splitter.setHandleWidth(6)

        # 左侧：系统状态面板（显示电机状态、传感器状态等）
        status_group = self._create_status_panel()
        horizontal_splitter.addWidget(status_group)

        # 右侧：控制面板（上=传送带控制，下=转盘控制）
        right_widget = self._create_control_panel()
        horizontal_splitter.addWidget(right_widget)

        # 设置初始宽度比例：状态列 360 / 控制区 664（1024 宽减边距）
        horizontal_splitter.setSizes([360, 664])
        main_layout.addWidget(horizontal_splitter, stretch=1)

    def _create_header(self):
        """
        创建顶栏
        
        顶栏包含：
        1. 页面标题
        2. MQTT Broker IP 地址输入框
        3. 端口号输入框
        4. 连接/断开按钮
        5. 实时时钟
        6. 连接状态显示
        
        布局：水平布局，从左到右依次排列
        """
        header = QFrame()
        header.setFixedHeight(64)
        header.setStyleSheet(
            f"background-color: {theme.PANEL}; border-bottom: 1px solid {theme.LINE};"
        )
        # 水平布局，控件从左到右排列
        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 8, 16, 8)  # 左、上、右、下边距

        # 标题（22px 粗体，1024x600 主标题级别）
        title = QLabel("产线控制中心")
        title.setStyleSheet(
            f"color: {theme.TXT}; border: none; font-size: 22px; font-weight: bold;"
        )
        layout.addWidget(title)
        layout.addSpacing(24)  # 标题和后面控件之间留24px间距

        # IP 输入框
        # 导入默认 Broker 地址和端口
        from core.mqtt_shared import DEFAULT_BROKER, DEFAULT_PORT
        ip_label = QLabel("IP:")
        ip_label.setStyleSheet(f"color: {theme.TXT2}; font-size: 14px; font-weight: bold;")
        layout.addWidget(ip_label)

        # 输入框：用于输入 MQTT Broker 的 IP 地址
        self.broker_entry = QLineEdit(DEFAULT_BROKER)  # 默认值：127.0.0.1
        self.broker_entry.setFixedWidth(150)  # 固定宽度 150px
        self.broker_entry.setStyleSheet(self._input_style())
        layout.addWidget(self.broker_entry)

        # 端口输入框
        port_label = QLabel("端口:")
        port_label.setStyleSheet(f"color: {theme.TXT2}; font-size: 14px; font-weight: bold;")
        layout.addWidget(port_label)

        # 输入框：用于输入 MQTT Broker 的端口号
        self.port_entry = QLineEdit(str(DEFAULT_PORT))  # 默认值：1883
        self.port_entry.setFixedWidth(80)  # 固定宽度 80px
        self.port_entry.setStyleSheet(self._input_style())
        layout.addWidget(self.port_entry)

        # 连接按钮：点击后连接或断开 broker
        self.btn_connect = QPushButton("连接设备")
        self.btn_connect.setFixedWidth(110)
        self.btn_connect.setFixedHeight(44)
        self.btn_connect.setStyleSheet(self._connect_btn_style(False))
        # 点击按钮时调用 _on_connect_clicked 方法
        self.btn_connect.clicked.connect(self._on_connect_clicked)
        layout.addWidget(self.btn_connect)

        # 添加弹性空间，让后面的控件靠右对齐
        layout.addStretch()

        # 连接状态标签：LED 圆点 + 文字（● 颜色随状态变）
        self.lbl_conn = QLabel("● 未连接")
        self.lbl_conn.setStyleSheet(
            f"color: {theme.RED}; font-size: 15px; font-weight: bold; border: none;"
        )
        layout.addWidget(self.lbl_conn)

        return header

    def _input_style(self):
        """
        返回输入框的样式表（QSS）
        
        样式说明：
        - 正常状态：浅灰色背景，灰色边框，圆角6px，14px 字（7寸屏可读）
        - 获得焦点时：边框变为绿色（#07C160），表示当前激活
        
        QSS 类似 CSS，用于美化 Qt 控件
        """
        return ("QLineEdit{background:#ffffff; border:1px solid #e0e0e0; "
                "border-radius:6px; padding:7px 10px; font-size:14px; color:#333333;}"
                "QLineEdit:focus{border-color:#07C160;}")

    def _connect_btn_style(self, connected: bool):
        """
        返回连接按钮的样式表
        
        参数：
            connected: 当前连接状态
            
        样式逻辑：
        - 已连接：红色背景（表示可以断开）
        - 未连接：绿色背景（表示可以连接）
        """
        if connected:
            bg, hover = theme.RED, theme.RED_D
        else:
            bg, hover = theme.ACC, theme.ACC_D
        return (f"QPushButton{{background:{bg}; color:#fff; border:none;"
                f" border-radius:6px; padding:10px 18px;"
                f" font-weight:bold; font-size:16px;}}"
                f"QPushButton:hover{{background:{hover};}}")

    def _group_style(self, accent: str):
        """
        分组框样式：左侧色条 + 18px 粗体标题（替代 QGroupBox 默认小标题）
        
        参数：
            accent: 左侧竖条颜色（分区识别色）
        """
        return (
            f"QGroupBox{{background:{theme.CARD}; border:1px solid {theme.LINE};"
            f" border-radius:6px; border-left:4px solid {accent};"
            f" margin-top:20px; padding:10px 8px 8px 8px;}}"
            f"QGroupBox::title{{subcontrol-origin:margin; left:14px; top:2px;"
            f" padding:0 8px; color:{theme.TXT}; font-size:18px; font-weight:bold;}}"
        )

    @staticmethod
    def _pill(bg: str, fg: str = "#fff"):
        """
        状态胶囊样式：状态值不是纯文字，是圆角色块（HMI 状态灯风格）
        配合布局（名称 + 弹性间隔 + 值）让胶囊贴住文字本身
        """
        return (f"color:{fg}; background:{bg}; border-radius:13px;"
                f" padding:3px 14px; font-size:18px; font-weight:bold;"
                f" font-family:'Noto Sans Mono CJK SC',monospace;")

    @staticmethod
    def _big_btn(bg: str, fg: str, hover: str):
        """大按钮样式：22px 粗体、68px 高，触控主目标"""
        return (
            f"QPushButton{{background:{bg}; color:{fg}; border:none;"
            f" border-radius:8px; padding:14px; font-weight:bold; font-size:22px;}}"
            f"QPushButton:hover{{background:{hover};}}"
            f"QPushButton:pressed{{border:2px solid {theme.ACC};}}"
        )

    @staticmethod
    def _step_btn_style():
        """步进按钮样式（速度 −/+）：描边方钮"""
        return (
            f"QPushButton{{background:{theme.PANEL}; color:{theme.TXT};"
            f" border:1px solid {theme.LINE}; border-radius:8px;"
            f" font-weight:bold; font-size:22px;}}"
            f"QPushButton:hover{{background:{theme.CARD};}}"
            f"QPushButton:pressed{{border:2px solid {theme.ACC};}}"
        )

    def _create_status_panel_legacy(self):
        """
        创建系统状态面板
        
        功能：显示设备的各种状态信息
        - 传送带：停止/自动
        - 转盘：停止/正转/反转
        - 光纤传感器：未检测/检测到物体
        - 网络连接：传送带控制板与 Broker 的连接（ht/avail/1 上线+遗嘱判定）
        - 消息日志：三个订阅话题的最新一条
        
        样式：16px 左标签 + 18px 胶囊状态值 + 12px 等宽日志
        """
        group = QGroupBox("系统状态")  # 带标题的分组框
        group.setStyleSheet(self._group_style(theme.ACC))  # 绿色分区条
        layout = QVBoxLayout(group)    # 垂直布局
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(0)  # 行间距为0，紧凑排列

        # 状态项定义：(名称, 默认值, 胶囊底色, 胶囊字色)
        status_items = [
            ("传送带", "停止",   "#909399", "#fff"),  # 传送带状态
            ("转盘",   "停止",   "#909399", "#fff"),  # 转盘状态
            ("光纤传感器", "未检测", "#909399", "#fff"),  # 传感器状态
            ("网络连接", "断开",  theme.RED, "#fff"),  # 传送带板与 Broker 的连接（avail 话题）
        ]

        # 存储状态标签的字典，用于后续更新
        # 键：状态名称，值：QLabel 控件
        self.status_labels = {}

        # 为每个状态项创建一行
        for i, (name, default, pill_bg, pill_fg) in enumerate(status_items):
            # 创建一行容器
            row_widget = QWidget()
            # 交替行背景色：偶数行深，奇数行稍浅
            bg = theme.CARD if i % 2 == 0 else theme.PANEL
            row_widget.setObjectName(f"row{i}")  # 设置对象名，用于样式表
            row_widget.setStyleSheet(f"QWidget#row{i}{{background:{bg}; border:none; border-radius:4px;}}")

            # 行内水平布局
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(12, 9, 12, 9)  # 行高约 48px（18px 胶囊 + 上下留白）
            row_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

            # 状态名称标签（左侧，16px 次要色）
            lbl_name = QLabel(name)
            lbl_name.setStyleSheet(
                f"color: {theme.TXT2}; font-size: 16px; background:transparent;"
            )
            lbl_name.setFixedWidth(120)  # 固定宽度，对齐整齐
            row_layout.addWidget(lbl_name)

            # 弹性间隔：把胶囊推到行右侧（值标签不拉伸，胶囊贴住文字）
            row_layout.addStretch(1)

            # 状态值标签：胶囊样式
            lbl_value = QLabel(default)
            lbl_value.setStyleSheet(self._pill(pill_bg, pill_fg))
            lbl_value.setAlignment(Qt.AlignmentFlag.AlignCenter)

            # 保存标签引用，以便后续更新
            self.status_labels[name] = lbl_value
            row_layout.addWidget(lbl_value)

            layout.addWidget(row_widget)

        # ---- 消息日志：三个订阅话题各显示最新一条 ----
        log_title = QLabel("消息日志")
        log_title.setStyleSheet(
            f"color: {theme.TXT2}; font-size: 13px; font-weight: bold; "
            f"background:transparent; padding-top: 10px;"
        )
        layout.addWidget(log_title)

        # 订阅的三个话题（与 mqtt_client._on_connect 的 subscribe 一一对应）
        self.log_labels = {}
        log_topics = ["ht/status/1", "ht/cmd/2", "ht/avail/+"]

        for i, topic in enumerate(log_topics):
            row_widget = QWidget()
            row_widget.setObjectName(f"log{i}")
            row_widget.setStyleSheet(
                f"QWidget#log{i}{{background:{theme.CARD if i % 2 == 0 else theme.PANEL};"
                f" border:none; border-radius:4px;}}"
            )
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(12, 5, 12, 5)

            # 话题名（等宽 12px）
            lbl_topic = QLabel(topic)
            lbl_topic.setStyleSheet(
                f"color: {theme.TXT2}; font-size: 12px; font-family: monospace;"
                f" background:transparent;"
            )
            lbl_topic.setFixedWidth(120)
            row_layout.addWidget(lbl_topic)

            # 最新消息内容（等宽 12px，超长截断）
            lbl_val = QLabel("-")
            lbl_val.setStyleSheet(
                f"color: {theme.TXT}; font-size: 12px; font-family: monospace;"
                f" background:transparent;"
            )
            lbl_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.log_labels[topic] = lbl_val
            row_layout.addWidget(lbl_val, stretch=1)

            layout.addWidget(row_widget)

        layout.addStretch(1)
        return group

    def _create_status_panel(self):
        """按站号 0～3 创建主控、传送带、相机和机器人状态卡片。"""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.status_labels = {}
        self.main_status_labels = {}
        self.camera_status_labels = {}
        self.robot_status_labels = {}
        self.log_views = {}

        main_card = self._create_status_card("站0 · 主控", "#07C160")
        main_layout = main_card.layout()
        self._add_status_row(
            main_layout, self.main_status_labels,
            "连接状态", "断开", theme.RED, "#fff", 0)
        self._add_log_box(main_layout, "指令", "ht/cmd/0")
        self._add_log_box(main_layout, "状态", "ht/status/0")
        layout.addWidget(main_card)

        conveyor_card = self._create_status_card("站1 · 传送带", "#576B95")
        conveyor_layout = conveyor_card.layout()
        status_items = [
            ("传送带运行状态", "停止", "#909399", "#fff"),
            ("转盘", "停止", "#909399", "#fff"),
            ("传送带末端检测", "未检测", "#909399", "#fff"),
            ("网络连接", "断开", theme.RED, "#fff"),
        ]
        for index, (name, value, bg, fg) in enumerate(status_items):
            self._add_status_row(
                conveyor_layout, self.status_labels, name, value, bg, fg, index)
        self._add_log_box(conveyor_layout, "指令", "ht/cmd/1")
        self._add_log_box(conveyor_layout, "状态", "ht/status/1")
        layout.addWidget(conveyor_card)

        camera_card = self._create_status_card("站2 · 相机", theme.AMBER)
        camera_layout = camera_card.layout()
        for slot_id in range(1, 5):
            self._add_status_row(
                camera_layout, self.camera_status_labels,
                f"槽位 C{slot_id}", "空闲", "#909399", "#fff", slot_id - 1)
        self._add_status_row(
            camera_layout, self.camera_status_labels,
            "网络连接", "断开", theme.RED, "#fff", 4)
        self._add_log_box(camera_layout, "指令", "ht/cmd/2")
        self._add_log_box(camera_layout, "状态", "ht/status/2")
        layout.addWidget(camera_card)

        robot_card = self._create_status_card("站3 · 机器人", "#6750A4")
        robot_layout = robot_card.layout()
        self._add_status_row(
            robot_layout, self.robot_status_labels,
            "连接状态", "断开", theme.RED, "#fff", 0)
        self._add_log_box(robot_layout, "指令", "ht/cmd/3")
        self._add_log_box(robot_layout, "状态", "ht/status/3")
        layout.addWidget(robot_card)
        layout.addStretch(1)

        self.camera_status_timer = QTimer(self)
        self.camera_status_timer.setInterval(700)
        self.camera_status_timer.timeout.connect(self._refresh_camera_status)
        self.camera_status_timer.start()
        self._refresh_camera_status()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(container)
        return scroll

    def _create_status_card(self, title: str, accent: str) -> QFrame:
        card = QFrame()
        card.setStyleSheet(
            f"QFrame{{background:{theme.CARD}; border:1px solid {theme.LINE};"
            f" border-radius:8px;}}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        title_label = QLabel(title)
        title_label.setStyleSheet(
            f"color:{theme.TXT}; font-size:17px; font-weight:bold;"
            f" border-left:4px solid {accent}; padding-left:9px;"
        )
        layout.addWidget(title_label)
        return card

    def _add_status_row(self, layout, store: dict, name: str, value: str,
                        bg: str, fg: str, index: int):
        row = QWidget()
        row.setStyleSheet(
            f"background:{theme.PANEL if index % 2 else theme.CARD};"
            " border:none; border-radius:5px;"
        )
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(10, 6, 10, 6)
        name_label = QLabel(name)
        name_label.setStyleSheet(
            f"color:{theme.TXT2}; font-size:14px; background:transparent;")
        row_layout.addWidget(name_label)
        row_layout.addStretch(1)
        value_label = QLabel(value)
        value_label.setStyleSheet(self._pill(bg, fg))
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row_layout.addWidget(value_label)
        store[name] = value_label
        layout.addWidget(row)

    def _add_log_box(self, layout, title: str, topic: str):
        label = QLabel(f"{title}日志 · {topic}")
        label.setStyleSheet(
            f"color:{theme.TXT2}; font-size:12px; font-weight:bold;"
            " padding-top:3px;")
        layout.addWidget(label)
        view = HoverLogView()
        view.setStyleSheet(
            f"background:#20252c; color:#e8edf2;"
            f" border:1px solid {theme.LINE}; border-radius:6px;"
            " font-size:11px; padding:5px;")
        self.log_views[topic] = view
        layout.addWidget(view)

    def _refresh_camera_status(self):
        manager = get_production_manager()
        config = get_production_config()
        try:
            active_slot = int(config.get("active_slot", 1))
        except (TypeError, ValueError):
            active_slot = 1
        for slot_id in range(1, 5):
            worker = manager._worker_for_slot(slot_id)
            detecting = bool(
                worker
                and (getattr(worker, "_inference_enabled", False)
                     or getattr(worker, "_qr_enabled", False))
            )
            active = slot_id == active_slot
            if detecting:
                text, bg, fg = "运行中", "#07C160", "#fff"
            elif active:
                text, bg, fg = "空闲", theme.AMBER, "#333"
            else:
                text, bg, fg = "空闲", "#909399", "#fff"
            label = self.camera_status_labels[f"槽位 C{slot_id}"]
            label.setText(text)
            label.setStyleSheet(self._pill(bg, fg))
        connected = self.client.is_connected()
        label = self.camera_status_labels["网络连接"]
        label.setText("已连接" if connected else "断开")
        label.setStyleSheet(self._pill("#07C160" if connected else theme.RED))

    def _create_control_panel(self):
        """
        创建右侧控制面板（两块）

        包含：
        1. 传送带控制区域（上）：停止 / 自动（传感器联动），2 个大按钮
        2. 转盘控制区域（下）：正转 / 反转 / 停止 + [−] 滑块 [+] 速度行

        两个"停止"各归各：传送带停带、转盘停盘，命令不同
        （belt stop / tt stop）

        布局：
        ┌─────────────────────┐
        │ ▌传送带控制          │
        │  [ 停 止 ] [ 自 动 ] │  68px 高 / 22px 字
        ├─────────────────────┤
        │ ▌转盘控制            │
        │  [正转][反转][停止]  │  68px 高 / 22px 字
        │  [−] ▓▓▓░░ [45][%]  │  步进 + 滑块 + 输入框
        └─────────────────────┘
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ---- 传送带控制：停止 / 自动 ----
        belt_group = self._create_status_card("传送带控制", "#576B95")
        belt_group.setMinimumHeight(126)
        belt_row = QHBoxLayout()
        belt_row.setContentsMargins(0, 2, 0, 0)
        belt_row.setSpacing(10)

        # (文字, 背景色, 文字色, 悬停色, MQTT命令)
        belt_buttons = [
            ("停止", theme.RED,   "#fff", theme.RED_D, "belt stop"),
            ("自动", theme.AMBER, "#333", "#e6b000",   "belt auto"),
        ]

        for text, bg, fg, hover, cmd in belt_buttons:
            btn = QPushButton(text)
            btn.setStyleSheet(self._big_btn(bg, fg, hover))
            btn.setMinimumHeight(68)  # 触控主目标
            # lambda c=cmd: 捕获当前 cmd 值，避免闭包陷阱
            btn.clicked.connect(lambda checked, c=cmd: self._send_command(c))
            belt_row.addWidget(btn, stretch=1)  # 两钮等分整行

        belt_group.layout().addLayout(belt_row)
        layout.addWidget(belt_group, stretch=1)

        # ---- 转盘控制：正转/反转/停止 + 速度行 ----
        tt_group = self._create_status_card("转盘控制", theme.AMBER)
        tt_group.setMinimumHeight(232)
        tt_layout = tt_group.layout()
        tt_layout.setSpacing(10)

        # 按钮行：三钮等分
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        tt_buttons = [
            ("正转", theme.ACC,   "#fff", theme.ACC_D, "tt fwd"),
            ("反转", theme.ACC,   "#fff", theme.ACC_D, "tt rev"),
            ("停止", theme.RED,   "#fff", theme.RED_D, "tt stop"),
        ]

        for text, bg, fg, hover, cmd in tt_buttons:
            btn = QPushButton(text)
            btn.setStyleSheet(self._big_btn(bg, fg, hover))
            btn.setMinimumHeight(68)
            btn.clicked.connect(lambda checked, c=cmd: self._send_command(c))
            btn_row.addWidget(btn, stretch=1)

        tt_layout.addLayout(btn_row)

        # 速度行：[−] 滑块 [+] 输入框 %
        slider_layout = QHBoxLayout()
        slider_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        slider_layout.setSpacing(8)

        # 步进按钮：−10%
        btn_minus = QPushButton("−")
        btn_minus.setFixedSize(48, 48)
        btn_minus.setStyleSheet(self._step_btn_style())
        btn_minus.clicked.connect(lambda: self._on_speed_step(-10))
        slider_layout.addWidget(btn_minus)

        # 速度滑块：水平方向，范围 0-100（%），只控转盘；粗槽 12px / 大手柄 24px
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(0, 100)     # 范围：0% 到 100%
        self.speed_slider.setValue(0)          # 初始值：0
        # 值改变时调用 _on_slider_change
        self.speed_slider.valueChanged.connect(self._on_slider_change)
        self.speed_slider.setMinimumHeight(40)  # 触控拖拽区 40px
        self.speed_slider.setStyleSheet(
            f"QSlider::groove:horizontal{{height:12px; background:{theme.LINE};"
            f" border-radius:6px;}}"
            f"QSlider::sub-page:horizontal{{background:{theme.ACC_D}; border-radius:6px;}}"
            f"QSlider::handle:horizontal{{width:24px; height:24px; margin:-6px 0;"
            f" border-radius:12px; background:{theme.ACC};}}"
        )
        slider_layout.addWidget(self.speed_slider, stretch=1)  # stretch=1 占据剩余空间

        # 步进按钮：+10%
        btn_plus = QPushButton("+")
        btn_plus.setFixedSize(48, 48)
        btn_plus.setStyleSheet(self._step_btn_style())
        btn_plus.clicked.connect(lambda: self._on_speed_step(10))
        slider_layout.addWidget(btn_plus)

        # 速度输入框：手动输入 0-100，18px 粗体（保留精确输入）
        self.speed_entry = QLineEdit("0")
        self.speed_entry.setFixedWidth(72)
        self.speed_entry.setAlignment(Qt.AlignmentFlag.AlignCenter)  # 居中对齐
        self.speed_entry.setStyleSheet(
            f"QLineEdit{{background:#ffffff; border:2px solid {theme.LINE};"
            f" border-radius:6px; padding:8px 6px; font-size:18px;"
            f" font-weight:bold; color:#333333;}}"
            f"QLineEdit:focus{{border-color:{theme.ACC};}}"
        )
        # 回车时调用 _on_entry_change
        self.speed_entry.returnPressed.connect(self._on_entry_change)
        slider_layout.addWidget(self.speed_entry)

        # 百分号标签：标明单位是 %
        pct_label = QLabel("%")
        pct_label.setStyleSheet(f"color: {theme.TXT2}; font-size: 16px; font-weight: bold;")
        slider_layout.addWidget(pct_label)

        tt_layout.addLayout(slider_layout)
        layout.addWidget(tt_group, stretch=3)  # 转盘卡片占据控制区主要高度

        # ---- 独立主控程序：只快速发送 run/stop 消息 ----
        main_group = self._create_status_card("主控", "#07C160")
        main_group.setMinimumHeight(108)
        main_layout = main_group.layout()
        main_layout.setSpacing(8)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        self.btn_main_start = QPushButton("启动")
        self.btn_main_start.setStyleSheet(self._big_btn("#07C160", "#fff", "#059c4d"))
        self.btn_main_start.setMinimumHeight(68)
        self.btn_main_start.clicked.connect(self._on_main_start)
        button_row.addWidget(self.btn_main_start, stretch=1)

        self.btn_main_stop = QPushButton("停止")
        self.btn_main_stop.setStyleSheet(self._big_btn(theme.RED, "#fff", theme.RED_D))
        self.btn_main_stop.setMinimumHeight(68)
        self.btn_main_stop.clicked.connect(self._on_main_stop)
        button_row.addWidget(self.btn_main_stop, stretch=1)
        main_layout.addLayout(button_row)

        layout.addWidget(main_group, stretch=1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(widget)
        return scroll

    def _on_main_start(self):
        """向独立主控发送启动和 GUI 当前速度，不直接控制设备。"""
        if not self.client.is_connected():
            self.signals.log_message.emit("主控启动失败：MQTT 未连接")
            return
        speed = int(self.speed_slider.value())
        if self.client.send_main_command("run", speed):
            self.signals.log_message.emit(f"→ ht/cmd/0: run {speed}")

    def _on_main_stop(self):
        """向独立主控发送停止，由主控联动机器人和相机。"""
        if not self.client.is_connected():
            self.signals.log_message.emit("主控停止失败：MQTT 未连接")
            return
        if self.client.send_main_command("stop"):
            self.signals.log_message.emit("→ ht/cmd/0: stop")

    # ============ 连接逻辑 ============
    def _on_connect_clicked(self):
        """
        连接按钮点击事件处理
        
        逻辑：
        1. 如果已连接 → 断开连接
        2. 如果未连接 → 尝试连接
        
        为什么使用后台线程？
        - MQTT 连接可能耗时较长（网络延迟）
        - 如果在主线程执行，会阻塞 UI，导致界面卡顿
        - 使用 threading.Thread 在后台执行，保持 UI 响应
        """
        # 如果已连接，则断开
        if self.client.is_connected():
            disconnect_shared()  # 断开全局 MQTT 连接
            self._update_connection_ui(False)  # 更新 UI 状态
            self.signals.log_message.emit("手动断开连接")
            return

        # 获取输入的 Broker 地址和端口
        broker = self.broker_entry.text().strip()
        port_str = self.port_entry.text().strip()
        if not broker:
            QMessageBox.warning(self, "提示", "请输入Broker地址")
            return

        # 禁用连接按钮，防止重复点击
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("连接中...")

        # 定义连接函数（在后台线程执行）
        def do_connect():
            try:
                self.signals.log_message.emit(f"正在连接 {broker}:{port_str} ...")
                # 调用全局连接函数
                result = connect_shared(
                    broker=broker,
                    port=int(port_str) if port_str else 1883  # 默认端口 1883
                )
                if result:
                    # 连接成功，发射 connected 信号
                    self.signals.connected.emit()
                else:
                    # 连接失败，发射 connect_failed 信号
                    self.signals.connect_failed.emit(f"{broker}:{port_str}")
            except Exception:
                # 连接异常，发射 connect_failed 信号
                self.signals.connect_failed.emit(f"{broker}:{port_str}")

        # 启动后台线程执行连接
        # daemon=True: 主程序退出时线程自动结束
        threading.Thread(target=do_connect, daemon=True).start()

    def _on_connected(self):
        """
        连接成功后的处理
        
        功能：
        1. 更新 UI 显示连接状态
        2. 刷新网络连接行（从 retain 缓存读主控存活状态）
        
        状态获取方式（无轮询）：
        - 主控状态一变就主动推 topic_sta（QoS1 + retain），GUI 收到即显示
        - 连接/重连时 broker 自动补发 retain 快照，立即恢复画面
        """
        self._update_connection_ui(True)  # 更新 UI 为已连接状态
        self.btn_connect.setEnabled(True)  # 重新启用连接按钮
        self.signals.log_message.emit("Connected!")

    def _on_connect_failed(self, addr):
        """
        连接失败后的处理
        
        参数：
            addr: 连接地址（IP:端口）
        
        功能：
        1. 恢复连接按钮状态
        2. 显示错误对话框，询问是否重试
        """
        # 恢复连接按钮状态
        self.btn_connect.setText("连接设备")
        self.btn_connect.setStyleSheet(self._connect_btn_style(False))
        self.btn_connect.setEnabled(True)

        # 显示错误对话框
        reply = QMessageBox.question(
            self, "连接失败",
            f"无法连接到 {addr}\n\n是否重试？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes  # 默认选中"是"
        )
        if reply == QMessageBox.StandardButton.Yes:
            # 用户选择重试，再次尝试连接
            self._on_connect_clicked()
        else:
            # 用户取消，记录日志
            self.signals.log_message.emit(f"连接失败，已取消：{addr}")

    def _on_disconnected(self):
        """
        连接断开后的处理
        
        功能：
        1. 更新 UI 显示断开状态
        2. 重新启用连接按钮
        
        调用场景：
        - 用户手动点击"断开"按钮
        - 网络异常导致连接断开
        """
        self._update_connection_ui(False)  # 更新 UI 为断开状态
        self.btn_connect.setEnabled(True)  # 重新启用连接按钮
        self.signals.log_message.emit("连接断开")

    def _update_connection_ui(self, connected):
        """
        更新连接相关的 UI 显示
        
        参数：
            connected: 连接状态（True=已连接，False=未连接）
        
        更新内容：
        1. 顶栏连接状态标签（上位机 ↔ Broker）
        2. 系统状态面板的"网络连接"→ 走 _refresh_network_status()
           （那里显示的是 主控 ↔ Broker 的存活状态，两者语义不同）
        3. 连接按钮的文字和颜色
        """
        if connected:
            # 已连接状态
            self.lbl_conn.setText("● 已连接")
            self.lbl_conn.setStyleSheet(
                f"color: #07C160; font-size: 15px; font-weight: bold; border: none;"
            )
            # 按钮变为"断开"，红色
            self.btn_connect.setText("断开")
            self.btn_connect.setStyleSheet(self._connect_btn_style(True))
        else:
            # 未连接状态
            self.lbl_conn.setText("● 未连接")
            self.lbl_conn.setStyleSheet(
                f"color: {theme.RED}; font-size: 15px; font-weight: bold; border: none;"
            )
            # 按钮变为"连接设备"，绿色
            self.btn_connect.setText("连接设备")
            self.btn_connect.setStyleSheet(self._connect_btn_style(False))

        # 网络连接行：主控与 Broker 的存活状态（本地断开则必然显示断开）
        self._refresh_network_status()
        self._refresh_main_status()

    def _on_status(self, data):
        """
        状态推送回调（MQTT 网络线程中执行，不能碰 UI）

        参数：
            data: 板子主动推来的状态字典 {"belt", "tt", "speed", "sensor"}

        转发成 status_update 信号 → _update_display 显示（无轮询，收到即显）
        """
        self.signals.status_update.emit(data)

    def _on_msg_log(self, topic, payload):
        """
        通用消息日志回调（MQTT 网络线程中执行，不能碰 UI）

        参数：
            topic: 消息话题（ht/status/1、ht/cmd/2、ht/avail/<id>...）
            payload: 消息内容（文本）

        转发成 msg_log 信号 → 日志行显示该话题最新一条
        """
        self.signals.msg_log.emit(topic, f"← {payload}")

    def _on_tx_log(self, topic, payload):
        """发送方向消息也进入对应 CMD/STATUS 日志卡片。"""
        self.signals.msg_log.emit(topic, f"→ {payload}")

    def _on_msg_log_update(self, topic, payload):
        """
        消息日志槽函数（主线程）：更新系统状态面板的日志行

        规则：
        - ht/status/1、ht/cmd/2 → 直接显示内容
        - ht/avail/<id> → 显示 "id: 内容"（一条通配符订阅混着所有设备）
        - 超过 40 字符截断（JSON 状态会很长）
        """
        view = self.log_views.get(topic)
        if view is not None:
            view.append_line(payload.strip().replace("\n", " "))

    def _on_avail(self, device_id, state):
        """
        设备存活回调（MQTT 网络线程中执行，不能碰 UI）

        参数：
            device_id: 设备号（"1"=传送带板）
            state: "online" / "offline"

        只做一件事：转发成 Qt 信号，交回主线程处理
        """
        self.signals.avail_update.emit(device_id, state)

    def _on_avail_update(self, device_id, state):
        """
        存活状态槽函数（主线程）

        参数：
            device_id: 设备号
            state: "online" / "offline"

        设备号 0 是独立主控，设备号 1 是传送带控制板。
        """
        if device_id == "0":
            self._refresh_main_status()
            self.signals.log_message.emit(f"独立主控存活: {state}")
            return
        if device_id == "3":
            self._refresh_robot_status()
            self.signals.log_message.emit(f"机器人存活: {state}")
            return
        if device_id != self.AVAIL_DEVICE:
            return
        self.signals.log_message.emit(f"传送带控制板存活: {state}")
        self._refresh_network_status()

    def _refresh_network_status(self):
        """
        刷新系统状态面板的"网络连接"行

        语义：传送带控制板是否真的连着 Broker
        = 上位机自己连着 Broker 且 收到过主控的 online（retain/遗嘱）
        """
        online = (
            self.client.is_connected()
            and self.client.get_avail(self.AVAIL_DEVICE) == "online"
        )
        lbl = self.status_labels["网络连接"]
        if online:
            lbl.setText("已连接")
            lbl.setStyleSheet(self._pill("#07C160"))
        else:
            lbl.setText("断开")
            lbl.setStyleSheet(self._pill(theme.RED))
        self._refresh_camera_status()
        self._refresh_robot_status()

    def _refresh_main_status(self):
        """显示独立主控 ht/avail/0 的在线状态。"""
        online = (
            self.client.is_connected()
            and self.client.get_avail("0") == "online"
        )
        label = self.main_status_labels["连接状态"]
        label.setText("已连接" if online else "断开")
        label.setStyleSheet(self._pill("#07C160" if online else theme.RED))

    def _refresh_robot_status(self):
        """显示机器人站 ht/avail/3 的在线状态。"""
        online = (
            self.client.is_connected()
            and self.client.get_avail("3") == "online"
        )
        label = self.robot_status_labels["连接状态"]
        label.setText("已连接" if online else "断开")
        label.setStyleSheet(self._pill("#07C160" if online else theme.RED))

    # ============ 状态更新显示 ============
    def _update_display(self, data):
        """
        更新状态显示
        
        参数：
            data: 传送带控制板主动推来的状态字典，包含：
                - belt: 传送带 (0=停止, 1=自动)
                - tt: 转盘 (0=停止, 1=正转, 2=反转)
                - speed: 转盘速度 (0-100, %)，同步滑块/输入框显示
                - sensor: 光纤传感器 (0=检测到, 1=未检测)
        
        优化：只更新变化的字段，避免不必要的 UI 刷新
        
        数据流向（push，无轮询）：
        1. 板子状态一变，主动 publish ht/status/1（QoS1 + retain）
        2. MQTT 网络线程收到 → _on_status 转发信号
        3. 此槽函数被调用，更新 UI
        （连接/重连时 broker 补发 retain 快照，同样走这条路恢复显示）
        """
        old = self.current_data  # 保存旧数据，用于对比
        self.current_data = data  # 更新为新数据

        # 提取各个状态值
        belt   = data.get("belt", 0)
        tt     = data.get("tt", 0)
        speed  = data.get("speed", 0)
        sensor = data.get("sensor", 0)

        # 传送带状态变化 → 更新胶囊
        if belt != old.get("belt"):
            belt_text, color = self.controller.get_belt_text(belt)
            self.status_labels["传送带运行状态"].setText(belt_text)
            fg = "#333333" if color.upper() == "#FFC300" else "#fff"  # 亮底用深字
            self.status_labels["传送带运行状态"].setStyleSheet(self._pill(color, fg))

        # 转盘状态变化 → 更新胶囊
        if tt != old.get("tt"):
            tt_text, color = self.controller.get_tt_text(tt)
            self.status_labels["转盘"].setText(tt_text)
            fg = "#333333" if color.upper() == "#FFC300" else "#fff"
            self.status_labels["转盘"].setStyleSheet(self._pill(color, fg))

        # 如果转盘速度变化，同步转盘控制的滑块和输入框
        if speed != old.get("speed"):
            # 设置 slider_updating=True，防止触发 valueChanged 信号
            self.slider_updating = True
            self.speed_slider.setValue(speed)  # 更新滑块
            self.speed_entry.setText(str(speed))  # 更新输入框
            self.slider_updating = False

        # 如果传感器状态变化，更新胶囊
        if sensor != old.get("sensor"):
            sensor_text, sensor_color = self.controller.get_sensor_text(sensor)
            self.status_labels["传送带末端检测"].setText(sensor_text)
            # 用状态色当胶囊底色（检测到=红，未检测=深灰）
            self.status_labels["传送带末端检测"].setStyleSheet(self._pill(sensor_color))

    # ============ 交互逻辑 ============
    def _on_slider_change(self, value):
        """
        速度滑块值改变时的处理
        
        参数：
            value: 滑块的新值 (0-100, %)
        
        功能：
        1. 同步更新速度输入框
        2. 发送速度命令到主控（speed N）
        
        为什么需要 slider_updating 标志？
        - 程序更新滑块时会触发 valueChanged 信号
        - 如果不跳过，会导致循环调用
        - 例如：程序设置值 → 触发信号 → 发送命令 → 更新值 → 触发信号...
        """
        # 如果是程序正在更新滑块，跳过此事件
        if self.slider_updating:
            return
        
        # 同步更新输入框显示
        self.speed_entry.setText(str(value))
        
        # 发送转盘速度命令
        cmd = self.controller.get_speed_command(value)
        self._send_command(cmd)

    def _on_speed_step(self, delta):
        """
        速度步进按钮（− / +）处理：以 10% 为步长调整并发送
        
        参数：
            delta: 步长，-10 或 +10
        
        为什么需要步进按钮？
        - 触屏上打字是最差交互，滑块又难精确
        - [−]/[+] 粗调 + 输入框精调，三种方式并存
        """
        val = self.controller.clamp_speed(self.speed_slider.value() + delta)
        # 防止循环触发（setValue 会触发 valueChanged → _on_slider_change）
        self.slider_updating = True
        self.speed_slider.setValue(val)
        self.speed_entry.setText(str(val))
        self.slider_updating = False
        # 手动发送速度命令
        self._send_command(self.controller.get_speed_command(val))

    def _on_entry_change(self):
        """
        速度输入框回车时的处理
        
        功能：
        1. 获取输入框的值
        2. 验证并限制在有效范围内 (0-100)
        3. 同步更新滑块
        4. 发送速度命令到主控（speed N）
        
        clamp_speed() 方法：
        - 将字符串转换为整数
        - 限制在 0-100 范围内
        - 如果输入无效，返回当前速度值
        """
        try:
            # 获取并验证输入值
            val = self.controller.clamp_speed(self.speed_entry.text())
            
            # 防止循环触发
            self.slider_updating = True
            self.speed_slider.setValue(val)  # 同步更新滑块
            self.speed_entry.setText(str(val))  # 确保输入框显示正确值
            self.slider_updating = False
            
            # 发送转盘速度命令
            cmd = self.controller.get_speed_command(val)
            self._send_command(cmd)
        except ValueError:
            # 输入无效，恢复为当前速度值
            self.speed_entry.setText(str(self.current_data.get("speed", 0)))

    def _send_command(self, cmd):
        """
        发送 MQTT 命令到主控
        
        参数：
            cmd: 要发送的命令字符串（如 "tt fwd", "belt stop", "speed 45"）
        
        功能：
        1. 在后台线程发送命令（避免阻塞 UI）
        2. 记录发送和接收的消息到日志
        3. 如果是 'status' 命令，解析响应并更新状态显示
        
        为什么使用后台线程？
        - MQTT 发送/接收可能阻塞（网络延迟）
        - 保持 UI 响应性
        """
        def do_send():
            # 记录发送的消息
            self.signals.log_message.emit(f"→ {cmd}")
            
            # 发送命令并获取响应
            response = self.client.send(cmd)
            
            # 如果没有响应，可能是连接断开
            if response is None:
                if not self.client.is_connected():
                    self.signals.disconnected.emit()  # 发射断开信号
                return
            
            # 记录接收的响应
            self.signals.log_message.emit(f"← {response}")
            
            # 如果是 status 命令，解析响应并更新状态
            if cmd.strip() == 'status':
                try:
                    import json
                    data = json.loads(response)  # 解析 JSON
                    self.signals.status_update.emit(data)  # 发射状态更新信号
                except Exception:
                    pass  # JSON 解析失败，忽略

        # 启动后台线程执行发送
        threading.Thread(target=do_send, daemon=True).start()

    # ============ BasePage 生命周期 ============
    def on_show(self):
        """
        页面显示时调用（BasePage 接口方法）
        
        调用场景：
        - 从其他页面切换到此页面
        - 应用程序启动时
        """
        # 无需额外操作（连接是全局共用的）

    def on_hide(self):
        """
        页面隐藏时调用（BasePage 接口方法）
        
        调用场景：
        - 切换到其他页面
        - 应用程序退出时
        
        功能：
        - 无需清理轮询（已无轮询）；不断开 MQTT 连接（连接是全局共用的）
        
        注意：MQTT 连接是全局的，切换页面时不断开
        """
        pass

    def save_state(self):
        """
        保存页面状态（BasePage 接口方法）
        
        功能：预留接口，当前未实现
        用途：可用于保存用户设置（如窗口大小、最后连接的地址等）
        """
        pass
