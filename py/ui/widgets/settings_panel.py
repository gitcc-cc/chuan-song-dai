"""
产线设置面板
============
悬浮在预览 view 右缘的设置 UI（点工具栏「⚙ 设置」开关）。
样式与 CalibPanel 完全同款：深底黄框、固定宽 380、内部滚动。
父控件挂 CameraView（与标定面板同款），贴 view 右上角。

职责：
- 横幅「产线设置」+ 关闭
- 承载页面塞进来的设置内容（检测区域 / 模型 / 槽位参数）
- 定位贴预览 view 右缘（由 CameraView._position_settings_panel 处理）
"""
from PyQt6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QWidget
)
from PyQt6.QtCore import Qt, pyqtSignal


class SettingsPanel(QFrame):
    """产线设置侧板（与 CalibPanel 同款视觉）。"""

    close_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsPanel")
        # 与 calib_panel.py 完全同一套 QSS（深底 + 黄边 + 深色控件）
        # #settingsPanel QWidget/QGroupBox 压掉 page_qss 的浅色级联
        # （page 有 QWidget{#f5f5f5} / QGroupBox{#fff}，不压会整块发白）
        self.setStyleSheet("""
            #settingsPanel {
                background: rgba(20, 24, 32, 230);
                border: 2px solid #ffdc00;
                border-radius: 8px;
            }
            #settingsPanel QWidget {
                background-color: transparent;
                color: #eee;
            }
            #settingsPanel QGroupBox {
                background: transparent;
                color: #ffdc00; font-weight: bold; font-size: 12px;
                border: 1px solid #4a5568; border-radius: 6px;
                margin-top: 8px; padding-top: 8px;
            }
            #settingsPanel QGroupBox::title {
                subcontrol-origin: margin; left: 10px; padding: 0 4px;
            }
            #settingsPanel QScrollArea {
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
            QLabel#hint { color: #8f8; font-size: 12px; }
            QLabel#muted { color: #999; font-size: 11px; }
            QPushButton {
                background: #2d3748; color: #eee; border: 1px solid #4a5568;
                border-radius: 4px; padding: 5px 12px; font-size: 12px;
            }
            QPushButton:hover { background: #3d4a5c; }
            QPushButton:disabled { color: #777; background: #222; }
            QPushButton#closeBtn {
                background: #c53030; border-color: #e53e3e; font-weight: bold;
            }
            QPushButton#closeBtn:hover { background: #e53e3e; }
            QPushButton#primaryBtn {
                background: #2b6cb0; border-color: #3182ce; font-weight: bold;
            }
            QPushButton#primaryBtn:hover { background: #3182ce; }
            QComboBox, QSpinBox, QLineEdit {
                background: #1a202c; color: #eee;
                border: 1px solid #4a5568; border-radius: 4px;
                padding: 2px 6px; font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background: #1a202c; color: #eee;
                selection-background-color: #3182ce;
            }
            QScrollBar:vertical {
                background: #1a202c; width: 10px; margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #4a5568; border-radius: 5px; min-height: 30px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            QSlider::groove:horizontal {
                background: #1a202c; height: 4px; border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #4a5568; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #ffdc00; width: 12px; margin: -5px 0;
                border-radius: 6px;
            }
            QCheckBox { color: #eee; }
            QCheckBox::indicator {
                width: 14px; height: 14px;
                border: 1px solid #4a5568; border-radius: 3px;
                background: #1a202c;
            }
            QCheckBox::indicator:checked {
                background: #ffdc00; border-color: #ffdc00;
            }
        """)
        self.setFixedWidth(380)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 横幅 + 关闭（结构同 CalibPanel 顶栏）
        top = QHBoxLayout()
        top.setContentsMargins(10, 8, 10, 0)
        top.setSpacing(6)
        banner = QLabel("● 产线设置")
        banner.setObjectName("banner")
        top.addWidget(banner, 1)
        btn_close = QPushButton("关闭")
        btn_close.setObjectName("closeBtn")
        btn_close.clicked.connect(self.close_requested.emit)
        top.addWidget(btn_close)
        outer.addLayout(top)

        # 内容滚动区：page 往 content_layout 里塞控件
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        inner.setObjectName("settingsInner")
        self.content_layout = QVBoxLayout(inner)
        self.content_layout.setContentsMargins(10, 8, 10, 10)
        self.content_layout.setSpacing(8)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        self._scroll = scroll

    def add_content(self, widget):
        """页面把设置内容控件挂进来。"""
        self.content_layout.addWidget(widget)

    def add_stretch(self):
        self.content_layout.addStretch()
