"""
检测结果列表组件（产线控制专用）
===============================
职责：以表格形式实时显示YOLO检测结果，支持以下功能：
- RGB模式：扫码结果累积显示（序号+码内容，扫到的码保持，切槽时清空）
- 深度模式：11列显示（序号、类别、颜色、规格、置信度、X、Y、距离(mm)、HSV、像素数、角度°）
  ——颜色/规格=标定分类（命中显示名字，未命中"-"），恒黑字无特殊色
  ——HSV/像素数/距离仅深度相机显示；RGB相机只显示二维码内容，互斥不共存
- 深度检测每帧完全替换数据；扫码结果累积去重，最多10条（滚动顶最旧）
- 二维码内容高亮显示（绿色背景）；标定选中行整行浅绿高亮（selectRow）
- 序号 = det["seq"]（与预览框 ID、标定点选同一套 conf 排序编号）
- 支持深度相机模式切换
"""
from typing import List, Dict, Any

from PyQt6.QtWidgets import (
    QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QBrush


class DetectionList(QTableWidget):
    """
    产线控制检测结果列表
    继承自QTableWidget，以表格形式显示YOLO检测结果
    """

    # RGB模式列头定义（扫码模式：序号 + 二维码内容，两列）
    HEADERS_RGB = ["#", "二维码"]
    # 深度模式列头定义（类别右加「颜色」「规格」两列=标定分类；
    # 末四列为距离/HSV/像素数/角度；深度相机不显示二维码）
    HEADERS_DEPTH = ["#", "类别", "颜色", "规格", "置信度", "X", "Y",
                     "距离(mm)", "HSV", "像素数", "角度°"]
    MAX_DETS = 10  # 最多显示的检测结果数量

    def __init__(self, parent=None):
        """初始化检测结果列表"""
        super().__init__(parent)

        self._depth_mode = False  # 深度模式标志
        self._setup_columns(self.HEADERS_RGB)  # 默认使用RGB模式列头

        # 设置表格样式（白色背景、灰色边框、交替行背景色）
        self.setStyleSheet("""
            QTableWidget {
                background-color: #ffffff;
                alternate-background-color: #f8f8f8;
                border: 1px solid #999999;
                border-radius: 4px;
                gridline-color: #999999;
                font-size: 10px;
            }
            QHeaderView::section {
                background-color: #f0f0f0;
                border: none;
                border-right: 1px solid #e0e0e0;
                border-bottom: 1px solid #e0e0e0;
                padding: 6px;
                font-weight: bold;
                color: #333333;
            }
            QTableWidget::item:selected {
                background-color: #e8f5e9;
                color: #07C160;
            }
        """)

        # 标定选中行高亮：整行选中（QSS 已有浅绿底绿字 item:selected 样式）
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        # 初始化为空表格
        self.setRowCount(0)

    def _setup_columns(self, headers: list):
        """设置表格列头和列宽调整模式"""
        self.setColumnCount(len(headers))  # 设置列数
        self.setHorizontalHeaderLabels(headers)  # 设置列标题
        header = self.horizontalHeader()
        # 设置列宽调整模式
        for i in range(len(headers)):
            if i == 0:
                # 第一列（序号）：根据内容自适应宽度
                header.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
            elif i == len(headers) - 1:
                # 最后一列（二维码）：拉伸填充剩余空间
                header.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch)
            else:
                # 其他列：根据内容自适应宽度
                header.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)

    def set_depth_mode(self, enabled: bool):
        """
        切换深度模式
        启用时增加距离(mm)列，禁用时隐藏该列
        """
        if self._depth_mode == enabled:
            return  # 状态未变化，直接返回
        self._depth_mode = enabled
        # 根据模式选择对应的列头
        headers = self.HEADERS_DEPTH if enabled else self.HEADERS_RGB
        self._setup_columns(headers)

    def update_detections(self, detections: List[Dict[str, Any]],
                          qr_bindings: Dict[int, str] = None):
        """
        替换整帧检测结果（每帧完全刷新）
        detections: 检测结果列表，每个元素包含：
            - bbox: [x1, y1, x2, y2] 边界框坐标
            - conf: 置信度分数
            - cls: 类别ID
            - cls_name: 类别名称
            - depth_mm: 深度值（毫米，仅深度模式）
        qr_bindings: 二维码绑定映射 {检测索引: 二维码内容}
        """
        if qr_bindings is None:
            qr_bindings = {}

        # RGB 列表只由 update_qr_results（delivered 快照）驱动——这里忽略
        if not self._depth_mode:
            return

        # 如果没有检测结果，清空表格（含标定高亮残留）
        if not detections:
            self.clearSelection()
            self.setRowCount(0)
            return

        # page 已按 conf 降序排好并写入 seq——这里不再重排，行号直接对应 seq-1
        shown = detections[:self.MAX_DETS]
        self.setRowCount(len(shown))  # 设置行数

        # 填充表格数据
        for i, det in enumerate(shown):
            bbox = det.get("bbox", [0, 0, 0, 0])
            # 计算边界框中心点坐标
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            conf = det.get("conf", 0)  # 置信度
            cls_name = det.get("cls_name", str(det.get("cls", 0)))  # 类别名称
            qr_content = qr_bindings.get(i, "")  # 绑定的二维码内容（page 已重映射键）
            depth_mm = det.get("depth_mm", -1)  # 深度值

            # 根据模式构建不同的列数据
            if self._depth_mode:
                # 深度模式：11列（颜色/规格=标定分类；末四列距离/HSV/面积/角度）
                depth_text = f"{depth_mm}" if depth_mm > 0 else "N/A"  # 无效深度显示N/A
                angle = det.get("angle")
                angle_text = f"{angle:.1f}" if angle is not None else "N/A"
                color = det.get("color") or ""
                spec = det.get("spec") or ""
                seq = det.get("seq", i + 1)
                items = [
                    QTableWidgetItem(str(seq)),        # 序号=seq（与框ID/点选同源）
                    QTableWidgetItem(cls_name),        # 类别
                    QTableWidgetItem(color or "-"),    # 颜色（命中名/未命中-，黑字）
                    QTableWidgetItem(spec or "-"),     # 规格（自定义名/未命中-，黑字）
                    QTableWidgetItem(f"{conf:.3f}"),   # 置信度（3位小数）
                    QTableWidgetItem(str(cx)),         # X坐标
                    QTableWidgetItem(str(cy)),         # Y坐标
                    QTableWidgetItem(depth_text),      # 深度值
                    QTableWidgetItem(str(det.get("hsv", "N/A"))),   # 框内HSV中位数
                    QTableWidgetItem(str(det.get("px_area", ""))),  # 旋转矩形面积（贴合斜物）
                    QTableWidgetItem(angle_text),      # 主轴角 0~90（0=正放）
                ]
            else:
                # RGB模式：6列
                items = [
                    QTableWidgetItem(str(i + 1)),  # 序号
                    QTableWidgetItem(cls_name),     # 类别
                    QTableWidgetItem(f"{conf:.3f}"), # 置信度
                    QTableWidgetItem(str(cx)),      # X坐标
                    QTableWidgetItem(str(cy)),      # Y坐标
                    QTableWidgetItem(qr_content),   # 二维码内容
                ]

            # 设置所有单元格居中对齐
            for idx, item in enumerate(items):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.setItem(i, idx, item)

            # 二维码内容高亮显示（绿色背景+白色文字）——仅RGB模式有二维码列
            if not self._depth_mode and qr_content:
                qr_item = self.item(i, 5)
                if qr_item:
                    # 深绿色背景（#186D3F）
                    qr_item.setBackground(QBrush(QColor(0x18, 0x6D, 0x3F)))
                    qr_item.setForeground(QBrush(QColor(255, 255, 255)))

    def is_depth_mode(self) -> bool:
        """当前列表是否深度模式（page 判断用哪个更新入口）"""
        return self._depth_mode

    def update_qr_results(self, qr_results: List[Dict[str, Any]]):
        """扫码模式专用：显示"当前画面已扫出的码"快照（跟画面同步，画面变自动清空）。

        数据源=解码线程的 delivered 快照，不是事件流（码是事件式交付，事件流刷会闪失）。
        深度模式下忽略（深度列表由 update_detections 填充）。
        """
        if self._depth_mode:
            return
        rows = [qr for qr in qr_results if qr.get("content")][:self.MAX_DETS]
        self.setRowCount(len(rows))
        for i, qr in enumerate(rows):
            idx_item = QTableWidgetItem(str(i + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setItem(i, 0, idx_item)
            item = QTableWidgetItem(qr["content"])
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setItem(i, 1, item)

    def clear_all(self):
        """清空表格所有内容（含标定选中高亮）"""
        self.clearSelection()
        self.setRowCount(0)
