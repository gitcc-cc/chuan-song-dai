"""订单信息页：展示站0主控的分步状态和最终入库结果。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.mqtt_shared import get_shared_mqtt
from ui import theme


class OrderStore:
    def __init__(self, path: Path):
        self.path = path
        self.orders: dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.orders = {
                    str(key): value
                    for key, value in data.items()
                    if isinstance(value, dict)
                }
                for order in self.orders.values():
                    order.pop("warehouse_name", None)
        except (OSError, ValueError):
            self.orders = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.orders, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def update(self, data: dict) -> dict:
        task_id = str(data.get("task_id") or "").strip()
        if not task_id:
            return {}
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        order = self.orders.setdefault(task_id, {
            "task_id": task_id,
            "status": "空闲",
            "color": "待检测",
            "size": "待检测",
            "codes": ["待检测"],
            "position": None,
            "angle": None,
            "warehouse": None,
            "updated_at": now,
            "history": [],
        })
        for key in (
            "status", "color", "size", "position", "angle",
            "warehouse",
        ):
            if key in data and data[key] is not None:
                order[key] = data[key]
        order.pop("warehouse_name", None)
        if "codes" in data:
            codes = data.get("codes") or []
            order["codes"] = [str(item) for item in codes]
        order["updated_at"] = now
        status = str(data.get("status") or "")
        if status and (not order["history"] or order["history"][-1].get("status") != status):
            order["history"].append({"time": now, "status": status})
        self.save()
        return order

    def clear(self) -> None:
        self.orders = {}
        self.save()


class OrderPage(QWidget):
    order_received = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.store = OrderStore(
            Path(__file__).resolve().parents[2] / "config" / "order_history.json"
        )
        self.order_received.connect(self._on_order_received)
        get_shared_mqtt().set_main_status_callback(self.order_received.emit)
        self._build_ui()
        self._refresh_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        title = QLabel("订单信息")
        title.setStyleSheet(
            f"color:{theme.TXT}; font-size:24px; font-weight:bold;"
        )
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.clear_button = QPushButton("清空订单")
        self.clear_button.setFixedHeight(42)
        self.clear_button.setStyleSheet(
            f"QPushButton{{background:{theme.RED}; color:#fff; border:none;"
            f" border-radius:7px; padding:8px 18px; font-size:14px;"
            " font-weight:bold;}"
            f"QPushButton:hover{{background:{theme.RED_D};}}"
        )
        self.clear_button.clicked.connect(self._clear_orders)
        title_row.addWidget(self.clear_button)
        root.addLayout(title_row)

        self.summary_labels: dict[str, QLabel] = {}
        summary_row = QHBoxLayout()
        summary_row.setSpacing(10)
        for key, label, color in (
            ("total", "总订单", theme.ACC),
            ("done", "已完成", "#07C160"),
            ("A0", "A0 红色小", "#e74c3c"),
            ("A1", "A1 红色大", "#e67e22"),
            ("B0", "B0 蓝色小", "#3498db"),
            ("B1", "B1 蓝色大", "#8e44ad"),
            ("G10", "人工复检", "#909399"),
        ):
            card = QFrame()
            card.setStyleSheet(
                f"QFrame{{background:{theme.CARD}; border:1px solid {theme.LINE};"
                " border-radius:8px;}"
            )
            layout = QVBoxLayout(card)
            layout.setContentsMargins(12, 9, 12, 9)
            name = QLabel(label)
            name.setStyleSheet(f"color:{theme.TXT2}; font-size:12px;")
            value = QLabel("0")
            value.setStyleSheet(
                f"color:{color}; font-size:22px; font-weight:bold;"
            )
            layout.addWidget(name)
            layout.addWidget(value)
            self.summary_labels[key] = value
            summary_row.addWidget(card, stretch=1)
        root.addLayout(summary_row)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                "订单号", "当前状态", "颜色", "大小规格",
                "位置(px)", "角度(°)", "二维码", "入库信息", "更新时间",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet(
            f"QTableWidget{{background:{theme.CARD}; border:1px solid {theme.LINE};"
            f" border-radius:8px; color:{theme.TXT}; gridline-color:{theme.LINE};}}"
            "QHeaderView::section{background:#e9eef5; color:#333; padding:8px;"
            " border:none; border-bottom:1px solid #ccd4df; font-weight:bold;}"
            "QTableWidget::item{padding:7px;}"
        )
        self.table.itemSelectionChanged.connect(self._show_selected_history)
        root.addWidget(self.table, stretch=1)

        history_label = QLabel("状态流水")
        history_label.setStyleSheet(
            f"color:{theme.TXT2}; font-size:13px; font-weight:bold;"
        )
        root.addWidget(history_label)
        self.history_view = QTextEdit()
        self.history_view.setReadOnly(True)
        self.history_view.setFixedHeight(110)
        self.history_view.setStyleSheet(
            f"QTextEdit{{background:#20252c; color:#e8edf2;"
            f" border:1px solid {theme.LINE}; border-radius:7px; padding:8px;}}"
        )
        root.addWidget(self.history_view)

    def on_show(self) -> None:
        self._refresh_table()

    def on_hide(self) -> None:
        pass

    def _on_order_received(self, data: dict) -> None:
        order = self.store.update(data)
        if order:
            self._refresh_table(select_task=order.get("task_id"))

    def _clear_orders(self) -> None:
        if not self.store.orders:
            return
        reply = QMessageBox.question(
            self,
            "清空订单",
            "确定清空全部订单记录吗？\n订单号计数不会重置。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.store.clear()
        self._refresh_table()
        self.history_view.clear()

    def _refresh_table(self, select_task: str = None) -> None:
        orders = sorted(
            self.store.orders.values(),
            key=lambda item: str(item.get("task_id", "")),
            reverse=True,
        )
        self.table.setRowCount(len(orders))
        selected_row = -1
        for row, order in enumerate(orders):
            warehouse = str(order.get("warehouse") or "")
            warehouse_text = "人工复检库" if warehouse == "G10" else warehouse
            position = order.get("position") or {}
            x = position.get("x")
            y = position.get("y")
            position_text = f"({x}, {y})" if x is not None and y is not None else "-"
            angle = order.get("angle")
            try:
                angle_text = f"{float(angle):.1f}" if angle is not None else "-"
            except (TypeError, ValueError):
                angle_text = "-"
            values = [
                order.get("task_id", ""),
                order.get("status", ""),
                order.get("color", ""),
                order.get("size", ""),
                position_text,
                angle_text,
                "、".join(order.get("codes", []) or []),
                warehouse_text,
                order.get("updated_at", ""),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setData(Qt.ItemDataRole.UserRole, order.get("task_id"))
                if col == 1:
                    item.setForeground(self._status_color(str(value)))
                self.table.setItem(row, col, item)
            if order.get("task_id") == select_task:
                selected_row = row
        self._refresh_summary()
        if 0 <= selected_row < self.table.rowCount():
            self.table.selectRow(selected_row)
        elif self.table.rowCount():
            self._show_history_for(orders[0])

    def _refresh_summary(self) -> None:
        orders = list(self.store.orders.values())
        counts = {"total": len(orders), "done": 0, "A0": 0, "A1": 0, "B0": 0, "B1": 0, "G10": 0}
        for order in orders:
            if order.get("status") == "入库完成":
                counts["done"] += 1
            warehouse = str(order.get("warehouse") or "")
            if warehouse in counts:
                counts[warehouse] += 1
        for key, label in self.summary_labels.items():
            label.setText(str(counts.get(key, 0)))

    def _show_selected_history(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 0)
        task_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        order = self.store.orders.get(str(task_id))
        if order:
            self._show_history_for(order)

    def _show_history_for(self, order: dict) -> None:
        lines = [
            f"{entry.get('time', '')}  {entry.get('status', '')}"
            for entry in order.get("history", [])
        ]
        self.history_view.setPlainText(
            f"订单 {order.get('task_id', '')}\n" + "\n".join(lines)
        )

    @staticmethod
    def _status_color(status: str):
        from PyQt6.QtGui import QBrush, QColor
        if "完成" in status:
            return QBrush(QColor("#07C160"))
        if "检测" in status or "扫码" in status:
            return QBrush(QColor("#2f6fed"))
        if "停止" in status or "超时" in status or "人工" in status:
            return QBrush(QColor("#e74c3c"))
        return QBrush(QColor("#333333"))
