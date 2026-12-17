"""独立主控程序：编排传送带、相机、机器人和订单状态。"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import threading
import time
from pathlib import Path
from typing import Any, Optional

import paho.mqtt.client as mqtt

from core.mqtt_shared import DEFAULT_BROKER, DEFAULT_PORT, local_ipv4s


TOPIC_MAIN_CMD = "ht/cmd/0"
TOPIC_MAIN_STATUS = "ht/status/0"
TOPIC_MAIN_AVAIL = "ht/avail/0"
TOPIC_BELT_CMD = "ht/cmd/1"
TOPIC_BELT_STATUS = "ht/status/1"
TOPIC_VISION_CMD = "ht/cmd/2"
TOPIC_VISION_STATUS = "ht/status/2"
TOPIC_ROBOT_CMD = "ht/cmd/3"
TOPIC_ROBOT_STATUS = "ht/status/3"

PHASE_IDLE = "idle"
PHASE_WAIT_SENSOR = "wait_sensor"
PHASE_WAIT_C1 = "wait_c1"
PHASE_WAIT_C2_INITIAL = "wait_c2_initial"
PHASE_WAIT_ROBOT_PICK = "wait_robot_pick"
PHASE_WAIT_ROBOT_FACE = "wait_robot_face"
PHASE_WAIT_FACE_SCAN = "wait_face_scan"
PHASE_WAIT_ROBOT_FINAL = "wait_robot_final"

FACE_POINTS = ("g2", "g3", "g4", "g5")
FACE_SCAN_CAMERAS = ("c3", "c4")
WAREHOUSE_POINTS = {
    "A0": "g6",
    "A1": "g7",
    "B0": "g8",
    "B1": "g9",
}


def parse_control_command(payload: str) -> tuple[str, Optional[int]]:
    """解析 run/stop，兼容 `run 35`、JSON 和纯文本。"""
    text = str(payload or "").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            return "", None
        command = str(data.get("command", "")).strip().lower()
        speed = data.get("speed")
    else:
        parts = text.split()
        command = parts[0].lower() if parts else ""
        speed = parts[1] if len(parts) > 1 else None
    if command not in ("run", "stop"):
        return "", None
    if command == "stop":
        return command, None
    try:
        value = int(speed) if speed is not None else 0
    except (TypeError, ValueError):
        value = 0
    return command, max(0, min(100, value))


def display_color(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in ("red", "红", "红色"):
        return "红色"
    if text in ("blue", "蓝", "蓝色"):
        return "蓝色"
    return str(value or "未知")


def display_size(value: Any) -> str:
    text = str(value or "").strip()
    if "300" in text:
        return "300*300"
    if "350" in text:
        return "350*350"
    return text or "未知"


def warehouse_for(color: Any, size: Any) -> tuple[str, str]:
    """返回仓库代码和机器人点位。未知统一进入 g10。"""
    color_text = str(color or "").lower()
    size_text = str(size or "").lower()
    letter = "A" if ("red" in color_text or "红" in color_text) else (
        "B" if ("blue" in color_text or "蓝" in color_text) else ""
    )
    if "300" in size_text or "小" in size_text or "small" in size_text:
        digit = "0"
    elif "350" in size_text or "大" in size_text or "large" in size_text:
        digit = "1"
    else:
        digit = ""
    if not letter or not digit:
        return "G10", "g10"
    code = f"{letter}{digit}"
    return code, WAREHOUSE_POINTS[code]


class MainControllerState:
    """持久化订单号，T0001 是第一个任务。"""

    def __init__(self, path: Path):
        self.path = path
        self.data = {"next_order": 1}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.data.update(data)
        except (OSError, ValueError):
            pass

    def task_id(self) -> str:
        return f"T{int(self.data.get('next_order', 1)):04d}"

    def complete(self) -> None:
        self.data["next_order"] = int(self.data.get("next_order", 1)) + 1
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.path)


class MainControllerService:
    """MQTT 网络线程只投递事件，业务状态机在独立线程中串行执行。"""

    def __init__(
        self,
        broker: str = DEFAULT_BROKER,
        port: int = DEFAULT_PORT,
        state_path: Optional[Path] = None,
        c1_timeout_s: float = 15.0,
        c2_timeout_s: float = 5.0,
        transport_timeout_s: float = 60.0,
    ):
        self.broker = broker
        self.port = port
        self.state = MainControllerState(
            state_path or Path(__file__).resolve().parent / "config" / "main_controller_state.json"
        )
        self.c1_timeout_s = c1_timeout_s
        self.c2_timeout_s = c2_timeout_s
        self.transport_timeout_s = transport_timeout_s

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"main-controller-{os.getpid()}",
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 30)
        self.client.will_set(TOPIC_MAIN_AVAIL, "offline", qos=1, retain=True)

        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="main-controller-state-machine",
            daemon=True,
        )

        self.phase = PHASE_IDLE
        self.deadline = 0.0
        self.task: dict[str, Any] = {}
        self.face_index = 0
        self.face_camera_index = 0
        self.robot_target = ""
        self.face_camera_id = ""
        self.speed = 0

    def start(self) -> None:
        print_controller_info(self.broker, self.port)
        self.client.connect_async(self.broker, self.port, keepalive=60)
        self.client.loop_start()
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self.task:
            self._abort_task("程序退出")
        try:
            self.client.publish(TOPIC_MAIN_AVAIL, "offline", qos=1, retain=True)
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass

    def wait(self) -> None:
        try:
            while not self._stop_event.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print(f"[主控] MQTT 连接失败: {reason_code}")
            return
        print(f"[主控] MQTT 连接成功: {self.broker}:{self.port}")
        client.subscribe(TOPIC_MAIN_CMD, qos=1)
        client.subscribe(TOPIC_BELT_STATUS, qos=1)
        client.subscribe(TOPIC_VISION_STATUS, qos=1)
        client.subscribe(TOPIC_ROBOT_STATUS, qos=1)
        client.publish(TOPIC_MAIN_AVAIL, "online", qos=1, retain=True)
        if not self.task:
            self._publish_main_status("空闲")

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        print(f"[主控] MQTT 已断开，自动重连中: {reason_code}")

    def _on_message(self, client, userdata, message):
        payload = message.payload.decode(errors="replace").strip()
        self.events.put((message.topic, payload))

    def _publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        text = payload if isinstance(payload, str) else json.dumps(
            payload, ensure_ascii=False
        )
        print(f"[主控→MQTT] {topic}: {text}")
        self.client.publish(topic, text, qos=1, retain=retain)

    def _publish_main_status(self, status: str, **extra: Any) -> None:
        payload = {
            "status": status,
            "task_id": self.task.get("task_id"),
            "color": self.task.get("color", "待检测"),
            "size": self.task.get("size", "待检测"),
            "codes": self.task.get("codes", ["待检测"]),
            "position": self.task.get("position"),
            "angle": self.task.get("angle"),
            "warehouse": self.task.get("warehouse"),
        }
        payload.update(extra)
        self._publish(TOPIC_MAIN_STATUS, payload, retain=True)

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            timeout = 0.1
            if self.task and self.deadline:
                timeout = max(0.01, min(0.2, self.deadline - time.monotonic()))
            try:
                topic, payload = self.events.get(timeout=timeout)
            except queue.Empty:
                self._handle_timeout()
                continue
            self._handle_event(topic, payload)

    def _handle_event(self, topic: str, payload: str) -> None:
        print(f"[MQTT→主控] {topic}: {payload}")
        if topic == TOPIC_MAIN_CMD:
            command, speed = parse_control_command(payload)
            if command == "run":
                self._start_task(speed or self.speed)
            elif command == "stop":
                self._abort_task("收到停止指令")
            return
        try:
            data = json.loads(payload)
        except (TypeError, ValueError):
            data = {}
        if topic == TOPIC_BELT_STATUS:
            self._handle_belt_status(data)
        elif topic == TOPIC_VISION_STATUS:
            self._handle_vision_status(data)
        elif topic == TOPIC_ROBOT_STATUS:
            self._handle_robot_status(payload)

    def _start_task(self, speed: int) -> None:
        if self.task:
            self._publish_main_status("任务执行中")
            return
        self.speed = max(0, min(100, int(speed)))
        task_id = self.state.task_id()
        self.task = {
            "task_id": task_id,
            "color": "待检测",
            "size": "待检测",
            "codes": ["待检测"],
            "position": None,
            "angle": None,
            "robot_target": None,
            "warehouse": None,
        }
        self.face_index = 0
        self.face_camera_index = 0
        self.robot_target = ""
        self.face_camera_id = ""
        self._publish(TOPIC_BELT_CMD, f"speed {self.speed}")
        self._publish(TOPIC_BELT_CMD, "tt fwd")
        self._publish(TOPIC_BELT_CMD, "belt auto")
        self._publish_main_status("输送中")
        self.phase = PHASE_WAIT_SENSOR
        self.deadline = time.monotonic() + self.transport_timeout_s

    def _handle_belt_status(self, data: dict) -> None:
        if self.phase != PHASE_WAIT_SENSOR or not self.task:
            return
        try:
            sensor_detected = int(data.get("sensor", 1)) == 0
        except (TypeError, ValueError):
            sensor_detected = False
        if not sensor_detected:
            return
        self._publish(TOPIC_BELT_CMD, "belt stop")
        self._publish(TOPIC_BELT_CMD, "tt stop")
        self._publish_main_status("到达检测工位1")
        self._start_c1()

    def _start_c1(self) -> None:
        self._publish(TOPIC_VISION_CMD, {
            "EN": "1",
            "task_id": self.task["task_id"],
            "camera_id": "c1",
        })
        self._publish_main_status("C1 YOLO检测中")
        self.phase = PHASE_WAIT_C1
        self.deadline = time.monotonic() + self.c1_timeout_s

    def _start_scan(self, camera_id: str, label: str, phase: str) -> None:
        self._publish(TOPIC_VISION_CMD, {
            "EN": "1",
            "task_id": self.task["task_id"],
            "camera_id": camera_id,
        })
        self._publish_main_status(label)
        self.phase = phase
        self.deadline = time.monotonic() + self.c2_timeout_s

    def _start_c2(self, label: str, phase: str) -> None:
        self._start_scan("c2", label, phase)

    def _stop_camera(self, camera_id: str) -> None:
        self._publish(TOPIC_VISION_CMD, {
            "EN": "0",
            "task_id": self.task.get("task_id"),
            "camera_id": camera_id,
        })

    def _handle_vision_status(self, data: dict) -> None:
        if not self.task or data.get("task_id") != self.task.get("task_id"):
            return
        camera_id = str(data.get("camera_id", "")).lower()
        if data.get("status") != "任务完成":
            return
        if camera_id == "c1" and self.phase == PHASE_WAIT_C1:
            self.task["color"] = display_color(data.get("color"))
            self.task["size"] = display_size(data.get("size"))
            self.task["position"] = data.get("position")
            self.task["angle"] = data.get("angle")
            self.task["robot_target"] = data.get("robot_target")
            self._publish_main_status("C1识别完成")
            self._start_c2("检测工位1扫码中", PHASE_WAIT_C2_INITIAL)
            return
        if self.phase == PHASE_WAIT_C2_INITIAL and camera_id != "c2":
            return
        if self.phase == PHASE_WAIT_FACE_SCAN and camera_id != self.face_camera_id:
            return
        if self.phase not in (PHASE_WAIT_C2_INITIAL, PHASE_WAIT_FACE_SCAN):
            return
        codes = [str(item) for item in data.get("codes", []) if str(item).strip()]
        if codes:
            self._complete_with_codes(codes)

    def _start_pick(self) -> None:
        """先到 g1 取料位抓取物料，带本次像素标定得到的末端目标。"""
        robot_target = self.task.get("robot_target")
        if robot_target:
            self._publish(TOPIC_ROBOT_CMD, {
                "command": "go",
                "program": "g1",
                "robot_target": {
                    "x": robot_target.get("x"),
                    "y": robot_target.get("y"),
                    "z": robot_target.get("z"),
                    "rotation_deg": robot_target.get("rotation_deg"),
                    "height_mm": robot_target.get(
                        "height_mm", robot_target.get("z")
                    ),
                },
                "position_unit": "mm",
            })
        else:
            self._publish(TOPIC_ROBOT_CMD, "go g1")
        self._publish_main_status("取料中")
        self.robot_target = "pick"
        self.phase = PHASE_WAIT_ROBOT_PICK
        self.deadline = 0.0

    def _start_face(self, index: int) -> None:
        if index >= len(FACE_POINTS):
            self._start_manual_review()
            return
        self.face_index = index
        point = FACE_POINTS[index]
        self._publish(TOPIC_ROBOT_CMD, f"go {point}")
        self._publish_main_status("转运中", face=index + 1)
        self.robot_target = "face"
        self.phase = PHASE_WAIT_ROBOT_FACE
        self.deadline = 0.0

    def _start_face_camera(self, camera_index: int) -> None:
        if camera_index >= len(FACE_SCAN_CAMERAS):
            self._start_face(self.face_index + 1)
            return
        self.face_camera_index = camera_index
        self.face_camera_id = FACE_SCAN_CAMERAS[camera_index]
        view_name = "侧视" if self.face_camera_id == "c3" else "仰视"
        self._start_scan(
            self.face_camera_id,
            f"检测面{self.face_index + 1}{view_name}扫码中",
            PHASE_WAIT_FACE_SCAN,
        )

    def _handle_robot_status(self, payload: str) -> None:
        if not self.task or payload.strip().lower() != "done":
            return
        if self.phase == PHASE_WAIT_ROBOT_PICK and self.robot_target == "pick":
            self._start_face(0)
        elif self.phase == PHASE_WAIT_ROBOT_FACE and self.robot_target == "face":
            self._start_face_camera(0)
        elif self.phase == PHASE_WAIT_ROBOT_FINAL:
            self._finish_task()

    def _complete_with_codes(self, codes: list[str]) -> None:
        self.task["codes"] = codes
        warehouse, point = warehouse_for(self.task["color"], self.task["size"])
        self.task["warehouse"] = warehouse
        if warehouse == "G10":
            self._start_manual_review()
            return
        self._publish_main_status("入库中")
        self._publish(TOPIC_ROBOT_CMD, f"go {point}")
        self.robot_target = "warehouse"
        self.phase = PHASE_WAIT_ROBOT_FINAL
        self.deadline = 0.0

    def _start_manual_review(self) -> None:
        if not self.task.get("codes") or self.task.get("codes") == ["待检测"]:
            self.task["codes"] = ["未识别"]
        self.task["warehouse"] = "G10"
        self._publish_main_status("人工复检中")
        self._publish(TOPIC_ROBOT_CMD, "go g10")
        self.robot_target = "manual"
        self.phase = PHASE_WAIT_ROBOT_FINAL
        self.deadline = 0.0

    def _finish_task(self) -> None:
        self._publish_main_status("入库完成")
        self.state.complete()
        self.task = {}
        self.phase = PHASE_IDLE
        self.deadline = 0.0

    def _handle_timeout(self) -> None:
        if not self.task or not self.deadline or time.monotonic() < self.deadline:
            return
        if self.phase == PHASE_WAIT_SENSOR:
            self._abort_task("物料到达超时")
        elif self.phase == PHASE_WAIT_C1:
            self._stop_camera("c1")
            self.task["color"] = "未知"
            self.task["size"] = "未知"
            self._start_c2("检测工位1扫码中", PHASE_WAIT_C2_INITIAL)
        elif self.phase == PHASE_WAIT_C2_INITIAL:
            self._stop_camera("c2")
            self._start_pick()
        elif self.phase == PHASE_WAIT_FACE_SCAN:
            self._stop_camera(self.face_camera_id)
            self._start_face_camera(self.face_camera_index + 1)

    def _abort_task(self, reason: str) -> None:
        had_task = bool(self.task)
        if had_task:
            self._stop_camera("c1")
            self._stop_camera("c2")
        self._publish(TOPIC_BELT_CMD, "belt stop")
        self._publish(TOPIC_BELT_CMD, "tt stop")
        self._publish(TOPIC_ROBOT_CMD, "stop")
        if had_task:
            self._publish_main_status("已停止", message=reason)
        else:
            self._publish_main_status("空闲")
        self.task = {}
        self.phase = PHASE_IDLE
        self.deadline = 0.0
        self.face_index = 0
        self.face_camera_index = 0
        self.robot_target = ""
        self.face_camera_id = ""
        if had_task:
            self.state.complete()
        self._publish_main_status("空闲")


def print_controller_info(broker: str, port: int) -> None:
    ips = local_ipv4s()
    print("=" * 76)
    print(" 【站0 独立主控程序】")
    print(f"   当前设备 IPv4  : {', '.join(f'{ip}:{port}' for ip in ips)}")
    print(f"   Broker         : {broker}:{port}")
    print("   ht/cmd/0       : 上位机 → 主控  run <速度> / stop")
    print("   ht/status/0    : 主控 → 上位机  订单过程与入库 JSON")
    print("   ht/avail/0     : 主控 → Broker  online/offline（遗嘱+retain）")
    print("   ht/cmd/3       : 主控 → 机器人  go g1...g10 / stop")
    print("   ht/status/3    : 机器人 → 主控  done")
    print("=" * 76)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="传送带视觉独立主控程序")
    parser.add_argument("--broker", default=os.environ.get("MQTT_BROKER", DEFAULT_BROKER))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MQTT_PORT", DEFAULT_PORT)))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    service = MainControllerService(args.broker, args.port)
    signal.signal(signal.SIGTERM, lambda *_: service.stop())
    service.start()
    service.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
