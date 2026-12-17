from __future__ import annotations

import json
import math
import re
import threading
from typing import Any, Callable

from web.program_store import ProgramStore


COMMAND_TOPIC = "ht/cmd/3"
STATUS_TOPIC = "ht/status/3"
AVAIL_TOPIC = "ht/avail/3"
PROGRAM_COMMAND_RE = re.compile(r"^go\s+(g(?:[1-9]|10))$")


def normalize_runtime_position(value: Any, unit: str = "m") -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("可变位置必须是包含 x、y、z 的对象")
    unit_name = str(unit).strip().lower()
    if unit_name in ("m", "meter", "meters"):
        scale = 1.0
    elif unit_name in ("mm", "millimeter", "millimeters"):
        scale = 0.001
    else:
        raise ValueError("position_unit 只支持 m 或 mm")
    try:
        position = {
            "x": float(value.get("x")) * scale,
            "y": float(value.get("y")) * scale,
            "z": float(value.get("z")) * scale,
        }
    except (TypeError, ValueError) as exc:
        raise ValueError("可变位置 x、y、z 必须是数字") from exc
    if not all(math.isfinite(item) for item in position.values()):
        raise ValueError("可变位置 x、y、z 必须是有限数字")
    return position


def normalize_robot_target(
    value: Any,
    rotation_deg: Any = None,
    unit: str = "m",
) -> dict[str, float]:
    target = normalize_runtime_position(value, unit)
    if rotation_deg is None and isinstance(value, dict):
        rotation_deg = value.get("rotation_deg")
    if rotation_deg is None:
        return target
    try:
        target["rotation_deg"] = float(rotation_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError("rotation_deg 必须是数字") from exc
    if not math.isfinite(target["rotation_deg"]):
        raise ValueError("rotation_deg 必须是有限数字")
    if isinstance(value, dict) and "height_mm" in value:
        try:
            target["height_mm"] = float(value["height_mm"])
        except (TypeError, ValueError) as exc:
            raise ValueError("height_mm 必须是数字") from exc
        if not math.isfinite(target["height_mm"]):
            raise ValueError("height_mm 必须是有限数字")
    return target


class MqttProgramBridge:
    def __init__(
        self,
        store: ProgramStore,
        backend_provider: Callable[[], Any],
    ):
        self.store = store
        self.backend_provider = backend_provider
        self._lock = threading.RLock()
        self._client = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.connected = False
        self.running_program: str | None = None
        self.current_row: int | None = None
        self.run_id = 0
        self.phase = "idle"
        self.message = "MQTT 未连接"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "connected": self.connected,
                "running_program": self.running_program,
                "current_row": self.current_row,
                "phase": self.phase,
                "message": self.message,
            }

    def _set_message(self, text: str) -> None:
        with self._lock:
            self.message = text

    def _set_phase(self, phase: str, text: str) -> None:
        with self._lock:
            self.phase = phase
            self.message = text

    def _set_run_message(self, run_id: int, text: str) -> None:
        with self._lock:
            if self.run_id == run_id:
                self.message = text

    def connect(self, host: str, port: int) -> tuple[bool, str]:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            return False, "缺少 paho-mqtt，请先安装项目依赖"
        with self._lock:
            if self.connected:
                return True, "MQTT 已连接"
            host = str(host).strip()
            port = int(port)
            if not host or not 1 <= port <= 65535:
                return False, "MQTT 地址或端口无效"
            try:
                client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2,
                    client_id="rebotarm-programmer",
                )
                client.on_connect = self._on_connect
                client.on_message = self._on_message
                client.on_disconnect = self._on_disconnect
                client.connect(host, port, keepalive=30)
                client.loop_start()
            except Exception as exc:
                return False, f"MQTT 连接失败：{exc}"
            self._client = client
            self.connected = False
            self.message = "MQTT 连接中"
            return True, self.message

    def disconnect(self) -> tuple[bool, str]:
        self.stop(force=False)
        with self._lock:
            client = self._client
            self._client = None
            self.connected = False
            self.message = "MQTT 未连接"
        if client is not None:
            try:
                client.publish(AVAIL_TOPIC, "offline", qos=1, retain=True)
                client.loop_stop()
                client.disconnect()
            except Exception:
                pass
        return True, "MQTT 已断开"

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties=None):
        reason_value = getattr(reason_code, "value", reason_code)
        if int(reason_value) != 0:
            with self._lock:
                self.connected = False
                self.message = f"MQTT 未连接：连接被拒绝 {reason_value}"
            return
        try:
            client.subscribe(COMMAND_TOPIC, qos=1)
            client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
        except Exception as exc:
            with self._lock:
                self.connected = False
                self.message = f"MQTT 订阅失败：{exc}"
            return
        with self._lock:
            self.connected = True
            self.message = "MQTT 已连接"

    def _on_disconnect(self, _client, _userdata, *_args):
        with self._lock:
            self.connected = False
            if not self.running_program:
                self.message = "MQTT 未连接"

    def _on_message(self, _client, _userdata, message):
        try:
            payload = message.payload.decode("utf-8").strip()
        except UnicodeDecodeError:
            self._set_message("收到非 UTF-8 MQTT 指令")
            return
        ok, result = self.handle_command(payload)
        if not ok:
            with self._lock:
                self.message = result
                if self.running_program is None:
                    self.phase = "failed"

    def handle_command(self, payload: str) -> tuple[bool, str]:
        text = str(payload).strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                return False, f"机器人 JSON 指令无效：{exc}"
            return self._handle_json_command(data)
        command = text.lower()
        if command == "stop":
            self.stop(force=True)
            return True, "机器人程序已停止"
        match = PROGRAM_COMMAND_RE.fullmatch(command)
        if not match:
            return False, "无效机器人指令，只支持 go g1～g10、stop 或 JSON go 指令"
        return self.start_program(match.group(1))

    def _handle_json_command(self, data: Any) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "机器人 JSON 指令必须是对象"
        command = str(data.get("command", "")).strip().lower()
        if command == "stop":
            self.stop(force=True)
            return True, "机器人程序已停止"
        if command != "go":
            return False, "机器人 JSON 指令只支持 command=go 或 command=stop"
        key = str(data.get("program", "")).strip().lower()
        target_position = None
        raw_target = data.get("robot_target", data.get("position"))
        if raw_target is not None:
            try:
                target_position = normalize_robot_target(
                    raw_target,
                    data.get("rotation_deg"),
                    data.get("position_unit", "m"),
                )
            except ValueError as exc:
                return False, str(exc)
        return self.start_program(key, target_position)

    def start_program(
        self,
        key: str,
        target_position: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        key = str(key).lower()
        with self._lock:
            if self.running_program:
                return False, f"正在执行 {self.running_program}，忽略 {key}"
            rows = self.store.get_program(key)
            if not rows:
                return False, f"{key} 没有已示教点位"
            has_variable_row = any(
                str(row.get("position_source", "fixed")).lower() == "mqtt"
                for row in rows
            )
            if has_variable_row and target_position is None:
                return False, (
                    f"{key} 包含可变位置点，JSON 指令必须提供 "
                    "robot_target 或 position"
                )
            if has_variable_row and "rotation_deg" not in (target_position or {}):
                return False, f"{key} 包含可变位置点，JSON 指令必须提供 rotation_deg"
            self._cancel.clear()
            self.run_id += 1
            run_id = self.run_id
            backend = self.backend_provider()
            resume_motion = getattr(backend, "resume_motion", None)
            if callable(resume_motion):
                resume_motion()
            self.running_program = key
            self.current_row = 0
            self.phase = "planning"
            self.message = f"正在执行 {key}"
            self._thread = threading.Thread(
                target=self._run_program,
                args=(key, rows, target_position, run_id),
                name=f"robot-program-{key}",
                daemon=True,
            )
            self._thread.start()
        return True, f"开始执行 {key}"

    def _run_program(
        self,
        key: str,
        rows: list[dict[str, Any]],
        target_position: dict[str, float] | None = None,
        run_id: int = 0,
    ) -> None:
        completed = False
        current_run = True
        try:
            for index, row in enumerate(rows):
                row_name = str(row.get("name") or index + 1)
                with self._lock:
                    if self.run_id != run_id:
                        return
                    self.current_row = index + 1
                    self.phase = "planning"
                    self.message = f"正在到达 {row_name}"
                if self._cancel.is_set():
                    return
                backend = self.backend_provider()

                def report_phase(phase: str, program=key, name=row_name):
                    labels = {
                        "planning": "正在到达",
                        "executing": "正在到达",
                        "completed": "已到达",
                    }
                    label = labels.get(phase, phase)
                    with self._lock:
                        if self.run_id != run_id:
                            return
                        self.phase = phase
                        self.message = f"{label} {name}"

                execute_kwargs = {
                    "cancel_check": self._cancel.is_set,
                    "status_callback": report_phase,
                    "wait_for_settle": True,
                }
                if str(row.get("position_source", "fixed")).lower() == "mqtt":
                    runtime_position = dict(target_position or {})
                    height_source = str(
                        row.get("height_source", "program")
                    ).lower()
                    if height_source == "current":
                        try:
                            row_z = float(row.get("pose", {}).get("z"))
                        except (TypeError, ValueError):
                            row_z = None
                        if row_z is None or not math.isfinite(row_z):
                            with self._lock:
                                if self.run_id == run_id:
                                    self.message = (
                                        f"{row_name} 无法到达：当前高度无效"
                                    )
                            return
                        runtime_position["z"] = row_z
                        runtime_position["height_mm"] = row_z * 1000.0
                    else:
                        height_mm = runtime_position.get("height_mm")
                        if height_mm is not None:
                            runtime_position["z"] = float(height_mm) / 1000.0
                    execute_kwargs["runtime_position"] = runtime_position
                if not backend.execute_program_row(row, **execute_kwargs):
                    backend_message = getattr(backend, "message", "")
                    with self._lock:
                        if self.run_id == run_id:
                            self.message = (
                                backend_message
                                or f"{row.get('name', index + 1)} 无法到达"
                            )
                    return
            completed = True
        except Exception as exc:
            with self._lock:
                if self.run_id == run_id:
                    self.message = f"{key} 执行异常：{exc}"
        finally:
            with self._lock:
                current_run = self.run_id == run_id
                if not current_run:
                    return
                self.running_program = None
                self.current_row = None
                self._thread = None
                if completed:
                    self.phase = "completed"
                    self.message = f"{key} 执行完成"
                elif self._cancel.is_set():
                    self.phase = "idle"
                    self.message = "机器人程序已停止"
                else:
                    self.phase = "failed"
            if completed and current_run:
                self._publish_done(key, run_id)

    def _publish_done(self, key: str, run_id: int) -> None:
        with self._lock:
            client = self._client
        if client is None:
            self._set_run_message(
                run_id,
                f"{key} 完成，但 MQTT 已断开，未发送 done"
            )
            return
        try:
            client.publish(STATUS_TOPIC, "done", qos=1, retain=True)
        except Exception as exc:
            self._set_run_message(
                run_id,
                f"{key} 完成，但 done 发送失败：{exc}"
            )
            return
        self._set_run_message(
            run_id,
            f"{key} 执行完成，已发送 done",
        )

    def stop(self, force: bool = True) -> tuple[bool, str]:
        self._cancel.set()
        with self._lock:
            self.run_id += 1
        with self._lock:
            was_running = self.running_program is not None
        backend = self.backend_provider()
        try:
            backend.stop_motion()
        except Exception:
            pass
        with self._lock:
            self.running_program = None
            self.current_row = None
            self.phase = "idle"
            self.message = "机器人程序已停止"
        return True, self.message

    def cancel_current(self) -> tuple[bool, str]:
        self._cancel.set()
        with self._lock:
            self.run_id += 1
            was_running = self.running_program is not None
            self.running_program = None
            self.current_row = None
            self.phase = "idle"
            self.message = "程序已取消，准备回原点" if was_running else "准备回原点"
        return True, self.message
