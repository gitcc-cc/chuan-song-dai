#!/usr/bin/env python3
"""B601-RS 仿真网页示教器入口。"""

from __future__ import annotations

import argparse
import errno
import json
import mimetypes
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from example.sim.visualizer import Visualizer
from web.hardware import TeachHardware
from web.mqtt_program import MqttProgramBridge
from web.program_store import PROGRAM_KEYS, ProgramStore
from web.teach_sim import RobotWebApp, TeachSimulator

CAN_CHANNEL_RE = re.compile(r"can\d+", flags=re.IGNORECASE)


class FallbackVisualizer:
    def update(self, _q):
        return None

    def meshcat_url(self):
        return ""


def _is_permission_error(text: str) -> bool:
    return bool(
        re.search(r"operation not permitted|permission denied|must be root", text, re.I)
    )


def _run_ip_command(args: list[str], timeout: float = 5.0):
    command = ["ip", *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    error = (result.stderr or result.stdout).strip()
    if result.returncode == 0:
        return result, command, False
    if not _is_permission_error(error):
        return result, command, False

    result = subprocess.run(
        ["pkexec", *command],
        capture_output=True,
        text=True,
        timeout=max(timeout, 60.0),
    )
    return result, command, True


def _can_link_status(channel: str) -> tuple[bool, int | None]:
    interface_dir = Path("/sys/class/net") / channel
    flags_path = interface_dir / "flags"
    is_up: bool | None = None
    try:
        is_up = bool(int(flags_path.read_text().strip(), 16) & 0x1)
    except (OSError, ValueError):
        pass

    try:
        speed = int((interface_dir / "speed").read_text().strip())
        return bool(is_up), speed if speed > 0 else None
    except (OSError, ValueError):
        pass

    try:
        result = subprocess.run(
            ["ip", "-details", "link", "show", "dev", channel],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        if is_up is not None:
            return is_up, None
        raise
    if result.returncode != 0:
        if is_up is not None and _is_permission_error(
            (result.stderr or result.stdout).strip()
        ):
            return is_up, None
        raise RuntimeError((result.stderr or result.stdout).strip() or "无法读取接口状态")
    output = result.stdout
    if is_up is None:
        is_up = bool(re.search(r"<[^>]*\bUP\b[^>]*>", output))
    bitrate_match = re.search(r"\bbitrate\s+(\d+)\b", output)
    bitrate = int(bitrate_match.group(1)) if bitrate_match else None
    return bool(is_up), bitrate


class TeachRequestHandler(BaseHTTPRequestHandler):
    app: RobotWebApp

    def log_message(self, fmt, *args):
        return

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, path: str):
        static_dir = Path(__file__).with_name("static")
        target = (static_dir / path.lstrip("/")).resolve()
        if static_dir.resolve() not in target.parents and target != static_dir.resolve():
            self.send_error(404)
            return
        if not target.is_file():
            target = static_dir / "index.html"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            with self.app.backend_lock:
                state = self.app.simulator.state()
            self.app.refresh_model()
            state["meshcat_url"] = self.app.meshcat_url()
            state["visualizer_error"] = self.app.visualizer_error
            state["programs"] = (
                self.app.program_store.snapshot()
                if self.app.program_store is not None
                else {"programs": {}, "selected_program": "g1"}
            )
            state["program_teaching"] = self.app.teaching_program
            state["mqtt_program"] = (
                self.app.mqtt_program.snapshot()
                if self.app.mqtt_program is not None
                else {"connected": False, "message": "MQTT 未初始化"}
            )
            state["program_move"] = self.app.program_move_snapshot()
            self._send_json(state)
            return
        if path == "/api/hardware/ports":
            self._send_json({"ok": True, "ports": self._list_ports()})
            return
        self._send_static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("payload must be object")
            if path == "/api/command":
                ok, message = self._run_command(payload)
            elif path == "/api/hardware/connect":
                ok, message = self._connect_hardware(payload)
            elif path == "/api/hardware/disconnect":
                ok, message = self._disconnect_hardware()
            elif path == "/api/hardware/port_open":
                ok, message = self._port_open(payload)
            elif path == "/api/hardware/port_close":
                ok, message = self._port_close()
            elif path == "/api/hardware/robot_connect":
                ok, message = self._robot_connect()
            elif path == "/api/hardware/robot_disconnect":
                ok, message = self._robot_disconnect()
            elif path == "/api/hardware/can_up":
                ok, message = self._can_up(payload)
            else:
                self.send_error(404)
                return
            self._send_json({"ok": ok, "message": message})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json({"ok": False, "message": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"ok": False, "message": f"控制服务异常: {exc}"}, status=500)

    def _run_command(self, payload: dict):
        action = str(payload.get("action", "")).strip()
        message = None
        if action == "reset":
            return self._reset_command()
        if action == "enable":
            return self._enable_command()
        if action == "stop_program":
            return self._stop_program()
        if action == "estop":
            self.app.stop_program_move()
            if self.app.mqtt_program is not None:
                self.app.mqtt_program.stop(force=True)
            with self.app.backend_lock:
                sim = self.app.simulator
                ok = sim.stop_motion()
                message = sim.message
            self.app.refresh_model()
            return ok, message
        if action == "disable":
            with self.app.backend_lock:
                sim = self.app.simulator
                ok = sim.emergency_stop()
                message = sim.message
            self.app.refresh_model()
            return ok, message
        with self.app.backend_lock:
            sim = self.app.simulator
            with sim._lock:
                if action == "jog":
                    ok = sim.jog(str(payload.get("key", "")))
                elif action == "jog_start":
                    ok = sim.start_jog(str(payload.get("key", "")).lower())
                elif action == "jog_stop":
                    ok = sim.stop_jog()
                elif action == "axis_jog_start":
                    ok = sim.start_axis_jog(
                        int(payload.get("index", -1)),
                        payload.get("direction", ""),
                    )
                elif action == "manual_jog":
                    ok = sim.manual_jog(
                        int(payload.get("index", -1)),
                        payload.get("direction", 0),
                    )
                elif action == "set_joint_positions":
                    ok = sim.set_joint_positions(payload.get("positions_deg"))
                elif action == "set_pose_position":
                    ok = sim.set_pose_position(payload)
                elif action == "clear_warning":
                    sim.limit_warning = None
                    sim.message = "运动警告已关闭"
                    ok = True
                elif action == "select_program":
                    ok, message = self._select_program(
                        str(payload.get("program", ""))
                    )
                elif action == "begin_teach":
                    ok, message = self._begin_teach(
                        str(payload.get("program", ""))
                    )
                elif action == "save_program_point":
                    ok, message = self._save_program_point(sim)
                elif action == "save_variable_program_point":
                    ok, message = self._save_program_point(sim, variable=True)
                elif action == "stop_teach":
                    ok, message = self._stop_teach()
                elif action == "update_program_row":
                    ok, message = self._update_program_row(payload)
                elif action == "duplicate_program_row":
                    ok, message = self._duplicate_program_row(payload)
                elif action == "move_program_row":
                    ok, message = self._move_program_row(payload)
                elif action == "move_to_program_row":
                    ok, message = self._move_to_program_row(payload)
                elif action == "delete_program_row":
                    ok, message = self._delete_program_row(payload)
                elif action == "clear_program":
                    ok, message = self._clear_program(
                        str(payload.get("program", ""))
                    )
                elif action == "import_program_config":
                    ok, message = self._import_program_config(
                        payload.get("config")
                    )
                elif action == "execute_program":
                    ok, message = self._execute_program(
                        str(payload.get("program", ""))
                    )
                elif action == "mqtt_save":
                    ok, message = self._mqtt_save(payload)
                elif action == "mqtt_connect":
                    ok, message = self._mqtt_connect(payload)
                elif action == "mqtt_disconnect":
                    ok, message = self._mqtt_disconnect()
                elif action == "select_joint":
                    ok = sim.select_joint(int(payload.get("index", 0)))
                elif action == "set_mode":
                    ok = sim.set_mode(str(payload.get("mode", "")))
                elif action == "set_gripper":
                    ok = sim.set_gripper(float(payload.get("value", 0.0)))
                elif action == "set_gripper_max_opening":
                    ok = sim.set_gripper_max_opening(
                        float(payload.get("opening_mm", 0.0))
                    )
                elif action == "set_gripper_contact_sensitivity":
                    ok = sim.set_gripper_contact_sensitivity(
                        float(payload.get("value", 50.0))
                    )
                elif action == "set_gripper_force":
                    ok = sim.set_gripper_force(
                        float(payload.get("value", 35.0))
                    )
                elif action == "set_speed_percent":
                    ok = sim.set_speed_percent(float(payload.get("value", 0.0)))
                elif action == "set_step_percent":
                    ok = sim.set_step_percent(float(payload.get("value", 0.0)))
                elif action == "set_joint_mit_gain":
                    ok = sim.set_joint_mit_gain(
                        int(payload.get("index", -1)),
                        float(payload.get("kp", float("nan"))),
                        float(payload.get("kd", float("nan"))),
                    )
                elif action == "restore_joint_mit_gain":
                    ok = sim.restore_joint_mit_gain(
                        int(payload.get("index", -1))
                    )
                elif action == "set_motion_acceleration":
                    ok = sim.set_motion_acceleration(
                        float(payload.get("value", 0.0))
                    )
                elif action == "set_gripper_speed":
                    ok = sim.set_gripper_speed(float(payload.get("value", 0.0)))
                elif action == "add_point":
                    ok = sim.add_point(str(payload.get("name", "")))
                elif action == "save_point":
                    index = payload.get("index")
                    ok = sim.save_point(
                        index=None if index is None else int(index),
                        name=str(payload.get("name", "")),
                    )
                elif action == "view_point":
                    ok = sim.view_point(int(payload.get("index", -1)))
                elif action == "delete_point":
                    ok = sim.delete_point(int(payload.get("index", -1)))
                elif action == "load_point":
                    ok = sim.load_point(int(payload.get("index", -1)))
                elif action == "clear_points":
                    ok = sim.clear_points()
                elif action == "set_step":
                    kind = str(payload.get("kind", ""))
                    value = float(payload.get("value", 0.0))
                    if kind == "linear":
                        sim.linear_step_m = max(0.0005, min(0.05, value))
                        ok = True
                    elif kind == "orientation":
                        sim.orientation_step_deg = max(0.1, min(15.0, value))
                        ok = True
                    elif kind in ("joint", "speed"):
                        ok = sim.set_motion_speed(value)
                    elif kind == "speed_percent":
                        ok = sim.set_speed_percent(value)
                    elif kind == "step_percent":
                        ok = sim.set_step_percent(value)
                    else:
                        ok = False
                else:
                    ok = False
                if message is None:
                    backend_message = getattr(sim, "message", "")
                    message = backend_message or (
                        f"不支持或无效的命令: {action}"
                    )
        self.app.refresh_model()
        return ok, message

    def _reset_command(self):
        self.app.stop_program_move()
        if self.app.mqtt_program is not None:
            self.app.mqtt_program.cancel_current()
        simulator = self.app.simulator
        ok = simulator.reset()
        message = simulator.message
        self.app.refresh_model()
        return ok, message

    def _enable_command(self):
        self.app.stop_program_move()
        if self.app.mqtt_program is not None:
            self.app.mqtt_program.cancel_current()
        simulator = self.app.simulator
        ok = simulator.enable_control()
        message = simulator.message
        self.app.refresh_model()
        return ok, message

    def _select_program(self, key: str):
        key = key.strip().lower()
        if key not in PROGRAM_KEYS:
            return False, "程序编号必须是 g1～g10"
        try:
            self.app.program_store.select_program(key)
        except Exception as exc:
            return False, str(exc)
        with self.app.program_lock:
            if self.app.teaching_program is not None:
                self.app.teaching_program = key
        return True, f"已选择程序 {key}"

    def _begin_teach(self, key: str):
        key = key.strip().lower()
        if key not in PROGRAM_KEYS:
            return False, "程序编号必须是 g1～g10"
        self.app.program_store.select_program(key)
        with self.app.program_lock:
            self.app.teaching_program = key
        if key == "g1":
            return True, "已进入 g1 快捷示教，按 P 保存固定点，按 O 添加 MQTT 可变位置点"
        return True, f"已进入 {key} 快捷示教，按 P 保存当前点"

    def _save_program_point(self, simulator, variable: bool = False):
        with self.app.program_lock:
            key = self.app.teaching_program
        if not key:
            return False, "请先点击“添加点位”进入示教"
        if variable and key != "g1":
            return False, "可变位置点只能添加到 g1"
        if variable:
            point = simulator.capture_variable_program_point()
        else:
            point = simulator.capture_program_point()
        self.app.program_store.add_point(key, point)
        count = len(self.app.program_store.get_program(key))
        if variable:
            return True, f"g1 已添加 MQTT 可变位置点 P{count}"
        return True, f"{key} 已保存 P{count}，继续移动后按 P 保存下一点"

    def _stop_teach(self):
        with self.app.program_lock:
            self.app.teaching_program = None
        return True, "快捷示教已结束"

    def _update_program_row(self, payload: dict):
        key = str(payload.get("program", "")).lower()
        row_id = str(payload.get("row_id", ""))
        changes = payload.get("changes")
        if not isinstance(changes, dict):
            return False, "点位修改内容无效"
        try:
            self.app.program_store.update_row(key, row_id, changes)
        except Exception as exc:
            return False, str(exc)
        return True, f"{key} 点位设置已更新"

    def _move_program_row(self, payload: dict):
        key = str(payload.get("program", "")).lower()
        row_id = str(payload.get("row_id", ""))
        try:
            self.app.program_store.move_row(
                key,
                row_id,
                int(payload.get("direction", 0)),
            )
        except Exception as exc:
            return False, str(exc)
        return True, f"{key} 点位顺序已更新"

    def _duplicate_program_row(self, payload: dict):
        key = str(payload.get("program", "")).lower()
        row_id = str(payload.get("row_id", ""))
        try:
            snapshot = self.app.program_store.duplicate_row(key, row_id)
        except Exception as exc:
            return False, str(exc)
        count = len(snapshot.get("programs", {}).get(key, []))
        return True, f"{key} 已复制点位，共 {count} 行"

    def _move_to_program_row(self, payload: dict):
        key = str(payload.get("program", "")).lower()
        row_id = str(payload.get("row_id", ""))
        if self.app.mqtt_program is not None:
            runtime = self.app.mqtt_program.snapshot()
            if runtime.get("running_program"):
                return False, "整套程序执行中，不能移动到单个点位"
        try:
            row = next(
                row
                for row in self.app.program_store.get_program(key)
                if row["id"] == row_id
            )
        except (StopIteration, ValueError) as exc:
            return False, str(exc) or "没有找到该示教点"
        runtime_position = None
        if str(row.get("position_source", "fixed")).lower() == "mqtt":
            if str(row.get("height_source", "program")).lower() != "current":
                return False, "物块高度点需要 MQTT 高度，不能直接移动到此处"
            pose = row.get("pose", {})
            try:
                runtime_position = {
                    "x": float(pose["x"]),
                    "y": float(pose["y"]),
                    "z": float(pose["z"]),
                }
            except (KeyError, TypeError, ValueError):
                return False, "当前高度点缺少有效的保存位置"
        return self.app.begin_program_move(key, row, runtime_position)

    def _delete_program_row(self, payload: dict):
        key = str(payload.get("program", "")).lower()
        row_id = str(payload.get("row_id", ""))
        try:
            self.app.program_store.delete_row(key, row_id)
        except Exception as exc:
            return False, str(exc)
        return True, f"{key} 点位已删除"

    def _clear_program(self, key: str):
        key = key.strip().lower()
        try:
            self.app.program_store.clear_program(key)
        except Exception as exc:
            return False, str(exc)
        return True, f"{key} 点位已清空"

    def _import_program_config(self, config):
        runtime = (
            self.app.mqtt_program.snapshot()
            if self.app.mqtt_program is not None
            else {}
        )
        if runtime.get("running_program"):
            return False, "程序执行中，禁止导入并覆盖配置"
        try:
            self.app.program_store.import_bundle(config)
        except Exception as exc:
            return False, f"程序配置导入失败：{exc}"
        was_connected = bool(runtime.get("connected"))
        if was_connected and self.app.mqtt_program is not None:
            self.app.mqtt_program.disconnect()
        with self.app.program_lock:
            self.app.teaching_program = None
        suffix = "，MQTT 已断开，请重新连接" if was_connected else ""
        return True, f"程序配置已导入并保存{suffix}"

    def _execute_program(self, key: str):
        if self.app.mqtt_program is None:
            return False, "MQTT 程序执行器未初始化"
        if self.app.program_move_active():
            return False, "正在移动到单个点位，请等待完成或点击停止"
        return self.app.mqtt_program.start_program(key)

    def _stop_program(self):
        self.app.stop_program_move()
        if self.app.mqtt_program is None:
            return False, "MQTT 程序执行器未初始化"
        return self.app.mqtt_program.stop(force=True)

    def _mqtt_save(self, payload: dict):
        try:
            self.app.program_store.update_mqtt(
                payload.get("host", ""),
                int(payload.get("port", 1883)),
            )
        except Exception as exc:
            return False, str(exc)
        return True, "MQTT 设置已保存"

    def _mqtt_connect(self, payload: dict):
        ok, message = self._mqtt_save(payload)
        if not ok:
            return False, message
        config = self.app.program_store.snapshot()["mqtt"]
        return self.app.mqtt_program.connect(config["host"], config["port"])

    def _mqtt_disconnect(self):
        if self.app.mqtt_program is None:
            return False, "MQTT 程序执行器未初始化"
        return self.app.mqtt_program.disconnect()

    def _list_ports(self):
        ports = []
        for path in sorted(Path("/sys/class/net").glob("can[0-9]*")):
            ports.append(path.name)
        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            ports.extend(str(path) for path in sorted(Path("/").glob(pattern.lstrip("/"))))
        by_id = Path("/dev/serial/by-id")
        if by_id.is_dir():
            ports.extend(str(path) for path in sorted(by_id.iterdir()))
        if not ports:
            ports = ["can0", "/dev/ttyACM0"]
        return list(dict.fromkeys(ports))

    def _port_open(self, payload: dict):
        channel = str(payload.get("channel", "")).strip()
        if not channel:
            return False, "请选择 CAN 或串口端口"
        if CAN_CHANNEL_RE.fullmatch(channel):
            can_ok, can_message = self._can_up(
                {"channel": channel, "bitrate": payload.get("can_bitrate", 1000000)}
            )
            if not can_ok:
                return False, can_message
        hw_config = str(payload.get("hw_config", "")).strip() or None
        if hw_config:
            web_relative_config = (ROOT / hw_config).resolve()
            if web_relative_config.is_file():
                hw_config = str(web_relative_config)
        try:
            gripper_angle_max = float(payload.get("gripper_angle_max", 345.0))
        except (TypeError, ValueError):
            gripper_angle_max = 345.0
        if gripper_angle_max <= 0:
            return False, "夹爪角度上限必须大于 0"

        with self.app.backend_lock:
            current = self.app.simulator
            if isinstance(current, TeachHardware) and current.channel == channel:
                if current.port_open:
                    return True, f"通信端口 {channel} 已经打开"
                ok = current.open_port()
                message = current.message
            else:
                try:
                    candidate = TeachHardware(
                        channel=channel,
                        hw_yaml=hw_config,
                        gripper_angle_max_deg=gripper_angle_max,
                        can_bitrate=(
                            int(payload.get("can_bitrate", 1000000))
                            if CAN_CHANNEL_RE.fullmatch(channel)
                            else None
                        ),
                        motion_settings=self.app.motion_settings,
                        mit_gain_settings=self.app.mit_gain_settings,
                    )
                except Exception as exc:
                    return False, f"端口配置错误：{exc}"
                ok = candidate.open_port()
                message = candidate.message
                if ok:
                    previous = self.app.swap_simulator(candidate)
                    if isinstance(previous, TeachHardware):
                        previous.close()
        if not ok:
            return False, message
        self.app.refresh_model()
        return True, message

    def _robot_connect(self):
        with self.app.backend_lock:
            sim = self.app.simulator
            if not isinstance(sim, TeachHardware):
                return False, "请先打开通信端口"
            ok = sim.connect()
            message = sim.message
        if not ok:
            return False, message
        self.app.refresh_model()
        return True, message

    def _robot_disconnect(self):
        with self.app.backend_lock:
            sim = self.app.simulator
            if not isinstance(sim, TeachHardware):
                return False, "当前没有连接机器人"
            ok = sim.disconnect_robot()
            message = sim.message
        if not ok:
            return False, message
        self.app.refresh_model()
        return True, message

    def _port_close(self):
        with self.app.backend_lock:
            sim = self.app.simulator
            if not isinstance(sim, TeachHardware) or not sim.port_open:
                return False, "当前没有打开通信端口"
            channel = sim.channel
            ok = sim.close_port()
            message = sim.message
        self.app.refresh_model()
        if not ok:
            return False, message
        if not CAN_CHANNEL_RE.fullmatch(channel):
            return True, message

        can_ok, can_message = self._can_down({"channel": channel})
        if not can_ok:
            return False, f"{message}；{can_message}"
        return True, f"{message}；{can_message}"

    def _connect_hardware(self, payload: dict):
        ok, message = self._port_open(payload)
        if not ok:
            return False, message
        return self._robot_connect()

    def _can_up(self, payload: dict):
        channel = str(payload.get("channel", "")).strip()
        if not CAN_CHANNEL_RE.fullmatch(channel):
            return False, "只有 CAN 接口可以执行启用操作"
        try:
            bitrate = int(payload.get("bitrate", 1000000))
        except (TypeError, ValueError):
            return False, "CAN 速率必须是整数"
        if bitrate <= 0:
            return False, "CAN 速率必须大于 0"

        try:
            is_up, current_bitrate = _can_link_status(channel)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return False, f"读取 {channel} 状态失败：{exc}"

        if is_up and current_bitrate == bitrate:
            return True, f"{channel} 已经是打开状态，速率 {bitrate} bps，无需输入密码"
        if is_up and current_bitrate is None:
            return True, f"{channel} 已经是打开状态；系统未返回速率，保留当前配置"
        if is_up:
            down_ok, down_message = self._can_down({"channel": channel})
            if not down_ok:
                return False, f"修改 {channel} 速率失败：{down_message}"

        args = ["link", "set", channel, "up", "type", "can", "bitrate", str(bitrate)]
        try:
            result, command, used_privilege = _run_ip_command(args)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"启用 {channel} 失败：{exc}"
        if result.returncode != 0:
            error = (result.stderr or result.stdout).strip() or "未知错误"
            return False, f"启用 {channel} 失败：{error}"
        try:
            is_up, current_bitrate = _can_link_status(channel)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return False, f"{channel} 命令已执行，但状态校验失败：{exc}"
        if not is_up:
            return False, f"{channel} 配置命令已执行，但接口仍未打开"
        if current_bitrate not in (None, bitrate):
            return False, f"{channel} 速率设置失败：当前为 {current_bitrate} bps"
        suffix = "，已通过管理员授权" if used_privilege else ""
        return True, f"{channel} 已启用，速率 {bitrate} bps{suffix}"

    def _can_down(self, payload: dict):
        channel = str(payload.get("channel", "")).strip()
        if not CAN_CHANNEL_RE.fullmatch(channel):
            return False, "只有 CAN 接口可以执行关闭操作"
        try:
            is_up, _ = _can_link_status(channel)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return False, f"读取 {channel} 状态失败：{exc}"
        if not is_up:
            return True, f"{channel} 已经是关闭状态"

        try:
            result, _, used_privilege = _run_ip_command(["link", "set", channel, "down"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"关闭 {channel} 失败：{exc}"
        if result.returncode != 0:
            error = (result.stderr or result.stdout).strip() or "未知错误"
            return False, f"关闭 {channel} 失败：{error}"
        try:
            is_up, _ = _can_link_status(channel)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return False, f"{channel} 关闭命令已执行，但状态校验失败：{exc}"
        if is_up:
            return False, f"{channel} 关闭命令已执行，但接口仍为 UP"
        suffix = "，已通过管理员授权" if used_privilege else ""
        return True, f"{channel} 已关闭{suffix}"

    def _disconnect_hardware(self):
        with self.app.backend_lock:
            if not isinstance(self.app.simulator, TeachHardware):
                return False, "当前没有连接真实机械臂"
            previous = self.app.swap_simulator(self.app.home_simulator)
        previous.close()
        self.app.refresh_model()
        return True, "已断开真实机械臂并恢复仿真"


def run(
    port: int,
    open_browser: bool,
    enable_meshcat: bool = True,
) -> None:
    simulator = TeachSimulator()
    visualizer = None
    if enable_meshcat:
        try:
            visualizer = Visualizer(open_browser=False)
        except Exception as exc:
            print(f"MeshCat 不可用，网页示教器继续以无模型模式运行: {exc}")
    if visualizer is None:
        visualizer = FallbackVisualizer()
    app = RobotWebApp(simulator, visualizer)
    app.program_store = ProgramStore()
    app.mqtt_program = MqttProgramBridge(
        app.program_store,
        lambda: app.simulator,
    )
    TeachRequestHandler.app = app
    app.refresh_model()
    app.start_model_refresh_loop()
    server = None
    last_error = None
    for candidate_port in range(port, min(port + 20, 65536)):
        try:
            server = ThreadingHTTPServer(
                ("127.0.0.1", candidate_port),
                TeachRequestHandler,
            )
            break
        except OSError as exc:
            last_error = exc
            if exc.errno != errno.EADDRINUSE:
                raise
    if server is None:
        raise last_error or OSError("没有可用的网页服务端口")
    actual_port = int(server.server_address[1])
    if actual_port != port:
        print(f"端口 {port} 已被占用，网页服务自动改用 {actual_port}")
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"网页示教器: {url}")
    print(f"MeshCat 模型: {app.meshcat_url()}")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop_model_refresh_loop()
        mqtt_program = getattr(app, "mqtt_program", None)
        if mqtt_program is not None:
            mqtt_program.disconnect()
        server.server_close()
        close = getattr(app.simulator, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-meshcat", action="store_true")
    args = parser.parse_args()
    run(args.port, not args.no_browser, not args.no_meshcat)

