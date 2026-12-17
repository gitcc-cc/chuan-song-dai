from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from web.mqtt_program import (
    STATUS_TOPIC,
    MqttProgramBridge,
    normalize_runtime_position,
)
from web.app import TeachRequestHandler
from web.program_store import ProgramStore
from web.teach_sim import RobotWebApp, TeachSimulator
from web.hardware import TeachHardware


class ProgramStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = ProgramStore(Path(self.tempdir.name) / "programs.json")

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def point(index: int, motion: str = "axis", action: str = "hold") -> dict:
        return {
            "joints_deg": [index, 2, 3, 4, 5, 6],
            "pose": {"x": index / 1000},
            "gripper_percent": 0.5,
            "motion": motion,
            "gripper_action": action,
        }

    def test_program_rows_keep_execution_order_and_settings(self):
        self.store.add_point("g3", self.point(1))
        self.store.add_point("g3", self.point(2))
        rows = self.store.get_program("g3")
        self.assertEqual([row["name"] for row in rows], ["P1", "P2"])

        self.store.update_row("g3", rows[1]["id"], {"motion": "linear"})
        self.store.update_row("g3", rows[1]["id"], {"gripper_action": "close"})
        rows = self.store.get_program("g3")
        self.assertEqual(rows[1]["motion"], "linear")
        self.assertEqual(rows[1]["gripper_action"], "close")

        with self.assertRaises(ValueError):
            self.store.update_row("g3", rows[1]["id"], {"motion": "invalid"})

        self.store.delete_row("g3", rows[0]["id"])
        rows = self.store.get_program("g3")
        self.assertEqual([row["name"] for row in rows], ["P1"])
        self.assertEqual(rows[0]["joints_deg"][0], 2)

    def test_export_import_round_trip_restores_all_programs(self):
        self.store.add_point(
            "g10",
            self.point(1, motion="linear", action="open"),
        )
        bundle = self.store.export_bundle()

        imported = ProgramStore(Path(self.tempdir.name) / "imported.json")
        result = imported.import_bundle(bundle)

        self.assertEqual(result, self.store.snapshot())
        self.assertEqual(imported.get_program("g10")[0]["motion"], "linear")
        self.assertEqual(imported.get_program("g10")[0]["gripper_action"], "open")

    def test_rows_can_move_up_and_down_with_renumbering(self):
        self.store.add_point("g4", self.point(1))
        self.store.add_point("g4", self.point(2))
        self.store.add_point("g4", self.point(3))
        rows = self.store.get_program("g4")

        self.store.move_row("g4", rows[2]["id"], -1)
        moved = self.store.get_program("g4")
        self.assertEqual([row["joints_deg"][0] for row in moved], [1, 3, 2])
        self.assertEqual([row["name"] for row in moved], ["P1", "P2", "P3"])

        self.store.move_row("g4", moved[1]["id"], 1)
        moved = self.store.get_program("g4")
        self.assertEqual([row["joints_deg"][0] for row in moved], [1, 2, 3])

    def test_duplicate_row_inserts_full_copy_on_next_line(self):
        self.store.add_point("g1", self.point(1))
        self.store.add_point("g1", self.point(2))
        source = self.store.get_program("g1")[0]
        self.store.update_row("g1", source["id"], {"motion": "linear"})

        self.store.duplicate_row("g1", source["id"])
        rows = self.store.get_program("g1")

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["joints_deg"], rows[1]["joints_deg"])
        self.assertEqual(rows[0]["pose"], rows[1]["pose"])
        self.assertEqual(rows[0]["motion"], rows[1]["motion"])
        self.assertEqual(rows[0]["gripper_action"], rows[1]["gripper_action"])
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        self.assertEqual([row["name"] for row in rows], ["P1", "P2", "P3"])

    def test_variable_position_is_only_allowed_in_g1(self):
        point = {
            **self.point(1),
            "position_source": "mqtt",
            "pose": {
                "roll": 0.0,
                "pitch": 0.1,
                "yaw": -0.2,
            },
        }
        self.store.add_point("g1", point)
        self.assertEqual(
            self.store.get_program("g1")[0]["position_source"],
            "mqtt",
        )
        with self.assertRaises(ValueError):
            self.store.add_point("g2", point)

    def test_invalid_import_does_not_overwrite_saved_programs(self):
        self.store.add_point("g1", self.point(1))
        before = self.store.export_bundle()
        invalid = before.copy()
        invalid["data"] = {
            **before["data"],
            "programs": {"g1": [{"joints_deg": [1, 2, 3]}]},
        }

        with self.assertRaises(ValueError):
            self.store.import_bundle(invalid)

        self.assertEqual(self.store.export_bundle(), before)


class ProgramMqttTests(unittest.TestCase):
    def test_paho_reason_code_connects_and_subscribes(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        bridge = MqttProgramBridge(store, Mock())
        client = Mock()
        reason_code = type("ReasonCode", (), {"value": 0})()

        bridge._on_connect(client, None, None, reason_code, None)

        snapshot = bridge.snapshot()
        self.assertTrue(snapshot["connected"])
        client.subscribe.assert_called_once_with("ht/cmd/3", qos=1)
        client.publish.assert_called_once_with(
            "ht/avail/3", "online", qos=1, retain=True
        )

    def test_program_height_uses_mqtt_height_mm(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {"pitch": 0.1, "yaw": -0.2, "z": 0.31},
            "gripper_percent": 0,
            "motion": "linear",
            "gripper_action": "hold",
            "position_source": "mqtt",
            "height_source": "program",
        })
        backend = Mock()
        backend.execute_program_row.return_value = True
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, message = bridge.handle_command(
            '{"command":"go","program":"g1",'
            '"robot_target":{"x":313,"y":167,"z":138,"rotation_deg":41.6,'
            '"height_mm":250},"position_unit":"mm"}'
        )
        self.assertTrue(ok, message)
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)

        runtime = backend.execute_program_row.call_args.kwargs["runtime_position"]
        self.assertAlmostEqual(runtime["z"], 0.25)
        self.assertAlmostEqual(runtime["height_mm"], 250.0)
        self.assertTrue(
            backend.execute_program_row.call_args.kwargs["wait_for_settle"]
        )

    def test_mqtt_callback_keeps_command_failure_visible(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        bridge = MqttProgramBridge(store, Mock())

        bridge._on_message(
            Mock(),
            Mock(),
            Mock(payload=b"{bad json"),
        )

        snapshot = bridge.snapshot()
        self.assertEqual(snapshot["phase"], "failed")
        self.assertIn("JSON 指令无效", snapshot["message"])

    def test_current_height_overrides_runtime_z_for_variable_row(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {"pitch": 0.1, "yaw": -0.2, "z": 0.31},
            "gripper_percent": 0,
            "motion": "linear",
            "gripper_action": "hold",
            "position_source": "mqtt",
            "height_source": "current",
        })
        backend = Mock()
        backend.execute_program_row.return_value = True
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, message = bridge.handle_command(
            '{"command":"go","program":"g1",'
            '"robot_target":{"x":320,"y":40,"z":280,"rotation_deg":35.2,'
            '"height_mm":280},"position_unit":"mm"}'
        )
        self.assertTrue(ok, message)
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)

        runtime = backend.execute_program_row.call_args.kwargs["runtime_position"]
        self.assertAlmostEqual(runtime["z"], 0.31)
        self.assertAlmostEqual(runtime["height_mm"], 310.0)

    def test_json_position_is_passed_to_variable_program_row(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {"roll": 0.0, "pitch": 0.1, "yaw": -0.2},
            "gripper_percent": 0,
            "motion": "linear",
            "gripper_action": "hold",
            "position_source": "mqtt",
        })
        backend = Mock()
        backend.execute_program_row.return_value = True
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, message = bridge.handle_command(
            '{"command":"go","program":"g1",'
            '"position":{"x":320,"y":40,"z":280},'
            '"rotation_deg":35.2,"position_unit":"mm"}'
        )
        self.assertTrue(ok, message)
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertEqual(backend.execute_program_row.call_count, 1)
        self.assertEqual(
            backend.execute_program_row.call_args.kwargs["runtime_position"],
            {"x": 0.32, "y": 0.04, "z": 0.28, "rotation_deg": 35.2},
        )

    def test_current_row_stays_visible_until_execution_finishes(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {},
            "gripper_percent": 0,
            "motion": "axis",
            "gripper_action": "hold",
        })
        started = threading.Event()
        release = threading.Event()
        backend = Mock()

        def execute(_row, **kwargs):
            kwargs["status_callback"]("executing")
            started.set()
            release.wait(2.0)
            return True

        backend.execute_program_row.side_effect = execute
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, _ = bridge.handle_command("go g1")
        self.assertTrue(ok)
        self.assertTrue(started.wait(1.0))
        running = bridge.snapshot()
        self.assertEqual(running["running_program"], "g1")
        self.assertEqual(running["current_row"], 1)
        self.assertEqual(running["phase"], "executing")
        self.assertEqual(running["message"], "正在到达 P1")

        release.set()
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(bridge.snapshot()["phase"], "completed")
        self.assertIsNone(bridge.snapshot()["current_row"])

    def test_variable_program_rejects_plain_command_without_position(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper_percent": 0,
            "motion": "axis",
            "gripper_action": "hold",
            "position_source": "mqtt",
        })
        bridge = MqttProgramBridge(store, Mock())

        ok, message = bridge.handle_command("go g1")

        self.assertFalse(ok)
        self.assertIn("position", message)

    def test_runtime_position_converts_millimeters(self):
        self.assertEqual(
            normalize_runtime_position(
                {"x": 320, "y": -10, "z": 280},
                "mm",
            ),
            {"x": 0.32, "y": -0.01, "z": 0.28},
        )

    def test_program_runs_top_to_bottom_then_publishes_done(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g2", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {},
            "gripper_percent": 0,
            "motion": "axis",
            "gripper_action": "hold",
        })
        store.add_point("g2", {
            "joints_deg": [2, 2, 3, 4, 5, 6],
            "pose": {},
            "gripper_percent": 0,
            "motion": "linear",
            "gripper_action": "open",
        })
        backend = Mock()
        backend.execute_program_row.return_value = True
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, _ = bridge.handle_command("go g2")
        self.assertTrue(ok)
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertEqual(backend.execute_program_row.call_count, 2)
        self.assertEqual(
            backend.execute_program_row.call_args_list[0].args[0]["name"],
            "P1",
        )
        self.assertEqual(
            backend.execute_program_row.call_args_list[1].args[0]["name"],
            "P2",
        )
        self.assertEqual(bridge.snapshot()["phase"], "completed")
        self.assertTrue(
            all(
                call.kwargs.get("status_callback") is not None
                for call in backend.execute_program_row.call_args_list
            )
        )
        bridge._client.publish.assert_called_once_with(
            STATUS_TOPIC,
            "done",
            qos=1,
            retain=True,
        )

    def test_failed_program_reports_reason_and_does_not_publish_done(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        store = ProgramStore(Path(tempdir.name) / "programs.json")
        store.add_point("g1", {
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "pose": {"roll": 0, "pitch": 0, "yaw": 0, "z": 0.15},
            "gripper_percent": 0,
            "motion": "linear",
            "gripper_action": "close",
            "position_source": "mqtt",
            "height_source": "current",
        })
        backend = Mock()
        backend.message = "P1 无法到达：到位等待超时，剩余误差 1.8°"
        backend.execute_program_row.return_value = False
        bridge = MqttProgramBridge(store, lambda: backend)
        bridge._client = Mock()
        bridge.connected = True

        ok, _ = bridge.handle_command(
            '{"command":"go","program":"g1",'
            '"robot_target":{"x":313,"y":167,"z":138,"rotation_deg":41.6},'
            '"position_unit":"mm"}'
        )
        self.assertTrue(ok)
        deadline = time.monotonic() + 2.0
        while bridge.snapshot()["running_program"] and time.monotonic() < deadline:
            time.sleep(0.01)

        snapshot = bridge.snapshot()
        self.assertEqual(snapshot["phase"], "failed")
        self.assertIn("P1 无法到达", snapshot["message"])
        self.assertIn("到位等待超时", snapshot["message"])
        bridge._client.publish.assert_not_called()


class ProgramMoveTests(unittest.TestCase):
    def test_program_move_exception_always_clears_active_state(self):
        backend = Mock()
        backend.execute_program_row.side_effect = RuntimeError("测试异常")
        app = RobotWebApp(backend, Mock())

        ok, _ = app.begin_program_move("g1", {
            "id": "row-error",
            "name": "P1",
            "joints_deg": [1, 2, 3, 4, 5, 6],
        })
        self.assertTrue(ok)
        deadline = time.monotonic() + 2.0
        while app.program_move_active() and time.monotonic() < deadline:
            time.sleep(0.01)

        snapshot = app.program_move_snapshot()
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["phase"], "idle")
        self.assertIn("测试异常", snapshot["message"])
        self.assertIsNone(app.program_move_thread)

    def test_current_height_variable_row_can_move_to_saved_position(self):
        handler = object.__new__(TeachRequestHandler)
        handler.app = Mock()
        handler.app.mqtt_program.snapshot.return_value = {}
        row = {
            "id": "row-1",
            "name": "P2",
            "position_source": "mqtt",
            "height_source": "current",
            "pose": {"x": 0.31, "y": 0.16, "z": 0.15},
        }
        handler.app.program_store.get_program.return_value = [row]
        handler.app.begin_program_move.return_value = (True, "ok")

        ok, _ = handler._move_to_program_row({
            "program": "g1",
            "row_id": "row-1",
        })

        self.assertTrue(ok)
        handler.app.begin_program_move.assert_called_once_with(
            "g1",
            row,
            {"x": 0.31, "y": 0.16, "z": 0.15},
        )

    def test_program_height_variable_row_cannot_move_without_mqtt_height(self):
        handler = object.__new__(TeachRequestHandler)
        handler.app = Mock()
        handler.app.mqtt_program.snapshot.return_value = {}
        row = {
            "id": "row-1",
            "name": "P3",
            "position_source": "mqtt",
            "height_source": "program",
            "pose": {"x": 0.31, "y": 0.16, "z": 0.15},
        }
        handler.app.program_store.get_program.return_value = [row]

        ok, message = handler._move_to_program_row({
            "program": "g1",
            "row_id": "row-1",
        })

        self.assertFalse(ok)
        self.assertIn("物块高度", message)
        handler.app.begin_program_move.assert_not_called()

    def test_single_row_move_uses_row_motion_and_keeps_gripper(self):
        backend = Mock()
        backend.execute_program_row.return_value = True
        app = RobotWebApp(backend, Mock())
        row = {
            "id": "row-1",
            "name": "P3",
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "motion": "linear",
            "gripper_action": "close",
        }

        ok, _ = app.begin_program_move("g2", row)
        self.assertTrue(ok)
        deadline = time.monotonic() + 2.0
        while app.program_move_active() and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertFalse(app.program_move_active())
        self.assertEqual(app.program_move_snapshot()["phase"], "completed")
        moved_row = backend.execute_program_row.call_args.args[0]
        self.assertEqual(moved_row["motion"], "linear")
        self.assertEqual(moved_row["gripper_action"], "hold")
        self.assertIn("status_callback", backend.execute_program_row.call_args.kwargs)


class TeachMotionCaptureTests(unittest.TestCase):
    def test_point_records_current_teaching_motion(self):
        simulator = object.__new__(TeachSimulator)
        simulator._lock = threading.RLock()
        simulator._hardware_joints_deg = Mock(return_value=[1, 2, 3, 4, 5, 6])
        simulator._pose = Mock(return_value={
            "x": 0.1,
            "roll": 0.25,
            "pitch": -0.1,
            "yaw": 0.4,
        })
        simulator._gripper_percent = Mock(return_value=0.25)

        simulator.mode = "linear"
        self.assertEqual(simulator.capture_program_point()["motion"], "linear")

        simulator.mode = "manual_axis"
        self.assertEqual(simulator.capture_program_point()["motion"], "axis")

        variable = simulator.capture_variable_program_point()
        self.assertEqual(variable["position_source"], "mqtt")
        self.assertEqual(variable["motion"], "linear")
        self.assertEqual(variable["pose"]["roll"], 0.25)

        hardware = object.__new__(TeachHardware)
        hardware.capture_program_point = Mock(return_value={
            "pose": {"roll": -0.4, "pitch": 0.2, "yaw": 0.1},
            "gripper_percent": 0.0,
            "motion": "axis",
            "gripper_action": "hold",
        })
        hardware_variable = hardware.capture_variable_program_point()
        self.assertEqual(hardware_variable["pose"]["roll"], -0.4)


class ManualKeyboardMotionTests(unittest.TestCase):
    def test_resume_motion_clears_all_cancel_events(self):
        hardware = object.__new__(TeachHardware)
        hardware._stop_requested = threading.Event()
        hardware._home_requested = threading.Event()
        hardware._reset_requested = threading.Event()
        hardware._stop_requested.set()
        hardware._home_requested.set()
        hardware._reset_requested.set()

        self.assertTrue(hardware.resume_motion())
        self.assertFalse(hardware._stop_requested.is_set())
        self.assertFalse(hardware._home_requested.is_set())
        self.assertFalse(hardware._reset_requested.is_set())

    def test_manual_axis_tap_updates_target_without_auto_tracking_gate(self):
        hardware = object.__new__(TeachHardware)
        hardware._lock = threading.RLock()
        hardware._require_control = Mock(return_value=True)
        hardware._sync_from_hardware = Mock()
        hardware._sync_model_q = Mock()
        hardware._log = Mock()
        hardware.mode = "manual_axis"
        hardware.motion_speed_deg_s = 10.0
        hardware.raw_q = [0.0] * 7
        hardware.limit_warning = None
        controller = Mock()
        controller.joint_targets = [0.0] * 6
        controller.set_joint_targets.return_value = True
        controller.move_joints_safely.side_effect = AssertionError(
            "manual tap must not use the automatic tracking gate"
        )
        hardware.controller = controller

        self.assertTrue(hardware.manual_jog(0, 1))

        target = controller.set_joint_targets.call_args.args[0]
        self.assertAlmostEqual(target[0], 0.0174532925, places=6)
        controller.move_joints_safely.assert_not_called()


if __name__ == "__main__":
    unittest.main()
