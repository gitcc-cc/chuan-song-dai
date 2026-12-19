from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from web.hardware import TeachHardware
from web.motion_planning import normalize_pose_command


def make_hardware() -> TeachHardware:
    hardware = object.__new__(TeachHardware)
    hardware._lock = threading.RLock()
    hardware._home_requested = threading.Event()
    hardware._stop_requested = threading.Event()
    hardware._jog_stop = threading.Event()
    hardware._jog_request = None
    hardware.estop = False
    hardware.busy = False
    hardware.connected = True
    hardware.port_open = True
    hardware.control_enabled = True
    hardware.feedback_ok = True
    hardware.raw_q = np.zeros(7)
    hardware.speed_percent = 20.0
    hardware.step_percent = 20.0
    hardware.controller = Mock()
    hardware.controller.joint_velocity_target = np.zeros(6)
    hardware.controller.joint_feedforward_torque = np.zeros(6)
    hardware.controller._arm_group._mit_kp = np.zeros(6)
    hardware.controller._arm_group._mit_kd = np.zeros(6)
    hardware.robot = Mock()
    hardware._apply_motion_settings()
    hardware.limit_warning = None
    hardware.message = ""
    hardware._sync_from_hardware = Mock()
    hardware._sync_model_q = Mock()
    hardware._log = Mock()
    hardware.controller._running = True
    hardware.controller._arm_group._pv_vlim = np.zeros(6)
    hardware.controller.move_joints_safely.return_value = True
    hardware.controller.joint_command = np.zeros(6)
    hardware._actual_joint_velocities = np.zeros(6)
    hardware._actual_joint_torques = np.zeros(6)
    return hardware


class JointPositionInputTests(unittest.TestCase):
    def test_pose_command_converts_mm_and_degrees(self):
        position, pose = normalize_pose_command({
            "x_mm": 313,
            "y_mm": 167,
            "z_mm": 138,
            "roll_deg": 41.6,
            "pitch_deg": 80.1,
            "yaw_deg": -3.5,
        })

        np.testing.assert_allclose(position, [0.313, 0.167, 0.138])
        np.testing.assert_allclose(
            [pose["roll"], pose["pitch"], pose["yaw"]],
            np.deg2rad([41.6, 80.1, -3.5]),
        )

    def test_program_execution_refreshes_feedback_before_control_check(self):
        hardware = make_hardware()
        hardware.feedback_ok = False

        def refresh_feedback():
            hardware.feedback_ok = True

        hardware._sync_from_hardware.side_effect = refresh_feedback
        hardware.controller.move_joints_safely.return_value = True

        ok = hardware.execute_program_row({
            "name": "P1",
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "motion": "axis",
            "gripper_action": "hold",
        })

        self.assertTrue(ok)
        hardware._sync_from_hardware.assert_called_once_with()

    @patch("web.hardware.solve_pose_target_q")
    def test_xyz_rpy_uses_direct_point_to_point_motion(self, solve_pose):
        hardware = make_hardware()
        hardware.model = Mock()
        hardware.data = Mock()
        hardware.end_frame_id = 1
        target = np.deg2rad([1, 2, 3, 4, 5, 6])
        solve_pose.return_value = target

        ok = hardware.set_pose_position({
            "x_mm": 313,
            "y_mm": 167,
            "z_mm": 138,
            "roll_deg": 41.6,
            "pitch_deg": 80.1,
            "yaw_deg": -3.5,
        })

        self.assertTrue(ok)
        solve_pose.assert_called_once()
        hardware.controller.move_joints_safely.assert_called_once()
        hardware.controller.move_joint_path_safely.assert_not_called()
        np.testing.assert_allclose(hardware.raw_q[:6], target)

    def test_state_snapshot_does_not_block_during_motion_lock(self):
        hardware = make_hardware()
        hardware.channel = "can0"
        hardware.can_bitrate = 1_000_000
        hardware.mode = "linear"
        hardware.selected_joint = 0
        hardware.points = []
        hardware.view_point_index = -1
        hardware.logs = []
        hardware.jog_active = False
        hardware.gripper_speed_mm_s = 50.0
        hardware.robot.has_gripper = False
        hardware.gripper_settings = Mock()
        hardware.gripper_settings.opening_mm.return_value = 0.0
        hardware.gripper_settings.snapshot.return_value = {}
        hardware.controller.joint_required_velocity = np.zeros(6)
        hardware.controller.joint_command_velocity = np.zeros(6)
        hardware.controller.joint_command = np.deg2rad(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )
        hardware.controller.joint_velocity_target = np.deg2rad(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )
        hardware.controller.joint_feedforward_torque = np.array(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        )
        hardware.controller._arm_group._mit_kp = np.full(6, 10.0)
        hardware.controller._arm_group._mit_kd = np.ones(6)
        hardware.raw_q[:6] = np.deg2rad(
            [0.8, 1.7, 2.6, 3.9, 4.6, 5.4]
        )
        hardware._actual_joint_velocities = np.deg2rad(
            [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        )
        hardware._actual_joint_torques = np.array(
            [1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
        )
        hardware._pose = Mock(return_value={
            "x": 0.0, "y": 0.0, "z": 0.0,
            "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
        })
        result = {}

        def read_state():
            result["state"] = hardware.state()

        with hardware._lock:
            reader = threading.Thread(target=read_state)
            reader.start()
            reader.join(0.2)

        self.assertFalse(reader.is_alive())
        self.assertEqual(result["state"]["backend"], "hardware")
        np.testing.assert_allclose(
            result["state"]["q_target_deg"],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        np.testing.assert_allclose(
            result["state"]["q_actual_deg"],
            [0.8, 1.7, 2.6, 3.9, 4.6, 5.4],
        )
        np.testing.assert_allclose(
            result["state"]["velocity_target_deg_s"],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        np.testing.assert_allclose(
            result["state"]["velocity_actual_deg_s"],
            [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        )
        np.testing.assert_allclose(
            result["state"]["velocity_error_deg_s"],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        )
        np.testing.assert_allclose(
            result["state"]["torque_actual_nm"],
            [1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        )
        np.testing.assert_allclose(
            result["state"]["torque_feedforward_nm"],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        )

    def test_enable_resyncs_target_to_physical_joint_positions(self):
        hardware = make_hardware()
        hardware.busy = False
        hardware.port_open = True
        hardware.connected = True
        hardware.controller._running = True
        hardware._read_positions_for_enable = Mock(
            return_value=np.array([0.1, 0.2, 0.3, -0.1, 0.4, 0.5, 0.0])
        )
        hardware._sync_model_q = Mock()
        hardware._log = Mock()
        hardware.robot.enable_all = Mock()

        self.assertTrue(hardware.enable_control())

        target = hardware.controller.sync_joint_command.call_args.args[0]
        np.testing.assert_allclose(
            target,
            [0.1, 0.2, 0.3, -0.1, 0.4, 0.5],
        )
        hardware.robot.enable_all.assert_called_once()

    def test_continuous_jog_restarts_after_previous_thread_stops(self):
        hardware = make_hardware()
        hardware.jog_active = True
        previous_thread = Mock()

        def finish_previous(*_args, **_kwargs):
            hardware.jog_active = False
            hardware._jog_thread = None

        previous_thread.join.side_effect = finish_previous
        hardware._jog_thread = previous_thread
        hardware.resume_motion = Mock()
        hardware._require_control = Mock(return_value=True)
        hardware.controller.joint_command = np.zeros(6)
        hardware.controller.set_joint_targets.return_value = True

        self.assertTrue(hardware.start_axis_jog(0, "+"))

        previous_thread.join.assert_called_once()
        self.assertTrue(hardware.jog_active)

    def test_repeated_same_continuous_request_keeps_current_motion(self):
        hardware = make_hardware()
        hardware.jog_active = True
        hardware._jog_request = ("axis", (("direction", 1.0), ("index", 0)))
        hardware._jog_stop.set()
        hardware.resume_motion = Mock()

        self.assertTrue(hardware.start_axis_jog(0, "+"))

        hardware.resume_motion.assert_not_called()
        self.assertFalse(hardware._jog_stop.is_set())
        self.assertIn("继续", hardware.message)

    def test_unreachable_continuous_pose_sets_popup_warning(self):
        hardware = make_hardware()
        hardware.mode = "linear"
        hardware._continuous_pose_target = Mock(return_value=None)
        hardware._jog_stop.clear()
        hardware._home_requested.clear()
        hardware._stop_requested.clear()
        hardware._require_control = Mock(return_value=True)
        hardware.controller.joint_command = np.zeros(6)

        hardware._run_continuous_jog("pose", {"key": "w"})

        self.assertEqual(hardware.limit_warning["kind"], "ik_unreachable")
        self.assertEqual(hardware.limit_warning["title"], "逆解未收敛")
        self.assertIn("逆解求解未收敛", hardware.limit_warning["message"])

    def test_stop_motion_keeps_control_enabled(self):
        hardware = make_hardware()

        self.assertTrue(hardware.stop_motion())
        self.assertTrue(hardware.control_enabled)
        self.assertFalse(hardware.estop)
        self.assertIn("保持使能", hardware.message)

    def test_disable_drops_control_enable(self):
        hardware = make_hardware()

        self.assertTrue(hardware.emergency_stop())
        self.assertTrue(hardware.estop)
        self.assertFalse(hardware.control_enabled)
        self.assertFalse(hardware.controller._running)

    def test_enable_keeps_current_position_without_homing(self):
        hardware = make_hardware()
        hardware.emergency_stop()
        hardware.controller._running = True
        hardware._read_positions_for_enable = Mock(return_value=np.zeros(7))

        self.assertTrue(hardware.enable_control())
        self.assertTrue(hardware.control_enabled)
        self.assertFalse(hardware.estop)
        hardware.robot.enable_all.assert_called_once()
        hardware.controller.move_joints_safely.assert_not_called()

    def test_speed_percent_is_shared_by_all_modes(self):
        hardware = make_hardware()
        hardware.mode = "orientation"

        self.assertTrue(hardware.set_speed_percent(40.0))
        self.assertEqual(hardware.speed_percent, 40.0)
        self.assertAlmostEqual(hardware.motion_speed_deg_s, 12.0)

        hardware.set_mode("linear")
        self.assertAlmostEqual(hardware.motion_speed_deg_s, 12.0)

        hardware.set_mode("orientation")
        self.assertAlmostEqual(hardware.motion_speed_deg_s, 12.0)

    def test_legacy_speed_command_maps_to_shared_percentage(self):
        hardware = make_hardware()

        self.assertTrue(hardware.set_motion_speed(3.0))
        self.assertAlmostEqual(hardware.speed_percent, 10.0)

    def test_step_percent_is_shared_by_all_modes(self):
        hardware = make_hardware()
        hardware.set_step_percent(40.0)
        expected_linear = hardware.linear_step_m
        expected_orientation = hardware.orientation_step_deg
        expected_joint = hardware.joint_step_deg

        for mode in ("linear", "orientation", "manual_axis"):
            hardware.set_mode(mode)
            self.assertAlmostEqual(hardware.linear_step_m, expected_linear)
            self.assertAlmostEqual(
                hardware.orientation_step_deg,
                expected_orientation,
            )
            self.assertAlmostEqual(hardware.joint_step_deg, expected_joint)

    def test_program_execution_uses_shared_speed_percentage(self):
        hardware = make_hardware()
        hardware.set_speed_percent(40.0)

        ok = hardware.execute_program_row({
            "name": "P1",
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "motion": "axis",
            "gripper_action": "hold",
        })

        self.assertTrue(ok)
        _, kwargs = hardware.controller.move_joints_safely.call_args
        self.assertAlmostEqual(kwargs["max_vel"], np.deg2rad(12.0))
        self.assertTrue(kwargs["wait_for_settle"])

    def test_program_motion_failure_reports_controller_reason(self):
        hardware = make_hardware()
        hardware._move_linear_to_target = Mock(return_value=False)
        hardware.controller.last_motion_error = "到位等待超时，剩余误差 1.8°"

        ok = hardware.execute_program_row({
            "name": "P3",
            "joints_deg": [1, 2, 3, 4, 5, 6],
            "motion": "linear",
            "gripper_action": "close",
        })

        self.assertFalse(ok)
        self.assertIn("P3 无法到达", hardware.message)
        self.assertIn("到位等待超时", hardware.message)

    def test_six_joint_positions_are_accepted_together(self):
        hardware = make_hardware()

        ok = hardware.set_joint_positions([10, 20, 30, -20, 30, 40])

        self.assertTrue(ok)
        hardware.controller.move_joints_safely.assert_called_once()
        np.testing.assert_allclose(
            hardware.raw_q[:6],
            np.deg2rad([10, 20, 30, -20, 30, 40]),
        )

    def test_joint_positions_are_absolute_not_offsets(self):
        hardware = make_hardware()
        hardware.raw_q[:6] = np.deg2rad([30, 30, 30, 30, 30, 30])

        self.assertTrue(
            hardware.set_joint_positions([10, 20, 30, -20, 30, 40, 0, 0])
        )
        np.testing.assert_allclose(
            hardware.raw_q[:6],
            np.deg2rad([10, 20, 30, -20, 30, 40]),
        )

    def test_out_of_range_joint_rejects_entire_target(self):
        hardware = make_hardware()

        ok = hardware.set_joint_positions([10, 20, 300, -20, 30, 40])

        self.assertFalse(ok)
        hardware.controller.move_joints_safely.assert_not_called()
        np.testing.assert_array_equal(hardware.raw_q[:6], np.zeros(6))
        self.assertEqual(hardware.limit_warning["title"], "轴位置超出限位")


class UnreachablePoseTests(unittest.TestCase):
    @patch("web.hardware.compute_fk")
    @patch("web.hardware.solve_ik")
    def test_unreachable_linear_pose_does_not_change_target(
        self, solve_ik, compute_fk
    ):
        hardware = make_hardware()
        hardware.mode = "linear"
        hardware.q = np.zeros(8)
        hardware.linear_step_m = 0.005
        hardware.model = Mock()
        hardware.model.lowerPositionLimit = np.full(6, -np.pi)
        hardware.model.upperPositionLimit = np.full(6, np.pi)
        hardware.data = Mock()
        hardware.end_frame_id = 1
        compute_fk.return_value = (np.zeros(3), np.eye(3), None)
        solve_ik.return_value = SimpleNamespace(
            success=False,
            error=0.8,
            q=np.ones(6),
            iterations=300,
        )

        ok = hardware._jog_pose("w")

        self.assertFalse(ok)
        hardware.controller.move_joints_safely.assert_not_called()
        np.testing.assert_array_equal(hardware.raw_q, np.zeros(7))
        self.assertEqual(hardware.limit_warning["title"], "逆解未收敛")
        self.assertEqual(hardware.limit_warning["kind"], "ik_unreachable")
        self.assertEqual(
            hardware.limit_warning["details"][0]["label"],
            "IK 误差",
        )
        self.assertIn("本次没有移动", hardware.limit_warning["message"])

    @patch("web.hardware.compute_fk")
    @patch("web.hardware.solve_ik")
    def test_ik_joint_limit_is_separate_from_unreachable_warning(
        self, solve_ik, compute_fk
    ):
        hardware = make_hardware()
        hardware.mode = "linear"
        hardware.q = np.zeros(8)
        hardware.linear_step_m = 0.005
        hardware.model = Mock()
        hardware.model.lowerPositionLimit = np.full(6, -np.pi)
        hardware.model.upperPositionLimit = np.full(6, np.pi)
        hardware.data = Mock()
        hardware.end_frame_id = 1
        compute_fk.return_value = (np.zeros(3), np.eye(3), None)
        solve_ik.return_value = SimpleNamespace(
            success=True,
            error=0.00001,
            q=np.deg2rad([0.0, 0.0, 230.0, 0.0, 0.0, 0.0]),
            iterations=20,
        )

        ok = hardware._jog_pose("w")

        self.assertFalse(ok)
        self.assertEqual(hardware.limit_warning["title"], "关节限位")
        self.assertEqual(hardware.limit_warning["kind"], "joint_limit")
        self.assertEqual(hardware.limit_warning["details"][0]["label"], "J3")


if __name__ == "__main__":
    unittest.main()
