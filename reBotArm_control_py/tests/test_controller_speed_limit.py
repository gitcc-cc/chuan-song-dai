from __future__ import annotations

import unittest
import time
from unittest.mock import Mock, patch

import numpy as np

from reBotArm_control_py.controllers.rebotarm_endpose_controller import (
    RebotArmEndPose,
)
from reBotArm_control_py.kinematics.robot_model import (
    HARDWARE_JOINT_LIMITS_DEG,
    load_robot_model,
)


class ControllerSpeedLimitTests(unittest.TestCase):
    def make_controller(self) -> RebotArmEndPose:
        controller = object.__new__(RebotArmEndPose)
        controller._n = 6
        controller._dt = 0.01
        controller._q_target = np.zeros(6)
        controller._q_command = np.zeros(6)
        controller._qd_target = np.zeros(6)
        controller._q_command_velocity = np.zeros(6)
        controller._q_required_velocity = np.zeros(6)
        controller._qd_filtered = np.zeros(6)
        controller._last_q_target_snapshot = np.zeros(6)
        controller._last_q_target_time = time.monotonic()
        controller._motion_speed_limit_rad_s = np.deg2rad(30.0)
        controller._motion_speed_limit_enabled = False
        controller._motion_acceleration_limit_rad_s2 = np.deg2rad(80.0)
        controller._motion_velocity_feedforward_enabled = True
        controller._motion_velocity_feedforward_scale = 1.0
        return controller

    def test_large_target_gap_is_acceleration_limited(self):
        controller = self.make_controller()
        controller._q_target[:] = np.deg2rad(90.0)
        previous_velocity = np.zeros(6)

        controller._advance_motion_command(0.1)

        np.testing.assert_allclose(
            controller._q_command,
            np.deg2rad(0.8),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            controller._q_command_velocity,
            np.deg2rad(8.0),
            atol=1e-12,
        )
        np.testing.assert_array_less(
            np.abs(controller._q_command_velocity - previous_velocity),
            np.full(6, np.deg2rad(8.0)) + 1e-12,
        )

        controller._advance_motion_command(0.1)
        np.testing.assert_allclose(
            controller._q_command,
            np.deg2rad(2.4),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            controller._q_command_velocity,
            np.deg2rad(16.0),
            atol=1e-12,
        )

    def test_acceleration_limiter_does_not_cross_stationary_target(self):
        controller = self.make_controller()
        controller._motion_acceleration_limit_rad_s2 = np.deg2rad(800.0)
        controller._q_command[:] = np.deg2rad(0.02)
        controller._q_command_velocity[:] = np.deg2rad(20.0)
        controller._q_target[:] = np.deg2rad(0.03)
        controller._last_q_target_snapshot[:] = controller._q_target

        controller._advance_motion_command(0.1)

        np.testing.assert_allclose(
            controller._q_command,
            controller._q_target,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            controller._q_command_velocity,
            np.deg2rad(0.1),
            atol=1e-12,
        )

    def test_velocity_feedforward_scale_limits_feedforward_velocity(self):
        controller = self.make_controller()
        controller.set_motion_velocity_feedforward_scale(0.25)
        controller._q_command_velocity[:] = np.deg2rad(30.0)
        controller._qd_filtered[:] = np.deg2rad(30.0)
        controller._q_target[:] = np.deg2rad(3.0)

        controller._advance_motion_command(0.1)

        np.testing.assert_allclose(
            controller._qd_target,
            np.deg2rad(7.5),
        )

    def test_velocity_feedforward_can_be_disabled_without_disabling_acceleration_limit(self):
        controller = self.make_controller()
        controller.set_motion_velocity_feedforward(False)
        controller._q_target[:] = np.deg2rad(90.0)

        controller._advance_motion_command(0.1)

        np.testing.assert_allclose(
            controller._q_command,
            np.deg2rad(0.8),
            atol=1e-12,
        )
        np.testing.assert_allclose(controller._qd_target, np.zeros(6))

    def test_required_velocity_uses_target_update_interval(self):
        controller = self.make_controller()
        controller._last_q_target_time = 1.0
        controller._last_q_target_snapshot[:] = 0.0
        controller._q_target[:] = np.deg2rad(0.6)

        with patch(
            "reBotArm_control_py.controllers."
            "rebotarm_endpose_controller.time.monotonic",
            return_value=1.02,
        ):
            controller._advance_motion_command(0.002)

        expected = 0.65 * np.deg2rad(30.0)
        np.testing.assert_allclose(
            controller._q_required_velocity,
            np.full(6, expected),
            atol=1e-12,
        )

    def test_speed_limit_is_not_required_to_prevent_initial_jump(self):
        controller = self.make_controller()
        controller.set_motion_speed_limit_enabled(False)
        controller._q_command[:] = 0.0
        controller._q_target[:] = np.deg2rad(90.0)

        controller._advance_motion_command(0.1)

        np.testing.assert_allclose(
            controller._q_command,
            np.deg2rad(0.8),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            controller._qd_target,
            np.deg2rad(8.0) * (1.0 - np.exp(-0.1 / 0.06)),
            atol=1e-12,
        )

    def test_sync_joint_command_prevents_old_target_jump(self):
        controller = self.make_controller()
        controller._model = load_robot_model()
        controller._q_target[:] = np.deg2rad(90.0)
        controller._q_command[:] = np.deg2rad(90.0)

        self.assertTrue(
            controller.sync_joint_command(np.deg2rad([5, 20, 20, 5, 5, 5]))
        )
        np.testing.assert_allclose(
            controller._q_command,
            np.deg2rad([5, 20, 20, 5, 5, 5]),
        )
        np.testing.assert_allclose(controller._q_target, controller._q_command)

    def test_hold_current_command_discards_pending_keyboard_target(self):
        controller = self.make_controller()
        controller._qd_target = np.ones(6)
        controller._q_command[:] = np.deg2rad([1, 2, 3, 4, 5, 6])
        controller._q_target[:] = np.deg2rad([10, 20, 30, 40, 50, 60])

        controller.hold_current_joint_command()

        np.testing.assert_allclose(controller._q_target, controller._q_command)
        np.testing.assert_allclose(controller._qd_target, np.zeros(6))

    def test_path_start_uses_current_command_not_old_target(self):
        controller = self.make_controller()
        controller._running = True
        controller._q_command[:] = np.deg2rad([1, 2, 3, 4, 5, 6])
        controller._q_target[:] = np.deg2rad([10, 20, 30, 40, 50, 60])
        controller.rebotarm = Mock()
        controller._vlim_override = None
        captured = {}

        def parameterize(points, **_kwargs):
            captured["points"] = np.asarray(points).copy()
            return (
                np.vstack((points[0], points[-1])),
                np.array([0.0, 0.02]),
            )

        with patch(
            "reBotArm_control_py.controllers."
            "rebotarm_endpose_controller.parameterize_joint_path",
            side_effect=parameterize,
        ):
            ok = controller.move_joint_path_safely(
                np.deg2rad([[2, 3, 4, 5, 6, 7]]),
                max_vel=np.deg2rad(30.0),
                wait_for_settle=False,
                start_from_target=True,
            )

        self.assertTrue(ok)
        np.testing.assert_allclose(
            captured["points"][0],
            np.deg2rad([1, 2, 3, 4, 5, 6]),
        )
        for call in controller.rebotarm.get_state.call_args_list:
            self.assertEqual(call.kwargs.get("request_feedback"), False)

    def test_tracking_error_stops_after_three_cached_feedback_checks(self):
        controller = self.make_controller()
        controller._running = True
        controller.rebotarm = Mock()
        controller.rebotarm.get_state.return_value = (
            np.deg2rad([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
            np.zeros(6),
            np.zeros(6),
        )

        def parameterize(points, **_kwargs):
            trajectory = np.zeros((7, 6))
            trajectory[:, 0] = np.linspace(0.0, 0.01, 7)
            return trajectory, np.arange(7) * 0.01

        with patch(
            "reBotArm_control_py.controllers."
            "rebotarm_endpose_controller.parameterize_joint_path",
            side_effect=parameterize,
        ), patch(
            "reBotArm_control_py.controllers."
            "rebotarm_endpose_controller.time.sleep"
        ):
            ok = controller.move_joint_path_safely(
                np.deg2rad([[1, 0, 0, 0, 0, 0]]),
                wait_for_settle=False,
                start_from_target=True,
            )

        self.assertFalse(ok)
        self.assertEqual(controller.rebotarm.get_state.call_count, 3)
        controller.rebotarm.get_state.assert_called_with(
            request_feedback=False
        )
        self.assertGreater(
            controller.tracking_error_rad,
            np.deg2rad(8.0),
        )

    def test_model_uses_real_arm_limits_without_touching_gripper(self):
        model = load_robot_model()

        np.testing.assert_allclose(
            model.lowerPositionLimit[:6],
            np.deg2rad([value[0] for value in HARDWARE_JOINT_LIMITS_DEG]),
        )
        np.testing.assert_allclose(
            model.upperPositionLimit[:6],
            np.deg2rad([value[1] for value in HARDWARE_JOINT_LIMITS_DEG]),
        )
        self.assertGreater(float(model.upperPositionLimit[6]), 0.0)


if __name__ == "__main__":
    unittest.main()
