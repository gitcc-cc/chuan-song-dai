from __future__ import annotations

import unittest

import numpy as np

from reBotArm_control_py.trajectory.joint_path import (
    JointPathError,
    parameterize_joint_path,
    validate_joint_path_continuity,
)


class JointPathTimeParameterizationTests(unittest.TestCase):
    def test_velocity_and_acceleration_limits_are_satisfied(self):
        path = np.array([
            [0.0, 0.0, 0.0],
            [0.2, 0.2, 0.1],
            [0.4, 0.1, 0.3],
            [0.6, -0.1, 0.2],
            [1.0, 0.0, 0.0],
        ])

        trajectory, times = parameterize_joint_path(
            path,
            max_vel=1.0,
            max_acc=1.0,
            sample_dt=0.02,
        )
        dt = times[1] - times[0]
        velocity = np.diff(trajectory, axis=0) / dt
        acceleration = np.diff(trajectory, n=2, axis=0) / dt**2

        self.assertLessEqual(float(np.max(np.abs(velocity))), 1.0)
        self.assertLessEqual(float(np.max(np.abs(acceleration))), 1.0)
        np.testing.assert_allclose(trajectory[0], path[0])
        np.testing.assert_allclose(trajectory[-1], path[-1])

    def test_discontinuous_ik_path_is_rejected(self):
        path = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [15.0, 0.0],
        ])

        with self.assertRaises(JointPathError):
            validate_joint_path_continuity(
                path,
                start_q=np.zeros(2),
                max_joint_step_deg=12.0,
            )

    def test_repeated_path_points_are_supported(self):
        path = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.5, 0.2],
            [0.5, 0.2],
            [1.0, 0.0],
        ])

        trajectory, times = parameterize_joint_path(
            path,
            max_vel=1.0,
            max_acc=2.0,
            sample_dt=0.02,
        )

        self.assertGreater(len(times), 2)
        self.assertTrue(np.all(np.isfinite(trajectory)))


if __name__ == "__main__":
    unittest.main()
