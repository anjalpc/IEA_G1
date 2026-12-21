import unittest

import torch

from simulation.isaac_lab.g1_stairs.command_runtime import (
    platform_finish_speed,
)


class CommandRuntimeTests(unittest.TestCase):
    def test_platform_finish_slows_by_position_and_stops_at_target(self):
        x = torch.tensor([1.95, 2.20, 2.30])
        speed, settling = platform_finish_speed(
            x,
            stop_x=2.30,
            cruise_speed=0.50,
            feet_safe=torch.tensor([False, False, False]),
            settling=torch.zeros(3, dtype=torch.bool),
            reset=torch.zeros(3, dtype=torch.bool),
            slowdown_distance=0.35,
            creep_speed=0.08,
            resume_x=2.20,
        )
        torch.testing.assert_close(speed, torch.tensor([0.50, 1.0 / 7.0, 0.0]))
        torch.testing.assert_close(settling, torch.tensor([False, False, False]))


    def test_platform_settles_only_with_safe_support(self):
        speed, settling = platform_finish_speed(
            torch.tensor([2.30, 2.30]),
            stop_x=2.30,
            cruise_speed=0.50,
            feet_safe=torch.tensor([True, False]),
            settling=torch.zeros(2, dtype=torch.bool),
            reset=torch.zeros(2, dtype=torch.bool),
            resume_x=2.20,
        )
        torch.testing.assert_close(speed, torch.zeros(2))
        torch.testing.assert_close(
            settling, torch.tensor([True, False])
        )

    def test_platform_can_settle_after_support_recovers(self):
        speed, settling = platform_finish_speed(
            torch.tensor([2.30]),
            stop_x=2.30,
            cruise_speed=0.50,
            feet_safe=torch.tensor([True]),
            settling=torch.tensor([False]),
            reset=torch.tensor([False]),
            resume_x=2.20,
        )
        torch.testing.assert_close(speed, torch.zeros(1))
        self.assertTrue(settling.item())

    def test_platform_finish_reset_clears_settling(self):
        speed, settling = platform_finish_speed(
            torch.tensor([2.30]),
            stop_x=2.30,
            cruise_speed=0.50,
            feet_safe=torch.tensor([False]),
            settling=torch.tensor([True]),
            reset=torch.tensor([True]),
            slowdown_distance=0.35,
            creep_speed=0.08,
            resume_x=2.20,
        )
        torch.testing.assert_close(speed, torch.tensor([0.08]))
        torch.testing.assert_close(settling, torch.tensor([False]))


if __name__ == "__main__":
    unittest.main()
