"""Tests for the replay config loader."""

import unittest
from types import SimpleNamespace

import torch

from simulation.isaac_lab.g1_stairs.replay.config import (
    apply_resolved_replay_agent_config,
    fixed_side_and_turn_commands,
    ramp_forward_command,
    resolved_replay_riser_height,
    widen_lone_course,
)
from simulation.isaac_lab.g1_stairs.terrain.geometry import extend_course_for_steps


class ReplayRiserHeightTests(unittest.TestCase):
    def test_single_recorded_height_overrides_inherited_scalar(self):
        self.assertEqual(
            resolved_replay_riser_height({"riser_height_m": 0.20, "riser_heights_m": [0.04]}), 0.04
        )

    def test_multi_height_replay_keeps_scalar_without_explicit_override(self):
        self.assertEqual(
            resolved_replay_riser_height({"riser_height_m": 0.20, "riser_heights_m": [0.04, 0.08]}), 0.20
        )

    def test_empty_recorded_height_list_is_rejected(self):
        with self.assertRaises(ValueError):
            resolved_replay_riser_height({"riser_height_m": 0.20, "riser_heights_m": []})


class ReplayAgentTests(unittest.TestCase):
    def test_replay_agent_uses_recorded_action_clip(self):
        agent_cfg = SimpleNamespace(clip_actions=100.0)
        apply_resolved_replay_agent_config(agent_cfg, {"ppo": {"action_clip": 5.0}})
        self.assertEqual(agent_cfg.clip_actions, 5.0)

    def test_replay_agent_rejects_invalid_action_clip(self):
        with self.assertRaises(ValueError):
            apply_resolved_replay_agent_config(SimpleNamespace(clip_actions=100.0), {"ppo": {"action_clip": 0.0}})


class ExtendCourseForStepsTests(unittest.TestCase):
    # Patch 105: longer replay staircases.
    def test_ten_steps_get_a_longer_tile_and_more_time(self):
        stair = SimpleNamespace(size=(5.75, 1.2), approach_length=2.0, platform_length=3.0)
        gen = SimpleNamespace(size=(5.75, 1.2), sub_terrains={"three_step_ascent": stair})
        extra = extend_course_for_steps(gen, stair, 10, 0.25)
        self.assertAlmostEqual(gen.size[0], 7.5)
        self.assertEqual(stair.size, gen.size)
        self.assertEqual(extra, 7.0)

    def test_trained_three_steps_unchanged(self):
        stair = SimpleNamespace(size=(5.75, 1.2), approach_length=2.0, platform_length=3.0)
        gen = SimpleNamespace(size=(5.75, 1.2), sub_terrains={"three_step_ascent": stair})
        self.assertEqual(extend_course_for_steps(gen, stair, 3, 0.25), 0.0)
        self.assertEqual(gen.size, (5.75, 1.2))


class LoneCourseTests(unittest.TestCase):
    def test_every_tile_is_wide_enough_for_the_height_scan(self):
        subs = {n: SimpleNamespace(size=(5.75, 1.2)) for n in ("three_step_ascent", "flat")}
        gen = SimpleNamespace(size=(5.75, 1.2), sub_terrains=subs)
        widen_lone_course(gen)
        self.assertEqual(gen.size[0], 5.75)
        self.assertGreaterEqual(gen.size[1] / 2, 0.5 + 0.3)   # scan reach plus sideways shift and turn
        self.assertTrue(all(sub.size == gen.size for sub in subs.values()))


class FixedSideAndTurnCommandTests(unittest.TestCase):
    # Patch 117: simctl --lateral / --yaw.
    def test_absent_or_zero_commands_give_zero(self):
        self.assertEqual(fixed_side_and_turn_commands({}), (0.0, 0.0))
        self.assertEqual(fixed_side_and_turn_commands(
            {"commands": {"lateral_velocity_mps": [0.0, 0.0], "yaw_velocity_radps": [0.0]}}), (0.0, 0.0))

    def test_first_value_is_used(self):
        self.assertEqual(fixed_side_and_turn_commands(
            {"commands": {"lateral_velocity_mps": [-0.3, -0.3], "yaw_velocity_radps": [0.5, 0.5]}}), (-0.3, 0.5))

    def test_out_of_range_is_rejected(self):
        with self.assertRaises(ValueError):
            fixed_side_and_turn_commands({"commands": {"lateral_velocity_mps": [0.9, 0.9]}})
        with self.assertRaises(ValueError):
            fixed_side_and_turn_commands({"commands": {"yaw_velocity_radps": [-1.2, -1.2]}})


class RampForwardCommandTests(unittest.TestCase):
    def test_ramp_writes_only_forward_channel(self):
        cmd = torch.full((3, 3), 9.0)
        ramp_forward_command(cmd, 1.0, torch.tensor([0.0, 0.5, 2.0]), 1.0)
        torch.testing.assert_close(cmd[:, 0], torch.tensor([0.0, 0.5, 1.0]))
        self.assertTrue(bool((cmd[:, 1:] == 9.0).all()))
        with self.assertRaises(ValueError):
            ramp_forward_command(cmd, 1.0, torch.zeros(3), 0.0)

    def test_ramp_with_stop(self):
        cmd = torch.zeros(4, 3)
        t = torch.tensor([0.5, 2.0, 4.25, 5.0])
        ramp_forward_command(cmd, 0.4, t, 1.0, stop_s=4.0, stop_ramp_s=0.5)
        torch.testing.assert_close(cmd[:, 0], torch.tensor([0.2, 0.4, 0.2, 0.0]))


if __name__ == "__main__":
    unittest.main()
