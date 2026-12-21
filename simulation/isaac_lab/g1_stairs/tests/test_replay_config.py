"""Tests for the replay config loader."""

import unittest
from types import SimpleNamespace

from simulation.isaac_lab.g1_stairs.replay_config import (
    apply_resolved_replay_agent_config,
    extend_course_for_steps,
    resolved_replay_riser_height,
)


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


if __name__ == "__main__":
    unittest.main()
