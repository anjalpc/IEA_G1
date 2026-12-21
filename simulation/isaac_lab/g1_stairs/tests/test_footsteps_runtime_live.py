"""Footstep runtime helper: created once per environment, geometry checked."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from simulation.isaac_lab.g1_stairs.footsteps import runtime


class LiveFootstepsTests(unittest.TestCase):
    def make_env(self):
        return SimpleNamespace(num_envs=2, device=torch.device("cpu"))

    @patch.object(runtime, "stair_cfg", return_value=SimpleNamespace(step_count=3))
    def test_runtime_is_created_once(self, _):
        env = self.make_env()
        first = runtime.ensure_runtime(env)
        self.assertIs(first, runtime.ensure_runtime(env))

    @patch.object(runtime, "stair_cfg", return_value=SimpleNamespace(step_count=4))
    def test_geometry_mismatch_fails_closed(self, _):
        env = self.make_env()
        env._g1_footstep_runtime = runtime.FootstepRuntime(
            num_envs=2, device="cpu", step_count=3,
            first_foot=torch.zeros(2, dtype=torch.long))
        with self.assertRaises(RuntimeError):
            runtime.ensure_runtime(env)


if __name__ == "__main__":
    unittest.main()
