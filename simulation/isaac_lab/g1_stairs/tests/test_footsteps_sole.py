"""Sole geometry: collision-sphere envelope and surface velocity."""
import unittest

import torch

from simulation.isaac_lab.g1_stairs.footsteps.sole import sole_state


class SoleGeometryTests(unittest.TestCase):
    def test_envelope_detects_center_on_edge(self):
        p = torch.tensor([[[1., 0., .035]]])
        q = torch.tensor([[[1., 0., 0., 0.]]])
        zero = torch.zeros_like(p)
        centre, bounds, velocity = sole_state(p, q, zero, zero)
        self.assertLess(float(bounds[0, 0, 0]), 1.)
        self.assertGreater(float(bounds[0, 0, 1]), 1.)
        torch.testing.assert_close(velocity, torch.zeros_like(velocity))
        self.assertAlmostEqual(float(centre[0, 0, 2]), 0., places=6)

    def test_angular_motion_contributes_to_slip(self):
        p = torch.zeros(1, 2, 3)
        q = torch.tensor([1., 0., 0., 0.]).expand(1, 2, 4)
        w = torch.zeros_like(p)
        w[..., 2] = 2.
        _, _, velocity = sole_state(p, q, torch.zeros_like(p), w)
        self.assertGreater(float(velocity[..., :2].abs().max()), .1)


if __name__ == "__main__":
    unittest.main()
