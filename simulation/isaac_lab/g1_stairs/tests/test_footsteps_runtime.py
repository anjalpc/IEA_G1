import unittest
import torch
from simulation.isaac_lab.g1_stairs.footsteps.runtime import FootstepRuntime

class FootstepRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FootstepRuntime(num_envs=2, device='cpu', step_count=3,
                                       first_foot=torch.tensor([0, 1]))
        self.geo = dict(first_riser_x=torch.tensor([1., 1.]),
                        tread_depth=torch.tensor([.25, .25]),
                        riser_height=torch.tensor([.2, .2]),
                        centre_y=torch.zeros(2), foot_separation=torch.full((2,), .16))

    def inputs(self):
        t, f, v = self.runtime.targets(**self.geo)
        sole = torch.zeros(2, 2, 3)
        sole[torch.arange(2), f[:, 0]] = t[:, 0, :3]
        return t, f, v, sole

    def update(self, supported):
        t, f, v, sole = self.inputs()
        return self.runtime.update(targets=t, feet=f, valid=v,
                                   sole_xyz=sole, supported=supported,
                                   xy_tolerance=.04, z_tolerance=.03)

    def test_landing_advances_only_assigned_foot(self):
        self.assertEqual(self.update(torch.tensor([[False, True], [True, False]])).tolist(), [False, False])
        self.assertEqual(self.update(torch.tensor([[True, True], [True, True]])).tolist(), [True, True])
        self.assertEqual(self.runtime.target_index.tolist(), [1, 1])

    def test_supported_hold_does_not_retrigger(self):
        self.update(torch.tensor([[True, False], [False, True]]))
        self.assertEqual(self.update(torch.tensor([[True, False], [False, True]])).tolist(), [False, False])
        self.assertEqual(self.runtime.completed.tolist(), [1, 1])

    def test_distance_rejects_false_landing(self):
        t, f, v, sole = self.inputs()
        sole[:, :, 0] += .4
        result = self.runtime.update(targets=t, feet=f, valid=v,
                                     sole_xyz=sole, supported=torch.tensor([[True, False], [False, True]]),
                                     xy_tolerance=.04, z_tolerance=.03)
        self.assertEqual(result.tolist(), [False, False])
        self.assertEqual(self.runtime.target_index.tolist(), [0, 0])

    def test_partial_reset_isolated(self):
        self.update(torch.tensor([[True, False], [False, True]]))
        self.runtime.reset(torch.tensor([0]))
        self.assertEqual(self.runtime.target_index.tolist(), [0, 1])
        self.assertEqual(self.runtime.was_supported.tolist(), [[False, False], [False, True]])

    def test_flat_targets_reuse_runtime(self):
        geo = dict(
            first_riser_x=torch.zeros(2),
            tread_depth=torch.full((2,), 0.20),
            riser_height=torch.zeros(2),
            centre_y=torch.zeros(2),
            foot_separation=torch.full((2,), 0.16),
        )

        targets, feet, valid = self.runtime.targets(
            **geo, flat_ground=True
        )
        self.assertEqual(feet.tolist(), [[0, 1], [1, 0]])
        self.assertTrue(valid.all().item())
        self.assertTrue(torch.allclose(
            targets[:, 0, 0], torch.tensor([0.20, 0.20])
        ))
        self.assertTrue(torch.all(targets[:, :, 2] == 0))

        sole = torch.zeros(2, 2, 3)
        sole[torch.arange(2), feet[:, 0]] = targets[:, 0, :3]

        first = self.runtime.update(
            targets=targets, feet=feet, valid=valid,
            sole_xyz=sole,
            supported=torch.tensor([[True, False], [False, True]]),
            xy_tolerance=0.08, z_tolerance=0.025,
        )
        self.assertEqual(first.tolist(), [True, True])
        self.assertEqual(self.runtime.target_index.tolist(), [1, 1])

        next_targets, next_feet, next_valid = self.runtime.targets(
            **geo, flat_ground=True
        )
        self.assertTrue(next_valid.all().item())
        self.assertEqual(next_feet.tolist(), [[1, 0], [0, 1]])
        self.assertTrue(torch.allclose(
            next_targets[:, 0, 0], torch.tensor([0.40, 0.40])
        ))

        stair_targets, _, _ = self.runtime.targets(**self.geo)
        self.assertTrue(torch.all(stair_targets[:, 0, 2] > 0))

    def test_observation_shape(self):
        t, f, v, sole = self.inputs()
        out = self.runtime.observation(targets=t, feet=f, valid=v,
                                       root_xyz=torch.zeros(2, 3), root_yaw=torch.zeros(2), position_scale=1.)
        self.assertEqual(out.shape, (2, 14))

if __name__ == '__main__':
    unittest.main()


class PerEnvironmentToleranceTests(unittest.TestCase):
    def test_one_radius_per_environment(self):
        runtime = FootstepRuntime(num_envs=2, device='cpu', step_count=3,
                                  first_foot=torch.tensor([0, 0]))
        geo = dict(first_riser_x=torch.tensor([1., 1.]), tread_depth=torch.tensor([.25, .25]),
                   riser_height=torch.tensor([.2, .2]), centre_y=torch.zeros(2),
                   foot_separation=torch.full((2,), .16))
        t, f, v = runtime.targets(**geo)
        sole = torch.zeros(2, 2, 3)
        sole[torch.arange(2), f[:, 0]] = t[:, 0, :3]
        sole[:, :, 1] += .15  # both 15 cm to the side
        runtime.update(targets=t, feet=f, valid=v, sole_xyz=sole,
                       supported=torch.zeros(2, 2, dtype=torch.bool),
                       xy_tolerance=.125, z_tolerance=.01)
        hit = runtime.update(targets=t, feet=f, valid=v, sole_xyz=sole,
                             supported=torch.ones(2, 2, dtype=torch.bool),
                             xy_tolerance=torch.tensor([.125, .20]), z_tolerance=.01)
        self.assertEqual(hit.tolist(), [False, True])

    def test_rejects_bad_tolerance(self):
        runtime = FootstepRuntime(num_envs=2, device='cpu', step_count=3,
                                  first_foot=torch.tensor([0, 0]))
        args = dict(targets=torch.zeros(2, 2, 4), feet=torch.tensor([[0, 1], [0, 1]]),
                    valid=torch.ones(2, 2, dtype=torch.bool), sole_xyz=torch.zeros(2, 2, 3),
                    supported=torch.ones(2, 2, dtype=torch.bool), z_tolerance=.01)
        for bad in (0.0, torch.tensor([.1, 0.]), torch.tensor([.1, .1, .1])):
            with self.assertRaises(ValueError):
                runtime.update(xy_tolerance=bad, **args)
