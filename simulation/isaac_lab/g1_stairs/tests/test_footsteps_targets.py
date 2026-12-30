import unittest
import torch
from simulation.isaac_lab.g1_stairs.footsteps.targets import planned_target_batch


class BatchedFootstepTests(unittest.TestCase):
    def build(self):
        return planned_target_batch(
            first_riser_x=torch.tensor([1., .8]),
            tread_depth=torch.tensor([.25, .3]),
            riser_height=torch.tensor([.20, .10]),
            step_count=3, first_foot=torch.tensor([0, 1]),
            target_index=torch.tensor([0, 4]),
            centre_y=torch.zeros(2), foot_separation=torch.tensor([.16, .20]))

    def test_flat_ground_targets_alternate_without_changing_stair_contract(self):
        params = dict(
            first_riser_x=torch.zeros(2),
            tread_depth=torch.full((2,), 0.20),
            riser_height=torch.zeros(2),
            step_count=3,
            first_foot=torch.tensor([0, 1]),
            target_index=torch.zeros(2, dtype=torch.long),
            centre_y=torch.zeros(2),
            foot_separation=torch.full((2,), 0.16),
        )
        targets, feet, valid = planned_target_batch(
            **params, flat_ground=True
        )
        self.assertEqual(feet.tolist(), [[0, 1], [1, 0]])
        self.assertEqual(valid.tolist(), [[True, True], [True, True]])
        self.assertTrue(torch.allclose(
            targets[:, :, 0],
            torch.tensor([[0.20, 0.40], [0.20, 0.40]])
        ))
        self.assertTrue(torch.allclose(
            targets[:, :, 1],
            torch.tensor([[0.08, -0.08], [-0.08, 0.08]])
        ))
        self.assertTrue(torch.all(targets[:, :, 2] == 0))

        params["riser_height"] = torch.full((2,), 0.20)
        stairs, _, _ = planned_target_batch(**params)
        self.assertTrue(torch.allclose(
            stairs[:, :, 0],
            torch.tensor([[0.085, 0.285], [0.085, 0.285]])
        ))
        self.assertTrue(torch.allclose(
            stairs[:, :, 2],
            torch.tensor([[0.20, 0.40], [0.20, 0.40]])
        ))

    def test_per_environment_geometry_and_foot(self):
        target, foot, valid = self.build()
        self.assertEqual(target.shape, (2, 2, 4))
        self.assertAlmostEqual(target[0, 0, 0].item(), 1.11, places=6)
        self.assertAlmostEqual(target[1, 0, 2].item(), .3)
        self.assertEqual(foot[0, 0].item(), 0)
        self.assertEqual(foot[1, 0].item(), 1)
        self.assertTrue(valid[1, 0].item())
        self.assertFalse(valid[1, 1].item())

def test_contact_landing_mask_judges_like_the_robot_program():
    from simulation.isaac_lab.g1_stairs.footsteps.targets import contact_landing_mask
    # tilted at the target | 13 cm short | on tread 1 | wrong foot loaded | tilted on tread 1
    # | 13 cm short of tread 1 | 20 cm past the first platform target | row not judged
    x = torch.tensor([0.89, 0.74, 0.90, 0.89, 1.12, 0.98, 2.075, 1.11])
    z = torch.tensor([0.006, 0.0, 0.15, 0.0, 0.166, 0.15, 0.45, 0.15])
    floor, tread, platform = [0.87, 0.1, 0.0, 0.0], [1.11, 0.1, 0.15, 0.0], [1.875, 0.1, 0.45, 0.0]
    target = torch.tensor([floor] * 4 + [tread, tread, platform, tread])
    n = len(x)
    supported = torch.tensor([[True, False]] * 3 + [[False, True]] + [[True, False]] * 4)
    out = contact_landing_mask(
        sole_centre=torch.stack((x, torch.full((n,), 0.1), z), -1)[:, None].expand(n, 2, 3),
        supported=supported, targets=target[:, None].expand(n, 2, 4),
        feet=torch.zeros(n, 2, dtype=torch.long), first_riser_x=torch.ones(n),
        tread_depth=torch.full((n,), 0.25), riser_height=torch.full((n,), 0.15), step_count=3,
        judged=torch.arange(n) < 7)
    assert not out[:, 1].any()
    assert out[:, 0].tolist() == [True, False, False, False, True, False, True, False]


if __name__ == '__main__':
    unittest.main()


class TreadShiftProbeTests(unittest.TestCase):
    def shifted(self, shift, idx):
        from simulation.isaac_lab.g1_stairs.footsteps import targets as ft
        try:
            ft.TREAD_TARGET_SHIFT_M = shift
            return ft.tread_target_x(torch.tensor(1.0), torch.tensor(0.25), idx, 3)
        finally:
            ft.TREAD_TARGET_SHIFT_M = ()

    def test_probe_moves_only_the_named_treads(self):
        idx = torch.tensor([0, 1, 2, 3])
        base = self.shifted((), idx)
        torch.testing.assert_close(base, torch.tensor([1.11, 1.36, 1.61, 1.875]))
        torch.testing.assert_close(self.shifted((0.015,), idx) - base, torch.tensor([0.015, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(self.shifted((0.0, -0.015), idx) - base, torch.tensor([0.0, -0.015, 0.0, 0.0]))

    def test_shifted_target_still_qualifies_its_tread(self):
        from simulation.isaac_lab.g1_stairs.footsteps import targets as ft
        from simulation.isaac_lab.g1_stairs.footsteps.targets import qualified_tread_mask
        x = dict(sole_bounds=torch.tensor([[[1.27, 1.40, .04, .12, .4, .4], [0., .1, -.12, -.04, 0., 0.]]]),
                 vertical_force=torch.tensor([[110., 110.]]),
                 targets=torch.tensor([[[1.345, .08, .4, 0.], [1.61, -.08, .6, 0.]]]),
                 feet=torch.tensor([[0, 1]]), valid=torch.ones((1, 2), dtype=torch.bool),
                 first_riser_x=torch.tensor([1.]), tread_depth=torch.tensor([.25]),
                 riser_height=torch.tensor([.2]), step_count=3, half_width=.6, full_sole=False)
        self.assertEqual(qualified_tread_mask(**x).tolist(), [[False, False]])  # off the nominal grid
        try:
            ft.TREAD_TARGET_SHIFT_M = (0.0, -0.015)
            self.assertEqual(qualified_tread_mask(**x).tolist(), [[True, False]])
        finally:
            ft.TREAD_TARGET_SHIFT_M = ()
