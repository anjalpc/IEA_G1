import unittest
import torch
from simulation.isaac_lab.g1_stairs.footsteps.targets import (
    qualified_tread_mask,
    qualified_flat_mask,
    tread_placement_quality,
)

class TreadTests(unittest.TestCase):
    def setup(self):
        bounds=torch.tensor([[[1.06,1.19,.04,.12,.2,.2],[0.,.1,-.12,-.04,0.,0.]]])
        force=torch.tensor([[110.,110.]])
        targets=torch.tensor([[[1.11,.08,.2,0.],[1.36,-.08,.4,0.]]])  # planner tread targets
        feet=torch.tensor([[0,1]])
        valid=torch.ones((1,2),dtype=torch.bool)
        return dict(sole_bounds=bounds,vertical_force=force,targets=targets,feet=feet,
                    valid=valid, first_riser_x=torch.tensor([1.]),
                    tread_depth=torch.tensor([.25]),riser_height=torch.tensor([.2]),
                    step_count=3,half_width=.6)
    def test_assigned_sole_on_tread(self):
        x=self.setup()
        self.assertEqual(qualified_tread_mask(**x).tolist(),[[True,False]])
    def test_riser_overlap_rejected(self):
        x=self.setup();x['sole_bounds'][0,0,0]=.99
        self.assertEqual(qualified_tread_mask(**x).tolist(),[[False,False]])
    def test_wrong_height_rejected(self):
        x=self.setup();x['sole_bounds'][0,0,4:]=.05
        self.assertEqual(qualified_tread_mask(**x).tolist(),[[False,False]])
    def test_unloaded_rejected(self):
        x=self.setup();x['vertical_force'][0,0]=0
        self.assertEqual(qualified_tread_mask(**x).tolist(),[[False,False]])

    def test_centre_on_tread_passes_only_lenient_check(self):
        # Tread 1 spans [1.0, 1.25]. Heel 0.5 cm over the front edge: only the
        # lenient (training) check accepts it, which allows up to
        # TREAD_HEEL_OVERHANG_M = 1 cm (patch 38; it was 3 cm before).
        x=self.setup();x['sole_bounds'][0,0,0:2]=torch.tensor([.995,1.175])
        self.assertEqual(qualified_tread_mask(**x).tolist(),[[False,False]])
        self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[True,False]])

    def test_lenient_check_rejects_heel_beyond_the_overhang_limit(self):
        x=self.setup();x['sole_bounds'][0,0,0:2]=torch.tensor([.98,1.16])   # heel 2 cm over
        self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[False,False]])

    def test_landing_toe_clearance_on_treads_and_at_the_stop(self):
        # Patch 98: toe 2.5 cm before riser 2 (tread 1) and before riser 1 (stop)
        # is accepted as before, rejected with a 3 cm clearance; 3.5 cm passes both.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        from simulation.isaac_lab.g1_stairs.footsteps.targets import APPROACH_LAST_GAP_M
        x = self.setup(); x['sole_bounds'][0, 0, 0:2] = torch.tensor([1.04, 1.225])
        stop = self.setup(); stop['targets'][0, 0, 0] = 1.0 - APPROACH_LAST_GAP_M
        stop['targets'][0, 0, 2] = 0.0
        stop['sole_bounds'][0, 0] = torch.tensor([0.79, 0.975, .04, .12, 0., 0.])
        stop['approach_steps'] = 1
        self.assertEqual(qualified_tread_mask(**x, full_sole=False).tolist(), [[True, False]])
        self.assertEqual(qualified_tread_mask(**stop, full_sole=False).tolist(), [[True, False]])
        saved = tr.LANDING_TOE_CLEARANCE_M
        try:
            tr.configure_landing_toe_clearance(0.03)
            self.assertEqual(qualified_tread_mask(**x, full_sole=False).tolist(), [[False, False]])
            self.assertEqual(qualified_tread_mask(**stop, full_sole=False).tolist(), [[False, False]])
            x['sole_bounds'][0, 0, 0:2] = torch.tensor([1.03, 1.215])
            stop['sole_bounds'][0, 0, 0:2] = torch.tensor([0.78, 0.965])
            self.assertEqual(qualified_tread_mask(**x, full_sole=False).tolist(), [[True, False]])
            self.assertEqual(qualified_tread_mask(**stop, full_sole=False).tolist(), [[True, False]])
        finally:
            tr.LANDING_TOE_CLEARANCE_M = saved

    def test_platform_overshoot_accepted_on_both_platform_targets(self):
        # Patch 59: platform 1 (1.75-2.00) and platform 2 (2.00-2.25) both
        # accept a landing past the cell; behind the cell start is rejected.
        for target_x, sole in ((1.875, (1.92, 2.10)), (2.125, (2.20, 2.38))):
            x=self.setup(); x['targets'][0,0,0]=target_x; x['targets'][0,0,2]=.6
            x['sole_bounds'][0,0,0:2]=torch.tensor(sole); x['sole_bounds'][0,0,4:]=.6
            self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[True,False]])
            x['sole_bounds'][0,0,0:2]=torch.tensor((target_x-0.30, target_x-0.12))
            self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[False,False]])

    def test_lenient_check_still_needs_correct_tread_level_and_load(self):
        x=self.setup();x['sole_bounds'][0,0,0:2]=torch.tensor([1.27,1.45])
        self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[False,False]])
        x=self.setup();x['sole_bounds'][0,0,4:]=.05
        self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[False,False]])
        x=self.setup();x['vertical_force'][0,0]=0
        self.assertEqual(qualified_tread_mask(**x,full_sole=False).tolist(),[[False,False]])


class FlatLandingTests(unittest.TestCase):
    def inputs(self):
        return dict(
            sole_centre=torch.tensor([[
                [0.20, 0.08, 0.015],
                [0.02, -0.08, 0.015],
            ]]),
            sole_bounds=torch.tensor([[
                [0.11, 0.29, 0.045, 0.115, 0.0, 0.03],
                [-0.07, 0.11, -0.115, -0.045, 0.0, 0.03],
            ]]),
            vertical_force=torch.tensor([[90.0, 90.0]]),
            targets=torch.tensor([[
                [0.20, 0.08, 0.0, 0.0],
                [0.40, -0.08, 0.0, 0.0],
            ]]),
            feet=torch.tensor([[0, 1]]),
            valid=torch.tensor([[True, True]]),
            half_width=0.60,
        )

    def test_assigned_foot_qualifies(self):
        self.assertEqual(
            qualified_flat_mask(**self.inputs()).tolist(),
            [[True, False]],
        )

    def test_distant_foot_rejected(self):
        args = self.inputs()
        args["sole_centre"][0, 0, 0] = 0.40
        self.assertEqual(
            qualified_flat_mask(**args).tolist(),
            [[False, False]],
        )

    def test_airborne_foot_rejected(self):
        args = self.inputs()
        args["sole_bounds"][0, 0, 4] = 0.10
        self.assertEqual(
            qualified_flat_mask(**args).tolist(),
            [[False, False]],
        )

    def test_unloaded_foot_rejected(self):
        args = self.inputs()
        args["vertical_force"][0, 0] = 0.0
        self.assertEqual(
            qualified_flat_mask(**args).tolist(),
            [[False, False]],
        )

    def test_outside_course_rejected(self):
        args = self.inputs()
        args["sole_bounds"][0, 0, 3] = 0.70
        self.assertEqual(
            qualified_flat_mask(**args).tolist(),
            [[False, False]],
        )

    def test_invalid_target_rejected(self):
        args = self.inputs()
        args["valid"][0, 0] = False
        self.assertEqual(
            qualified_flat_mask(**args).tolist(),
            [[False, False]],
        )


class TreadPlacementQualityTests(unittest.TestCase):
    """1.0 on the planned target (1.5 cm behind the tread centre), 0.5 at the
    heel-overhang limit behind it and at riser contact ahead of it."""
    def args(self, heel, target_x=1.11, riser=0.04):
        bounds = torch.tensor([[[heel, heel + 0.18, .04, .12, .04, .04],
                                [0., .18, -.12, -.04, 0., 0.]]])
        return dict(sole_bounds=bounds, targets=torch.tensor([[[target_x, .08, .04, 0.], [1.36, -.08, .08, 0.]]]),
                    feet=torch.tensor([[0, 1]]), first_riser_x=torch.tensor([1.]),
                    tread_depth=torch.tensor([.25]), riser_height=torch.tensor([riser]), step_count=3)

    def q(self, **kw):
        return tread_placement_quality(**self.args(**kw)).item()

    def test_target_pays_full(self):
        self.assertAlmostEqual(self.q(heel=1.02), 1.0, places=5)

    def test_acceptance_limit_pays_floor(self):
        self.assertAlmostEqual(self.q(heel=0.99), 0.5, places=5)
        self.assertAlmostEqual(self.q(heel=0.95), 0.5, places=5)

    def test_riser_contact_pays_floor(self):
        # sphere toe 1.5 cm short of riser 2 (1.25 m): heel 1.055
        self.assertAlmostEqual(self.q(heel=1.055), 0.5, places=4)
        self.assertAlmostEqual(self.q(heel=1.07), 0.5, places=5)

    def test_linear_on_each_side(self):
        self.assertAlmostEqual(self.q(heel=1.0), 1 - 0.5 * 0.02 / 0.03, places=4)
        self.assertAlmostEqual(self.q(heel=1.04), 1 - 0.5 * 0.02 / 0.035, places=4)
        self.assertGreater(self.q(heel=1.01), self.q(heel=1.0))
        self.assertGreater(self.q(heel=1.03), self.q(heel=1.04))

    def test_non_tread_rows_pay_full(self):
        self.assertEqual(self.q(heel=0.5, target_x=0.8), 1.0)      # approach
        self.assertEqual(self.q(heel=1.6, target_x=1.875), 1.0)    # platform
        self.assertEqual(self.q(heel=0.99, riser=0.0), 1.0)        # flat tile

    def lq(self, heel, target_x, riser=0.04, dy=0.0):
        a = self.args(heel=heel, target_x=target_x, riser=riser)
        b = a["sole_bounds"]
        centre = torch.stack([0.5 * (b[..., 0] + b[..., 1]), 0.5 * (b[..., 2] + b[..., 3]) + dy,
                              b[..., 4]], dim=-1)
        return tread_placement_quality(**a, sole_centre=centre, level_radius=0.125).item()

    def test_level_targets_graded_by_distance(self):
        # Patch 72: non-tread targets pay 1.0 on target, 0.5 at the 12.5 cm radius.
        self.assertAlmostEqual(self.lq(heel=0.71, target_x=0.8), 1.0, places=5)      # approach, on target
        self.assertAlmostEqual(self.lq(heel=0.75, target_x=0.8), 1 - 0.5 * 0.04 / 0.125, places=4)
        self.assertAlmostEqual(self.lq(heel=0.67, target_x=0.8), 1 - 0.5 * 0.04 / 0.125, places=4)
        self.assertAlmostEqual(self.lq(heel=0.95, target_x=0.8), 0.5, places=5)      # beyond the radius
        self.assertAlmostEqual(self.lq(heel=0.71, target_x=0.8, riser=0.0, dy=0.03), 1 - 0.5 * 0.03 / 0.125, places=4)
        self.assertAlmostEqual(self.lq(heel=1.785, target_x=1.875), 1.0, places=5)   # platform

    def test_tread_graded_sideways_when_configured(self):
        # Run O: free up to 4 cm beside the target, 0.5 at 12.5 cm, on top of the forward grade.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as ft
        def q(dy, heel=1.02, target_x=1.11):
            a = self.args(heel=heel, target_x=target_x)
            a["sole_bounds"][:, 0, 2:4] += dy
            b = a["sole_bounds"]
            centre = torch.stack([0.5 * (b[..., 0] + b[..., 1]), 0.5 * (b[..., 2] + b[..., 3]), b[..., 4]], dim=-1)
            return tread_placement_quality(**a, sole_centre=centre, level_radius=0.125).item()
        self.assertAlmostEqual(q(0.10), 1.0, places=5)              # off by default
        level = q(0.10, heel=0.71, target_x=0.8)
        try:
            ft.configure_tread_side_free(0.04)
            for dy, expected in ((0.0, 1.0), (0.04, 1.0), (-0.04, 1.0), (0.0825, 0.75), (-0.0825, 0.75), (0.125, 0.5), (0.18, 0.5)):
                with self.subTest(dy=dy):
                    self.assertAlmostEqual(q(dy), expected, places=4)
            self.assertAlmostEqual(q(0.0825, heel=1.0), 0.75 * (1 - 0.5 * 0.02 / 0.03), places=4)
            self.assertAlmostEqual(q(0.10, heel=0.71, target_x=0.8), level, places=5)   # ground targets as before
        finally:
            ft.configure_tread_side_free(None)

    def test_pre_riser_graded_tightly_when_configured(self):
        # Patch 79: pre-riser target 16.3 cm before the riser, 0.5 at 2 cm x error.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as ft
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        saved = (ft.APPROACH_LAST_GAP_M, tr.APPROACH_LAST_GAP_M, tr.PRE_RISER_RADIUS_M,
                 tr.PRE_RISER_WEIGHT, tr.PRE_RISER_FLOOR)
        try:
            ft.configure_pre_riser(0.163, 0.02)
            t = 1.0 - 0.163
            self.assertAlmostEqual(self.lq(heel=t - 0.09, target_x=t), 1.0, places=4)
            self.assertAlmostEqual(self.lq(heel=t - 0.08, target_x=t), 0.75, places=3)   # 1 cm long
            self.assertAlmostEqual(self.lq(heel=t - 0.13, target_x=t), 0.5, places=4)    # 4 cm short
            self.assertAlmostEqual(self.lq(heel=t - 0.08, target_x=t, riser=0.0), 1 - 0.5 * 0.01 / 0.125, places=4)  # flat tile: unchanged
            self.assertAlmostEqual(self.lq(heel=t - 0.34, target_x=t - 0.25), 1 - 0.5 * 0.0 / 0.125, places=4)       # earlier approach target: unchanged
        finally:
            (ft.APPROACH_LAST_GAP_M, tr.APPROACH_LAST_GAP_M, tr.PRE_RISER_RADIUS_M,
             tr.PRE_RISER_WEIGHT, tr.PRE_RISER_FLOOR) = saved

    def test_pre_riser_weight_and_floor(self):
        # Patch 86: pay weight x (1 at the target, floor at the radius); other targets unchanged.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as ft
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        saved = (ft.APPROACH_LAST_GAP_M, tr.APPROACH_LAST_GAP_M, tr.PRE_RISER_RADIUS_M,
                 tr.PRE_RISER_WEIGHT, tr.PRE_RISER_FLOOR)
        try:
            ft.configure_pre_riser(0.15, 0.02, 5.0, 0.0)
            t = 1.0 - 0.15
            self.assertAlmostEqual(self.lq(heel=t - 0.09, target_x=t), 5.0, places=3)
            self.assertAlmostEqual(self.lq(heel=t - 0.10, target_x=t), 2.5, places=3)    # 1 cm short
            self.assertAlmostEqual(self.lq(heel=t - 0.13, target_x=t), 0.0, places=4)    # beyond the radius
            self.assertAlmostEqual(self.lq(heel=t - 0.34, target_x=t - 0.25), 1.0, places=4)  # earlier approach target
            self.assertAlmostEqual(self.lq(heel=1.02, target_x=1.11), self.q(heel=1.02), places=6)  # tread 1
        finally:
            (ft.APPROACH_LAST_GAP_M, tr.APPROACH_LAST_GAP_M, tr.PRE_RISER_RADIUS_M,
             tr.PRE_RISER_WEIGHT, tr.PRE_RISER_FLOOR) = saved

    def test_heel_zero_grades_short_landings_to_zero(self):
        # Patch 91: target heel +2 cm (1.02) pays 1, heel at the edge 0, behind it 0;
        # forward side and non-tread targets unchanged.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        before = {h: self.q(heel=h) for h in (1.03, 1.04, 1.055)}
        saved = tr.TREAD_HEEL_ZERO_M
        try:
            tr.configure_tread_heel_zero(0.0)
            self.assertAlmostEqual(self.q(heel=1.02), 1.0, places=5)
            self.assertAlmostEqual(self.q(heel=1.01), 0.5, places=4)
            self.assertAlmostEqual(self.q(heel=1.0), 0.0, places=5)
            self.assertAlmostEqual(self.q(heel=0.99), 0.0, places=5)
            for h, v in before.items():
                self.assertAlmostEqual(self.q(heel=h), v, places=6)
            self.assertEqual(self.q(heel=0.5, target_x=0.8), 1.0)     # approach
            self.assertEqual(self.q(heel=0.99, riser=0.0), 1.0)       # flat tile
            tr.configure_tread_heel_zero(None)
            self.assertAlmostEqual(self.q(heel=0.99), 0.5, places=5)  # off: as before
        finally:
            tr.TREAD_HEEL_ZERO_M = saved

    def test_toe_zero_grades_long_landings_to_zero(self):
        # Patch 92: target heel 1.02 pays 1; toe 2 cm before riser 2 (heel 1.05) 0,
        # beyond 0; short side and non-tread targets unchanged.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        before = {h: self.q(heel=h) for h in (0.99, 1.0, 1.01)}
        saved = tr.TREAD_TOE_ZERO_M
        try:
            tr.configure_tread_toe_zero(0.02)
            self.assertAlmostEqual(self.q(heel=1.02), 1.0, places=5)
            self.assertAlmostEqual(self.q(heel=1.035), 0.5, places=4)
            self.assertAlmostEqual(self.q(heel=1.05), 0.0, places=4)
            self.assertAlmostEqual(self.q(heel=1.07), 0.0, places=5)
            for h, v in before.items():
                self.assertAlmostEqual(self.q(heel=h), v, places=6)
            self.assertEqual(self.q(heel=0.85, target_x=0.8), 1.0)    # approach
            self.assertEqual(self.q(heel=1.07, riser=0.0), 1.0)       # flat tile
            tr.configure_tread_toe_zero(None)
            self.assertAlmostEqual(self.q(heel=1.07), 0.5, places=5)  # off: as before
        finally:
            tr.TREAD_TOE_ZERO_M = saved

    def test_first_platform_landing_has_no_riser_ahead(self):
        # Patch 129: target heel 1.52; short side as a tread, long side as level ground.
        import simulation.isaac_lab.g1_stairs.footsteps.targets as tr
        saved = tr.TREAD_HEEL_ZERO_M, tr.TREAD_TOE_ZERO_M
        try:
            tr.configure_tread_heel_zero(0.0)
            tr.configure_tread_toe_zero(0.02)
            pay = lambda heel: self.lq(heel=heel, target_x=1.61)
            self.assertAlmostEqual(pay(1.50), 0.0, places=4)      # heel on the edge
            self.assertAlmostEqual(pay(1.51), 0.5, places=4)
            self.assertAlmostEqual(pay(1.52), 1.0, places=4)
            self.assertAlmostEqual(pay(1.55), 1 - 0.5 * 0.03 / 0.125, places=4)   # was 0
            self.assertAlmostEqual(pay(1.80), 0.5, places=4)
            self.assertAlmostEqual(self.lq(heel=1.05, target_x=1.11), 0.0, places=4)   # treads as before
            self.assertAlmostEqual(self.lq(heel=1.30, target_x=1.36), 0.0, places=4)
        finally:
            tr.TREAD_HEEL_ZERO_M, tr.TREAD_TOE_ZERO_M = saved

    def test_level_grading_leaves_treads_unchanged(self):
        for heel in (0.99, 1.0, 1.02, 1.04):
            self.assertAlmostEqual(self.lq(heel=heel, target_x=1.11), self.q(heel=heel), places=6)
