import math
import unittest

import torch

from simulation.isaac_lab.g1_stairs.footsteps import clock as fc


class ClockConfigTests(unittest.TestCase):
    GOOD = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7,
            "period_stairs_s": 1.3, "period_jitter": 0.1, "max_stride_m": 0.55}

    def test_disabled_and_valid(self):
        self.assertIsNone(fc.validate_clock_cfg(None))
        self.assertIsNone(fc.validate_clock_cfg({"enabled": False}))
        self.assertEqual(fc.validate_clock_cfg(dict(self.GOOD)),
                         {**self.GOOD, "period_stairs_per_m": 0.0, "period_stairs_rise_from_m": 0.0})

    def test_rejects_bad_values(self):
        for change in ({"period_fast_s": 1.2},            # faster than slow
                       {"period_jitter": 0.5},
                       {"period_stairs_s": 3.0},
                       {"max_stride_m": 2.0},
                       {"typo": 1},
                       {"approach_step_tolerance": 1.0},
                       {"other_foot_after_climb": 1},
                       {"floor_landing_by_contact": "yes"},
                       {"stair_landing_by_contact": 1},
                       {"period_s": [0.6, 1.2]}):          # old key
            with self.assertRaises(ValueError):
                fc.validate_clock_cfg({**self.GOOD, **change})
        missing = dict(self.GOOD)
        del missing["period_jitter"]
        with self.assertRaises(ValueError):
            fc.validate_clock_cfg(missing)


class ScheduleTests(unittest.TestCase):
    def test_alternating_swings_and_assignment(self):
        phase = torch.tensor([0.05, 0.3, 0.55, 0.8])
        swing, assigned = fc.clock_schedule(phase)
        # double support, left swing, double support, right swing
        self.assertEqual(swing.tolist(), [[False, False], [True, False],
                                          [False, False], [False, True]])
        # assigned = swinging foot, or next one in double support
        self.assertEqual(assigned.tolist(), [0, 0, 1, 1])

    def test_swing_fractions_cover_cycle(self):
        total = 2 * (fc.DOUBLE_SUPPORT_FRACTION + fc.SINGLE_SUPPORT_FRACTION)
        self.assertAlmostEqual(total, 1.0)

    def test_features_zero_when_standing(self):
        phase = torch.tensor([0.25, 0.25])
        out = fc.clock_features(phase, torch.tensor([True, False]))
        self.assertAlmostEqual(out[0, 0].item(), 1.0, places=6)
        self.assertEqual(out[1].tolist(), [0.0, 0.0])

    def test_speed_period(self):
        cfg = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_jitter": 0.1, "max_stride_m": 0.55}
        speed = torch.tensor([0.0, 0.1, 0.35, 0.6, 1.0, 0.35])
        scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.1])
        out = fc.speed_period(speed, scale, cfg)
        self.assertAlmostEqual(out[0].item(), 1.0, places=6)       # slow end
        self.assertAlmostEqual(out[1].item(), 1.0, places=6)
        self.assertAlmostEqual(out[2].item(), 0.85, places=6)      # halfway
        self.assertAlmostEqual(out[3].item(), 0.7, places=6)       # fast end
        self.assertAlmostEqual(out[4].item(), 0.55, places=6)      # stride cap 0.55 m
        self.assertAlmostEqual(out[5].item(), 0.935, places=6)     # jitter scale

    def test_walk_period_level_rows(self):
        cfg = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_jitter": 0.1, "max_stride_m": 0.55}
        speed = torch.tensor([0.35, 0.35, 1.0, 0.35])
        scale = torch.tensor([1.0, 1.0, 1.0, 1.1])
        level = torch.tensor([True, False, True, True])
        # no period_level_s: speed_period everywhere
        torch.testing.assert_close(fc.walk_period(speed, scale, level, cfg), fc.speed_period(speed, scale, cfg))
        out = fc.walk_period(speed, scale, level, {**cfg, "period_level_s": 0.6})
        self.assertAlmostEqual(out[0].item(), 0.6, places=6)       # level: fixed cycle
        self.assertAlmostEqual(out[1].item(), 0.85, places=6)      # approach: speed cycle
        self.assertAlmostEqual(out[2].item(), 0.55, places=6)      # stride cap
        self.assertAlmostEqual(out[3].item(), 0.6, places=6)       # no jitter on level rows

    def test_period_level_validated(self):
        base = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_stairs_s": 1.25,
                "period_jitter": 0.1, "max_stride_m": 0.55}
        self.assertNotIn("period_level_s", fc.validate_clock_cfg(base))
        self.assertEqual(fc.validate_clock_cfg({**base, "period_level_s": 0.6})["period_level_s"], 0.6)
        with self.assertRaises(ValueError):
            fc.validate_clock_cfg({**base, "period_level_s": 0.3})

    def test_level_rewards_off_validated(self):
        base = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_stairs_s": 1.25,
                "period_jitter": 0.1, "max_stride_m": 0.55}
        self.assertNotIn("level_rewards_off", fc.validate_clock_cfg(base))
        self.assertTrue(fc.validate_clock_cfg({**base, "level_rewards_off": True})["level_rewards_off"])
        self.assertNotIn("level_rewards_off", fc.validate_clock_cfg({**base, "level_rewards_off": False}))
        with self.assertRaises(ValueError):
            fc.validate_clock_cfg({**base, "level_rewards_off": "yes"})

    def test_level_rewards_start_validated(self):
        base = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_stairs_s": 1.25,
                "period_jitter": 0.1, "max_stride_m": 0.55, "level_rewards_off": True}
        self.assertEqual(fc.validate_clock_cfg({**base, "level_rewards_start_s": 1.0})["level_rewards_start_s"], 1.0)
        self.assertNotIn("level_rewards_start_s", fc.validate_clock_cfg(base))
        for bad in ({**base, "level_rewards_start_s": 4.0},
                    {**base, "level_rewards_off": False, "level_rewards_start_s": 1.0}):
            with self.assertRaises(ValueError):
                fc.validate_clock_cfg(bad)

    def test_level_rewards_paid_after_climb_validated(self):
        base = {"enabled": True, "period_slow_s": 1.0, "period_fast_s": 0.7, "period_stairs_s": 1.25,
                "period_jitter": 0.1, "max_stride_m": 0.55, "level_rewards_off": True}
        self.assertTrue(fc.validate_clock_cfg({**base, "level_rewards_paid_after_climb": True})["level_rewards_paid_after_climb"])
        self.assertNotIn("level_rewards_paid_after_climb", fc.validate_clock_cfg(base))
        for bad in ({**base, "level_rewards_paid_after_climb": "yes"},
                    {**base, "level_rewards_off": False, "level_rewards_paid_after_climb": True}):
            with self.assertRaises(ValueError):
                fc.validate_clock_cfg(bad)

    def test_unpay_level_ground(self):
        from types import SimpleNamespace
        env = SimpleNamespace(_g1_footstep_acquisition_paid=torch.tensor([True, True, False]),
                              _g1_footstep_net_progress=torch.tensor([0.5, 0.5, 0.5]),
                              _g1_footstep_swing_clearance=torch.tensor([1.0, 1.0, 1.0]))
        fc.unpay_level_ground(env, torch.tensor([True, False, True]))
        self.assertEqual(env._g1_footstep_acquisition_paid.tolist(), [False, True, False])
        self.assertEqual(env._g1_footstep_net_progress.tolist(), [0.0, 0.5, 0.0])
        self.assertEqual(env._g1_footstep_swing_clearance.tolist(), [0.0, 1.0, 0.0])
        self.assertIn("_g1_footstep_stance_knee_bend", fc.LEVEL_UNPAID)

    def test_own_window(self):
        phase = torch.tensor([0.10, 0.20, 0.60, 0.70, 0.10, 0.60])
        foot = torch.tensor([0, 0, 0, 0, 1, 1])
        self.assertEqual(fc.own_window(phase, foot).tolist(),
                         [False, True, True, False, True, False])

    def test_approach_steps_left(self):
        step = torch.full((6,), 0.2)
        distance = torch.tensor([0.20, 0.25, 0.26, 0.90, 0.0, -0.3])
        out = fc.approach_steps_left(distance, step)
        # one step up to 25% long; 0.26 m becomes two; passed counts as one
        self.assertEqual(out.tolist(), [1.0, 1.0, 2.0, 5.0, 1.0, 1.0])
        # run M: one step up to 50% long
        out = fc.approach_steps_left(torch.tensor([0.29, 0.30, 0.31]), torch.full((3,), 0.2), 0.5)
        self.assertEqual(out.tolist(), [1.0, 1.0, 2.0])

    def test_follow_plan_foot(self):
        # rows: right swing opens but the plan waits for left (shift); right
        # swing opens for the planned right foot (keep); inside the right
        # swing with the plan already on left (keep); double support (keep,
        # a late touchdown can still count); not a stair row (keep).
        phase = torch.tensor([0.66, 0.66, 0.80, 0.55, 0.66])
        was_swinging = torch.tensor([False, False, True, False, False])
        plan_foot = torch.tensor([0, 1, 0, 0, 0])
        rows = torch.tensor([True, True, True, True, False])
        out = fc.follow_plan_foot(phase, was_swinging, plan_foot, rows)
        self.assertAlmostEqual(out[0].item(), 0.16, places=5)   # left swings again
        self.assertEqual(out[1:].tolist(), phase[1:].tolist())
        swing, _ = fc.clock_schedule(out)
        self.assertEqual(swing[0].tolist(), [True, False])

    def test_moving(self):
        cmd = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.2]])
        self.assertEqual(fc.moving(cmd).tolist(), [False, True, True])


class OffBeatStepTests(unittest.TestCase):
    def step(self, prev, sup, turn, x, rows=(True,)):
        b = lambda v: torch.tensor([v], dtype=torch.bool)
        return fc.off_beat_steps(b(prev), b(sup), self.on_turn, self.x0,
                                 torch.tensor([x]), b(turn), torch.tensor(rows))

    def setUp(self):
        self.on_turn = torch.ones((1, 2), dtype=torch.bool)
        self.x0 = torch.zeros((1, 2))

    def test_step_on_its_turn_is_free_and_off_turn_costs(self):
        # left lifts on its turn, lands 25 cm on: free
        n, self.on_turn, self.x0 = self.step([1, 1], [0, 1], [1, 0], [0.0, 0.0])
        n, self.on_turn, self.x0 = self.step([0, 1], [1, 1], [0, 1], [0.25, 0.0])
        self.assertEqual(n.item(), 0.0)
        # right lifts while it is not its turn, lands 17 cm on: one off-beat step
        n, self.on_turn, self.x0 = self.step([1, 1], [1, 0], [1, 0], [0.25, 0.0])
        n, self.on_turn, self.x0 = self.step([1, 0], [1, 1], [1, 0], [0.25, 0.17])
        self.assertEqual(n.item(), 1.0)

    def test_replant_on_the_spot_and_other_rows_are_free(self):
        n, self.on_turn, self.x0 = self.step([1, 1], [1, 0], [1, 0], [0.0, 0.10])
        n, _, _ = self.step([1, 0], [1, 1], [1, 0], [0.0, 0.12])        # moved 2 cm
        self.assertEqual(n.item(), 0.0)
        n, _, _ = self.step([1, 0], [1, 1], [1, 0], [0.0, 0.30], rows=(False,))
        self.assertEqual(n.item(), 0.0)                                    # not on the plan

    def test_missed_touchdown_is_the_attempt(self):
        t = lambda *v: torch.tensor(v, dtype=torch.bool)
        prev = torch.tensor([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1]], dtype=torch.bool)
        now = torch.ones(5, 2, dtype=torch.bool)
        right = torch.tensor([1, 1, 1, 1, 1])
        missed = fc.missed_touchdown(prev, now, right, t(1, 1, 0, 1, 1), t(1, 1, 1, 0, 1),
                                     t(0, 1, 0, 0, 0))
        # row 0: assigned right foot lands, no hit -> missed; row 1: lands and hits;
        # row 2: not on the plan; row 3: target not valid; row 4: the other foot lands
        self.assertEqual(missed.tolist(), [True, False, False, False, False])

    def test_reset_clears_the_bookkeeping(self):
        state = fc.RollingClockState(2, "cpu")
        state.liftoff_on_turn[:] = False
        state.prev_supported[:] = True
        state.reset(torch.tensor([0]), 0.0)
        self.assertEqual(state.liftoff_on_turn[0].tolist(), [True, True])
        self.assertEqual(state.prev_supported[0].tolist(), [False, False])
        self.assertEqual(state.liftoff_on_turn[1].tolist(), [False, False])
        state.off_beat_since_hit[:] = True
        state.reset(torch.tensor([1]), 0.0)
        self.assertEqual(state.off_beat_since_hit.tolist(), [True, False])


class LandingImpactTests(unittest.TestCase):
    """Patch 36: touchdown speed cost and the late-swing height cap."""

    def test_swing_progress_per_foot(self):
        p = fc.swing_progress(torch.tensor([0.0, 0.15, 0.325, 0.45, 0.65, 0.825, 0.99]))
        left, right = p[:, 0].tolist(), p[:, 1].tolist()
        self.assertEqual([round(v, 4) for v in left], [0.0, 0.0, 0.5, 0.8571, 0.0, 0.0, 0.0])
        self.assertEqual([round(v, 4) for v in right], [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.9714])

    def test_late_swing_cap(self):
        cap = fc.late_swing_cap(torch.tensor([[0.0, 0.5], [0.75, 0.99]]))
        self.assertEqual([round(v, 4) for v in cap.flatten().tolist()], [1.0, 1.0, 0.5, 0.02])

    def test_touchdown_cost_from_the_faster_of_two_steps(self):
        f = fc.LANDING_FREE_SPEED_MPS
        prev = torch.tensor([[False, True], [False, False], [True, False]])
        sup = torch.tensor([[True, True], [True, True], [True, False]])
        prev_vz = torch.tensor([[-2 * f, -9.0], [-0.1, -3 * f], [-9.0, -9.0]])
        vz = torch.tensor([[-0.1, 0.0], [-0.1, -0.2], [0.0, 0.0]])
        cost = fc.landing_impact(prev, sup, prev_vz, vz, torch.ones(3, dtype=torch.bool))
        # row 0: left lands at 2x free speed -> 1; right stays loaded -> 0
        # row 1: left lands slower than free -> 0; right at 3x -> 4
        # row 2: no touchdown
        self.assertEqual([round(v, 5) for v in cost.tolist()], [1.0, 4.0, 0.0])
        off = fc.landing_impact(prev, sup, prev_vz, vz, torch.tensor([False, True, True]))
        self.assertEqual(off[0].item(), 0.0)

    def test_reset_clears_the_impact_bookkeeping(self):
        state = fc.RollingClockState(2, "cpu")
        state.prev_sole_vz[:] = -1.0
        state.contact_armed[:] = True
        state.reset(torch.tensor([1]), 0.0)
        self.assertEqual(state.prev_sole_vz[:, 0].tolist(), [-1.0, 0.0])
        self.assertEqual(state.contact_armed.tolist(), [True, False])


class HeadingTargetTests(unittest.TestCase):
    def test_straight_ahead_one_step_from_stance(self):
        cmd = torch.tensor([[0.4, 0.0, 0.0]])
        targets, feet = fc.heading_targets(
            torch.tensor([[1.0, -0.1175]]), torch.tensor([0]), torch.tensor([0.0]),
            cmd, torch.tensor([1.0]), 0.235)
        self.assertEqual(feet.tolist(), [[0, 1]])
        self.assertAlmostEqual(targets[0, 0, 0].item(), 1.2, places=6)
        self.assertAlmostEqual(targets[0, 0, 1].item(), 0.1175, places=6)
        self.assertAlmostEqual(targets[0, 1, 0].item(), 1.4, places=6)
        self.assertAlmostEqual(targets[0, 1, 1].item(), -0.1175, places=6)
        self.assertEqual(targets[0, 0, 2].item(), 0.0)

    def test_robot_heading_rotates_steps(self):
        # Robot heading 90 deg: forward is +y, the right foot lies at +x.
        targets, _ = fc.heading_targets(
            torch.tensor([[0.0, 0.0]]), torch.tensor([1]), torch.tensor([math.pi / 2]),
            torch.tensor([[0.2, 0.0, 0.0]]), torch.tensor([2.0]), 0.235)
        self.assertAlmostEqual(targets[0, 0, 0].item(), 0.235, places=5)
        self.assertAlmostEqual(targets[0, 0, 1].item(), 0.2, places=5)
        self.assertAlmostEqual(targets[0, 0, 3].item(), math.pi / 2, places=6)

    def test_turn_command_turns_heading_at_touchdown(self):
        targets, _ = fc.heading_targets(
            torch.tensor([[0.0, 0.0]]), torch.tensor([0]), torch.tensor([0.0]),
            torch.tensor([[0.0, 0.0, 0.5]]), torch.tensor([1.0]), 0.235)
        self.assertAlmostEqual(targets[0, 0, 3].item(), 0.25, places=6)
        self.assertAlmostEqual(targets[0, 1, 3].item(), 0.5, places=6)


class StateTests(unittest.TestCase):
    def test_reset_and_advance(self):
        torch.manual_seed(0)
        state = fc.RollingClockState(64, "cpu")
        state.reset(None, 0.1)
        self.assertTrue(bool(((state.period_scale >= 0.9) & (state.period_scale <= 1.1)).all()))
        self.assertTrue(set(state.phase.tolist()) <= {0.0, 0.5})
        self.assertEqual(set(state.phase.tolist()), {0.0, 0.5})  # both leads occur
        state.period_s[:] = 1.0
        walking = torch.zeros(64, dtype=torch.bool)
        walking[0] = True
        before = state.phase.clone()
        state.advance(0.25, walking)
        self.assertAlmostEqual(state.phase[0].item(), (before[0].item() + 0.25) % 1.0, places=6)
        self.assertEqual(state.phase[1].item(), before[1].item())   # standing holds
        state.reset(torch.tensor([0]), 0.0)
        self.assertEqual(state.period_scale[0].item(), 1.0)
        self.assertEqual(state.assigned[0].item(), -1)

    def test_advance_moves_phase_of_walking_rows(self):
        state = fc.RollingClockState(2, "cpu")
        state.period_s[:] = 1.0
        state.advance(0.25, torch.tensor([True, False]))
        self.assertAlmostEqual(state.phase[0].item(), 0.25, places=6)
        self.assertEqual(state.phase[1].item(), 0.0)


class YawDriftTests(unittest.TestCase):
    def run_cycle(self, errors, walking=(True, True)):
        state = fc.RollingClockState(len(walking), "cpu")
        state.period_s[:] = 1.0
        rows = torch.tensor(walking)
        for err in errors:   # 4 steps of 0.25 s = one full cycle (exact in float)
            state.advance(0.25, rows, yaw_rate_error=torch.tensor(err))
        return state

    def test_steady_drift_is_held_after_the_cycle(self):
        state = self.run_cycle([[0.02, 0.0]] * 4)
        self.assertAlmostEqual(state.cycle_yaw_error[0].item(), 0.02, places=5)
        self.assertEqual(state.cycle_yaw_error[1].item(), 0.0)
        self.assertEqual(state.yaw_error_time[0].item(), 0.0)    # new cycle started

    def test_in_step_twist_cancels(self):
        twist = [[0.3, 0.0], [-0.3, 0.0], [0.3, 0.0], [-0.3, 0.0]]
        state = self.run_cycle(twist)
        self.assertLess(abs(state.cycle_yaw_error[0].item()), 1e-3)

    def test_no_value_before_a_full_cycle_and_standing_clears(self):
        state = self.run_cycle([[0.05, 0.05]] * 3)
        self.assertEqual(state.cycle_yaw_error.tolist(), [0.0, 0.0])
        state.advance(0.25, torch.tensor([True, True]),
                      yaw_rate_error=torch.tensor([0.05, 0.05]))
        self.assertAlmostEqual(state.cycle_yaw_error[0].item(), 0.05, places=5)
        state.advance(0.25, torch.tensor([True, False]),
                      yaw_rate_error=torch.tensor([0.05, 0.05]))
        self.assertAlmostEqual(state.cycle_yaw_error[0].item(), 0.05, places=5)
        self.assertEqual(state.cycle_yaw_error[1].item(), 0.0)   # standing row cleared
        state.reset(torch.tensor([0]), 0.0)
        self.assertEqual(state.cycle_yaw_error[0].item(), 0.0)

    def test_cost(self):
        s = fc.YAW_DRIFT_STD_RADPS
        cost = fc.yaw_drift_cost(torch.tensor([0.0, 0.5 * s, s, -s, 3 * s, -1.0]))
        self.assertEqual(cost[0].item(), 0.0)
        self.assertAlmostEqual(cost[1].item(), 0.25, places=6)
        self.assertAlmostEqual(cost[2].item(), 1.0, places=6)
        self.assertAlmostEqual(cost[3].item(), 1.0, places=6)      # symmetric
        self.assertAlmostEqual(cost[4].item(), 5.0, places=5)      # linear tail
        self.assertAlmostEqual(cost[5].item(), 2.0 / s - 1.0, places=3)  # no saturation


class ApplyRollingClockTests(unittest.TestCase):
    """apply_rolling_clock on a stand-in env (Isaac pieces patched out)."""

    def setUp(self):
        from types import SimpleNamespace
        from unittest import mock
        import simulation.isaac_lab.g1_stairs.footsteps.progress as lp
        self.lp = lp
        self.command = torch.tensor([[0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.env = SimpleNamespace(
            num_envs=3, device="cpu",
            # slow == fast and no jitter: a fixed 1.0 s cycle at any speed
            cfg=SimpleNamespace(footstep_clock={"enabled": True, "period_slow_s": 1.0,
                                                "period_fast_s": 1.0, "period_stairs_s": 1.3,
                                                "period_jitter": 0.0, "max_stride_m": 0.55}),
            command_manager=SimpleNamespace(get_command=lambda name: self.command),
            step_dt=0.02,
        )
        # rows 0 and 2 flat (clock), row 1 a stair tile
        patches = [
            mock.patch.object(lp, "riser_height_per_env",
                              lambda env: torch.tensor([0.0, 0.04, 0.0])),
            mock.patch.object(lp, "course_root_pose",
                              lambda env: (torch.zeros(3, 3), self.yaw)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.state = lp.ensure_rolling_clock(self.env)
        self.state.phase[:] = 0.0        # left assigned first
        self.yaw = torch.zeros(3)
        self.centre = torch.tensor([[[0.0, 0.1175, 0.0], [0.0, -0.1175, 0.0]]] * 3)

    def run_once(self, plan_foot=0, on_plan=None, first_plan_x=5.0):
        if on_plan is not None:
            self.state.on_plan[1] = on_plan
        targets = torch.full((3, 2, 4), 9.0)
        feet = torch.zeros((3, 2), dtype=torch.long)
        feet[:, 0] = plan_foot
        valid = torch.ones((3, 2), dtype=torch.bool)
        rows, walking, swing, self.handover = self.lp.apply_rolling_clock(
            self.env, self.state, centre=self.centre, targets=targets,
            feet=feet, valid=valid, resets=torch.zeros(3, dtype=torch.bool),
            first_plan_x=torch.full((3,), first_plan_x))
        return rows, walking, targets, feet, valid

    def test_first_window_targets_swing_foot_from_stance(self):
        rows, walking, targets, feet, valid = self.run_once(on_plan=True)
        self.assertEqual(rows.tolist(), [True, False, True])
        # stair row on its plan walks while the plan has a target; standing flat row does not
        self.assertEqual(walking.tolist(), [True, True, False])
        # left foot: from the right stance foot, step = 0.4 * 1.0 / 2
        self.assertAlmostEqual(targets[0, 0, 0].item(), 0.2, places=6)
        self.assertAlmostEqual(targets[0, 0, 1].item(), 0.1175, places=6)
        self.assertEqual(feet[0].tolist(), [0, 1])
        self.assertEqual(valid[0].tolist(), [True, True])
        # stair row untouched; standing flat row has no valid target
        self.assertEqual(targets[1, 0, 0].item(), 9.0)
        self.assertEqual(valid[2].tolist(), [False, False])
        self.assertEqual(self.state.window[0].item(), 1)

    def test_window_holds_then_switches_foot(self):
        self.run_once()
        self.state.acquired[0] = True
        _, _, targets, _, valid = self.run_once()      # same window
        self.assertEqual(self.state.window[0].item(), 1)
        self.assertFalse(valid[0, 0].item())            # one hit per window
        self.state.phase[0] = 0.6                       # right foot's turn
        _, _, targets, feet, valid = self.run_once()
        self.assertEqual(self.state.window[0].item(), 2)
        self.assertEqual(feet[0].tolist(), [1, 0])
        self.assertTrue(valid[0, 0].item())
        self.assertAlmostEqual(targets[0, 0, 1].item(), -0.1175, places=6)

    def test_resume_after_standing_replans(self):
        self.run_once()
        self.command[0, 0] = 0.0
        self.yaw[0] = 0.3                                # turned while standing
        self.run_once()                                  # standing
        self.assertEqual(self.state.window[0].item(), 1)
        self.command[0, 0] = 0.4
        self.centre[0, 1, 0] = 0.5                       # stance foot moved
        _, _, targets, _, _ = self.run_once()
        self.assertEqual(self.state.window[0].item(), 2)
        self.assertAlmostEqual(targets[0, 0, 3].item(), 0.3, places=6)

    def test_targets_follow_the_robot_heading(self):
        self.run_once()
        self.yaw[0] = 0.2                                # robot now faces 0.2 rad
        for _ in range(250):                             # 5 s, five 1 s cycles
            self.run_once()
        self.state.phase[0] = 0.6                        # next window
        _, _, targets, _, _ = self.run_once()
        # body-relative: a held heading change is followed (patch 56: within ~a cycle)
        self.assertAlmostEqual(targets[0, 0, 3].item(), 0.2, delta=0.005)

    def test_targets_ignore_a_one_step_twist(self):
        # patch 56: a brief pelvis twist does not swing the next target
        self.run_once()
        self.yaw[0] = 0.05
        self.state.phase[0] = 0.6
        _, _, targets, _, _ = self.run_once()
        self.assertLess(abs(targets[0, 0, 3].item()), 0.01)

    def test_period_follows_the_command(self):
        self.env.cfg.footstep_clock.update(period_slow_s=1.0, period_fast_s=0.7)
        self.command[0, 0] = 0.6
        self.run_once()
        self.assertAlmostEqual(self.state.period_s[0].item(), 0.7, places=6)

    def test_stair_approach_walks_like_a_flat_tile(self):
        rows, _, targets, _, _ = self.run_once()                  # far from the stairs
        self.assertEqual(rows.tolist(), [True, True, True])
        self.assertAlmostEqual(targets[1, 0, 0].item(), 0.2, places=6)   # rolling target
        self.assertAlmostEqual(self.state.period_s[1].item(), 1.0, places=6)
        self.assertFalse(bool(self.handover[1]))

    def test_approach_counts_down_in_equal_steps(self):
        # stance foot at 0.0, placement 0.9 m ahead, normal step 0.2 m:
        # five steps of 0.18 m instead of four of 0.2 and one of 0.1
        _, _, targets, _, _ = self.run_once(first_plan_x=0.9)
        self.assertFalse(bool(self.handover[1]))
        self.assertAlmostEqual(targets[1, 0, 0].item(), 0.18, places=6)
        self.assertAlmostEqual(targets[1, 1, 0].item(), 0.36, places=6)
        self.assertAlmostEqual(targets[0, 0, 0].item(), 0.2, places=6)  # flat tile unchanged

    def test_handover_near_the_stairs_starts_the_plan_with_the_next_swing_foot(self):
        _, _, _, _, valid = self.run_once(first_plan_x=0.25)      # stance at 0.0, one long step
        self.assertTrue(bool(self.handover[1]))
        self.assertFalse(bool(self.handover[0]))                  # flat tiles never hand over
        self.assertTrue(bool(self.state.on_plan[1]))
        self.assertEqual(self.state.assigned[1].item(), 0)        # left swings next
        self.assertEqual(valid[1].tolist(), [False, False])       # plan targets next step
        rows, _, targets, _, _ = self.run_once()
        self.assertFalse(bool(rows[1]))
        self.assertEqual(targets[1, 0, 0].item(), 9.0)            # stair plan kept
        self.assertAlmostEqual(self.state.period_s[1].item(), 1.3, places=6)

    def test_configured_tolerance_decides_between_one_and_two_last_steps(self):
        # stance at 0.0, normal step 0.4 m/s x 1.0 s / 2 = 0.20 m, 0.28 m to go
        self.run_once(first_plan_x=0.28)
        self.assertFalse(bool(self.state.on_plan[1]))
        self.setUp()
        self.env.cfg.footstep_clock["approach_step_tolerance"] = 0.5
        self.run_once(first_plan_x=0.28)
        self.assertTrue(bool(self.state.on_plan[1]))

    def test_stair_target_only_valid_in_its_own_window(self):
        self.state.phase[1] = 0.05                                # double support before left
        _, _, _, _, valid = self.run_once(plan_foot=0, on_plan=True)
        self.assertFalse(bool(valid[1, 0]))
        self.state.phase[1] = 0.30                                # left swinging
        _, _, _, _, valid = self.run_once(plan_foot=0, on_plan=True)
        self.assertTrue(bool(valid[1, 0]))
        self.state.phase[1] = 0.55                                # double support after left
        _, _, _, _, valid = self.run_once(plan_foot=0, on_plan=True)
        self.assertTrue(bool(valid[1, 0]))

    def test_miss_on_stairs_gives_the_same_foot_the_next_window(self):
        self.state.phase[1] = 0.45                                # left swinging
        self.run_once(plan_foot=0, on_plan=True)
        self.state.phase[1] = 0.55                                # double support:
        self.run_once(plan_foot=0, on_plan=True)                  # no shift yet
        self.assertAlmostEqual(self.state.phase[1].item(), 0.55, places=6)
        self.state.phase[1] = 0.66                                # right swing opens,
        self.run_once(plan_foot=0, on_plan=True)                  # plan waits for left
        swing, _ = self.lp.clock_schedule(self.state.phase)
        self.assertEqual(swing[1].tolist(), [True, False])

    def test_landed_foot_is_cleared_when_its_window_ends(self):
        self.state.phase[:] = 0.30                                # left swinging
        self.state.landed[:, 0] = True                            # left reached its target
        self.run_once()
        self.assertTrue(bool(self.state.landed[0, 0]))            # still its window
        self.state.phase[:] = 0.55                                # double support
        self.run_once()
        self.assertFalse(bool(self.state.landed[0, 0]))

    def test_climbed_stair_row_rolls_on_without_a_new_handover(self):
        self.state.climbed[1] = True
        rows, walking, targets, _, valid = self.run_once(first_plan_x=0.25)
        self.assertFalse(bool(self.handover[1]))                  # never re-enters a plan
        self.assertTrue(bool(rows[1]) and bool(walking[1]))
        self.assertAlmostEqual(targets[1, 0, 0].item(), 0.2, places=6)  # normal step

    def test_after_the_climb_the_other_foot_steps_next(self):
        # the plan ends while the foot that landed is still in its swing window
        for foot, phase in ((0, 0.35), (1, 0.80)):
            for ended in (False, True):
                with self.subTest(foot=foot, ended=ended):
                    self.setUp()
                    self.state.climbed[1] = True
                    self.state.phase[:] = phase
                    if ended:
                        self.state.end_swing(torch.tensor([False, True, False]), torch.full((3,), foot))
                        self.assertAlmostEqual(self.state.phase[0].item(), phase, places=6)   # other rows stay
                    _, _, _, feet, _ = self.run_once()
                    self.assertEqual(feet[1, 0].item(), 1 - foot if ended else foot)
                    swing, _ = fc.clock_schedule(self.state.phase)
                    self.assertEqual(bool(swing[1].any()), not ended)      # both feet down first

    def test_rolling_targets_take_the_terrain_height(self):
        targets = torch.full((3, 2, 4), 9.0)
        feet = torch.zeros((3, 2), dtype=torch.long)
        valid = torch.ones((3, 2), dtype=torch.bool)
        self.lp.apply_rolling_clock(
            self.env, self.state, centre=self.centre, targets=targets, feet=feet,
            valid=valid, resets=torch.zeros(3, dtype=torch.bool),
            first_plan_x=torch.full((3,), 5.0),
            terrain_z=lambda x: torch.full_like(x, 0.06))
        self.assertAlmostEqual(targets[0, 0, 2].item(), 0.06, places=6)
        self.assertAlmostEqual(targets[0, 1, 2].item(), 0.06, places=6)

    def test_late_touchdown_in_double_support_needs_no_shift(self):
        self.state.phase[1] = 0.45                                # left swinging
        self.run_once(plan_foot=0, on_plan=True)
        self.state.phase[1] = 0.55                                # left lands late: hit,
        self.run_once(plan_foot=1, on_plan=True)                  # plan now on right
        self.state.phase[1] = 0.66                                # right swing opens
        self.run_once(plan_foot=1, on_plan=True)
        self.assertAlmostEqual(self.state.phase[1].item(), 0.66, places=6)
    def test_overshoot_does_not_carry_into_the_next_target(self):
        # Run 20261104_111123 model_9200 landed every flat step ~5 cm past
        # its target (inside the 8 cm tolerance) and the next target
        # restarted from that foot: overspeed 0.49 m/s for 0.35.
        self.run_once()                                   # left target at x 0.2
        self.centre[0, 0, 0] = 0.25                       # left lands 5 cm long
        self.state.phase[0] = 0.6                         # right's turn
        _, _, targets, feet, _ = self.run_once()
        self.assertEqual(feet[0].tolist(), [1, 0])
        # origin 0.2 + 0.2 x 0.05 = 0.21, not the landed 0.25
        self.assertAlmostEqual(targets[0, 0, 0].item(), 0.41, places=6)
        self.assertAlmostEqual(targets[0, 0, 1].item(), -0.1175, places=6)

    def test_far_off_grid_restarts_from_the_stance_foot(self):
        self.run_once()                                   # left target at x 0.2
        self.centre[0, 0, 0] = 0.4                        # 20 cm long (pushed)
        self.state.phase[0] = 0.6
        _, _, targets, _, _ = self.run_once()
        self.assertAlmostEqual(targets[0, 0, 0].item(), 0.6, places=6)

    def test_stair_approach_still_counts_from_the_stance_foot(self):
        self.run_once(first_plan_x=0.9)                   # approach target 0.18
        self.centre[1, 0, 0] = 0.23                       # left lands 5 cm long
        self.state.phase[1] = 0.6
        _, _, targets, _, _ = self.run_once(first_plan_x=0.9)
        # 0.67 m left from 0.23 in steps of <= 0.2: four of 0.1675
        self.assertAlmostEqual(targets[1, 0, 0].item(), 0.23 + 0.67 / 4, places=5)
    def test_lateral_drift_also_fades(self):
        self.run_once()                                   # left target y +0.1175
        self.centre[0, 0, 0] = 0.2                        # on target in x,
        self.centre[0, 0, 1] = 0.1175 + 0.05              # 5 cm wide
        self.state.phase[0] = 0.6
        _, _, targets, _, _ = self.run_once()
        self.assertAlmostEqual(targets[0, 0, 1].item(), 0.1175 + 0.01 - 0.235, places=6)

if __name__ == "__main__":
    unittest.main()


class FollowHeadingTests(unittest.TestCase):
    """Patch 56: rolling-target heading filters the per-step pelvis twist."""
    dt, period = 0.02, 0.835

    def run_heading(self, yaw_fn, wz=0.0, seconds=6.0):
        from simulation.isaac_lab.g1_stairs.footsteps.clock import follow_heading
        h = torch.tensor([yaw_fn(0.0)]); out = []
        for k in range(int(seconds / self.dt)):
            t = (k + 1) * self.dt
            h = follow_heading(h, torch.tensor([yaw_fn(t)]), torch.tensor([wz]), self.dt, torch.tensor([self.period]))
            out.append(float(h))
        return out

    def test_twist_attenuated(self):
        amp = math.radians(2.9)
        out = self.run_heading(lambda t: amp * math.sin(2 * math.pi * t / self.period))
        self.assertLess(max(abs(v) for v in out[-100:]), 0.2 * amp)

    def test_follows_commanded_turn_without_lag(self):
        wz = 0.2
        out = self.run_heading(lambda t: wz * t, wz=wz, seconds=3.0)
        self.assertAlmostEqual(out[-1], wz * 3.0, places=4)

    def test_real_heading_change_followed_within_cycles(self):
        out = self.run_heading(lambda t: 0.1 if t > 0.1 else 0.0)
        self.assertAlmostEqual(out[int(4 * self.period / self.dt)], 0.1, delta=0.01)

    def test_wraps(self):
        from simulation.isaac_lab.g1_stairs.footsteps.clock import follow_heading
        h = follow_heading(torch.tensor([3.1]), torch.tensor([-3.1]), torch.tensor([0.0]), 0.02, torch.tensor([0.02]))
        self.assertAlmostEqual(float(h), -3.1, places=4)


def test_resync_phase_once_at_first_liftoff_after_gate_opens():
    import torch
    from simulation.isaac_lab.g1_stairs.footsteps.clock import resync_phase
    phase = torch.tensor([0.9, 0.3, 0.7, 0.5])
    gate = torch.tensor([0.1, 0.1, 0.0, 0.1])
    done = torch.tensor([False, False, False, True])
    prev = torch.tensor([[True, True], [True, True], [True, True], [True, True]])
    now = torch.tensor([[False, True], [True, False], [False, True], [False, True]])
    reset = torch.zeros(4, dtype=torch.bool)
    p, d = resync_phase(phase, gate, done, prev, now, reset)
    # left lift-off -> 0.15; right -> 0.65; gate closed -> unchanged; already done -> unchanged
    torch.testing.assert_close(p, torch.tensor([0.15, 0.65, 0.7, 0.5]))
    assert d.tolist() == [True, True, False, True]
    p2, d2 = resync_phase(p, gate, d, prev, now, torch.tensor([False, False, False, True]))
    torch.testing.assert_close(p2, torch.tensor([0.15, 0.65, 0.7, 0.15]))  # reset re-arms row 4
