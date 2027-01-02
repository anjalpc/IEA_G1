import unittest
import torch
from simulation.isaac_lab.g1_stairs.mdp.rewards import clock_contact_scores

class PaperScoreTests(unittest.TestCase):
    def test_signed_gait_rewards_both_feet(self):
        force = torch.tensor([[100., 0.]])
        sole = torch.zeros((1, 2, 3))
        velocity = torch.tensor([[[0., 0., 0.], [.3, 0., 0.]]])
        targets = torch.zeros((1, 2, 4))
        feet = torch.tensor([[0, 1]])
        valid = torch.tensor([[True, True]])
        swing = torch.tensor([[0., 1.]])
        stance = torch.tensor([[1., 0.]])

        def scores():
            return clock_contact_scores(
                force, sole, velocity, targets, feet, valid, swing, stance
            )

        contact, speed = scores()
        self.assertAlmostEqual(contact.item(), .5)
        self.assertAlmostEqual(speed.item(), .5)

        # Right swing still receives credit while LEFT target is assigned.
        feet[0, 0] = 0
        self.assertAlmostEqual(scores()[1].item(), .5)

        # Contact on the scheduled swing foot is penalized.
        force[0, 1] = 100.
        self.assertAlmostEqual(scores()[0].item(), 0.)

        # Stance-foot motion reduces the foot-speed reward.
        velocity[0, 0, 0] = .3
        self.assertAlmostEqual(scores()[1].item(), 0.)

        # Mirror both feet: same physical scores.
        force = force.flip(1)
        velocity = velocity.flip(1)
        swing = swing.flip(1)
        stance = stance.flip(1)
        self.assertAlmostEqual(scores()[0].item(), 0.)
        self.assertAlmostEqual(scores()[1].item(), 0.)

    def test_plan_complete_stand_mode_rewards_standing(self):
        # Stand mode = double stance masks from the clock after the plan ends.
        force = torch.tensor([[100., 100.]])
        sole = torch.zeros((1, 2, 3))
        still = torch.zeros((1, 2, 3))
        moving = torch.tensor([[[.3, 0., 0.], [0., 0., 0.]]])
        targets = torch.zeros((1, 2, 4))
        feet = torch.tensor([[0, 1]])
        done = torch.tensor([[False, False]])
        swing = torch.zeros((1, 2))
        stance = torch.ones((1, 2))
        frc, vel = clock_contact_scores(
            force, sole, still, targets, feet, done, swing, stance)
        self.assertAlmostEqual(frc.item(), 1.)
        self.assertAlmostEqual(vel.item(), 0.)
        _, vel = clock_contact_scores(
            force, sole, moving, targets, feet, done, swing, stance)
        self.assertAlmostEqual(vel.item(), -.5)

    def test_double_support_penalizes_foot_motion(self):
        force = torch.tensor([[100., 100.]])
        sole = torch.zeros((1, 2, 3))
        velocity = torch.zeros((1, 2, 3))
        targets = torch.zeros((1, 2, 4))
        feet = torch.tensor([[0, 1]])
        valid = torch.tensor([[True, True]])
        swing = torch.zeros((1, 2))
        stance = torch.ones((1, 2))

        def scores():
            return clock_contact_scores(
                force, sole, velocity, targets, feet, valid, swing, stance
            )

        self.assertAlmostEqual(scores()[0].item(), 1.)
        self.assertAlmostEqual(scores()[1].item(), 0.)

        velocity[:, :, 0] = .3
        self.assertAlmostEqual(scores()[1].item(), -1.)

    def test_new_progress_no_recycling(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import new_target_progress
        previous=torch.tensor([1.0])
        best=torch.tensor([1.0])
        valid=torch.tensor([True])
        total=0.0
        for current in (0.8, 0.95, 0.8, 0.75):
            score,best=new_target_progress(previous,torch.tensor([current]),best,valid)
            total+=score.item()
            previous=torch.tensor([current])
        self.assertAlmostEqual(total,2.5,places=5)
        self.assertAlmostEqual(best.item(),0.75,places=5)

    def test_new_progress_invalid_is_zero(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import new_target_progress
        score,best=new_target_progress(torch.tensor([1.]),torch.tensor([.5]),
                                      torch.tensor([1.]),torch.tensor([False]))
        self.assertEqual(score.item(),0.)
        self.assertEqual(best.item(),1.)

    def test_event_terms_cancel_manager_dt(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp import rewards as fr
        flag = torch.tensor([True, False])
        env = SimpleNamespace(
            num_envs=2, step_dt=0.02,
            _g1_footstep_last_advanced=flag,
            _g1_footstep_net_progress=torch.tensor([0.5, 0.]),
            _g1_footstep_clearance_progress=torch.tensor([0.25, 0.]),
            _g1_footstep_failure_event=flag.float(),
            _g1_footstep_stall_event=flag.float(),
            _g1_footstep_directed_swing=torch.tensor([0.5, 0.]),
            _g1_footstep_stance_support=torch.tensor([0.5, 0.]),
        )
        # Reward manager multiplies by step_dt: event terms become per-event.
        for fn, per_event in ((fr.cached_stall_event, 1.0),
                              (fr.cached_acquisition, 1.0),
                              (fr.cached_net_progress, 0.5),
                              (fr.cached_clearance_progress, 0.25),
                              (fr.cached_failure_event, 1.0)):
            self.assertAlmostEqual(fn(env)[0].item() * env.step_dt, per_event, places=6)
        # Per-step rate terms are NOT rescaled.
        self.assertAlmostEqual(fr.cached_directed_swing(env)[0].item(), 0.5)
        self.assertAlmostEqual(fr.cached_stance_support(env)[0].item(), 0.5)

if __name__=="__main__":
    unittest.main()


class TreadLiftTests(unittest.TestCase):
    def lift(self, z, target_z, riser, index):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import tread_lift
        f = lambda v: torch.tensor([float(v)])
        return tread_lift(f(z), f(target_z), f(riser), f(index), 3)

    def test_riser_height_alone_is_not_full_credit(self):
        lift, goal = self.lift(0.04, 0.04, 0.04, 0)
        self.assertAlmostEqual(goal.item(), 0.07, places=6)
        self.assertLess((lift / goal).item(), 0.6)
        lift, goal = self.lift(0.09, 0.04, 0.04, 0)
        self.assertAlmostEqual((lift / goal).item(), 1.0, places=6)

    def test_lift_is_measured_from_the_tread_below(self):
        # Foot resting on tread 1 (z = 0.04) while targeting tread 2.
        lift, _ = self.lift(0.04, 0.08, 0.04, 1)
        self.assertAlmostEqual(lift.item(), 0.0, places=6)

    def test_no_credit_without_a_riser(self):
        for index in (-2, -1, 3, 4):  # approach and platform targets
            self.assertEqual(self.lift(0.12, 0.12, 0.04, index)[0].item(), 0.0)
        self.assertEqual(self.lift(0.05, 0.0, 0.0, 0)[0].item(), 0.0)  # flat


class ResidualMagnitudeTests(unittest.TestCase):
    def test_squared_difference_from_teacher(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import residual_magnitude
        teacher = torch.zeros((2, 29))
        executed = teacher.clone()
        executed[1, 0] = 2.0
        executed[1, 9] = -1.0
        env = SimpleNamespace(num_envs=2, _g1_balance_teacher_action=teacher,
                              _g1_balance_executed_action=executed)
        self.assertEqual(residual_magnitude(env).tolist(), [0.0, 5.0])

    def test_requires_residual_wrapper(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import residual_magnitude
        with self.assertRaises(RuntimeError):
            residual_magnitude(SimpleNamespace(num_envs=1))


class YawDriftRewardTests(unittest.TestCase):
    def test_reads_cached_cost(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_yaw_drift
        env = SimpleNamespace(num_envs=2, _g1_footstep_yaw_drift=torch.tensor([0.0, 0.5]))
        self.assertEqual(cached_yaw_drift(env).tolist(), [0.0, 0.5])
        with self.assertRaises(RuntimeError):
            cached_yaw_drift(SimpleNamespace(num_envs=2))


class SwingClearanceTests(unittest.TestCase):
    def test_ground_height_along_the_course(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import stair_ground_height
        x = torch.tensor([[0.9, 1.1, 1.3, 1.6, 2.5], [0.9, 1.1, 1.3, 1.6, 2.5]])
        h = stair_ground_height(x, torch.ones(2), torch.full((2,), .25),
                                torch.tensor([0.2, 0.0]), 3)
        self.assertEqual([round(v, 6) for v in h[0].tolist()], [0.0, 0.2, 0.4, 0.6, 0.6])
        self.assertEqual(h[1].tolist(), [0.0] * 5)                     # flat tile

    def test_fraction_of_needed_lift_for_the_swing_foot_only(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import swing_clearance
        t = lambda *v: torch.tensor([list(v)])
        swing = t(1.0, 0.0)
        # level ground: 1 cm of the 2 cm flat margin
        self.assertAlmostEqual(swing_clearance(t(.01, .1), t(0., 0.), t(0., 0.), swing).item(), .5, places=5)
        # before a 20 cm riser: 12.5 cm of 25 cm, measured from the ground
        self.assertAlmostEqual(swing_clearance(t(.125, 0.), t(0., 0.), t(.2, 0.), swing).item(), .5)
        # above the margin pays no more; below the ground nothing
        self.assertEqual(swing_clearance(t(.4, 0.), t(0., 0.), t(.2, 0.), swing).item(), 1.0)
        self.assertEqual(swing_clearance(t(-.01, 0.), t(0., 0.), t(0., 0.), swing).item(), 0.0)
        self.assertEqual(swing_clearance(t(.03, 0.), t(0., 0.), t(0., 0.), swing).item(), 1.0)  # 3 cm on flat is full
        # a lifted foot outside its swing window earns nothing
        self.assertEqual(swing_clearance(t(.1, .1), t(0., 0.), t(0., 0.), t(0., 0.)).item(), 0.0)
        # over tread 1 with its target on the same level: 1 cm of the flat 2 cm
        self.assertAlmostEqual(
            swing_clearance(t(.21, 0.), t(.2, 0.), t(.2, 0.), swing).item(), .5, places=5)

    def test_cap_limits_credit_per_foot(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import swing_clearance
        t = lambda *v: torch.tensor([list(v)])
        both = t(1.0, 1.0)
        # 3 cm on flat is full credit, capped at 0.25; 0.5 cm is 0.25 anyway
        self.assertAlmostEqual(
            swing_clearance(t(.03, .005), t(0., 0.), t(0., 0.), both, t(.25, .25)).item(), .5, places=5)
        with self.assertRaises(ValueError):
            swing_clearance(t(.03, 0.), t(0., 0.), t(0., 0.), both, torch.ones(2))

    def test_cached_value(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_swing_clearance
        env = SimpleNamespace(num_envs=2, _g1_footstep_swing_clearance=torch.tensor([0.0, 0.5]))
        self.assertEqual(cached_swing_clearance(env).tolist(), [0.0, 0.5])
        with self.assertRaises(RuntimeError):
            cached_swing_clearance(SimpleNamespace(num_envs=2))


class BodyRateTests(unittest.TestCase):
    def test_roll_pitch_and_uncommanded_yaw(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import body_rate_l2
        w = torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
        cmd = torch.tensor([[0.3, 0.0, 0.3], [0.3, 0.0, 0.5], [0.3, 0.0, -0.2]])
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=SimpleNamespace(root_ang_vel_b=w))},
            command_manager=SimpleNamespace(get_command=lambda name: cmd))
        out = body_rate_l2(env)
        # row 0: commanded yaw tracked, only roll/pitch; row 1: commanded
        # turn is free; row 2: not turning while 0.2 rad/s is commanded
        self.assertEqual([round(v, 6) for v in out.tolist()], [0.05, 0.0, 0.04])


class LandingImpactRewardTests(unittest.TestCase):
    def test_reads_cached_cost_per_event(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_landing_impact
        env = SimpleNamespace(num_envs=2, step_dt=0.02, _g1_footstep_landing_impact=torch.tensor([0.0, 1.5]))
        self.assertEqual([round(v * env.step_dt, 6) for v in cached_landing_impact(env).tolist()], [0.0, 1.5])
        with self.assertRaises(RuntimeError):
            cached_landing_impact(SimpleNamespace(num_envs=2, step_dt=0.02))


class FootStumbleTests(unittest.TestCase):
    def test_horizontal_push_into_a_face_counts_once_per_step(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import foot_stumble
        forces = torch.tensor([
            [[-60., 0., 0.], [0., 0., 300.]],     # toe pushed into a riser
            [[-30., 5., 200.], [0., 0., 0.]],     # normal stance friction
            [[0., 0., 0.], [0., 0., 0.]],         # both feet in the air
            [[-50., 0., 10.], [40., 0., 5.]],     # both feet: still one event
        ])
        env = SimpleNamespace(step_dt=0.02, scene=SimpleNamespace(sensors={
            "contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w=forces))}))
        cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
        out = foot_stumble(env, cfg) * env.step_dt
        self.assertEqual([round(v, 6) for v in out.tolist()], [1.0, 0.0, 0.0, 1.0])


    def test_threshold_counts_loaded_toe_pressing_a_riser(self):
        # Patch 99: p97's riser-3 strikes are loaded (88 N horizontal, 227 N
        # vertical): invisible to the 4x rule, counted with a 50 N threshold.
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import foot_stumble
        forces = torch.tensor([
            [[-88., 0., 227.], [0., 0., 300.]],   # loaded toe pressing a riser
            [[-60., 0., 0.], [0., 0., 300.]],     # swing toe into a riser
            [[0., 0., 450.], [0., 0., 0.]],       # flat stance (normal force only)
            [[-50., 0., 10.], [40., 0., 5.]],     # at or below the threshold
        ])
        env = SimpleNamespace(step_dt=0.02, scene=SimpleNamespace(sensors={
            "contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w=forces))}))
        cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
        old = foot_stumble(env, cfg) * env.step_dt
        new = foot_stumble(env, cfg, horizontal_threshold_n=50.0) * env.step_dt
        self.assertEqual([round(v, 6) for v in old.tolist()], [0.0, 1.0, 0.0, 1.0])
        self.assertEqual([round(v, 6) for v in new.tolist()], [1.0, 1.0, 0.0, 0.0])

class StanceKneeBendTests(unittest.TestCase):
    def test_charges_scheduled_stance_knees_beyond_the_limit_on_rows(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import STANCE_KNEE_LIMIT_RAD, stance_knee_bend
        self.assertEqual(STANCE_KNEE_LIMIT_RAD, 0.35)
        knee = torch.tensor([[0.20, 0.30], [0.55, 0.85], [0.55, 0.85], [0.55, 0.85]])
        stance = torch.tensor([[True, True], [True, True], [True, False], [True, True]])
        rows = torch.tensor([True, True, True, False])
        torch.testing.assert_close(
            stance_knee_bend(knee, stance, rows), torch.tensor([0.0, 0.70, 0.20, 0.0]))

    def test_reads_cached_value_per_second(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_stance_knee_bend
        env = SimpleNamespace(num_envs=2, _g1_footstep_stance_knee_bend=torch.tensor([0.0, 0.2]))
        torch.testing.assert_close(cached_stance_knee_bend(env), torch.tensor([0.0, 0.2]))
        with self.assertRaises(RuntimeError):
            cached_stance_knee_bend(SimpleNamespace(num_envs=2))


class LevelPitchTests(unittest.TestCase):
    def test_charges_pitch_beyond_the_deadband_either_sign_on_rows(self):
        import math
        from simulation.isaac_lab.g1_stairs.mdp.rewards import LEVEL_PITCH_DEADBAND_RAD, level_pitch
        self.assertAlmostEqual(LEVEL_PITCH_DEADBAND_RAD, math.radians(3.0), places=3)
        pitch = torch.tensor([0.0, 0.03, 0.2, -0.2, 0.2])   # rad, + = forward
        gravity = torch.stack([torch.sin(pitch), torch.zeros(5), -torch.cos(pitch)], dim=-1)
        rows = torch.tensor([True, True, True, True, False])
        excess = 0.2 - LEVEL_PITCH_DEADBAND_RAD
        torch.testing.assert_close(
            level_pitch(gravity, rows), torch.tensor([0.0, 0.0, excess, excess, 0.0]))

    def test_reads_cached_value_per_second(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_level_pitch
        env = SimpleNamespace(num_envs=2, _g1_footstep_level_pitch=torch.tensor([0.0, 0.1]))
        torch.testing.assert_close(cached_level_pitch(env), torch.tensor([0.0, 0.1]))
        with self.assertRaises(RuntimeError):
            cached_level_pitch(SimpleNamespace(num_envs=2))


class EdgeClearanceTests(unittest.TestCase):
    """Three 20 cm steps on 25 cm treads, first riser at 1.0 m; the toe counts 1.5 cm ahead."""

    def cost(self, before, now, height, target=0.6, swinging=(True, True), rows=True, riser=0.2):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import edge_clearance
        f = lambda v: torch.tensor([v], dtype=torch.float32)
        return edge_clearance(f(before), f(now), f(height), torch.tensor([swinging]), f([target, target]),
                              torch.tensor([1.0]), torch.tensor([0.25]), torch.tensor([riser]), 3,
                              torch.tensor([rows])).item()

    def test_cost_falls_with_height_over_the_edge(self):
        for over, expected in ((0.06, 0.0), (0.04, 0.0), (0.02, 0.5), (0.01, 0.75), (0.0, 1.0), (-0.05, 1.0)):
            with self.subTest(over=over):
                self.assertAlmostEqual(self.cost([0.96, 0.0], [0.99, 0.0], [0.2 + over, 0.0]), expected, places=4)

    def test_only_the_step_that_passes_the_edge_counts(self):
        self.assertEqual(self.cost([0.90, 0.0], [0.97, 0.0], [0.0, 0.0]), 0.0)     # not there yet
        self.assertEqual(self.cost([0.99, 0.0], [1.05, 0.0], [0.2, 0.0]), 0.0)     # already past it
        self.assertEqual(self.cost([0.99, 0.0], [0.96, 0.0], [0.2, 0.0]), 0.0)     # moving back
        self.assertAlmostEqual(self.cost([1.22, 0.0], [1.25, 0.0], [0.42, 0.0]), 0.5, places=4)   # second edge
        self.assertAlmostEqual(self.cost([0.97, 1.22], [0.99, 1.25], [0.22, 0.41]), 1.25, places=4)  # both feet

    def test_deep_landing_near_the_next_riser_is_free(self):
        self.assertEqual(self.cost([1.21, 0.0], [1.24, 0.0], [0.21, 0.0], target=0.2), 0.0)
        self.assertGreater(self.cost([1.21, 0.0], [1.24, 0.0], [0.21, 0.0], target=0.4), 0.9)

    def test_foot_deep_on_a_tread_may_rise_before_it_moves_on(self):
        # toe 2.5 cm before the next riser, drifts to 1.8 cm while still 9 cm too low
        self.assertEqual(self.cost([1.225, 0.0], [1.232, 0.0], [0.31, 0.0]), 0.0)

    def test_standing_foot_and_other_rows_are_free(self):
        self.assertEqual(self.cost([0.96, 0.0], [0.99, 0.0], [0.2, 0.0], swinging=(False, True)), 0.0)
        self.assertEqual(self.cost([0.96, 0.0], [0.99, 0.0], [0.2, 0.0], rows=False), 0.0)

    def test_paid_once_per_event(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_edge_clearance
        env = SimpleNamespace(num_envs=2, step_dt=0.02, _g1_footstep_edge_clearance=torch.tensor([0.0, 0.5]))
        torch.testing.assert_close(cached_edge_clearance(env) * env.step_dt, torch.tensor([0.0, 0.5]))
        with self.assertRaises(RuntimeError):
            cached_edge_clearance(SimpleNamespace(num_envs=2, step_dt=0.02))


class SwingSidewaysTests(unittest.TestCase):
    """Left foot swings, right foot stands. Path = (y, z) per step in cm; first and last are on the ground."""

    def swing(self, path, rows=True, flip=1.0):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import swing_sideways
        state = torch.zeros(1, 2, 4)
        before = torch.tensor([[True, True]])
        paid = []
        for i, (y, z) in enumerate(path):
            now = torch.tensor([[i in (0, len(path) - 1), True]])
            y_now, z_now = torch.tensor([[flip * y, -11.75]]) / 100, torch.tensor([[z, 0.0]]) / 100
            cost, state = swing_sideways(y_now, z_now, now, before, state, torch.tensor([rows]))
            paid.append(cost.item())
            before = now
        self.assertEqual(paid[:-1], [0.0] * (len(path) - 1))      # only at the landing
        return paid[-1]

    def test_moving_over_steadily_is_free(self):
        self.assertEqual(self.swing([(12, 0), (12, 2), (12, 0)]), 0.0)
        self.assertEqual(self.swing([(12, 0), (9, 5), (6, 5), (3, 0)]), 0.0)
        self.assertEqual(self.swing([(3, 0), (7, 5), (12, 5), (18, 0)]), 0.0)

    def test_unitree_walk_is_free(self):
        self.assertEqual(self.swing([(12, 0), (12.7, 2), (12, 0)]), 0.0)

    def test_detour_on_the_ground(self):
        self.assertAlmostEqual(self.swing([(12, 0), (15, 2), (12, 0)]), 1.0, places=4)       # out and back
        self.assertAlmostEqual(self.swing([(12, 0), (10, 2), (14, 2), (12, 0)]), 1.5, places=4)   # both ways
        self.assertAlmostEqual(self.swing([(12, 0), (15, 2), (13, 0)]), 0.5, places=4)       # lands further out
        self.assertEqual(self.swing([(12, 0), (40, 2), (12, 0)]), 2.0)

    def test_the_way_up_has_more_room(self):
        ground, step = (self.swing([(12, 0), (3, 20), (12, z)]) for z in (0, 40))
        self.assertAlmostEqual(step, (0.09 - 0.01) / (0.02 + 0.4 * 0.4), places=4)
        self.assertGreater(ground, step)

    def test_mirrored_and_other_rows(self):
        path = [(12, 0), (10, 2), (14, 2), (12.5, 0)]
        self.assertAlmostEqual(self.swing(path), self.swing(path, flip=-1.0), places=5)
        self.assertEqual(self.swing(path, rows=False), 0.0)

    def test_paid_once_per_event(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_swing_sideways
        env = SimpleNamespace(num_envs=2, step_dt=0.02, _g1_footstep_swing_sideways=torch.tensor([0.0, 0.5]))
        torch.testing.assert_close(cached_swing_sideways(env) * env.step_dt, torch.tensor([0.0, 0.5]))
        with self.assertRaises(RuntimeError):
            cached_swing_sideways(SimpleNamespace(num_envs=2, step_dt=0.02))


class TorsoRollTests(unittest.TestCase):
    @staticmethod
    def _quat(roll, pitch, yaw):
        """wxyz of Rz(yaw) Ry(pitch) Rx(roll)."""
        cr, sr, cp, sp, cy, sy = (f(torch.as_tensor(a) / 2) for a in (roll, pitch, yaw)
                                  for f in (torch.cos, torch.sin))
        return torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], dim=-1)

    def test_charges_side_roll_only_beyond_deadband_on_rows(self):
        import math
        from simulation.isaac_lab.g1_stairs.mdp.rewards import TORSO_ROLL_DEADBAND_RAD, torso_roll
        self.assertAlmostEqual(TORSO_ROLL_DEADBAND_RAD, math.radians(3.0), places=3)
        #        inside  left  right  lean only  yaw only  right, turned  other row
        roll = torch.tensor([0.04, 0.2, -0.2, 0.0, 0.0, -0.2, 0.2])
        pitch = torch.tensor([0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0])
        yaw = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 2.5, 0.0])
        rows = torch.tensor([True] * 6 + [False])
        e = 0.2 - TORSO_ROLL_DEADBAND_RAD
        torch.testing.assert_close(
            torso_roll(self._quat(roll, pitch, yaw), rows),
            torch.tensor([0.0, e, e, 0.0, 0.0, e, 0.0]), atol=1e-5, rtol=0)

    def test_reads_cached_value_per_second(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_torso_roll
        env = SimpleNamespace(num_envs=2, _g1_footstep_torso_roll=torch.tensor([0.0, 0.1]))
        torch.testing.assert_close(cached_torso_roll(env), torch.tensor([0.0, 0.1]))
        with self.assertRaises(RuntimeError):
            cached_torso_roll(SimpleNamespace(num_envs=2))


class LevelFootYawTests(unittest.TestCase):
    @staticmethod
    def _q(yaw):
        yaw = torch.as_tensor(yaw, dtype=torch.float32)
        z = torch.zeros_like(yaw)
        return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)

    def test_charges_stance_yaw_beyond_deadband_either_sign_on_rows(self):
        import math
        from simulation.isaac_lab.g1_stairs.mdp.rewards import LEVEL_FOOT_YAW_DEADBAND_RAD, level_foot_yaw
        self.assertAlmostEqual(LEVEL_FOOT_YAW_DEADBAND_RAD, math.radians(5.0), places=3)
        root = torch.tensor([0.0, 1.0, 3.1, 0.0])
        # left out +0.2, right in +0.04; root-relative, wrapping across pi
        feet = torch.stack([root + 0.2, root + 0.04], dim=-1)
        supported = torch.tensor([[True, True], [True, False], [True, True], [True, True]])
        rows = torch.tensor([True, True, True, False])
        e = 0.2 - LEVEL_FOOT_YAW_DEADBAND_RAD
        out = level_foot_yaw(self._q(feet), self._q(root), supported, rows)
        torch.testing.assert_close(out, torch.tensor([e, e, e, 0.0]), atol=1e-5, rtol=0)
        toe_in = torch.stack([root - 0.2, root + 0.2], dim=-1)
        out = level_foot_yaw(self._q(toe_in), self._q(root), supported, rows)
        torch.testing.assert_close(out, torch.tensor([2 * e, e, 2 * e, 0.0]), atol=1e-5, rtol=0)

    def test_reads_cached_value_per_second(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_level_foot_yaw
        env = SimpleNamespace(num_envs=2, _g1_footstep_level_foot_yaw=torch.tensor([0.0, 0.1]))
        torch.testing.assert_close(cached_level_foot_yaw(env), torch.tensor([0.0, 0.1]))
        with self.assertRaises(RuntimeError):
            cached_level_foot_yaw(SimpleNamespace(num_envs=2))


class OffBeatRewardTests(unittest.TestCase):
    def test_reads_cached_count_per_event(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_off_beat_step
        env = SimpleNamespace(num_envs=2, step_dt=0.02, _g1_footstep_off_beat=torch.tensor([0.0, 2.0]))
        self.assertEqual([round(v * env.step_dt, 6) for v in cached_off_beat_step(env).tolist()], [0.0, 2.0])
        with self.assertRaises(RuntimeError):
            cached_off_beat_step(SimpleNamespace(num_envs=2, step_dt=0.02))

    def test_acquisition_pays_only_the_paid_hits_when_set(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_acquisition
        env = SimpleNamespace(num_envs=2, step_dt=0.02,
                              _g1_footstep_last_advanced=torch.tensor([True, True]),
                              _g1_footstep_acquisition_paid=torch.tensor([True, False]))
        self.assertEqual([round(v * env.step_dt, 6) for v in cached_acquisition(env).tolist()], [1.0, 0.0])
        del env._g1_footstep_acquisition_paid
        self.assertEqual([round(v * env.step_dt, 6) for v in cached_acquisition(env).tolist()], [1.0, 1.0])


class SwingGroundTests(unittest.TestCase):
    """Patch 60: ground also read 2 cm ahead of the toe."""
    def ground(self, centre_x, toe_x):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import swing_ground
        return swing_ground(torch.tensor([[centre_x]]), torch.tensor([[toe_x]]),
                            torch.tensor([1.0]), torch.tensor([.25]), torch.tensor([.12]), 3).item()

    def test_toe_near_next_riser_raises_ground(self):
        # Sole on tread 1 (riser 2 at 1.25): toe 3 cm back keeps tread 1,
        # toe 1 cm back reads tread 2.
        self.assertAlmostEqual(self.ground(1.11, 1.22), .12)
        self.assertAlmostEqual(self.ground(1.13, 1.24), .24)

    def test_platform_and_flat_unchanged(self):
        self.assertAlmostEqual(self.ground(1.9, 2.3), .36)  # clamped at the platform
        self.assertAlmostEqual(self.ground(.5, .6), 0.0)

    def test_scuffing_swing_loses_credit(self):
        from simulation.isaac_lab.g1_stairs.mdp.rewards import swing_clearance, swing_ground
        # Swinging from tread 1 to tread 2 (goal .24): sole 10 cm up, toe
        # 1 cm from riser 2 -> below the tread-2 top, no credit; toe 5 cm
        # back -> credit for 10 cm above tread 1.
        def lift(toe):
            g = swing_ground(torch.tensor([[toe - .11, 0.]]), torch.tensor([[toe, 0.]]),
                             torch.tensor([1.0]), torch.tensor([.25]), torch.tensor([.12]), 3)
            goal = torch.maximum(g, torch.tensor([[.24, 0.]]))
            return swing_clearance(torch.tensor([[.22, 0.]]), g, goal,
                                   torch.tensor([[1., 0.]])).item()
        self.assertAlmostEqual(lift(1.24), 0.0)
        self.assertAlmostEqual(lift(1.20), .10 / .17, places=5)


class ShinClearanceTests(unittest.TestCase):
    """Run R: a standing shin next to the edge of the next step."""

    def cost(self, room_m, supported=True, lean_deg=0.0, steps=3, rows=True):
        import math
        from simulation.isaac_lab.g1_stairs.mdp.rewards import SHIN_CONTACT_REACH_M, shin_clearance
        # Left foot on step 1 (edge of step 2 at x 1.25, z 0.40); the edge meets the
        # shin 14 cm below the knee, where the front is 5.5 cm ahead of the knee axis.
        a = math.radians(lean_deg)
        ahead, up = 0.055 + SHIN_CONTACT_REACH_M + room_m, -0.14
        knee = [1.25 - (ahead * math.cos(a) + up * math.sin(a)), 0.1,
                0.40 - (-ahead * math.sin(a) + up * math.cos(a))]
        far = [0.3, -0.1, 0.33]
        quat = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]
        one = torch.ones(1)
        return shin_clearance(torch.tensor([[knee, far]]), torch.tensor([[quat, [1.0, 0.0, 0.0, 0.0]]]),
                              torch.tensor([[supported, True]]), one, 0.25 * one, 0.20 * one, steps,
                              torch.tensor([rows])).item()

    def test_graded_by_the_room_left(self):
        for lean in (0.0, 30.0):
            self.assertAlmostEqual(self.cost(0.03, lean_deg=lean), 0.0, places=4)
            self.assertAlmostEqual(self.cost(0.01, lean_deg=lean), 0.5, places=4)
            self.assertAlmostEqual(self.cost(-0.01, lean_deg=lean), 1.0, places=4)

    def test_only_standing_legs_climbing_robots_and_existing_steps(self):
        self.assertEqual(self.cost(0.0, supported=False), 0.0)
        self.assertEqual(self.cost(0.0, rows=False), 0.0)
        self.assertEqual(self.cost(0.0, steps=1), 0.0)

    def test_cached_term(self):
        from types import SimpleNamespace
        from simulation.isaac_lab.g1_stairs.mdp.rewards import cached_shin_clearance
        env = SimpleNamespace(num_envs=2, _g1_footstep_shin_clearance=torch.tensor([0.0, 0.5]))
        torch.testing.assert_close(cached_shin_clearance(env), torch.tensor([0.0, 0.5]))
        with self.assertRaises(RuntimeError):
            cached_shin_clearance(SimpleNamespace(num_envs=2))
