"""Unit-level observation binding tests (not live Isaac validation)."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import torch
from simulation.isaac_lab.g1_stairs.mdp import observations as phase


class PhaseBindingTests(TestCase):
    def build(self):
        coord = NS(runtime=NS())
        env = NS(num_envs=2, cfg=NS(flat_ground_footsteps=False))
        return env, coord

    def test_width_targets_then_zero_timing(self):
        env, coord = self.build()
        targets = torch.arange(28, dtype=torch.float32).reshape(2, 14)
        with (patch.object(phase, 'ensure_coordinator', return_value=coord),
              patch.object(phase, 'target_observation', return_value=targets) as obs):
            a = phase.planned_footsteps_with_phase(env)
        self.assertEqual(tuple(a.shape), (2, 16))
        self.assertTrue(torch.equal(a[:, :14], targets))
        # Timing is policy-chosen: former clock channels carry no signal.
        self.assertEqual(a[:, 14:].abs().sum().item(), 0.0)
        self.assertEqual(obs.call_args.kwargs['foot_separation_m'], 0.235)

    def test_reset_calls_coordinator_reset_with_random_lead_foot(self):
        env, coord = self.build()
        env.device = torch.device("cpu")
        selected = torch.tensor([1])
        calls = []
        coord.reset = lambda ids, first_foot=None: calls.append((ids, first_foot))
        with patch.object(phase, 'ensure_coordinator', return_value=coord):
            phase.reset_footsteps_with_phase(env, selected)
        self.assertIs(calls[0][0], selected)
        self.assertEqual(tuple(calls[0][1].shape), (1,))
        self.assertIn(int(calls[0][1][0]), (0, 1))

    def test_given_first_foot_is_the_foot_the_clock_moves_first(self):
        from simulation.isaac_lab.g1_stairs.footsteps.clock import RollingClockState, clock_schedule
        env, coord = self.build()
        env.num_envs, env.device = 4, torch.device("cpu")
        env.cfg.footstep_clock = {"period_jitter": 0.0}
        coord.reset = lambda ids, first_foot=None: None
        state = RollingClockState(4, "cpu")
        wanted = torch.tensor([1, 0, 1])
        with (patch.object(phase, 'ensure_coordinator', return_value=coord),
              patch.object(phase, 'ensure_rolling_clock', return_value=state)):
            for _ in range(5):                                  # the draw would differ sooner or later
                state.phase[0] = 0.3
                phase.reset_footsteps_with_phase(env, torch.tensor([1, 2, 3]), first_foot=wanted)
                self.assertEqual(clock_schedule(state.phase)[1][1:].tolist(), wanted.tolist())
                self.assertAlmostEqual(state.phase[0].item(), 0.3, places=6)

    def test_lead_foot_is_balanced(self):
        torch.manual_seed(0)
        feet = phase.random_first_foot(10000, torch.device("cpu"))
        self.assertTrue(bool(((feet == 0) | (feet == 1)).all()))
        self.assertAlmostEqual(feet.float().mean().item(), 0.5, delta=0.03)
