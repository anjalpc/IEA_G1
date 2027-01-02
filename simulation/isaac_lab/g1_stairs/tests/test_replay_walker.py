import unittest
from types import SimpleNamespace as NS

import torch

from simulation.isaac_lab.g1_stairs.footsteps.sole import FOOT_BODY_NAMES
from simulation.isaac_lab.g1_stairs.mdp.walk_in import CLIMB, STOP, WALK
from simulation.isaac_lab.g1_stairs.replay import walker as module

STAIR, WALKER = torch.full((1, 29), 2.0), torch.full((1, 29), 1.0)


class WalkerHandoverTests(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.handover = module.WalkerHandover(lambda obs: self.seen.append(obs) or WALKER, 0.02)

    def step(self, phase, climb_in_s=9.0, climbed=False, command=0.35, behind=False):
        return float(self.handover.action(
            STAIR, torch.zeros(1, 688), torch.tensor([[command, 0.0, 0.0]]), walk_in_phase=phase,
            climb_in_s=climb_in_s, climbed=climbed, right_foot_behind=behind)[0, 0])

    def test_who_walks_when(self):
        self.assertEqual(self.step(WALK), 1.0)
        self.assertEqual(self.step(STOP, 0.8, command=0.0), 1.0)
        self.assertEqual(self.step(STOP, 0.6, command=0.0), 2.0)       # stance of the stair policy
        self.assertEqual(self.step(CLIMB), 2.0)
        change = [self.step(CLIMB, climbed=True, behind=True) for _ in range(16)]
        self.assertTrue(all(a >= b for a, b in zip(change, change[1:])))
        self.assertAlmostEqual(change[0], 2.0 - 0.02 / 0.3, places=5)
        self.assertEqual(change[-1], 1.0)
        self.assertTrue(bool(self.handover.right_first))

    def test_walker_input_is_the_robot_state_and_five_clock_frames(self):
        self.step(WALK)
        self.step(WALK)
        self.assertEqual(self.seen[-1].shape, (1, 490))
        self.assertEqual(float(self.seen[-1][0, 480:486].abs().sum()), 0.0)     # clock history still empty
        self.assertGreater(float(self.seen[-1][0, 486:].abs().sum()), 0.0)

    def test_attached_walker_replaces_only_what_reaches_the_simulator(self):
        sent = []
        foot_x = torch.zeros(1, 2, 3)
        raw = NS(device="cpu", step_dt=0.02, episode_length_buf=torch.tensor([10]),
                 scene={"robot": NS(body_names=list(FOOT_BODY_NAMES), data=NS(body_pos_w=foot_x))},
                 cfg=NS(footstep_clock={"walk_in": {"stop_ramp_s": 0.5}}),
                 command_manager=NS(get_command=lambda _: torch.tensor([[0.35, 0.0, 0.0]])),
                 _g1_rolling_clock=NS(climbed=torch.tensor([False])),
                 _g1_walk_in={"phase": torch.tensor([WALK]), "t_stop": torch.zeros(1), "settle": torch.ones(1)})
        env = NS(unwrapped=raw, _last_observations={"policy": torch.zeros(1, 688)},
                 _wrapped=NS(step=lambda a: sent.append(a) or "result"))
        original, module.load_walker = module.load_walker, lambda *_: (lambda obs: WALKER)
        try:
            module.attach_walker(env, "walker.onnx")
        finally:
            module.load_walker = original
        self.assertEqual(env._wrapped.step(STAIR), "result")
        raw._g1_walk_in["phase"][:] = CLIMB
        env._wrapped.step(STAIR)
        self.assertEqual([float(a[0, 0]) for a in sent], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
