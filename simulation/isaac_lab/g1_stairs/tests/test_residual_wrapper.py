from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import pytest
import torch

from simulation.isaac_lab.g1_stairs.residual.wrapper import (
    _policy_observation,
    compose_balance_residual_action,
    residual_clip_vector,
    residual_scale_vector,
)
from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS


class _TensorDictLike:
    """Minimal non-dict stand-in for RSL-RL 2.3 TensorDict."""

    def __init__(self, values):
        self._values = dict(values)

    def get(self, key, default=None):
        return self._values.get(key, default)


class BalanceResidualTests(unittest.TestCase):
    def test_policy_observation_accepts_tensordict_like_container(self):
        expected = torch.randn((4, 98))
        observations = _TensorDictLike({"policy": expected})
        self.assertIs(_policy_observation(observations), expected)

    def test_policy_observation_accepts_legacy_tuple_container(self):
        expected = torch.randn((2, 98))
        observations = (_TensorDictLike({"policy": expected}), {"extras": 1})
        self.assertIs(_policy_observation(observations), expected)

    def test_scale_map_requires_exact_joint_contract(self):
        mapping = {name: 0.1 for name in BODY_JOINTS}
        scale = residual_scale_vector(mapping, device="cpu")
        self.assertEqual(tuple(scale.shape), (29,))
        self.assertTrue(torch.allclose(scale, torch.full((29,), 0.1)))

        broken = dict(mapping)
        broken.pop(BODY_JOINTS[0])
        with self.assertRaises(ValueError):
            residual_scale_vector(broken, device="cpu")

    def test_zero_residual_exactly_preserves_teacher(self):
        teacher = torch.linspace(-0.7, 0.7, 58).reshape(2, 29)
        residual = torch.zeros_like(teacher)
        scale = torch.ones(29)
        executed = compose_balance_residual_action(
            teacher,
            residual,
            residual_scale=scale,
            residual_clip=1.0,
            executed_clip=5.0,
        )
        self.assertTrue(torch.equal(executed, teacher))

    def test_residual_is_clipped_before_joint_scaling(self):
        teacher = torch.zeros((1, 29))
        residual = torch.full((1, 29), 10.0)
        scale = torch.linspace(0.0, 1.4, 29)
        executed = compose_balance_residual_action(
            teacher,
            residual,
            residual_scale=scale,
            residual_clip=1.0,
            executed_clip=5.0,
        )
        self.assertTrue(torch.allclose(executed[0], scale))

    def test_per_joint_residual_clip(self):
        """Patch 64: knee and hip pitch get a wider clip, the rest keep the base."""
        control = {"residual_clip": 2.0, "residual_clip_by_joint": {
            "left_knee_joint": 3.0, "right_knee_joint": 3.0,
            "left_hip_pitch_joint": 3.0, "right_hip_pitch_joint": 3.0}}
        clip = residual_clip_vector(control, device="cpu")
        wide = [BODY_JOINTS.index(n) for n in control["residual_clip_by_joint"]]
        self.assertEqual(clip.shape, (29,))
        self.assertEqual(sorted(i for i in range(29) if clip[i] == 3.0), sorted(wide))
        self.assertEqual(float(clip.min()), 2.0)
        teacher = torch.zeros((2, 29))
        residual = torch.stack([torch.full((29,), 10.0), torch.full((29,), -10.0)])
        executed = compose_balance_residual_action(
            teacher, residual, residual_scale=torch.ones(29), residual_clip=clip, executed_clip=8.0)
        self.assertTrue(torch.equal(executed[0], clip))
        self.assertTrue(torch.equal(executed[1], -clip))
        # Without overrides: the scalar everywhere (old behaviour).
        self.assertTrue(torch.equal(residual_clip_vector({"residual_clip": 2.0}, device="cpu"),
                                    torch.full((29,), 2.0)))

    def test_per_joint_residual_clip_is_validated(self):
        for bad in ({"left_knee_joint": 3.0},                              # right partner differs
                    {"left_knee_joint": 3.0, "right_knee_joint": 2.5},
                    {"no_such_joint": 3.0},
                    {"left_knee_joint": 0.0, "right_knee_joint": 0.0}):
            with self.assertRaises(ValueError):
                residual_clip_vector({"residual_clip": 2.0, "residual_clip_by_joint": bad}, device="cpu")
        with self.assertRaises(ValueError):
            compose_balance_residual_action(
                torch.zeros((1, 29)), torch.zeros((1, 29)), residual_scale=torch.ones(29),
                residual_clip=torch.ones(5), executed_clip=5.0)

    def test_executed_action_has_final_safety_clip(self):
        teacher = torch.full((1, 29), 4.9)
        residual = torch.ones((1, 29))
        scale = torch.ones(29)
        executed = compose_balance_residual_action(
            teacher,
            residual,
            residual_scale=scale,
            residual_clip=1.0,
            executed_clip=5.0,
        )
        self.assertEqual(float(executed.max()), 5.0)

class MirrorAveragedTeacherTests(unittest.TestCase):
    def test_average_is_equivariant_and_keeps_symmetric_teachers(self):
        from simulation.isaac_lab.g1_stairs.footsteps import symmetry as fs
        from simulation.isaac_lab.g1_stairs.residual.wrapper import MirrorAveragedTeacher
        torch.manual_seed(3)
        lopsided = torch.nn.Linear(480, 29)
        sym = MirrorAveragedTeacher(lopsided)
        x = torch.randn(5, 480)
        with torch.no_grad():
            self.assertTrue(torch.allclose(sym(fs.mirror_teacher_obs(x)), fs.mirror_actions(sym(x)), atol=1e-6))
            self.assertFalse(torch.allclose(lopsided(fs.mirror_teacher_obs(x)), fs.mirror_actions(lopsided(x)), atol=1e-3))
            # an already equivariant teacher is returned unchanged
            self.assertTrue(torch.allclose(MirrorAveragedTeacher(sym)(x), sym(x), atol=1e-6))


if __name__ == "__main__":
    unittest.main()


class BalanceResidualConfigTests(unittest.TestCase):
    def test_footstep_configs_enable_the_residual_on_body_joints(self):
        from simulation.isaac_lab.g1_stairs.scripts.prepare_experiment import REPO_ROOT, resolve_config

        configs = sorted((REPO_ROOT / "simulation/isaac_lab/g1_stairs/configs").glob("footstep_*.yaml"))
        self.assertTrue(configs)
        for path in configs:
            resolved, _ = resolve_config(path)
            cfg = resolved.get("balance_residual_control") or {}
            if not cfg.get("enabled", False):
                continue
            self.assertEqual(set(cfg["scale_by_joint"]), set(BODY_JOINTS), msg=path.name)
            self.assertTrue(cfg["teacher_onnx"].endswith("policy.onnx"), msg=path.name)
            self.assertEqual(cfg["teacher_observation_dim"], 480, msg=path.name)


class UnitreeOnnxTeacherTests(unittest.TestCase):
    def _write_onnx(self, directory: Path) -> Path:
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper

        from simulation.isaac_lab.g1_stairs.residual.initialization import EXPECTED_ONNX_SHAPES

        rng = np.random.default_rng(0)
        initializers = [
            numpy_helper.from_array(
                rng.standard_normal(shape).astype(np.float32) * 0.05, name
            )
            for name, shape in EXPECTED_ONNX_SHAPES.items()
        ]
        graph = helper.make_graph([], "unitree_actor", [], [], initializers)
        path = directory / "policy.onnx"
        onnx.save(helper.make_model(graph), str(path))
        return path

    def test_teacher_reads_only_the_480_channel_prefix(self):
        from simulation.isaac_lab.g1_stairs.residual.wrapper import (
            load_frozen_unitree_onnx_teacher,
            teacher_observation,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_onnx(Path(tmp))
            teacher, meta = load_frozen_unitree_onnx_teacher(
                path, device="cpu", observation_dim=480
            )
        self.assertEqual(meta["observation_dim"], 480)
        self.assertEqual(meta["teacher_type"], "unitree_onnx")
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))

        obs = torch.randn(3, 688)
        changed = obs.clone()
        changed[:, 480:] = torch.randn(3, 208)   # height scan / footsteps etc.
        a = teacher(teacher_observation(obs, 480))
        b = teacher(teacher_observation(changed, 480))
        self.assertEqual(tuple(a.shape), (3, len(BODY_JOINTS)))
        self.assertTrue(torch.equal(a, b))

    def test_prefix_dimension_check(self):
        from simulation.isaac_lab.g1_stairs.residual.wrapper import teacher_observation

        with self.assertRaises(RuntimeError):
            teacher_observation(torch.zeros(2, 400), 480)
        self.assertEqual(tuple(teacher_observation(torch.zeros(2, 480), 480).shape), (2, 480))

    def test_onnx_teacher_rejects_wrong_observation_dim(self):
        from simulation.isaac_lab.g1_stairs.residual.wrapper import load_frozen_unitree_onnx_teacher

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_onnx(Path(tmp))
            with self.assertRaises(ValueError):
                load_frozen_unitree_onnx_teacher(path, device="cpu", observation_dim=688)


def test_residual_gate_weight_on_stairs_fades_after_climb():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import residual_gate_weight

    prev = torch.tensor([1.0, 1.0, 0.0, 0.5, 0.3])
    active = torch.tensor([True, False, False, False, True])
    reset = torch.tensor([False, False, True, True, False])
    w = residual_gate_weight(prev, active, reset, dt=0.02, fade_s=0.8)
    torch.testing.assert_close(w, torch.tensor([1.0, 0.975, 0.0, 0.0, 1.0]))
    for _ in range(60):
        w = residual_gate_weight(w, torch.zeros(5, dtype=torch.bool), torch.zeros(5, dtype=torch.bool), 0.02, 0.8)
    assert bool((w == 0.0).all())


def test_residual_gate_weight_rejects_bad_fade():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import residual_gate_weight

    with pytest.raises(ValueError):
        residual_gate_weight(torch.ones(1), torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), 0.02, 0.0)


def test_gated_residual_off_on_flat_tiles_and_after_the_climb(monkeypatch):
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.terrain import state as terrain_state
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper

    env = SimpleNamespace(step_dt=0.02, episode_length_buf=torch.tensor([0, 0, 5]),
                          _g1_rolling_clock=SimpleNamespace(climbed=torch.tensor([False, False, True])))
    monkeypatch.setattr(terrain_state, "riser_height_per_env", lambda e: torch.tensor([0.0, 0.2, 0.2]))
    w = FrozenBalanceResidualWrapper.__new__(FrozenBalanceResidualWrapper)
    w._wrapped = SimpleNamespace(unwrapped=env)
    w._gate, w._gate_fade_s, w._gate_weight = "stair_tiles", 0.8, torch.ones(3)
    w._residual_clip = torch.tensor(2.0)
    out = w._gated(torch.full((3, len(BODY_JOINTS)), 3.0))
    # flat tile (reset): 0; stair tile, not climbed: clipped residual; climbed: fading
    torch.testing.assert_close(out[:, 0], torch.tensor([0.0, 2.0, 2.0 * 0.975]))


def test_start_raw_mask_first_seconds_of_a_move():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import start_raw_mask

    t = torch.zeros(3)
    moving = torch.tensor([True, True, False])
    reset = torch.tensor([True, False, False])
    t, raw = start_raw_mask(t, moving, reset, 0.02, 0.3)
    assert raw.tolist() == [True, True, False]
    torch.testing.assert_close(t, torch.tensor([0.0, 0.02, 0.0]))
    for _ in range(20):
        t, raw = start_raw_mask(t, moving, torch.zeros(3, dtype=torch.bool), 0.02, 0.3)
    assert raw.tolist() == [False, False, False]
    # standing again restarts the count
    t, raw = start_raw_mask(t, torch.tensor([False, True, False]), torch.zeros(3, dtype=torch.bool), 0.02, 0.3)
    t, raw = start_raw_mask(t, torch.tensor([True, True, False]), torch.zeros(3, dtype=torch.bool), 0.02, 0.3)
    assert raw.tolist() == [True, False, False]
    with pytest.raises(ValueError):
        start_raw_mask(t, moving, reset, 0.02, 0.0)


def test_raw_start_only_where_the_teacher_walks_alone():
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper

    cmd = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = SimpleNamespace(step_dt=0.02, episode_length_buf=torch.tensor([0, 0, 0]),
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    w = FrozenBalanceResidualWrapper.__new__(FrozenBalanceResidualWrapper)
    w._wrapped = SimpleNamespace(unwrapped=env)
    w._start_raw_s, w._moving_s, w._start_until_step = 0.3, None, False
    import simulation.isaac_lab.g1_stairs.footsteps.symmetry as fs
    fs_mirror_obs, fs_mirror_act = fs.mirror_teacher_obs, fs.mirror_actions
    fs.mirror_teacher_obs, fs.mirror_actions = (lambda o: o), (lambda a: a)
    w._gate_weight = torch.tensor([0.0, 1.0, 0.0])
    w._raw_teacher = lambda obs: torch.ones(3, 29)
    out = w._raw_start(torch.zeros(3, 480), torch.zeros(3, 29))
    fs.mirror_teacher_obs, fs.mirror_actions = fs_mirror_obs, fs_mirror_act
    # env 0: flat, moving -> raw; env 1: residual on (stairs) -> averaged; env 2: standing -> averaged
    assert out[:, 0].tolist() == [1.0, 0.0, 0.0]


def test_start_side_redrawn_only_at_the_start_of_a_move():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import start_side_draw
    side = torch.tensor([0, 1, 1, 0])
    moving_s = torch.tensor([0.02, 0.10, 0.0, 0.02])   # new move, ongoing, standing, new move
    out = start_side_draw(side, moving_s, 0.02, torch.tensor([1, 0, 0, 0]))
    assert out.tolist() == [1, 1, 1, 0]


def test_walk_in_gate_starts_off_fades_in_and_out():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import residual_gate_walk_in_weight
    on = torch.ones(2, dtype=torch.bool); off = torch.zeros(2, dtype=torch.bool)
    w = residual_gate_walk_in_weight(torch.ones(2), off, on, 0.02, 0.4, 0.8)
    assert torch.equal(w, torch.zeros(2))                 # reset: teacher alone
    for _ in range(10):
        w = residual_gate_walk_in_weight(w, on, off, 0.02, 0.4, 0.8)
    assert torch.allclose(w, torch.full((2,), 0.5))       # half way after 0.2 s
    for _ in range(20):
        w = residual_gate_walk_in_weight(w, on, off, 0.02, 0.4, 0.8)
    assert torch.equal(w, torch.ones(2))                  # capped at 1
    for _ in range(20):
        w = residual_gate_walk_in_weight(w, off, off, 0.02, 0.4, 0.8)
    assert torch.allclose(w, torch.full((2,), 0.5))       # out over 0.8 s


def test_walk_in_gate_rejects_bad_fades():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import residual_gate_walk_in_weight
    z = torch.zeros(1, dtype=torch.bool)
    with pytest.raises(ValueError):
        residual_gate_walk_in_weight(torch.zeros(1), z, z, 0.02, 0.0, 0.8)


def test_start_step_done_needs_a_real_lift_and_landing():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import start_step_done
    dt = 0.02
    unloaded = torch.zeros(3, 2)
    done = torch.zeros(3, dtype=torch.bool)
    # robot 0: left foot lifts 0.2 s then lands; robot 1: a 0.04 s weight shift;
    # robot 2: unloaded only during the first 0.1 s (spawn settling), then lands
    for k in range(1, 40):
        t = k * dt
        sup = torch.ones(3, 2, dtype=torch.bool)
        if 0.3 <= t < 0.5: sup[0, 0] = False
        if 0.3 <= t < 0.34: sup[1, 1] = False
        if t < 0.1: sup[2, 0] = False
        moving_s = torch.full((3,), t)
        unloaded, done = start_step_done(unloaded, done, moving_s, sup, dt)
    assert done.tolist() == [True, False, False]
    # a new move clears it
    unloaded, done = start_step_done(unloaded, done, torch.full((3,), dt), torch.ones(3, 2, dtype=torch.bool), dt)
    assert done.tolist() == [False, False, False]


def test_hold_arm_actions_blends_only_arm_joints_by_gate_weight():
    # Patch 95: arm-hold replay probe.
    import torch
    from simulation.isaac_lab.g1_stairs.residual.wrapper import ARM_JOINTS, hold_arm_actions
    from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS
    assert len(ARM_JOINTS) == 14 and all(n in BODY_JOINTS for n in ARM_JOINTS)
    mask = torch.tensor([n in ARM_JOINTS for n in BODY_JOINTS])
    executed = torch.ones(3, 29)
    held = torch.zeros(3, 29)
    out = hold_arm_actions(executed, held, torch.tensor([0.0, 0.5, 1.0]), mask)
    assert torch.equal(out[0], executed[0])                       # gate closed: unchanged
    assert torch.allclose(out[1, mask], torch.full((14,), 0.5))  # half open: half way
    assert torch.equal(out[2, mask], torch.zeros(14))             # open: held
    assert torch.equal(out[:, ~mask], executed[:, ~mask])         # legs and waist untouched


def test_floor_knee_actions_raises_only_knees_below_the_floor():
    # Patch 102: knee target floor.
    from simulation.isaac_lab.g1_stairs.residual.wrapper import KNEE_JOINTS, floor_knee_actions
    ids = [BODY_JOINTS.index(n) for n in KNEE_JOINTS]
    assert ids == [9, 10]
    executed = torch.full((2, 29), -3.0)
    executed[1, ids] = torch.tensor([0.5, -1.0])
    out = floor_knee_actions(executed, -1.2, ids)
    assert torch.allclose(out[0, ids], torch.tensor([-1.2, -1.2]))  # below the floor: raised
    assert torch.allclose(out[1, ids], torch.tensor([0.5, -1.0]))  # above: unchanged
    other = [i for i in range(29) if i not in ids]
    assert torch.equal(out[:, other], executed[:, other])          # other joints untouched
    assert executed[0, 9].item() == -3.0                           # input not modified


def test_knee_target_floor_range_is_checked():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    with pytest.raises(ValueError, match="knee_target_floor_rad"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, knee_target_floor_rad=-0.2)


def test_ramped_starts_at_start_and_holds_the_final_value():
    # Patches 103/104: knee floor and arm hold ramped in during training.
    from simulation.isaac_lab.g1_stairs.residual.wrapper import KNEE_HARD_STOP_RAD, ramped
    assert ramped(KNEE_HARD_STOP_RAD, 0.0, 0, 0) == 0.0                  # no ramp (replays): final value
    assert ramped(KNEE_HARD_STOP_RAD, 0.0, 1000, 0) == KNEE_HARD_STOP_RAD  # start: no change
    assert abs(ramped(KNEE_HARD_STOP_RAD, 0.0, 1000, 24 * 500) - KNEE_HARD_STOP_RAD / 2) < 1e-9
    assert ramped(KNEE_HARD_STOP_RAD, 0.0, 1000, 24 * 5000) == 0.0       # held after the ramp
    assert ramped(0.0, 0.5, 2000, 24 * 1000) == 0.25                     # arm hold fraction


def test_partial_arm_hold_moves_arms_part_of_the_way():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import ARM_JOINTS, hold_arm_actions
    mask = torch.tensor([n in ARM_JOINTS for n in BODY_JOINTS])
    executed = torch.ones(1, 29); held = torch.zeros(1, 29)
    out = hold_arm_actions(executed, held, torch.tensor([1.0]) * 0.5, mask)
    assert torch.allclose(out[0, mask], torch.full((int(mask.sum()),), 0.5))  # half way to the held pose
    assert torch.equal(out[0, ~mask], executed[0, ~mask])                     # legs and waist untouched


def test_arm_hold_options_are_checked():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    with pytest.raises(ValueError, match="arm_hold_fraction must be"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", arm_hold_fraction=1.5)
    with pytest.raises(ValueError, match="not both"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", arm_hold_fraction=0.5, arm_hold_during_climb=True)
    with pytest.raises(ValueError, match="arm_hold_ramp_iterations"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", arm_hold_ramp_iterations=100)


def test_knee_floor_ramp_needs_a_floor():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    with pytest.raises(ValueError, match="knee_floor_ramp_iterations"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, knee_floor_ramp_iterations=100)


def test_lag_buffer_returns_the_value_from_each_robots_own_delay():
    from simulation.isaac_lab.g1_stairs.mdp.events import LagBuffer
    buf = LagBuffer(2)
    no = torch.tensor([False, False, False])
    delay = torch.tensor([0, 1, 2])
    out = []
    for i in range(4):
        buf.push(torch.full((3, 2), float(i)), no)
        out.append(buf.read(delay)[:, 0].tolist())
    assert out[0] == [0.0, 0.0, 0.0]                  # filled with the first value
    assert out[3] == [3.0, 2.0, 1.0]                  # robot k sees the value from k steps ago
    buf.push(torch.full((3, 2), 9.0), torch.tensor([False, False, True]))   # robot 2 restarts
    assert buf.read(delay)[:, 0].tolist() == [9.0, 3.0, 9.0]


def test_delay_is_installed_in_the_joint_term_not_the_observed_action():
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    applied = []
    term = SimpleNamespace(process_actions=lambda a: applied.append(a.clone()))
    env = SimpleNamespace(episode_length_buf=torch.tensor([5]), num_envs=1,
                          action_manager=SimpleNamespace(get_term=lambda name: term))
    wrapper = SimpleNamespace(unwrapped=env, _action_delay_max=1, _delay_installed=False)
    FrozenBalanceResidualWrapper._install_delay(wrapper)
    for v in (1.0, 2.0, 3.0):
        term.process_actions(torch.full((1, 2), v))   # what the action manager calls with the command
    assert [float(a[0, 0]) for a in applied] == [1.0, 1.0, 2.0] and wrapper._delay_installed


def test_installed_delay_follows_each_robots_drawn_delay():
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    applied = []
    term = SimpleNamespace(process_actions=lambda a: applied.append(a.clone()))
    env = SimpleNamespace(episode_length_buf=torch.tensor([5, 5]), num_envs=2,
                          _g1_action_delay=torch.tensor([0, 1]),
                          action_manager=SimpleNamespace(get_term=lambda name: term))
    wrapper = SimpleNamespace(unwrapped=env, _action_delay_max=1, _delay_installed=False)
    FrozenBalanceResidualWrapper._install_delay(wrapper)
    for v in (1.0, 2.0):
        term.process_actions(torch.full((2, 1), v))
    assert applied[-1][:, 0].tolist() == [2.0, 1.0]   # robot 0 undelayed, robot 1 one step late


@pytest.mark.parametrize("ms, late", [(5, 1), (10, 2), (15, 3)])
def test_delay_ms_keeps_the_previous_target_for_the_first_physics_steps(ms, late):
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper

    class Term:                                    # as Isaac Lab's JointPositionAction
        def __init__(self):
            self.sent = []

        def process_actions(self, actions):
            self._raw_actions = actions
            self._processed_actions = actions * 1.0

        def apply_actions(self):
            self.sent.append(self._processed_actions[:, 0].tolist())

    term = Term()
    env = SimpleNamespace(episode_length_buf=torch.tensor([5, 5]), physics_dt=0.005, step_dt=0.02,
                          _g1_action_delay_ms=torch.tensor([ms, ms]),
                          action_manager=SimpleNamespace(get_term=lambda name: term))
    wrapper = SimpleNamespace(unwrapped=env, _action_delay_ms=ms, _delay_installed=False)
    FrozenBalanceResidualWrapper._install_delay_ms(wrapper)
    for k, v in enumerate((1.0, 2.0, 3.0)):
        env.episode_length_buf = torch.tensor([k + 5, 0 if v == 3.0 else 7])   # robot 1 restarts at the third step
        term.process_actions(torch.full((2, 1), v))
        assert term._raw_actions[0, 0] == v                                    # the command itself is not late
        for _ in range(4):
            term.apply_actions()
    assert term.sent[:4] == [[1.0, 1.0]] * 4                                   # nothing earlier to hold
    assert term.sent[4:8] == [[1.0, 1.0]] * late + [[2.0, 2.0]] * (4 - late)
    assert term.sent[8:] == [[2.0, 3.0]] * late + [[3.0, 3.0]] * (4 - late)    # no old target after a restart


def test_delay_ms_is_read_per_robot():
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    sent = []
    term = SimpleNamespace(apply_actions=lambda: sent.append(term._processed_actions[:, 0].tolist()))
    term.process_actions = lambda a: setattr(term, "_processed_actions", a * 1.0)
    env = SimpleNamespace(episode_length_buf=torch.full((4,), 9), physics_dt=0.005, step_dt=0.02,
                          _g1_action_delay_ms=torch.tensor([0, 5, 10, 15]),
                          action_manager=SimpleNamespace(get_term=lambda name: term))
    FrozenBalanceResidualWrapper._install_delay_ms(
        SimpleNamespace(unwrapped=env, _action_delay_ms=15, _delay_installed=False))
    for v in (1.0, 2.0):
        term.process_actions(torch.full((4, 1), v))
        for _ in range(4):
            term.apply_actions()
    assert sent[4:] == [[2, 1, 1, 1], [2, 2, 1, 1], [2, 2, 2, 1], [2, 2, 2, 2]]


def test_delay_ms_must_fit_the_physics_step():
    from types import SimpleNamespace
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    env = SimpleNamespace(physics_dt=0.002, step_dt=0.02)
    with pytest.raises(ValueError):
        FrozenBalanceResidualWrapper._install_delay_ms(SimpleNamespace(unwrapped=env, _action_delay_ms=5))

def _gravity(roll, pitch=0.0):
    """Projected gravity [1,3] of a pelvis with this roll and pitch."""
    return torch.tensor([[math.sin(pitch), -math.sin(roll) * math.cos(pitch), -math.cos(roll) * math.cos(pitch)]])


def test_level_waist_residual_moves_the_waist_towards_a_level_torso():
    # Patch 133: raw units, waist scale 0.15, limit +-2, action scale 0.25 rad.
    from simulation.isaac_lab.g1_stairs.residual.wrapper import level_waist_residual
    k = dict(scale=0.15, clip=2.0, default_rad=0.0, action_scale=0.25)
    r, t = torch.tensor([0.8]), torch.tensor([0.1])
    target = lambda raw: 0.25 * (t + raw * 0.15).item()
    assert torch.allclose(level_waist_residual(r, t, _gravity(0.3), 0.0, **k), r)       # off: unchanged
    for roll in (0.05, -0.05):                                                            # full: waist = -pelvis roll
        assert abs(target(level_waist_residual(r, t, _gravity(roll, 0.2), 1.0, **k)) + roll) < 1e-6
    half = target(level_waist_residual(r, t, _gravity(0.05), 0.5, **k))
    assert abs(half - 0.5 * (target(r) - 0.05)) < 1e-6
    assert level_waist_residual(r, t, _gravity(0.5), 1.0, **k).item() == -2.0             # own limit kept
    # left and right are treated alike
    a = level_waist_residual(r, t, _gravity(0.07), 0.5, **k)
    b = level_waist_residual(-r, -t, _gravity(-0.07), 0.5, **k)
    assert torch.allclose(a, -b)


def test_waist_level_in_a_full_step_changes_only_the_waist_while_the_gate_is_open():
    from types import SimpleNamespace as NS
    from simulation.isaac_lab.g1_stairs.residual import wrapper as W
    teacher = torch.linspace(-0.4, 0.4, 29)[None]
    policy = torch.full((1, 29), 0.5)
    obs = torch.zeros(1, 688); obs[0, 15:27] = 9.0; obs[0, 27:30] = _gravity(0.06)[0]  # older frames differ
    robot = NS(find_joints=lambda names: ([13], names), data=NS(default_joint_pos=torch.zeros(1, 29)))
    env = NS(common_step_counter=24 * 500, scene={"robot": robot}, cfg=NS(actions=NS(JointPositionAction=NS(scale=0.25))))

    def run(level, gate, ramp=0):
        w = object.__new__(W.FrozenBalanceResidualWrapper); sent = []
        w._wrapped = NS(unwrapped=env, step=lambda a: (sent.append(a), (obs,))[1])
        w._last_observations, w.teacher_metadata, w._teacher = obs, {"observation_dim": 480}, lambda o: teacher
        w._gate, w._gated = "after_stop", lambda r: r.clamp(-2, 2) * gate
        w._start_raw_s, w._scale, w._residual_clip, w._executed_clip = 0.0, torch.full((29,), 0.15), torch.tensor(2.0), 7.0
        w._arm_hold, w._knee_floor_rad, w._delay_installed = False, None, True
        w._waist_level, w._waist_terms, w._waist_ramp = level, None, ramp
        w.step(policy)
        return sent[0][0]

    off, on = run(None, 1.0), run(0.5, 1.0)
    i = W.WAIST_ROLL
    assert (off != on).nonzero().flatten().tolist() == [i]
    assert abs(on[i].item() - 0.5 * (off[i].item() - 0.06 / 0.25)) < 1e-5
    assert torch.allclose(run(0.5, 1.0, ramp=1000)[i], run(0.25, 1.0)[i])   # iteration 500 of a 1000 ramp
    assert torch.equal(run(None, 0.0), run(0.5, 0.0))      # gate closed: Unitree alone
    assert torch.equal(policy, torch.full((1, 29), 0.5))    # the policy's own output is not modified


def test_floor_step_scale_only_acts_before_the_stairs():
    from simulation.isaac_lab.g1_stairs.residual.wrapper import floor_step_scale
    # walk-in plan, last floor step, tread 1, tread 3, after the climb; also on a 2 cm step
    for h in (0.2, 0.02):
        on_plan = torch.tensor([False, True, True, True, False])
        climbed = torch.tensor([False, False, False, False, True])
        z = h * torch.tensor([0.0, 0.0, 1.0, 3.0, 0.0])
        out = floor_step_scale(on_plan, climbed, z, torch.full((5,), h), 0.5)
        assert out.tolist() == [0.5, 0.5, 1.0, 1.0, 1.0]


def test_floor_step_options_are_checked():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    with pytest.raises(ValueError, match="floor_step_fraction must be in"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", floor_step_fraction=1.5)
    with pytest.raises(ValueError, match="floor_step_fraction needs"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, floor_step_fraction=0.5)


def test_waist_level_options_are_checked():
    import pytest
    from simulation.isaac_lab.g1_stairs.residual.wrapper import FrozenBalanceResidualWrapper
    with pytest.raises(ValueError, match="must be in"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", waist_level_fraction=1.5)
    with pytest.raises(ValueError, match="waist_level_ramp_iterations"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, residual_gate="after_stop", waist_level_ramp_iterations=100)
    with pytest.raises(ValueError, match="needs residual_gate"):
        FrozenBalanceResidualWrapper(object(), teacher_onnx="unused.onnx", scale_by_joint={}, waist_level_fraction=0.5)
