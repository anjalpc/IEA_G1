from types import SimpleNamespace

import pytest
import torch

from simulation.isaac_lab.g1_stairs.mdp.events import (
    reset_stair_belief,
    stair_belief_offset,
    validate_domain_cfg,
)


def test_validate():
    assert validate_domain_cfg(None) is None
    out = validate_domain_cfg({"friction": True, "stair_offset_m": [-0.03, 0.03]})
    assert out == {"friction": True, "mass": False, "push": False, "obs_noise": False,
                   "stair_offset_m": (-0.03, 0.03), "height_scan_noise_m": 0.0,
                   "friction_range": (0.3, 1.0), "mass_range_kg": (-1.0, 3.0),
                   "ramp_iterations": 0, "ramp_start": 0.0, "fixed_scale": None,
                   "ramp_max": 1.0, "friction_ramp_iterations": 0,
                   "action_delay_steps": 0, "motor_strength_scale": 1.0, "pd_gain_scale": 1.0,
                   "com_offset_x_m": 0.0, "armature_scale": 1.0, "obs_delay_steps": 0,
                   "delay_random": False, "delay_ramp_iterations": 0, "action_delay_ms": (0, 0)}
    legacy_off = {"enabled": False, "rigid_body_material": False, "added_mass": False,
                  "pushes": False, "observation_noise": False, "action_latency": False}
    assert validate_domain_cfg(legacy_off) is None          # every resolved config carries this
    assert validate_domain_cfg({**legacy_off, "push": True})["push"] is True
    assert validate_domain_cfg({**legacy_off, "pushes": True})["push"] is True
    with pytest.raises(ValueError):
        validate_domain_cfg({**legacy_off, "action_latency": True})
    for bad in ({"wind": True}, {"stair_offset_m": [0.02, -0.02]}, {"stair_offset_m": [0.0, 0.08]}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_offset_drawn_per_reset_and_zero_when_off():
    env = SimpleNamespace(num_envs=4, device="cpu", common_step_counter=0,
                          cfg=SimpleNamespace(domain_randomization=None))
    reset_stair_belief(env, None)
    assert stair_belief_offset(env) == 0.0
    env.cfg.domain_randomization = validate_domain_cfg({"stair_offset_m": [-0.03, 0.03]})
    reset_stair_belief(env, None)
    off = stair_belief_offset(env)
    assert off.shape == (4,) and bool((off.abs() <= 0.03).all())
    before = off.clone()
    reset_stair_belief(env, torch.tensor([1]))
    assert stair_belief_offset(env)[0] == before[0] and stair_belief_offset(env)[2] == before[2]
    env.cfg.domain_randomization = validate_domain_cfg({"stair_offset_m": [0.02, 0.02]})
    reset_stair_belief(env, None)
    assert torch.allclose(stair_belief_offset(env), torch.full((4,), 0.02))


def test_real_stair_frame_off_is_identity():
    from simulation.isaac_lab.g1_stairs.mdp.events import real_stair_frame
    course = {"first_riser_x": torch.ones(2), "tread_depth": torch.full((2,), 0.25)}
    targets = torch.zeros(2, 2, 4)
    real, out = real_stair_frame(course, targets, 0.0, torch.ones(2, dtype=torch.bool))
    assert real is course and out is targets


def test_real_stair_frame_moves_plan_rows_onto_real_treads():
    from simulation.isaac_lab.g1_stairs.mdp.events import real_stair_frame
    from simulation.isaac_lab.g1_stairs.footsteps.targets import tread_target_x
    from simulation.isaac_lab.g1_stairs.footsteps.targets import qualified_tread_mask
    offset = torch.tensor([0.03, 0.03])                 # believed 3 cm further
    believed = torch.full((2,), 1.0) + offset
    depth, height = torch.full((2,), 0.25), torch.full((2,), 0.10)
    course = {"first_riser_x": believed, "tread_depth": depth, "riser_height": height}
    targets = torch.zeros(2, 2, 4)
    idx = torch.zeros(2, dtype=torch.long)
    targets[:, :, 0] = tread_target_x(believed, depth, idx, 3)[:, None]
    targets[:, :, 2] = 0.10
    plan_rows = torch.tensor([True, False])             # row 1: rolling clock
    real, out = real_stair_frame(course, targets, offset, plan_rows)
    assert torch.allclose(real["first_riser_x"], torch.ones(2))
    assert torch.allclose(out[0, :, 0], tread_target_x(torch.ones(1), depth[:1], idx[:1], 3))
    assert torch.equal(out[1], targets[1])
    assert torch.allclose(targets[0, 0, 0], tread_target_x(believed, depth, idx, 3)[0])  # input untouched
    # A foot on the real tread 1 centre, where the believed plan target is 3 cm ahead.
    x = out[0, 0, 0].item()
    bounds = torch.tensor([[[x - 0.1, x + 0.1, 0.05, 0.15, 0.10, 0.10],
                            [0.7, 0.9, -0.15, -0.05, 0.0, 0.0]]] * 2)
    force = torch.full((2, 2), 200.0)
    feet = torch.tensor([[0, 1]] * 2)
    valid = torch.ones(2, 2, dtype=torch.bool)
    ok = qualified_tread_mask(sole_bounds=bounds, vertical_force=force, targets=out,
                              feet=feet, valid=valid, first_riser_x=real["first_riser_x"],
                              tread_depth=depth, riser_height=height, step_count=3,
                              half_width=1.0, approach_steps=2)
    assert bool(ok[0, 0])


def test_height_scan_noise_needs_observation_noise():
    out = validate_domain_cfg({"obs_noise": True, "height_scan_noise_m": 0.03})
    assert out["height_scan_noise_m"] == 0.03
    with pytest.raises(ValueError):
        validate_domain_cfg({"height_scan_noise_m": 0.03})
    with pytest.raises(ValueError):
        validate_domain_cfg({"obs_noise": True, "height_scan_noise_m": 0.2})


def test_ranges_and_ramp_validation():
    out = validate_domain_cfg({"friction": True, "friction_range": [0.5, 1.0],
                               "mass": True, "mass_range_kg": [-1.0, 2.0],
                               "ramp_iterations": 4000, "ramp_start": 0.375})
    assert out["friction_range"] == (0.5, 1.0) and out["mass_range_kg"] == (-1.0, 2.0)
    assert out["ramp_iterations"] == 4000 and out["ramp_start"] == 0.375
    for bad in ({"friction": True, "friction_range": [1.0, 0.5]},
                {"mass": True, "mass_range_kg": [-9.0, 1.0]},
                {"push": True, "ramp_iterations": -1},
                {"push": True, "ramp_start": 1.5}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_ramp_scale():
    from simulation.isaac_lab.g1_stairs.mdp.events import ramp_scale
    dr = validate_domain_cfg({"push": True, "ramp_iterations": 100})
    assert ramp_scale(dr, 0) == 0.0
    assert ramp_scale(dr, 24 * 50) == pytest.approx(0.5)
    assert ramp_scale(dr, 24 * 500) == 1.0
    dr["ramp_start"] = 0.4
    assert ramp_scale(dr, 0) == pytest.approx(0.4)
    assert ramp_scale(dr, 24 * 50) == pytest.approx(0.7)
    dr["ramp_iterations"] = 0
    assert ramp_scale(dr, 0) == 1.0


def test_fixed_scale_overrides_ramp():
    from simulation.isaac_lab.g1_stairs.mdp.events import ramp_scale
    dr = validate_domain_cfg({"obs_noise": True, "ramp_iterations": 100, "fixed_scale": 0.25})
    assert ramp_scale(dr, 0) == 0.25 and ramp_scale(dr, 24 * 10**6) == 0.25
    dr["ramp_iterations"] = 0                                # as replays set it
    assert ramp_scale(dr, 0) == 0.25
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            validate_domain_cfg({"obs_noise": True, "fixed_scale": bad})


def _ramp_env(dr, step):
    push = SimpleNamespace(params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
    noisy = SimpleNamespace(noise=SimpleNamespace(n_min=-0.2, n_max=0.2))
    plain = SimpleNamespace(noise=None)
    events = SimpleNamespace(get_term_cfg=lambda name: {"push_robot": push}[name])
    obs = SimpleNamespace(_group_obs_term_cfgs={"policy": [noisy, plain]})
    env = SimpleNamespace(num_envs=1000, device="cpu", common_step_counter=step,
                          cfg=SimpleNamespace(domain_randomization=dr),
                          event_manager=events, observation_manager=obs)
    return env, push, noisy


def test_ramp_scales_push_noise_and_offset_from_full_ranges():
    dr = validate_domain_cfg({"push": True, "obs_noise": True, "stair_offset_m": [-0.015, 0.015],
                              "ramp_iterations": 100})
    env, push, noisy = _ramp_env(dr, 24 * 25)                 # a quarter of the ramp
    reset_stair_belief(env, None)
    assert env._g1_dr_scale == pytest.approx(0.25)
    assert push.params["velocity_range"]["x"] == pytest.approx((-0.125, 0.125))
    assert (noisy.noise.n_min, noisy.noise.n_max) == pytest.approx((-0.05, 0.05))
    assert float(stair_belief_offset(env).abs().max()) <= 0.015 * 0.25 + 1e-9
    env.common_step_counter = 24 * 1000                       # past the ramp: full, not compounded
    reset_stair_belief(env, None)
    assert push.params["velocity_range"]["y"] == pytest.approx((-0.5, 0.5))
    assert (noisy.noise.n_min, noisy.noise.n_max) == pytest.approx((-0.2, 0.2))
    assert float(stair_belief_offset(env).abs().max()) > 0.0075   # 1000 draws reach the outer half


def test_fixed_scale_applies_to_push_noise_and_offset_in_a_replay():
    dr = validate_domain_cfg({"push": True, "obs_noise": True, "stair_offset_m": [-0.015, 0.015],
                              "fixed_scale": 0.5})
    dr["ramp_iterations"] = 0                                 # replay.config does this
    env, push, noisy = _ramp_env(dr, 0)
    reset_stair_belief(env, None)
    assert env._g1_dr_scale == 0.5
    assert push.params["velocity_range"]["x"] == pytest.approx((-0.25, 0.25))
    assert (noisy.noise.n_min, noisy.noise.n_max) == pytest.approx((-0.1, 0.1))
    assert float(stair_belief_offset(env).abs().max()) <= 0.0075 + 1e-9


def test_ramp_max_holds_and_caps_replays():
    from simulation.isaac_lab.g1_stairs.mdp.events import ramp_scale, STEPS_PER_ITERATION
    dr = validate_domain_cfg({"push": True, "obs_noise": True, "ramp_iterations": 2000, "ramp_max": 0.5})
    assert ramp_scale(dr, 0) == 0.0
    assert ramp_scale(dr, STEPS_PER_ITERATION * 1000) == pytest.approx(0.25)
    assert ramp_scale(dr, STEPS_PER_ITERATION * 2000) == pytest.approx(0.5)
    assert ramp_scale(dr, STEPS_PER_ITERATION * 9000) == pytest.approx(0.5)   # holds
    dr["ramp_iterations"] = 0                                               # the run's own replays
    assert ramp_scale(dr, 0) == 0.5
    dr["fixed_scale"] = 1.0                                                 # --dr-scale still wins
    assert ramp_scale(dr, 0) == 1.0
    old = validate_domain_cfg({"push": True, "ramp_iterations": 0})          # earlier runs unchanged
    assert old["ramp_max"] == 1.0 and ramp_scale(old, 0) == 1.0
    for bad in ({"ramp_max": 0.0}, {"ramp_max": 1.2}, {"ramp_start": 0.6, "ramp_max": 0.5}):
        with pytest.raises(ValueError):
            validate_domain_cfg({"push": True, **bad})


class _FakeView:
    def __init__(self, n, shapes):
        self.materials = torch.ones(n, shapes, 3)
        self.materials[:, :, 2] = 0.0
        self.writes = 0

    def get_material_properties(self):
        return self.materials.clone()

    def set_material_properties(self, materials, ids):
        self.materials[ids] = materials[ids]
        self.writes += 1


def _friction_env(dr, step, n=200):
    view = _FakeView(n, 5)
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=step,
                          cfg=SimpleNamespace(domain_randomization=dr),
                          scene={"robot": SimpleNamespace(root_physx_view=view)})
    return env, view


def test_friction_one_value_per_robot_on_every_shape():
    dr = validate_domain_cfg({"friction": True, "friction_range": [0.5, 1.0]})
    env, view = _friction_env(dr, 0)
    reset_stair_belief(env, None)
    mu = view.materials[:, :, 0]
    assert torch.equal(mu, mu[:, :1].expand_as(mu))                 # same on all shapes
    assert torch.equal(view.materials[:, :, 1], mu)                  # dynamic = static
    assert bool((view.materials[:, :, 2] == 0.0).all())              # restitution untouched
    assert 0.5 <= float(mu.min()) and float(mu.max()) <= 1.0 and float(mu.min()) < 0.6
    reset_stair_belief(env, torch.tensor([3]))                       # later resets keep the draw
    assert view.writes == 1


def test_friction_ramp_eases_from_one_to_the_draw():
    from simulation.isaac_lab.g1_stairs.mdp.events import friction_scale
    dr = validate_domain_cfg({"friction": True, "friction_range": [0.5, 1.0],
                              "friction_ramp_iterations": 100})
    assert friction_scale(dr, 0) == 0.0 and friction_scale(dr, 24 * 100) == 1.0
    assert friction_scale(dr, 24 * 27) == pytest.approx(0.25)        # 0.27 rounds down to 0.25
    env, view = _friction_env(dr, 0)
    reset_stair_belief(env, None)
    assert torch.allclose(view.materials[:, :, :2], torch.ones(200, 5, 2))   # starts at 1.0
    env.common_step_counter = 24 * 50
    reset_stair_belief(env, None)
    draw = env._g1_friction_draw
    assert torch.allclose(view.materials[:, 0, 0], 1.0 - 0.5 * (1.0 - draw))
    writes = view.writes
    env.common_step_counter = 24 * 50 + 1                             # same 5 % step: no write
    reset_stair_belief(env, None)
    assert view.writes == writes
    env.common_step_counter = 24 * 500
    reset_stair_belief(env, None)
    assert torch.allclose(view.materials[:, 0, 0], draw)             # full strength holds


def test_friction_ramp_needs_friction():
    for bad in ({"push": True, "friction_ramp_iterations": 10},
                {"friction": True, "friction_ramp_iterations": -1}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_robot_probes_validate_and_switch_randomisation_on():
    dr = validate_domain_cfg({"action_delay_steps": 2})
    assert dr["action_delay_steps"] == 2 and dr["motor_strength_scale"] == 1.0 and not dr["push"]
    assert validate_domain_cfg({"pd_gain_scale": 0.9})["pd_gain_scale"] == 0.9
    for bad in ({"action_delay_steps": 4}, {"motor_strength_scale": 0.4}, {"pd_gain_scale": 1.6}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_action_delay_ms_validates():
    assert validate_domain_cfg({"action_delay_ms": 10})["action_delay_ms"] == (10, 10)
    assert validate_domain_cfg({"action_delay_ms": [5, 15], "delay_ramp_iterations": 9})["action_delay_ms"] == (5, 15)
    for bad in ({"action_delay_ms": 7}, {"action_delay_ms": [15, 5]}, {"action_delay_ms": [5]}, {"action_delay_ms": 20}, {"action_delay_ms": 5, "action_delay_steps": 1}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_action_delay_ms_grows_in_size_and_ends_in_the_range():
    from simulation.isaac_lab.g1_stairs.mdp.events import STEPS_PER_ITERATION, _draw_delays
    dr = validate_domain_cfg({"action_delay_ms": [5, 15], "delay_ramp_iterations": 100})
    torch.manual_seed(0)
    env = SimpleNamespace(num_envs=30000, common_step_counter=0)
    def shares(progress):
        env.common_step_counter = int(progress * 100 * STEPS_PER_ITERATION)
        _draw_delays(env, dr, None)
        return [round((env._g1_action_delay_ms == v).float().mean().item(), 2) for v in (0, 5, 10, 15)]
    assert shares(0.0) == [1.0, 0.0, 0.0, 0.0]
    half = shares(0.5)                                      # 2.5, 5 and 7.5 ms on average, never 15
    assert half[3] == 0.0 and abs(env._g1_action_delay_ms.float().mean().item() - 5.0) < 0.1
    for done in (1.0, 5.0):
        assert shares(done) == pytest.approx([0.0, 1 / 3, 1 / 3, 1 / 3], abs=0.01)
    before = env._g1_action_delay_ms.clone()
    _draw_delays(env, dr, torch.tensor([3]))
    assert torch.equal(env._g1_action_delay_ms[:3], before[:3])                  # only the reset robot
    probe = SimpleNamespace(num_envs=4, common_step_counter=0)
    _draw_delays(probe, validate_domain_cfg({"action_delay_ms": 10}), None)
    assert probe._g1_action_delay_ms.tolist() == [10] * 4                        # a replay: every robot at once


def test_scale_actuators_scales_numbers_and_joint_maps():
    from simulation.isaac_lab.g1_stairs.mdp.events import scale_actuators
    knee = SimpleNamespace(effort_limit_sim=139.0, stiffness={".*_knee_.*": 150.0}, damping={".*_knee_.*": 4.0}, armature=0.01)
    arm = SimpleNamespace(effort_limit_sim=25.0, stiffness=40.0, damping=10.0, armature=None)
    scale_actuators({"knee": knee, "arm": arm}, 0.9, 1.1)
    assert knee.effort_limit_sim == pytest.approx(125.1) and arm.effort_limit_sim == pytest.approx(22.5)
    assert knee.stiffness[".*_knee_.*"] == pytest.approx(165.0) and arm.damping == pytest.approx(11.0)
    scale_actuators({"arm": arm}, 1.0, 1.0)
    assert arm.stiffness == pytest.approx(44.0)                       # nominal leaves it alone


def test_patch110_probe_keys_validate():
    out = validate_domain_cfg({"com_offset_x_m": -0.02, "armature_scale": 2.0, "obs_delay_steps": 1})
    assert (out["com_offset_x_m"], out["armature_scale"], out["obs_delay_steps"]) == (-0.02, 2.0, 1)
    for bad in ({"com_offset_x_m": 0.06}, {"armature_scale": 0.4}, {"obs_delay_steps": 4}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_armature_scaling_and_usd_armature_rejected():
    from simulation.isaac_lab.g1_stairs.mdp.events import scale_actuators
    leg = SimpleNamespace(effort_limit_sim=139.0, stiffness=150.0, damping=4.0, armature={".*_hip_.*": 0.01})
    scale_actuators({"leg": leg}, 1.0, 1.0, 2.0)
    assert leg.armature[".*_hip_.*"] == pytest.approx(0.02) and leg.stiffness == 150.0
    usd = SimpleNamespace(effort_limit_sim=25.0, stiffness=40.0, damping=10.0, armature=None)
    with pytest.raises(ValueError):
        scale_actuators({"arm": usd}, 1.0, 1.0, 2.0)


def test_sensor_delay_lags_one_step_per_env_step_and_refills_fresh_robots():
    import inspect
    from simulation.isaac_lab.g1_stairs.mdp.events import SensorDelay
    reading = {"v": None}
    def joint_pos_rel(env, asset_cfg=None):
        return reading["v"].clone()
    env = SimpleNamespace(common_step_counter=0, num_envs=2, episode_length_buf=torch.tensor([0, 0]))
    term = SensorDelay(joint_pos_rel, 1)
    assert list(inspect.signature(term).parameters) == ["env", "asset_cfg"]
    seen = []
    for step, v in enumerate((1.0, 2.0, 3.0)):
        env.common_step_counter = step
        env.episode_length_buf = torch.tensor([0, 0]) if step == 0 else torch.tensor([step, step])
        reading["v"] = torch.full((2, 1), v)
        seen.append(term(env)[0, 0].item())
    assert seen == [1.0, 1.0, 2.0]
    reading["v"] = torch.full((2, 1), 9.0)           # same step, second call: newest replaced, no advance
    assert term(env)[0, 0].item() == 2.0
    env.common_step_counter = 3
    env.episode_length_buf = torch.tensor([0, 3])     # robot 0 restarts
    reading["v"] = torch.full((2, 1), 4.0)
    out = term(env)
    assert out[0, 0].item() == 4.0 and out[1, 0].item() == 9.0


def test_delay_training_keys_validate():
    out = validate_domain_cfg({"action_delay_steps": 1, "obs_delay_steps": 1, "delay_random": True,
                               "delay_ramp_iterations": 1500})
    assert out["delay_random"] is True and out["delay_ramp_iterations"] == 1500
    for bad in ({"delay_random": True}, {"action_delay_steps": 1, "delay_ramp_iterations": 100},
                {"action_delay_steps": 1, "delay_random": True, "delay_ramp_iterations": -1}):
        with pytest.raises(ValueError):
            validate_domain_cfg(bad)


def test_delay_draws_ramp_in_and_probes_delay_every_robot():
    from simulation.isaac_lab.g1_stairs.mdp.events import (
        STEPS_PER_ITERATION,
        _draw_delays,
        delay_share,
    )
    dr = validate_domain_cfg({"action_delay_steps": 1, "obs_delay_steps": 1, "delay_random": True,
                              "delay_ramp_iterations": 100})
    assert delay_share(dr, 0) == 0.0 and delay_share(dr, 50 * STEPS_PER_ITERATION) == 0.5
    assert delay_share(dr, 10**9) == 1.0
    torch.manual_seed(0)
    env = SimpleNamespace(num_envs=4000, common_step_counter=0)
    _draw_delays(env, dr, None)
    assert env._g1_action_delay.sum() == 0 and env._g1_obs_delay.sum() == 0     # ramp start: none
    env.common_step_counter = 10**9
    _draw_delays(env, dr, None)
    a = env._g1_action_delay.float().mean().item()
    o = env._g1_obs_delay.float().mean().item()
    assert 0.45 < a < 0.55 and 0.45 < o < 0.55                                   # half delayed by 1
    assert not torch.equal(env._g1_action_delay, env._g1_obs_delay)              # drawn independently
    env._g1_action_delay.zero_()
    _draw_delays(env, dr, torch.tensor([3]))
    assert env._g1_action_delay[:3].sum() == 0                                   # only the reset robot
    probe = SimpleNamespace(num_envs=3, common_step_counter=0)
    _draw_delays(probe, validate_domain_cfg({"action_delay_steps": 2}), None)
    assert probe._g1_action_delay.tolist() == [2, 2, 2] and probe._g1_obs_delay.tolist() == [0, 0, 0]
