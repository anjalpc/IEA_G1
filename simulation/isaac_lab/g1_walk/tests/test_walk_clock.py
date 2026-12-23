import torch

from simulation.isaac_lab.g1_walk import clock

DT = 0.02


def run(commands, start_right):
    """Phase and moving flag over a sequence of single-robot commands."""
    phase, moving = torch.zeros(1), torch.zeros(1, dtype=torch.bool)
    out = []
    for command in commands:
        now = clock.is_moving(torch.tensor([command]))
        phase = clock.advance_phase(phase, now, moving, torch.tensor([start_right]), DT)
        moving = now
        out.append((float(phase), clock.scheduled_stance(phase, moving)[0].tolist(),
                    clock.clock_signal(phase, moving)[0]))
    return out


def test_standing_shows_no_clock_and_wants_both_feet_down():
    for _, stance, signal in run([(0.0, 0.0, 0.0), (0.02, 0.0, 0.03)], False):
        assert stance == [True, True]
        assert signal.abs().sum() == 0.0


def test_a_move_starts_with_the_drawn_foot_within_a_tenth_of_a_second():
    for start_right, first in ((False, [False, True]), (True, [True, False])):
        steps = run([(0.0, 0.0, 0.3)] * 10, start_right)
        lifted = next(k for k, (_, stance, _) in enumerate(steps) if stance != [True, True])
        assert steps[0][1] == [True, True] and lifted * DT <= 0.1
        assert steps[lifted][1] == first


def test_mirrored_starts_have_negated_signals():
    left, right = run([(0.5, 0.0, 0.0)] * 40, False), run([(0.5, 0.0, 0.0)] * 40, True)
    for a, b in zip(left, right):
        assert torch.allclose(a[2], -b[2], atol=1e-5)
        assert a[1] == b[1][::-1]


def test_commands_stay_in_range_and_every_mode_occurs():
    torch.manual_seed(0)
    c = clock.sample_commands(20000, (0.15, 0.25, 0.08, 0.22, 0.14, 0.16), (-0.4, 1.1), 0.3, 0.8)
    assert c[:, 0].min() >= -0.4 and c[:, 0].max() <= 1.1
    assert c[:, 1].abs().max() <= 0.3 and c[:, 2].abs().max() <= 0.8
    still = (c == 0).all(dim=1).float().mean()
    turn = ((c[:, :2] == 0).all(dim=1) & (c[:, 2] != 0)).float().mean()
    assert 0.15 < still < 0.24 and 0.18 < turn < 0.24
    assert ((c != 0).all(dim=1)).float().mean() > 0.14
    assert 0.15 < (c[:, 0] < 0).float().mean() < 0.21


def test_cycle_mean_ignores_sway_but_keeps_drift():
    mean = clock.CycleMean(1, 1, DT)
    t = torch.arange(100) * DT
    for value in 0.05 + 0.2 * torch.sin(2 * torch.pi * t / clock.PERIOD_S):
        mean.push(value.view(1, 1))
    assert abs(float(mean.mean()) - 0.05) < 1e-4
    mean.reset(torch.tensor([0]))
    mean.push(torch.tensor([[0.3]]))
    assert abs(float(mean.mean()) - 0.3) < 1e-6


def test_ramp_is_held_at_its_end():
    assert clock.ramp(0.2, 0.8, 0.0) == 0.2
    assert abs(clock.ramp(0.2, 0.8, 5.0) - 0.8) < 1e-9


def test_swing_height_follows_the_swinging_foot_softly():
    phase, moving = torch.linspace(0.0, 0.99, 100), torch.ones(100, dtype=torch.bool)
    height, stance = clock.swing_height(phase, moving), clock.scheduled_stance(phase, moving)
    assert height[stance].abs().max() < 1e-6 and height.max() > 0.99
    assert (height[1:] - height[:-1]).abs().max() < 0.1        # no jump at lift-off or landing
    assert clock.swing_height(phase, ~moving).abs().max() == 0.0


def test_step_height_grows_with_the_step_and_not_beyond_three_centimetres():
    height = clock.step_height(torch.tensor([[0.1, 0, 0], [0, -0.3, 0], [0, 0, 0.6], [0.5, 0, 0], [1.0, 0.3, -0.8]]))
    assert torch.allclose(height, torch.tensor([0.018, 0.024, 0.01716, 0.03, 0.03]), atol=1e-5)


def test_left_and_right_get_the_same_steps_in_every_cycle():
    steps = round(clock.PERIOD_S / DT)
    assert steps % 2 == 0 and abs(steps * DT - clock.PERIOD_S) < 1e-9
    for start_right in (False, True):
        out = run([(0.6, 0.0, 0.0)] * (6 * steps), start_right)
        air = torch.tensor([[not foot for foot in stance] for _, stance, _ in out[steps:]])
        for cycle in air.split(steps):
            assert cycle[:, 0].sum() == cycle[:, 1].sum() == 11
            assert torch.equal(cycle[:, 0], cycle[:, 1].roll(steps // 2))
