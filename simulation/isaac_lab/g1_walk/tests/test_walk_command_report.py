import numpy as np

from simulation.isaac_lab.g1_walk.scripts.command_report import measure, report

DT, STAND, COMMAND, STOP = 0.02, 1.0, 12.0, 3.0


def walk(command, achieved, creep=(0.0, 0.0), stop_late=0.0, fall=False, arm_deg=0.0, foot_space=0.03, rock_deg=0.0):
    """Signals of one robot that moves at ``achieved`` during the command."""
    n, a, b = round((STAND + COMMAND + STOP) / DT), round(STAND / DT), round((STAND + COMMAND) / DT)
    t = np.arange(n) * DT
    active = (np.arange(n) >= a) & (np.arange(n) < b)
    yaw = np.cumsum(active * achieved[2]) * DT
    body = np.outer(active, np.add(achieved[:2], creep))
    vel = np.stack((np.cos(yaw) * body[:, 0] - np.sin(yaw) * body[:, 1],
                    np.sin(yaw) * body[:, 0] + np.cos(yaw) * body[:, 1], np.zeros(n)), -1)
    stepping = (np.arange(n) >= a + 5) & (np.arange(n) < b + round(stop_late / DT)) & bool(np.any(achieved))
    left = ~(stepping & ((t % 0.58) < 0.2))
    right = ~(stepping & ((t % 0.58) >= 0.29) & ((t % 0.58) < 0.49))
    force = np.zeros((n, 2, 3))
    force[..., 2] = 300.0 * np.stack((left, right), -1)
    joints = np.zeros((n, 29))
    joints[b + 50:b + 80, 22] = np.radians(arm_deg)     # right elbow, 1 s after the stop
    foot = np.zeros((n, 2, 3))
    lean = np.radians(rock_deg / 2) * np.sin(2 * np.pi * t / 0.6)
    foot[..., 2] = 0.035 + foot_space * (1 - np.stack((left, right), -1))
    return {"foot_pos": foot, "foot_quat": np.broadcast_to([1.0, 0, 0, 0], (n, 2, 4)), "joint_pos": joints, "command": np.outer(active, command), "root_pos": np.cumsum(vel, 0) * DT, "root_vel": vel,
            "root_quat": np.stack((np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)), -1),
            "torso_rate": np.zeros((n, 3)), "torso_quat": np.stack((np.cos(lean / 2), np.sin(lean / 2), 0 * lean, 0 * lean), -1), "foot_force": force, "foot_vel": np.zeros((n, 2, 3)),
            "fell": (np.arange(n) == a + 100) & fall}


def signals(robots):
    s = {k: np.stack([r[k] for r in robots], axis=1) for k in robots[0]}
    return {**s, "dt": DT, "stand_s": STAND, "command_s": COMMAND}


def test_good_walker_passes_everything():
    text = report(signals([walk(c, c) for c in [(0, 0, 0), (0.6, 0, 0), (0, 0, 0.6), (0, 0, -0.6)]]))
    assert "4 of 4 commands pass, left and right even" in text


def test_measured_values():
    _, fell, m = measure(signals([walk((0, 0, 0.6), (0, 0, 0.5), creep=(-0.1, 0.0))]))
    assert not fell.any()
    assert abs(m["wz"][0] - 0.5) < 1e-3 and abs(m["vx"][0] + 0.1) < 1e-3
    assert abs(m["drift"][0] - 0.4) < 0.02          # circle of radius v / w = 0.2 m
    assert abs(m["start"][0] - 0.1) < 0.35


def test_each_fault_is_named():
    cases = {
        "falls": walk((0.6, 0, 0), (0.6, 0, 0), fall=True),
        "turn speed": walk((0, 0, 0.3), (0, 0, 0.2)),
        "moves off the spot": walk((0, 0, 0.6), (0, 0, 0.6), creep=(-0.1, 0)),
        "sideways creep": walk((0.6, 0, 0), (0.6, 0.04, 0)),
        "heading drift": walk((0.6, 0, 0), (0.6, 0, 0.01)),
        "arms swing out": walk((0.6, 0, 0), (0.6, 0, 0), arm_deg=-34.0),
        "feet too low": walk((0.6, 0, 0), (0.6, 0, 0), foot_space=0.01),
        "upper body rocks": walk((0.6, 0, 0), (0.6, 0, 0), rock_deg=6.0),
        "late stop": walk((0.6, 0, 0), (0.6, 0, 0), stop_late=2.0),
        "late start": walk((0, 0, 0.3), (0, 0, 0)),
        "does not stand still": walk((0, 0, 0), (0, 0.01, 0)),
    }
    for fault, robot in cases.items():
        assert fault in report(signals([robot])), fault


def test_randomised_test_counts_only_falls():
    drifting = signals([walk((0.6, 0, 0), (0.6, 0.04, 0))])
    assert "1 of 1 commands pass" in report({**drifting, "randomised": True})
    assert "0 of 1 commands pass" in report(drifting)


def test_uneven_turns_are_reported():
    text = report(signals([walk((0, 0, 0.3), (0, 0, 0.30)), walk((0, 0, -0.3), (0, 0, -0.27))]))
    assert "NOT even" in text
