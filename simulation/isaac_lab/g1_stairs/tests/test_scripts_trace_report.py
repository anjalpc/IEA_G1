"""Patch 93: trace_report judges strikes against the replay's own tread depth."""
import importlib.util
import pathlib

_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "trace_report.py"
_spec = importlib.util.spec_from_file_location("trace_report", _PATH)
trace_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace_report)


def _row(t, toe):
    """One frame: both feet loaded, left toe at ``toe``, 100 N horizontal force on it."""
    forces = [[0.0, 0.0, 0.0] for _ in range(14)]
    forces[6] = [100.0, 0.0, 300.0]
    forces[12] = [0.0, 0.0, 300.0]
    return {
        "episode_time_s": t,
        "footstep_landing_audit": {
            "supported_lr": [True, True],
            "sole_bounds_local": [[toe - 0.18, toe, 0, 0, 0.0], [0.4, 0.58, 0, 0, 0.0]],
            "raw_acquisition": True,
        },
        "root_quat_w": [1.0, 0.0, 0.0, 0.0],
        "root_lin_vel_w": [0.0, 0.0, 0.0],
        "root_pos_w": [0.0, 0.0, 0.8],
        "env_origin_w": [0.0, 0.0, 0.0],
        "command_base_velocity": [0.0, 0.0, 0.0],
        "contact_net_forces_w": forces,
        "joint_pos_rad": [0.0] * 29,
        "foot_quat_w": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        "footstep_rolling_clock": {"on_stair_plan": False},
    }


def test_strike_rule_follows_the_tread_depth():
    # Toe at 1.33 m: 8 cm past riser 2 of 25 cm treads (no strike), 3 cm before
    # riser 2 of 30 cm treads (riser at 1.30, inside the 6 cm window).
    rows = [_row(0.02 * k, 1.33) for k in range(3)]
    assert trace_report.episode(rows, True)["strikes"] == 0
    assert trace_report.episode(rows, True, 0.25)["strikes"] == 0
    assert trace_report.episode(rows, True, 0.30)["strikes"] == 3


def test_strike_rule_follows_the_number_of_steps():
    # Toe 3 cm before riser 5 (x 2.00 m): on the platform of three steps, a strike on ten.
    rows = [_row(0.02 * k, 1.97) for k in range(3)]
    assert trace_report.episode(rows, True)["strikes"] == 0
    assert trace_report.episode(rows, True, 0.25, 10)["strikes"] == 3


def _standing(n, x, riser=0.15, terminated=False, shin=0.0):
    """Left foot in the air for one frame, then loaded on step 1 with its heel at ``x``."""
    rows = []
    for k in range(n):
        row = _row(0.02 * k, 0.5)
        row["contact_net_forces_w"][6] = [0.0, 0.0, 300.0 if k else 0.0]
        row["contact_net_forces_w"][4] = [shin if k == n - 1 else 0.0, 0.0, 0.0]
        audit = row["footstep_landing_audit"]
        audit["supported_lr"] = [k > 0, True]
        audit["sole_bounds_local"][0] = [x(k), x(k) + 0.18, 0.10, 0.18, riser, riser]
        audit.update(assigned_foot=0, target_xyz_before=[1.125, 0.12, riser])
        row["terminated"] = terminated and k == n - 1
        rows.append(row)
    return rows


NAMES = ["b0", "b1", "b2", "b3", "left_knee_link", "b5", "left_ankle_roll_link"]


def test_placement_and_slip_on_a_step():
    found = trace_report.body_checks(_standing(30, lambda k: 1.02), NAMES, 0.15)
    assert abs(found["heel"][1] - 2.0) < 1e-6 and abs(found["side"][1] - 2.0) < 1e-6
    assert found["slip"] == 0.0 and not found["body"] and not found["toe"]
    rows = _standing(40, lambda k: 1.02 - 0.002 * k)          # the loaded foot creeps back
    rows[-1]["contact_net_forces_w"][6] = [0.0, 0.0, 0.0]     # and is lifted at the end
    assert trace_report.body_checks(rows, NAMES, 0.15)["slip"] > trace_report.SLIP_CM


def test_shin_contact_counts_but_not_in_the_crash():
    found = trace_report.body_checks(_standing(60, lambda k: 1.02, shin=40.0), NAMES, 0.15)
    assert found["body"] == 40.0 and found["parts"] == {"left_knee_link"}
    assert not trace_report.body_checks(_standing(60, lambda k: 1.02, terminated=True, shin=40.0), NAMES, 0.15)["body"]


def test_push_counts_only_on_the_steps():
    def rows(x):
        out = []
        for t in (4.98, 5.0, 5.02):
            row = _row(t, 0.5)
            row["root_pos_w"][0] = x
            out.append(row)
        return out
    assert trace_report.body_checks(rows(1.3), NAMES, 0.15, pushes=True)["pushed"]
    assert not trace_report.body_checks(rows(0.7), NAMES, 0.15, pushes=True)["pushed"]
    assert not trace_report.body_checks(rows(1.3), NAMES, 0.15)["pushed"]


def test_short_view_marks_what_failed(capsys):
    good = dict(climbed=True, clean=True, strict=True, spotless=True, ended="time_out", nose=0, misses=0, cycle=1.4, vx=0.3,
                contacts=dict(toe=0.0, body=0.0, slip=0.1, pushed=False, heel={1: 2.0}, side={1: 5.0}))
    bad = dict(good, spotless=False, contacts=dict(good["contacts"], body=90.0, heel={1: -0.5}))
    trace_report.print_summary(1, [(15, [good, good]), (20, [good, bad])],
                               {15: [("only feet touch", True)], 20: [("only feet touch", False)]}, False)
    lines = {text[:40].strip(): text[40:].split("  ") for text in capsys.readouterr().out.splitlines()}
    cells = {k: [c.strip() for c in v if c.strip()] for k, v in lines.items()}
    assert cells["shin or other body part"] == ["0", "! 1 (90 N)"]
    assert cells["spotless (climbed, no touch or slip)"] == ["2 of 2", "1 of 2"]
    assert cells["step 1"] == ["5.0 (5.0)", "5.0 (5.0)"] and "20 cm failed: only feet touch" in lines
