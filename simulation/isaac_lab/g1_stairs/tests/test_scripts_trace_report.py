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
