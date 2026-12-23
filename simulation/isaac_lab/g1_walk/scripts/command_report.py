#!/usr/bin/env python3
"""Score a command test (signals.npz) against the walker's pass criteria.

usage: command_report.py <signals.npz>

Steady values use the command phase from 3 s after its start. Drift is the
furthest the pelvis got from its place at 3 s; for turns in place only.
A randomised test includes pushes that move the robot, so only falls count.
"""
from __future__ import annotations

import sys

import numpy as np

SETTLE_S = 3.0
FALL_SHARE = 1 / 30             # randomised: at most 1 fall in 30 robots
HEADING_STRAIGHT, HEADING_SIDE = 0.2, 0.5   # deg/s
CREEP_MPS = 0.02
TURN_DRIFT_M = 0.10
START_S, STOP_S = 0.4, 1.0
SYMMETRY = 0.05
# Shoulders, elbows and wrists in BODY_JOINTS order. Unitree's arms stay within
# about 10 deg; the 20261222 style run threw them out by up to 56 deg at starts and stops.
ARMS = [11, 12, 15, 16, *range(19, 29)]
ARM_SWING_DEG = 20.0
# Lowest point of the sole at the top of the swing (geometry: g1_stairs/contracts.py).
SOLE_M = np.array([(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)])
SOLE_RADIUS_M = 0.005
FOOT_SPACE_M = 0.015
ROCK_DEG = 4.5                  # torso (camera) to and fro sideways; averaged Unitree 3.0 to 3.5


def heading(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), axis=0)


def side_lean(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def sole_height(position, quat):
    """Height of the lowest point of each sole over the flat ground at 0."""
    w, x, y, z = np.moveaxis(quat[..., None, :], -1, 0)
    points = (2 * (x * z - w * y) * SOLE_M[:, 0] + 2 * (y * z + w * x) * SOLE_M[:, 1]
              + (1 - 2 * (x * x + y * y)) * SOLE_M[:, 2])
    return position[..., 2] + points.min(axis=-1) - SOLE_RADIUS_M


def measure(s):
    """Per-robot results of every robot; NaN after a fall."""
    dt = float(s["dt"])
    begin = round(float(s["stand_s"]) / dt)
    end = begin + round(float(s["command_s"]) / dt)
    steady = slice(begin + round(SETTLE_S / dt), end)
    yaw = heading(s["root_quat"])
    c, n = np.cos(yaw), np.sin(yaw)
    vx = c * s["root_vel"][..., 0] + n * s["root_vel"][..., 1]
    vy = -n * s["root_vel"][..., 0] + c * s["root_vel"][..., 1]
    span = (steady.stop - 1 - steady.start) * dt
    place = s["root_pos"][steady][..., :2]
    contact = s["foot_force"][..., 2] >= 30.0
    # off[t]: some foot is in the air at t and for the next two steps
    air = ~contact.all(axis=2)
    off = air.copy()
    off[:-2] = air[:-2] & air[1:-1] & air[2:]
    after = off[begin:end]
    start = np.where(after.any(axis=0), after.argmax(axis=0) * dt, np.nan)
    tail = off[end:]
    last = np.where(tail.any(axis=0), (len(tail) - tail[::-1].argmax(axis=0)) * dt, 0.0)
    arms = np.degrees(s["joint_pos"][:, :, ARMS])
    out = {
        "space": np.percentile(sole_height(s["foot_pos"][steady], s["foot_quat"][steady]), 98, axis=0).min(axis=-1),
        "arms": np.abs(arms[begin:] - arms[begin - 1]).max(axis=(0, 2)),
        "vx": vx[steady].mean(axis=0), "vy": vy[steady].mean(axis=0),
        "wz": (yaw[steady.stop - 1] - yaw[steady.start]) / span,
        "drift": np.linalg.norm(place - place[0], axis=-1).max(axis=0),
        "start": start, "stop": last,
        "sway": np.degrees(np.sqrt((s["torso_rate"][steady][..., :2] ** 2).sum(-1).mean(axis=0))),
        "rock": np.degrees(np.subtract(*np.percentile(side_lean(s["torso_quat"][steady]), (98, 2), axis=0))),
        "force": np.percentile(s["foot_force"][steady][..., 2].max(axis=-1), 99, axis=0),
        "slide": np.where(contact[steady], np.linalg.norm(s["foot_vel"][steady][..., :2], axis=-1), 0.0)
        .mean(axis=(0, 2)),
    }
    fell = s["fell"].any(axis=0)
    for value in out.values():
        value[fell] = np.nan
    return s["command"][begin], fell, out


def judge(command, fell, m, falls_only=False):
    """Failed checks of one command. ``m``: its robots' results."""
    vx, vy, wz = command
    fails = []
    worst = lambda value: np.nanmax(np.abs(value))  # noqa: E731
    if fell.mean() > (FALL_SHARE if len(fell) >= 30 else 0.0):
        fails.append("falls")
    if falls_only or fell.all():
        return fails
    if worst(m["arms"]) > ARM_SWING_DEG:
        fails.append("arms swing out")
    if not command.any():
        if np.isfinite(m["start"]).any() or worst(m["drift"]) > 0.03:
            fails.append("does not stand still")
        return fails
    if np.nanmin(m["space"]) < FOOT_SPACE_M:
        fails.append("feet too low")
    if np.nanmean(m["rock"]) > ROCK_DEG:
        fails.append("upper body rocks")
    mean = np.array([np.nanmean(m[k]) for k in ("vx", "vy", "wz")])
    relative = (0.10, 0.15, 0.15)
    for k, (name, want) in enumerate(zip(("forward", "sideways", "turn"), command)):
        if want and abs(mean[k] - want) > max(relative[k] * abs(want), 0.03 if k == 0 else 0.015):
            fails.append(f"{name} speed")
    if not wz:
        limit = HEADING_SIDE if vy else HEADING_STRAIGHT
        if np.degrees(worst(m["wz"])) > limit:
            fails.append("heading drift")
        if not vy and worst(m["vy"]) > CREEP_MPS:
            fails.append("sideways creep")
    elif not vx and not vy and worst(m["drift"]) > TURN_DRIFT_M:
        fails.append("moves off the spot")
    if np.isnan(m["start"][~fell]).any() or worst(m["start"]) > START_S:
        fails.append("late start")
    if worst(m["stop"]) > STOP_S:
        fails.append("late stop")
    return fails


def report(s) -> str:
    commands, fell, m = measure(s)
    lines = ["command (m/s, m/s, rad/s)   robots falls |  forward sideways  turn   | heading   drift  start  stop |"
             "  sway  rock  force slide  arms  foot | result",
             "                                          |   m/s     m/s    rad/s  | deg/s max m max  s max  s max |"
             " deg/s   deg    N   m/s   deg    cm |"]
    summary, passed = {}, 0
    order = list(dict.fromkeys(tuple(c) for c in commands.astype(float).round(3).tolist()))
    for command in order:
        pick = np.isclose(commands, command, atol=1e-3).all(axis=1)
        mine = {k: v[pick] for k, v in m.items()}
        fails = judge(commands[pick][0], fell[pick], mine, bool(s.get("randomised", False)))
        passed += not fails
        head = f"{command[0]:+5.2f} {command[1]:+5.2f} {command[2]:+5.2f}          {pick.sum():6d} {fell[pick].sum():5d}"
        if fell[pick].all():
            lines.append(f"{head} | all fell | FAIL falls")
            continue
        a, w = (lambda k: np.nanmean(mine[k])), (lambda k: np.nanmax(np.abs(mine[k])) if np.isfinite(mine[k]).any() else np.nan)
        summary[command] = a("wz"), a("vy")
        lines.append(f"{head} | {a('vx'):+7.3f} {a('vy'):+7.3f} {a('wz'):+7.3f} | {np.degrees(w('wz')):7.2f} {w('drift'):7.3f}"
                     f" {w('start'):6.2f} {w('stop'):5.2f} | {a('sway'):5.1f} {a('rock'):5.1f} {a('force'):6.0f} {a('slide'):5.3f} {w('arms'):5.0f} {100 * a('space'):5.1f} | "
                     + ("PASS" if not fails else "FAIL " + ", ".join(fails)))
    lines.append("")
    even = True
    for command, (wz, vy) in summary.items():
        mirrored = (command[0], -command[1] or 0.0, -command[2] or 0.0)
        for name, k, value in (("turn", 2, wz), ("sideways", 1, vy)):
            if command[k] > 0 and mirrored in summary:
                other = summary[mirrored][0 if k == 2 else 1]
                gap = abs(abs(value) - abs(other)) / max(abs(value), abs(other), 1e-9)
                even &= gap <= SYMMETRY
                lines.append(f"left/right {name} {command}: {value:+.3f} / {other:+.3f}, {100 * gap:.1f} % apart, "
                             + ("PASS" if gap <= SYMMETRY else "FAIL"))
    lines.append(f"\n{passed} of {len(order)} commands pass, left and right {'even' if even else 'NOT even'}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(dict(np.load(sys.argv[1]))))
