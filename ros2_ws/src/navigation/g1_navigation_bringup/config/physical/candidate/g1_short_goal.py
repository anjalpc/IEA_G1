"""Geometry checks for a reviewed, bounded navigation goal."""
import math


def heading_difference(angle, reference):
    delta = angle - reference
    return abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))


def rejection_reason(start, start_yaw, goal, goal_yaw, points, *,
                     max_goal_m=0.60, max_path_m=0.80, check_heading=True):
    if len(points) < 2 or not all(
        math.isfinite(value)
        for value in (*start, start_yaw, *goal, goal_yaw,
                      *(value for point in points for value in point))
    ):
        return "Path or pose is invalid"
    if math.dist(start, goal) > max_goal_m:
        return f"Choose a goal no more than {max_goal_m:.2f} m from the robot"
    if math.dist(points[-1], goal) > 0.06:
        return "Planner did not reach the selected goal"
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    if not 0.35 <= length <= max_path_m:
        return f"Path length is outside the 0.35 to {max_path_m:.2f} m range"
    if not check_heading:
        return None
    first = next(
        (point for point in points[1:] if math.dist(points[0], point) > 0.12),
        points[-1],
    )
    initial_heading = math.atan2(first[1] - points[0][1], first[0] - points[0][0])
    if heading_difference(initial_heading, start_yaw) > 30:
        return "Initial path turn exceeds 30 degrees"
    if heading_difference(goal_yaw, start_yaw) > 15:
        return "Selected final heading differs by more than 15 degrees"
    return None
