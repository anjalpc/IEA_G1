"""Bounded recovery tree for the external navigation goal."""

import time


class ObstacleRecoveryTree:
    """Run a guarded review sequence, waiting only for recoverable blockers."""

    def __init__(self, wait_seconds):
        self.wait_seconds = wait_seconds

    async def review(self, supervisor, goal):
        deadline = time.monotonic() + self.wait_seconds
        last_blocker = None

        async def replan():
            return await supervisor.review_goal(
                goal.request, start_from_current_pose=True, recovery_goal=goal,
                recovery_deadline=deadline,
            )

        async def check_clearance():
            return await supervisor.review_recovery_departure(
                goal, check_goal_footprint=True, recovery_deadline=deadline,
            )

        # Sequence: fresh stopped inputs, same-goal Smac plan, fresh clearance.
        # Failed route checks fall back to another stopped review until deadline.
        while time.monotonic() < deadline:
            supervisor.reviewed_route = None
            reason = await supervisor.wait_for_lidar_recovery(goal, deadline=deadline)
            if goal.is_cancel_requested:
                return "Operator canceled during obstacle recovery"
            if time.monotonic() >= deadline:
                break
            if reason is not None:
                return reason
            reason = await replan()
            if reason is None:
                reason = await check_clearance()
            if goal.is_cancel_requested:
                return "Operator canceled during obstacle recovery"
            if time.monotonic() >= deadline:
                break
            if reason is None:
                return supervisor.blocked_reason()
            if not reason.startswith((
                "No valid map path", "Recovery route obstructed",
                "Recovery goal footprint obstructed", "No fresh local grid",
            )):
                return reason
            if reason != last_blocker:
                supervisor.get_logger().info(f"Obstacle recovery waiting while stopped: {reason}")
                last_blocker = reason
        return "Obstacle recovery wait expired"
