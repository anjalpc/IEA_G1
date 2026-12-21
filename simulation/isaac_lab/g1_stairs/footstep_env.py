"""ManagerBasedRLEnv for the footstep tasks: footstep progress updates after terminations."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv


class FootstepManagerBasedRLEnv(ManagerBasedRLEnv):
    """Update footstep contacts between termination and reward computation.

    Isaac Lab 2.3.0 ManagerBasedRLEnv.step calls termination_manager.compute()
    after physics and before reward_manager.compute(). Only this boundary is
    wrapped; the upstream physics and control loop is not overridden.
    """

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        original_compute = self.termination_manager.compute

        def compute_and_update(*args, **kw):
            result = original_compute(*args, **kw)
            from .footstep_live_progress import audit_after_step

            try:
                audit_after_step(self)
            except BaseException as exc:
                import traceback
                print("CONTACT_UPDATE_EXCEPTION:", repr(exc), flush=True)
                traceback.print_exc()
                raise
            return result

        self.termination_manager.compute = compute_and_update
