"""Per-environment footstep state: targets, contact progress, gait coordinator, conditioning input."""
from __future__ import annotations

import math

import torch

from ..terrain.state import stair_cfg
from .clock import FootstepGaitClock
from .targets import NOMINAL_APPROACH_STEPS, planned_target_batch

# Each slot: [valid, left, right, local_x, local_y, relative_z, relative_yaw].
SLOT_WIDTH = 7
OBS_WIDTH = 2 * SLOT_WIDTH


def encode_next_two(*, targets: torch.Tensor, feet: torch.Tensor,
                    valid: torch.Tensor, root_xyz: torch.Tensor,
                    root_yaw: torch.Tensor, position_scale: float) -> torch.Tensor:
    """Return [N,14] current-frame targets; invalid slots are entirely zero.

    Input target coordinates are course-local [x,y,z,yaw], and root_xyz must be
    expressed in the same course-local frame. Foot convention: 0=L, 1=R.
    """
    if not math.isfinite(position_scale) or position_scale <= 0:
        raise ValueError("position_scale must be finite and positive")
    if root_xyz.ndim != 2 or root_xyz.shape[1] != 3:
        raise ValueError("root_xyz must have shape [N,3]")
    n = root_xyz.shape[0]
    if (targets.shape != (n, 2, 4) or feet.shape != (n, 2)
            or valid.shape != (n, 2) or root_yaw.shape != (n,)):
        raise ValueError("invalid footstep observation shapes")
    if (targets.device != root_xyz.device or feet.device != root_xyz.device
            or valid.device != root_xyz.device or root_yaw.device != root_xyz.device):
        raise ValueError("all observation tensors must be on the same device")
    if torch.any(valid & ((feet != 0) & (feet != 1))):
        raise ValueError("valid target foot must be 0 or 1")
    if not (torch.isfinite(targets[valid]).all() and
            torch.isfinite(root_xyz).all() and torch.isfinite(root_yaw).all()):
        raise ValueError("active targets and robot pose must be finite")

    delta = targets[..., :3] - root_xyz[:, None, :]
    c, s = torch.cos(root_yaw[:, None]), torch.sin(root_yaw[:, None])
    local_x = (c * delta[..., 0] + s * delta[..., 1]) / position_scale
    local_y = (-s * delta[..., 0] + c * delta[..., 1]) / position_scale
    local_z = delta[..., 2] / position_scale
    yaw_delta = targets[..., 3] - root_yaw[:, None]
    local_yaw = torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta)) / torch.pi
    out = torch.stack((valid.to(local_x.dtype), (feet == 0).to(local_x.dtype),
                       (feet == 1).to(local_x.dtype), local_x, local_y,
                       local_z, local_yaw), dim=-1)
    return torch.where(valid[..., None], out, torch.zeros_like(out)).reshape(n, OBS_WIDTH)


class FootstepRuntime:
    """Per-env alternating planned-footstep progress; no Isaac imports."""

    def __init__(self, *, num_envs: int, device: torch.device | str,
                 step_count: int, first_foot: torch.Tensor,
                 approach_steps: int = 0):
        if num_envs < 1 or step_count < 1 or first_foot.shape != (num_envs,):
            raise ValueError("invalid environment count, step count or first-foot shape")
        if approach_steps < 0:
            raise ValueError("approach_steps must be non-negative")
        if first_foot.device != torch.device(device) or torch.any((first_foot != 0) & (first_foot != 1)):
            raise ValueError("first_foot must be 0=L / 1=R on runtime device")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.step_count = step_count
        # Stair plans only; flat plans never use approach targets.
        self.approach_steps = int(approach_steps)
        self.first_foot = first_foot.to(torch.long).clone()
        self.target_index = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.was_supported = torch.zeros((num_envs, 2), dtype=torch.bool, device=self.device)
        self.completed = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.attempted = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None, *, first_foot: torch.Tensor | None = None):
        ids = slice(None) if env_ids is None else env_ids
        if first_foot is not None:
            if first_foot.shape != self.first_foot[ids].shape or first_foot.device != self.device:
                raise ValueError("first_foot reset shape/device mismatch")
            if torch.any((first_foot != 0) & (first_foot != 1)):
                raise ValueError("first_foot must be 0 or 1")
            self.first_foot[ids] = first_foot
        self.target_index[ids] = 0
        self.was_supported[ids] = False
        self.completed[ids] = 0
        self.attempted[ids] = 0

    def approach_for(self, flat_ground: bool) -> int:
        return 0 if flat_ground else self.approach_steps

    def plan_length(self, flat_ground: bool) -> int:
        """Total targets: approach (stairs only) + treads + two platform."""
        return self.approach_for(flat_ground) + self.step_count + 2

    def targets(self, *, first_riser_x: torch.Tensor, tread_depth: torch.Tensor,
                riser_height: torch.Tensor, centre_y: torch.Tensor,
                foot_separation: torch.Tensor, flat_ground: bool = False):
        return planned_target_batch(
            first_riser_x=first_riser_x, tread_depth=tread_depth,
            riser_height=riser_height, step_count=self.step_count,
            first_foot=self.first_foot, target_index=self.target_index,
            centre_y=centre_y, foot_separation=foot_separation,
            flat_ground=flat_ground,
            approach_steps=self.approach_for(flat_ground),
        )

    def observation(self, *, targets: torch.Tensor, feet: torch.Tensor,
                    valid: torch.Tensor, root_xyz: torch.Tensor,
                    root_yaw: torch.Tensor, position_scale: float):
        return encode_next_two(targets=targets, feet=feet, valid=valid,
                               root_xyz=root_xyz, root_yaw=root_yaw,
                               position_scale=position_scale)

    def update(self, *, targets: torch.Tensor, feet: torch.Tensor,
               valid: torch.Tensor, sole_xyz: torch.Tensor,
               supported: torch.Tensor, xy_tolerance: float | torch.Tensor,
               z_tolerance: float) -> torch.Tensor:
        """Advance only at newly supported target-foot landing within XYZ tolerance.

        ``xy_tolerance`` is one radius or one per environment [N].

        Caller is responsible for contact semantics, course frame, collision
        validity and optionally sustained-support gating. Returns [N] advances.
        """
        n = self.num_envs
        if (targets.shape != (n, 2, 4) or feet.shape != (n, 2)
                or valid.shape != (n, 2) or sole_xyz.shape != (n, 2, 3)
                or supported.shape != (n, 2) or supported.dtype != torch.bool):
            raise ValueError("invalid update tensor shapes or support dtype")
        xy_tolerance = torch.as_tensor(xy_tolerance, device=self.device)
        if (xy_tolerance.shape not in ((), (n,)) or not bool((xy_tolerance > 0).all())
                or not 0 < z_tolerance):
            raise ValueError("tolerances must be positive (scalar or one per environment)")
        if any(x.device != self.device for x in (targets, feet, valid, sole_xyz, supported)):
            raise ValueError("update tensors must be on runtime device")
        rising = supported & ~self.was_supported
        target_foot = feet[:, 0].long()
        row = torch.arange(n, device=self.device)
        observed = sole_xyz[row, target_foot]
        delta = observed - targets[:, 0, :3]
        close_xy = torch.linalg.vector_norm(delta[:, :2], dim=-1) <= xy_tolerance
        close_z = delta[:, 2].abs() <= z_tolerance
        candidate = rising[row, target_foot] & valid[:, 0]
        success = candidate & close_xy & close_z
        self.attempted += candidate.long()
        self.completed += success.long()
        self.target_index += success.long()
        self.was_supported.copy_(supported)
        return success


def ensure_runtime(env):
    runtime = getattr(env, "_g1_footstep_runtime", None)
    count = int(stair_cfg(env).step_count)
    if runtime is None:
        runtime = FootstepRuntime(
            num_envs=env.num_envs, device=env.device,
            step_count=count,
            first_foot=torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            approach_steps=NOMINAL_APPROACH_STEPS,
        )
        env._g1_footstep_runtime = runtime
    if runtime.num_envs != env.num_envs or runtime.step_count != count:
        raise RuntimeError("footstep runtime does not match environment geometry")
    return runtime


class FootstepCoordinator:
    def __init__(self, *, runtime: FootstepRuntime, clock: FootstepGaitClock):
        if runtime.num_envs != clock.num_envs or runtime.device != clock.device:
            raise ValueError("runtime/clock batch and device must agree")
        self.runtime = runtime
        self.clock = clock
        self.last_step = -1
        self._primed = torch.zeros(runtime.num_envs, device=runtime.device, dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | None = None,
              first_foot: torch.Tensor | None = None):
        self.runtime.reset(env_ids, first_foot=first_foot)
        self.clock.reset(env_ids)
        self._primed[slice(None) if env_ids is None else env_ids] = False

    def step(self, *, step_id: int, dt: float, targets: torch.Tensor,
             feet: torch.Tensor, valid: torch.Tensor, sole_xyz: torch.Tensor,
             supported: torch.Tensor, qualified_tread: torch.Tensor,
             xy_tolerance: float | torch.Tensor, z_tolerance: float) -> torch.Tensor:
        """Return successful target transitions [N]; idempotent for same step.

        qualified_tread must be computed independently from collider/sole bounds
        and collision-free tread support. Raw foot force is NOT sufficient.
        """
        if not isinstance(step_id, int) or step_id < 0 or step_id < self.last_step:
            raise ValueError("policy step id must be monotonically increasing")
        n = self.runtime.num_envs
        if supported.shape != (n, 2) or supported.dtype != torch.bool:
            raise ValueError("supported must be [N,2] bool")
        if qualified_tread.shape != (n, 2) or qualified_tread.dtype != torch.bool:
            raise ValueError("qualified_tread must be [N,2] bool")
        if supported.device != self.runtime.device or qualified_tread.device != self.runtime.device:
            raise ValueError("contact device mismatch")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if step_id == self.last_step:
            return torch.zeros(n, device=self.runtime.device, dtype=torch.bool)

        # Prime initial support per environment after reset: no artificial
        # unsupported->supported transition can become an acquisition.
        unprimed = ~self._primed
        previous = self.runtime.was_supported.clone()
        self.runtime.was_supported[unprimed] = supported[unprimed]
        self._primed[:] = True
        foot_id = feet[:, 0].long()
        qualified_current = qualified_tread.gather(1, foot_id[:, None]).squeeze(1)
        qualified_valid = valid.clone()
        qualified_valid[:, 0] &= qualified_current
        acquired = self.runtime.update(
            targets=targets, feet=feet, valid=qualified_valid,
            sole_xyz=sole_xyz, supported=supported,
            xy_tolerance=xy_tolerance, z_tolerance=z_tolerance,
        )
        # Track RAW support edges. A contact which becomes geometrically
        # qualified later without unloading is NOT a new touchdown.
        self.clock.update(dt=dt, acquired=acquired)
        self.last_step = step_id
        return acquired
