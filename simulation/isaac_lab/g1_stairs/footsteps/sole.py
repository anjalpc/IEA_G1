"""G1 foot geometry: contact-sensor body lookup and the sole collision-sphere envelope."""
from __future__ import annotations

import torch

from ..contracts import G1_SOLE_SPHERE_CENTRES_M, G1_SOLE_SPHERE_RADIUS_M

FOOT_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

FORBIDDEN_CONTACT_BODY_NAMES = (
    "pelvis",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_rubber_hand",
    "right_rubber_hand",
)


def resolve_available_body_indices(
    available_names,
    requested_names,
):
    """Return indices for requested bodies that exist in the active sensor.

    Contact sensors only expose bodies represented by their runtime collision
    inventory.  Fixed visual-only bodies can therefore be absent even when
    they exist in the articulation.  Optional diagnostic contact semantics
    must follow the sensor inventory instead of treating those bodies as
    mandatory.
    """

    index_by_name = {
        name: index
        for index, name in enumerate(available_names)
    }
    return {
        name: index_by_name[name]
        for name in requested_names
        if name in index_by_name
    }


def rotate(q, v):
    xyz = q[..., 1:].expand_as(v)
    cross = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1] * cross + torch.cross(xyz, cross, dim=-1)


def sole_state(position, quaternion, velocity, omega):
    """Collision-sphere envelope and surface velocity, not contact-patch area."""
    offsets = position.new_tensor(G1_SOLE_SPHERE_CENTRES_M)
    offsets = offsets.expand(*position.shape[:-1], -1, -1)
    rotated = rotate(quaternion.unsqueeze(-2), offsets)
    points = position.unsqueeze(-2) + rotated
    radius = G1_SOLE_SPHERE_RADIUS_M
    bottom = points.clone()
    bottom[..., 2] -= radius
    surface_offset = rotated.clone()
    surface_offset[..., 2] -= radius
    surface_velocity = velocity.unsqueeze(-2) + torch.cross(
        omega.unsqueeze(-2).expand_as(surface_offset), surface_offset, dim=-1
    )
    bounds = torch.stack((points[..., 0].amin(-1)-radius,
                          points[..., 0].amax(-1)+radius,
                          points[..., 1].amin(-1)-radius,
                          points[..., 1].amax(-1)+radius,
                          bottom[..., 2].amin(-1), bottom[..., 2].amax(-1)), -1)
    return bottom.mean(-2), bounds, surface_velocity
