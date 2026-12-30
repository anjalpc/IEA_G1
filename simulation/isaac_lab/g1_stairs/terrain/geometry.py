"""Simulator-independent geometry contract for the stair-ascent task."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """Axis-aligned box expressed by its centre and full extents."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]


@dataclass(frozen=True)
class StaircaseSpec:
    """A forward (+X) staircase followed by a continuous top platform."""

    riser_height: float = 0.20
    tread_depth: float = 0.25
    step_count: int = 3
    width: float = 1.2
    approach_length: float = 2.0
    platform_length: float = 3.0
    foundation_depth: float = 0.10
    start_clearance: float = 1.0

    def validate(self) -> None:
        values = (
            self.riser_height,
            self.tread_depth,
            self.width,
            self.approach_length,
            self.platform_length,
            self.foundation_depth,
            self.start_clearance,
        )
        if any(value <= 0.0 for value in values):
            raise ValueError("all staircase dimensions must be positive")
        if self.step_count < 1:
            raise ValueError("step_count must be at least one")
        if self.start_clearance >= self.approach_length:
            raise ValueError("start_clearance must be shorter than approach_length")

    @property
    def total_rise(self) -> float:
        return self.step_count * self.riser_height

    @property
    def stair_run(self) -> float:
        return self.step_count * self.tread_depth

    @property
    def course_length(self) -> float:
        return self.approach_length + self.stair_run + self.platform_length

    @property
    def fixed_start_xy_yaw(self) -> tuple[float, float, float]:
        """Base start pose: one metre before the first riser, facing +X."""
        self.validate()
        return (self.approach_length - self.start_clearance, 0.0, 0.0)

    def collision_boxes(self) -> tuple[Box, ...]:
        """Return non-overlapping boxes with exact vertical riser faces.

        The course begins at x=0.  The first riser is at ``approach_length``;
        the top platform starts immediately after the third tread.
        """
        self.validate()
        boxes = [
            Box(
                center=(self.approach_length / 2.0, 0.0, -self.foundation_depth / 2.0),
                size=(self.approach_length, self.width, self.foundation_depth),
            )
        ]
        for index in range(self.step_count):
            height = (index + 1) * self.riser_height
            x0 = self.approach_length + index * self.tread_depth
            boxes.append(
                Box(
                    center=(x0 + self.tread_depth / 2.0, 0.0, height / 2.0),
                    size=(self.tread_depth, self.width, height),
                )
            )
        platform_x0 = self.approach_length + self.stair_run
        boxes.append(
            Box(
                center=(platform_x0 + self.platform_length / 2.0, 0.0, self.total_rise / 2.0),
                size=(self.platform_length, self.width, self.total_rise),
            )
        )
        return tuple(boxes)


def nominal_staircase() -> StaircaseSpec:
    """Return the agreed 20 cm rise, 25 cm tread, three-step course."""
    return StaircaseSpec()


NOMINAL_STEP_COUNT = 3
MAX_STEP_COUNT = 12


def extra_stair_length(step_count: int, tread_depth: float) -> float:
    """How much longer the staircase is than the nominal three steps [m]."""
    return max(0, int(step_count) - NOMINAL_STEP_COUNT) * float(tread_depth)


def extend_course_for_steps(terrain_generator, stair_cfg, step_count, tread_depth_m) -> float:
    """A staircase longer than the course tile gets a longer tile (same
    approach and platform). Returns the extra episode time [s], about 1 s per
    step beyond the nominal three."""
    needed = stair_cfg.approach_length + step_count * tread_depth_m + stair_cfg.platform_length
    if step_count <= NOMINAL_STEP_COUNT or needed <= stair_cfg.size[0]:
        return 0.0
    terrain_generator.size = (needed, terrain_generator.size[1])
    for sub in terrain_generator.sub_terrains.values():
        sub.size = terrain_generator.size
    return 1.0 * (step_count - NOMINAL_STEP_COUNT)


def effective_platform_length(
    *,
    terrain_size_x: float,
    approach_length: float,
    step_count: int,
    tread_depth: float,
    minimum_platform_length: float,
) -> float:
    """Return platform length that makes the stair course fill its terrain tile."""

    if step_count < 1:
        raise ValueError("step_count must be at least 1")

    stair_run = step_count * tread_depth

    platform_length = (
        terrain_size_x
        - approach_length
        - stair_run
    )

    if platform_length <= 0.0:
        raise ValueError(
            "approach and stair run leave no room for a platform"
        )

    if platform_length + 1e-9 < minimum_platform_length:
        raise ValueError(
            "terrain tile is too short for the requested staircase "
            "and minimum platform length"
        )

    return platform_length
