"""Look of a single-robot video (simctl video). Visual only.

One finished look: dark grey floor with a light grid, slate stairs with an orange strip
on every step edge, soft sky light and one warm key light, a camera that walks
beside the robot. The staircase the robot stands on stays in the scene unchanged
and is only made invisible; what the camera sees are shapes without collision.

The camera and the shapes are plain numbers in the course frame (x forward from
1 m before riser 1, y left, z up), so the MuJoCo film uses the same ones.
"""
from __future__ import annotations

from dataclasses import dataclass

RESOLUTION = (1920, 1080)
FLOOR_RGB = (0.115, 0.125, 0.145)
LINE_RGB = (0.26, 0.28, 0.32)
STAIR_RGB = (0.18, 0.205, 0.245)
EDGE_RGB = (0.95, 0.33, 0.03)
SKY_RGB = (0.72, 0.81, 0.95)
KEY_RGB = (1.00, 0.95, 0.87)
SKY_INTENSITY, KEY_INTENSITY = 700.0, 4500.0
KEY_ANGLE_DEG = 2.5                      # size of the light: soft shadow edges
KEY_ROTATE_XYZ_DEG = (38.0, -28.0, 0.0)  # light falls from the camera side, from behind the robot

FLOOR_M, GRID_M, GRID_CELL_M, LINE_M = 120.0, 24.0, 0.5, 0.010
EDGE_DEPTH_M, EDGE_HEIGHT_M, SKIN_M = 0.030, 0.020, 0.001

# Camera relative to the robot: start, end of the climb. It moves from behind
# the robot's shoulder to slightly in front of it while the robot climbs.
EYE_M = ((-1.75, -3.55, 0.75), (0.95, -3.45, 0.55))
LOOK_M = ((0.45, 0.0, -0.12), (0.10, 0.0, -0.12))
FOLLOW = 0.05                            # share of the way to the robot per 20 ms


@dataclass(frozen=True)
class Stairs:
    riser_m: float
    tread_m: float
    steps: int
    width_m: float
    platform_m: float
    first_riser_x: float = 1.0


def stair_shapes(s: Stairs):
    """[(name, rgb, centre, size)]: one box per step, the platform, the edge strips."""
    shapes = []
    for i in range(s.steps if s.riser_m > 0.0 else 0):       # flat replay: only the floor
        x, h = s.first_riser_x + i * s.tread_m, (i + 1) * s.riser_m
        last = i == s.steps - 1
        depth = s.tread_m + (s.platform_m if last else 0.0)
        shapes.append((f"step_{i + 1}", STAIR_RGB, (x + depth / 2, 0.0, h / 2), (depth, s.width_m, h)))
        # The strip lies around the edge, 1 mm proud of the step.
        shapes.append((f"edge_{i + 1}", EDGE_RGB,
                       (x + (EDGE_DEPTH_M - SKIN_M) / 2, 0.0, h + (SKIN_M - EDGE_HEIGHT_M) / 2),
                       (EDGE_DEPTH_M + SKIN_M, s.width_m + 2 * SKIN_M, EDGE_HEIGHT_M + SKIN_M)))
    return shapes


def grid_lines():
    """[(centre, size)] of the flat grid lines on the floor."""
    half = int(round(GRID_M / GRID_CELL_M / 2))
    at = [k * GRID_CELL_M for k in range(-half, half + 1)]
    return ([((v, 0.0), (LINE_M, GRID_M)) for v in at] + [((0.0, v), (GRID_M, LINE_M)) for v in at])


class FilmCamera:
    """(eye, look at) in the course frame from the pelvis position, once per policy step."""

    def __init__(self, stairs: Stairs, x: float, z: float):
        self.x0 = stairs.first_riser_x - 0.4
        self.x1 = stairs.first_riser_x + stairs.steps * stairs.tread_m + 0.3
        self.x, self.z = float(x), float(z)

    def update(self, x: float, z: float):
        self.x += FOLLOW * (float(x) - self.x)
        self.z += FOLLOW * (float(z) - self.z)
        return self.pose()

    def pose(self):
        u = min(max((self.x - self.x0) / (self.x1 - self.x0), 0.0), 1.0)
        u = u * u * (3.0 - 2.0 * u)
        base = (self.x, 0.0, self.z)
        mix = lambda ends: tuple(b + p + u * (q - p) for b, p, q in zip(base, *ends))
        return mix(EYE_M), mix(LOOK_M)


def configure(env_cfg) -> None:
    """Before the scene is built: picture size, render quality, plain sky instead of the photo sky."""
    import isaaclab.sim as sim_utils

    env_cfg.viewer.resolution = RESOLUTION
    env_cfg.sim.render.rendering_mode = "quality"
    env_cfg.sim.render.antialiasing_mode = "DLAA"
    env_cfg.scene.sky_light.spawn = sim_utils.DomeLightCfg(intensity=SKY_INTENSITY, color=SKY_RGB)


def dress_stage(stage, stairs: Stairs, origin, ground_path="/World/ground", root="/World/Film") -> None:
    """Hide the plain staircase and put the film shapes in its place (no physics on any of them)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    # The shapes one by one: on a parent without a type the switch has no effect.
    ground = stage.GetPrimAtPath(ground_path)
    shapes = [p for p in Usd.PrimRange(ground) if p.IsA(UsdGeom.Gprim)] if ground.IsValid() else []
    if not shapes:
        raise RuntimeError(f"no ground shape under {ground_path}")
    for prim in shapes:
        UsdGeom.Imageable(prim).MakeInvisible()
    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in origin)))

    def material(name, rgb, roughness):
        mat = UsdShade.Material.Define(stage, f"{root}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{root}/Looks/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def mesh(name, mat, rgb, points, faces):
        prim = UsdGeom.Mesh.Define(stage, f"{root}/{name}")
        prim.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        prim.CreateFaceVertexCountsAttr([len(f) for f in faces])
        prim.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        prim.CreateSubdivisionSchemeAttr("none")
        normals = []                     # one per face corner: flat faces, sharp edges
        for a, b, c, *_ in faces:
            pa, pb, pc = (Gf.Vec3f(*points[i]) for i in (a, b, c))
            normals += [Gf.Cross(pb - pa, pc - pa).GetNormalized()] * 4
        prim.CreateNormalsAttr(normals)
        prim.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        prim.CreateDoubleSidedAttr(True)
        prim.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        prim.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(prim.GetPointsAttr().Get()))
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)

    def rectangles(items, z):
        points, faces = [], []
        for (x, y), (a, b) in items:
            n = len(points)
            points += [(x - a / 2, y - b / 2, z), (x + a / 2, y - b / 2, z), (x + a / 2, y + b / 2, z), (x - a / 2, y + b / 2, z)]
            faces.append((n, n + 1, n + 2, n + 3))
        return points, faces

    looks = {FLOOR_RGB: material("floor", FLOOR_RGB, 0.55), LINE_RGB: material("line", LINE_RGB, 0.55),
             STAIR_RGB: material("stair", STAIR_RGB, 0.60), EDGE_RGB: material("edge", EDGE_RGB, 0.45)}
    mesh("floor", looks[FLOOR_RGB], FLOOR_RGB, *rectangles([((0.0, 0.0), (FLOOR_M, FLOOR_M))], 0.0))
    lines = grid_lines()                 # the two directions at different heights: no flicker where they cross
    for name, part, z in (("grid_y", lines[:len(lines) // 2], SKIN_M), ("grid_x", lines[len(lines) // 2:], 1.5 * SKIN_M)):
        mesh(name, looks[LINE_RGB], LINE_RGB, *rectangles(part, z))
    box = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for name, rgb, c, s in stair_shapes(stairs):
        corners = [(c[0] + i * s[0] / 2, c[1] + j * s[1] / 2, c[2] + k * s[2] / 2)
                   for k in (-1, 1) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mesh(name, looks[rgb], rgb, corners, box)

    key = UsdLux.DistantLight.Define(stage, f"{root}/key_light")
    key.CreateIntensityAttr(KEY_INTENSITY)
    key.CreateNormalizeAttr(True)        # brightness does not depend on the angle
    key.CreateAngleAttr(KEY_ANGLE_DEG)
    key.CreateColorAttr(Gf.Vec3f(*KEY_RGB))
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*KEY_ROTATE_XYZ_DEG))
