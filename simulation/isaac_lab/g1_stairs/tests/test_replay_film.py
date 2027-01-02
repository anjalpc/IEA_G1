import unittest

from simulation.isaac_lab.g1_stairs.replay import film
from simulation.isaac_lab.g1_stairs.terrain.geometry import StaircaseSpec

STAIRS = film.Stairs(riser_m=0.17, tread_m=0.25, steps=8, width_m=2.0, platform_m=3.0)


class FilmLookTests(unittest.TestCase):
    def test_shapes_lie_exactly_on_the_real_staircase(self):
        spec = StaircaseSpec(riser_height=0.17, tread_depth=0.25, step_count=8, width=2.0)
        shift = spec.approach_length - spec.start_clearance          # tile to course frame
        real = spec.collision_boxes()[1:]                            # without the floor
        shown = {n: (c, s) for n, _, c, s in film.stair_shapes(STAIRS) if n.startswith("step")}
        self.assertEqual(len(shown), 8)
        for i in range(8):
            (cx, _, cz), (sx, sy, sz) = shown[f"step_{i + 1}"]
            self.assertAlmostEqual(cx - sx / 2, real[i].center[0] - real[i].size[0] / 2 - shift)
            self.assertAlmostEqual(cz + sz / 2, real[i].center[2] + real[i].size[2] / 2)
            self.assertAlmostEqual(sy, real[i].size[1])
        platform, (cx, _, _), (sx, _, _) = real[-1], *shown["step_8"]
        self.assertAlmostEqual(cx + sx / 2, platform.center[0] + platform.size[0] / 2 - shift)

    def test_flat_replay_shows_only_the_floor(self):
        self.assertEqual(film.stair_shapes(film.Stairs(0.0, 0.25, 3, 2.0, 3.0)), [])

    def test_camera_follows_and_never_crosses_the_stairs(self):
        camera = film.FilmCamera(STAIRS, -0.7, 0.8)
        for k in range(850):
            x = -0.7 + 0.006 * k
            eye, look = camera.update(x, 0.8 + max(0.0, min(x - 1.0, 2.0)) * 0.68)
            self.assertLess(eye[1], -0.5 * STAIRS.width_m - 1.0)
            self.assertLess(abs(look[0] - x), 0.7)

    def test_scene_hides_the_ground_and_adds_no_physics(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("pxr not installed")
        stage = Usd.Stage.CreateInMemory()
        ground = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/mesh")
        film.dress_stage(stage, STAIRS, (3.0, 1.0, 0.0))
        self.assertEqual(UsdGeom.Imageable(ground).ComputeVisibility(), "invisible")
        new = [p for p in stage.Traverse() if str(p.GetPath()).startswith("/World/Film")]
        self.assertFalse([p for p in new if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)])
        box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(stage.GetPrimAtPath("/World/Film/step_1"))
        low = box.ComputeAlignedRange().GetMin()
        self.assertAlmostEqual(low[0], 4.0, places=5)                # start at 3 m, riser 1 m ahead
        self.assertAlmostEqual(low[1], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
