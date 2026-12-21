import unittest
from pathlib import Path


class ArchiveBoundaryTest(unittest.TestCase):
    def test_active_config_directory_holds_only_the_footstep_method(self):
        root = Path(__file__).resolve().parents[4]
        config_dir = root / "simulation/isaac_lab/g1_stairs/configs"
        names = sorted(path.name for path in config_dir.glob("*.yaml"))

        # Only the planned-footstep method and its shared base are active.
        # Configs of earlier approaches live in git history.
        self.assertIn("nominal_stairs_base.yaml", names)
        self.assertIn("footstep_stair_clock_resume.yaml", names)
        self.assertEqual(
            [name for name in names
             if name != "nominal_stairs_base.yaml" and not name.startswith("footstep_")],
            [],
            msg=f"non-footstep config in the active directory: {names}",
        )

if __name__ == "__main__":
    unittest.main()
