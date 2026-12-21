import ast
import unittest
from pathlib import Path


ARCHIVED_MODULE_BASENAMES = {
    "approach_teacher",
    "approach_teacher_ppo",
    "halfway_reset",
    "physical_step_config",
    "physical_step_runtime",
    "structured_step044_config",
    "structured_step044_runtime",
    "rewards",
    "unified_rewards",
}


class ArchiveBoundaryTest(unittest.TestCase):
    def test_active_config_directory_holds_only_the_footstep_method(self):
        root = Path(__file__).resolve().parents[4]
        config_dir = root / "experiments/g1_stairs/configs"
        names = sorted(path.name for path in config_dir.glob("*.yaml"))

        # Only the planned-footstep method and its shared base are active.
        # Configs of earlier approaches live in git history; the few that
        # tests still use are fixtures under tests/fixtures/configs.
        self.assertIn("nominal_stairs_base.yaml", names)
        self.assertIn("footstep_stair_clock_resume.yaml", names)
        self.assertEqual(
            [name for name in names
             if name != "nominal_stairs_base.yaml" and not name.startswith("footstep_")],
            [],
            msg=f"non-footstep config in the active directory: {names}",
        )

    def test_active_python_does_not_import_archived_runtime_modules(self):
        package = Path(__file__).resolve().parents[1]
        offenders = []

        for path in package.rglob("*.py"):
            if "tests" in path.parts:
                continue

            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    imported.append(module)
                    imported.extend(
                        f"{module}.{alias.name}" if module else alias.name
                        for alias in node.names
                    )

            for module in imported:
                basename = module.rsplit(".", 1)[-1]
                if basename in ARCHIVED_MODULE_BASENAMES:
                    offenders.append(
                        f"{path.relative_to(package)} imports {module}"
                    )
                if "controller_port" in module.split("."):
                    offenders.append(
                        f"{path.relative_to(package)} imports {module}"
                    )

        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
