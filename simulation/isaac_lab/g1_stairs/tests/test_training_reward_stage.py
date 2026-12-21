"""Reward runtime: the active stage becomes exactly the manager-visible reward set."""

import ast
import unittest
from pathlib import Path

from simulation.isaac_lab.g1_stairs.training.reward_stage import (
    active_reward_weights,
    apply_resolved_rewards,
)
from simulation.isaac_lab.g1_stairs.scripts.prepare_experiment import resolve_config


class _Term:
    def __init__(self, weight=1.0, **params):
        self.func = object()
        self.weight = weight
        self.params = params


def _resolved(stage, parameters=None, strict=True):
    resolved = {
        "reward_experiment": {
            "active_stage": "stage",
            "strict_runtime_set": strict,
            "rewards": {"stage_plan": {"stage": stage}},
        }
    }
    if parameters is not None:
        resolved["reward_parameters"] = parameters
    return resolved


class RewardRuntimeTests(unittest.TestCase):

    def test_footstep_configs_only_activate_catalogue_terms(self):
        root = Path(__file__).resolve().parents[4]
        source = (
            root / "simulation/isaac_lab/g1_stairs/env_cfg.py"
        ).read_text(encoding="utf-8")
        catalog = set()
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef) and node.name == "FootstepRewardsCfg":
                for statement in node.body:
                    if isinstance(statement, ast.Assign):
                        catalog.update(
                            t.id for t in statement.targets if isinstance(t, ast.Name)
                        )
        self.assertTrue(catalog)
        for config in sorted((root / "simulation/isaac_lab/g1_stairs/configs").glob("footstep_*.yaml")):
            resolved, _ = resolve_config(config)
            experiment = resolved["reward_experiment"]
            stage = experiment["rewards"]["stage_plan"][experiment["active_stage"]]
            self.assertEqual(set(stage) - catalog, set(), msg=config.name)

    def test_strict_set_prunes_other_terms(self):
        class _Rewards:
            upright = _Term(-1.0)
            action_rate = _Term(-0.01)
            extra = _Term(7.0)

        class _EnvCfg:
            rewards = _Rewards()

        weights = apply_resolved_rewards(_EnvCfg(), _resolved({"upright": -2.0, "action_rate": -0.02}))
        self.assertEqual(weights, {"upright": -2.0, "action_rate": -0.02})
        self.assertEqual(_EnvCfg.rewards.upright.weight, -2.0)
        self.assertEqual(_EnvCfg.rewards.action_rate.weight, -0.02)
        self.assertIsNone(_EnvCfg.rewards.extra)

    def test_missing_term_is_rejected(self):
        class _EnvCfg:
            rewards = type("R", (), {"upright": _Term()})()

        with self.assertRaisesRegex(ValueError, "missing from FootstepRewardsCfg"):
            apply_resolved_rewards(_EnvCfg(), _resolved({"upright": -1.0, "nope": 1.0}))

    def test_parameter_overrides_are_active_term_scoped(self):
        class _EnvCfg:
            rewards = type("R", (), {"progress": _Term(1.0, distance_m=0.18), "extra": _Term(7.0, unused=1.0)})()

        weights = apply_resolved_rewards(_EnvCfg(), _resolved({"progress": 2.0}, {"progress": {"distance_m": 0.22}}))
        self.assertEqual(weights, {"progress": 2.0})
        self.assertAlmostEqual(_EnvCfg.rewards.progress.params["distance_m"], 0.22)
        self.assertIsNone(_EnvCfg.rewards.extra)

    def test_null_parameter_block_is_ignored(self):
        class _EnvCfg:
            rewards = type("R", (), {"upright": _Term(x=1.0), "progress": _Term(x=1.0)})()

        self.assertEqual(apply_resolved_rewards(_EnvCfg(), _resolved({"upright": -1.0}, {"progress": None})), {"upright": -1.0})
        self.assertIsNone(_EnvCfg.rewards.progress)

    def test_parameter_override_rejects_inactive_term_and_unknown_key(self):
        class _EnvCfg:
            rewards = type("R", (), {"upright": _Term(x=1.0), "progress": _Term(x=1.0)})()

        with self.assertRaisesRegex(ValueError, "only override active rewards"):
            apply_resolved_rewards(_EnvCfg(), _resolved({"upright": -1.0}, {"progress": {"x": 2.0}}))
        with self.assertRaisesRegex(ValueError, "undeclared keys"):
            apply_resolved_rewards(_EnvCfg(), _resolved({"upright": -1.0}, {"upright": {"y": 2.0}}))

    def test_stage_must_exist_be_strict_and_numeric(self):
        with self.assertRaisesRegex(ValueError, "strict_runtime_set"):
            active_reward_weights(_resolved({"upright": -1.0}, strict=False))
        resolved = _resolved({"upright": -1.0})
        resolved["reward_experiment"]["active_stage"] = "other"
        with self.assertRaisesRegex(ValueError, "not found"):
            active_reward_weights(resolved)
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            active_reward_weights(_resolved({"upright": "x"}))

    def test_live_configs_resolve_to_their_stage(self):
        root = Path(__file__).resolve().parents[4]
        for config in sorted((root / "simulation/isaac_lab/g1_stairs/configs").glob("footstep_*.yaml")):
            resolved, _ = resolve_config(config)
            experiment = resolved["reward_experiment"]
            stage = experiment["rewards"]["stage_plan"][experiment["active_stage"]]
            self.assertEqual(active_reward_weights(resolved), {k: float(v) for k, v in stage.items()}, msg=config.name)


if __name__ == "__main__":
    unittest.main()
