"""Apply an experiment's reward stage to the Isaac Lab reward config.

The config names one stage under ``reward_experiment.rewards.stage_plan``;
its terms and weights become exactly the manager-visible reward set, and
``reward_parameters`` overrides scalar params of active terms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_resolved_config(path: Path) -> dict[str, Any]:
    """Load a resolved experiment config (a YAML mapping)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Resolved configuration must be a mapping: {path}")
    return data


def active_reward_weights(resolved: dict[str, Any]) -> dict[str, float]:
    """Return {term: weight} of the active stage, in declaration order."""
    experiment = resolved.get("reward_experiment")
    if not isinstance(experiment, dict) or not experiment.get("strict_runtime_set", False):
        raise ValueError("reward_experiment.strict_runtime_set must be true")
    stage = experiment.get("active_stage")
    stage_plan = (experiment.get("rewards") or {}).get("stage_plan") or {}
    if stage not in stage_plan or not isinstance(stage_plan[stage], dict):
        raise ValueError(f"reward stage {stage!r} not found in reward_experiment.rewards.stage_plan")
    weights = {}
    for name, weight in stage_plan[stage].items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"reward {name} in {stage} has non-numeric weight: {weight!r}")
        weights[name] = float(weight)
    if not weights:
        raise ValueError(f"reward stage {stage!r} activates no rewards")
    return weights


def _configured_reward_names(rewards_cfg: Any) -> set[str]:
    """Reward terms currently configured on the env cfg (objects with func and weight)."""
    return {
        name for name in dir(rewards_cfg)
        if not name.startswith("_")
        and hasattr(getattr(rewards_cfg, name), "func")
        and hasattr(getattr(rewards_cfg, name), "weight")
    }


def _apply_reward_parameter_overrides(rewards_cfg: Any, weights: dict[str, float], resolved: dict[str, Any]) -> None:
    """Override declared scalar params of active terms (null entries are skipped)."""
    overrides = resolved.get("reward_parameters") or {}
    if not isinstance(overrides, dict):
        raise ValueError("reward_parameters must be a mapping")
    overrides = {name: params for name, params in overrides.items() if params is not None}
    unknown_terms = sorted(set(overrides) - set(weights))
    if unknown_terms:
        raise ValueError("reward_parameters may only override active rewards: " + ", ".join(unknown_terms))
    for name, params in overrides.items():
        if not isinstance(params, dict):
            raise ValueError(f"reward_parameters.{name} must be a mapping")
        term = getattr(rewards_cfg, name)
        unknown = sorted(set(params) - set(term.params))
        if unknown:
            raise ValueError(f"reward_parameters.{name} contains undeclared keys: " + ", ".join(unknown))
        for key, value in params.items():
            if not isinstance(value, (int, float, bool, str)):
                raise ValueError(f"reward_parameters.{name}.{key} must be scalar")
            term.params[key] = value


def apply_resolved_rewards(env_cfg: Any, resolved: dict[str, Any]) -> dict[str, float]:
    """Make the reward set exactly the active stage; every other term is set to None."""
    weights = active_reward_weights(resolved)
    rewards_cfg = env_cfg.rewards
    configured = _configured_reward_names(rewards_cfg)
    missing = sorted(set(weights) - configured)
    if missing:
        raise ValueError("resolved experiment activates reward terms missing from FootstepRewardsCfg: " + ", ".join(missing))
    for name in configured:
        if name in weights:
            getattr(rewards_cfg, name).weight = weights[name]
        else:
            setattr(rewards_cfg, name, None)
    _apply_reward_parameter_overrides(rewards_cfg, weights, resolved)
    return weights
