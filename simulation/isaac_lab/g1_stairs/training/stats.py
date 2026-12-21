"""Streaming statistics used by stair-training diagnostics.

This module is intentionally reward- and policy-agnostic.
It accumulates diagnostic tensor statistics without changing
values consumed by PPO, rewards, terminations, or the physical
success detector.
"""

from __future__ import annotations



class NamedTensorStatsAccumulator:
    """Accumulate many named scalar signals in one batched tensor."""

    def __init__(self, names) -> None:
        names = tuple(names)

        if not names:
            raise ValueError(
                "diagnostic names cannot be empty"
            )

        if len(set(names)) != len(names):
            raise ValueError(
                "diagnostic names must be unique"
            )

        self.names = names
        self.reset()

    def reset(self) -> None:
        self._count = 0
        self._sum = None
        self._sum_sq = None
        self._abs_sum = None
        self._minimum = None
        self._maximum = None
        self._nonzero = None
        self._positive = None
        self._negative = None

    def update(self, values) -> None:
        import torch

        values = values.detach()

        if values.ndim != 2:
            raise ValueError(
                "named diagnostic values must be [samples, signals]"
            )

        if values.shape[1] != len(self.names):
            raise ValueError(
                "named diagnostic signal count does not match names"
            )

        if values.shape[0] == 0:
            return

        batch_count = int(values.shape[0])

        batch_sum = values.sum(dim=0)
        batch_sum_sq = values.square().sum(dim=0)
        batch_abs_sum = values.abs().sum(dim=0)
        batch_min = values.amin(dim=0)
        batch_max = values.amax(dim=0)

        batch_nonzero = torch.count_nonzero(
            values,
            dim=0,
        )

        batch_positive = torch.count_nonzero(
            values > 0,
            dim=0,
        )

        batch_negative = torch.count_nonzero(
            values < 0,
            dim=0,
        )

        self._count += batch_count

        if self._sum is None:
            self._sum = batch_sum
            self._sum_sq = batch_sum_sq
            self._abs_sum = batch_abs_sum
            self._minimum = batch_min
            self._maximum = batch_max
            self._nonzero = batch_nonzero
            self._positive = batch_positive
            self._negative = batch_negative
            return

        self._sum = self._sum + batch_sum
        self._sum_sq = self._sum_sq + batch_sum_sq
        self._abs_sum = self._abs_sum + batch_abs_sum

        self._minimum = torch.minimum(
            self._minimum,
            batch_min,
        )

        self._maximum = torch.maximum(
            self._maximum,
            batch_max,
        )

        self._nonzero = self._nonzero + batch_nonzero
        self._positive = self._positive + batch_positive
        self._negative = self._negative + batch_negative

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        import torch

        if self._count == 0:
            return {
                name: {
                    "sample_count": 0,
                    "mean": 0.0,
                    "mean_abs": 0.0,
                    "std": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                    "nonzero_fraction": 0.0,
                    "positive_fraction": 0.0,
                    "negative_fraction": 0.0,
                }
                for name in self.names
            }

        mean = self._sum / self._count

        variance = (
            self._sum_sq / self._count
            - mean.square()
        ).clamp_min(0.0)

        std = torch.sqrt(variance)

        stacked = torch.stack(
            (
                mean,
                self._abs_sum / self._count,
                std,
                self._minimum,
                self._maximum,
            ),
            dim=0,
        )

        if not bool(torch.isfinite(stacked).all()):
            raise RuntimeError(
                "named diagnostic accumulator contains "
                "non-finite values"
            )

        mean_values = mean.cpu().tolist()
        mean_abs_values = (
            self._abs_sum / self._count
        ).cpu().tolist()
        std_values = std.cpu().tolist()
        minimum_values = self._minimum.cpu().tolist()
        maximum_values = self._maximum.cpu().tolist()
        nonzero_values = self._nonzero.cpu().tolist()
        positive_values = self._positive.cpu().tolist()
        negative_values = self._negative.cpu().tolist()

        result = {}

        for index, name in enumerate(self.names):
            result[name] = {
                "sample_count": self._count,
                "mean": float(mean_values[index]),
                "mean_abs": float(
                    mean_abs_values[index]
                ),
                "std": float(std_values[index]),
                "min": float(
                    minimum_values[index]
                ),
                "max": float(
                    maximum_values[index]
                ),
                "nonzero_fraction": (
                    float(nonzero_values[index])
                    / self._count
                ),
                "positive_fraction": (
                    float(positive_values[index])
                    / self._count
                ),
                "negative_fraction": (
                    float(negative_values[index])
                    / self._count
                ),
            }

        return result

