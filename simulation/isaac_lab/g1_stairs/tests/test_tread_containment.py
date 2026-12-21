import torch

from simulation.isaac_lab.g1_stairs.evaluation.isaac_training_metrics import tread_containment_score


def test_tread_containment_requires_complete_foot_inside_margin() -> None:
    contained = tread_containment_score(
        torch.tensor([[0.45]]),
        torch.tensor([[0.60]]),
        riser_x_m=0.425,
        tread_depth_m=0.25,
        margin_m=0.015,
    )
    overhang = tread_containment_score(
        torch.tensor([[0.45]]),
        torch.tensor([[0.68]]),
        riser_x_m=0.425,
        tread_depth_m=0.25,
        margin_m=0.015,
    )

    assert contained.item() == 1.0
    assert overhang.item() == 0.0
