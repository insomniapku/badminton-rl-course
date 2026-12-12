"""Identify the receiving phase from the standard court-frame observation."""

import torch

from serve_profile_policy import opening_coordinates


def receive_phase(obs: torch.Tensor) -> torch.Tensor:
    position, velocity = opening_coordinates(obs)
    vx = (obs[:, 0] * velocity[:, 0] - obs[:, 1] * velocity[:, 1])
    awaiting = (
        ((position[:, 0] - 2.55).abs() < 0.025)
        & (position[:, 1].abs() < 0.025)
        & (velocity[:, :2].abs().amax(dim=1) < 0.09)
        & (velocity[:, 2] < 0.09)
    )
    return (awaiting | (vx < -0.14)) & (position[:, 2] > 0.22)
