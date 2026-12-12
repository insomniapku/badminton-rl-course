"""A frozen opening actor and a separately tuned neural recovery head."""

import torch
from torch import nn


def canonical_ball(observations: torch.Tensor) -> torch.Tensor:
    """Derive canonical court x and forward speed from the standard observations."""
    gravity = observations[:, 48:51]
    vertical = -gravity
    body_x = torch.zeros_like(gravity)
    body_x[:, 0] = 1.0
    horizontal_forward = body_x - vertical[:, :1] * vertical
    horizontal_forward = horizontal_forward / torch.linalg.vector_norm(
        horizontal_forward, dim=1, keepdim=True
    ).clamp_min(0.05)
    horizontal_left = torch.cross(vertical, horizontal_forward, dim=1)
    world_x = observations[:, 0:1] * horizontal_forward - observations[:, 1:2] * horizontal_left
    relative_ball = observations[:, 5:8]
    ball_position_x = observations[:, 2:3] + (world_x * relative_ball).sum(dim=1, keepdim=True)
    ball_velocity_b = observations[:, 8:11] + observations[:, 42:45]
    ball_velocity_x = (world_x * ball_velocity_b).sum(dim=1, keepdim=True)
    ball_height = observations[:, 4:5] + (vertical * relative_ball).sum(dim=1, keepdim=True)
    return torch.cat((ball_position_x, ball_velocity_x, ball_height), dim=1)


class GuardedRecoveryPolicy(nn.Module):
    def __init__(self, opening, strength, head_weights, head_bias, drop_x, delay, width, opening_bias):
        super().__init__()
        self.opening = opening
        self.drop_x = drop_x
        self.delay = delay
        self.width = width
        self.register_buffer("strength", strength)
        self.register_buffer("opening_bias", opening_bias)
        self.recovery = nn.Linear(6, 23)
        with torch.no_grad():
            self.recovery.weight.copy_(head_weights)
            self.recovery.bias.copy_(head_bias)

    @torch.jit.export
    def recovery_gate(self, observations: torch.Tensor) -> torch.Tensor:
        ball = canonical_ball(observations)
        travel = ((ball[:, :1] - self.drop_x - self.delay) / self.width).clamp(0, 1)
        departure = ((ball[:, 1:2] - 0.18) / 0.55).clamp(0, 1)
        return travel * departure

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        original = self.opening(observations)
        ball = canonical_ball(observations)
        aligned_drop = ((0.04 - (ball[:, :1] - self.drop_x).abs()) / 0.015).clamp(0, 1)
        dropping = ((0.28 - ball[:, 1:2].abs()) / 0.16).clamp(0, 1)
        swing_window = ((1.45 - ball[:, 2:3]) / 0.24).clamp(0, 1) * ((ball[:, 2:3] - 0.56) / 0.18).clamp(0, 1)
        original = original + self.opening_bias * aligned_drop * dropping * swing_window
        features = torch.cat((observations[:, 48:50], observations[:, 45:47], observations[:, 42:44]), dim=1)
        target = self.recovery(features).clamp(-1.5, 1.5)
        amount = self.strength * self.recovery_gate(observations)
        return torch.lerp(original, target, amount)
