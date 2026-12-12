"""Stand ready for incoming shots and release the swing near the intercept."""

import torch
from torch import nn


def shuttle_in_level_frame(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get relative position and absolute ball velocity in the level robot frame."""
    up = -obs[:, 48:51]
    body_forward = torch.zeros_like(up)
    body_forward[:, 0] = 1.0
    forward = body_forward - up[:, :1] * up
    forward = forward / torch.linalg.vector_norm(forward, dim=1, keepdim=True).clamp_min(0.05)
    left = torch.cross(up, forward, dim=1)
    frame = torch.stack((forward, left, up), dim=1)
    position = torch.bmm(frame, obs[:, 5:8, None]).squeeze(2)
    velocity_body = obs[:, 8:11] + obs[:, 42:45]
    velocity = torch.bmm(frame, velocity_body[:, :, None]).squeeze(2)
    return position, velocity, forward, left


def intercept_at_height(position: torch.Tensor, velocity: torch.Tensor, height: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the official gravity and quadratic drag to estimate the descending intercept."""
    dt = 0.06
    drag = 0.00110 / 0.00519
    gravity = torch.zeros_like(position)
    gravity[:, 2] = -9.81
    target = position
    time = torch.full_like(position[:, :1], 22.0 * dt)
    found = (position[:, 2:3] <= height) & (velocity[:, 2:3] < 0)
    time = torch.where(found, 0.0, time)
    for step in range(22):
        speed = torch.linalg.vector_norm(velocity, dim=1, keepdim=True)
        midpoint_v = velocity + 0.5 * dt * (gravity - drag * speed * velocity)
        midpoint_speed = torch.linalg.vector_norm(midpoint_v, dim=1, keepdim=True)
        next_velocity = velocity + dt * (gravity - drag * midpoint_speed * midpoint_v)
        next_position = position + dt * midpoint_v
        descending_crossing = (position[:, 2:3] >= height) & (next_position[:, 2:3] <= height) & ~found
        fraction = ((position[:, 2:3] - height) / (position[:, 2:3] - next_position[:, 2:3]).clamp_min(1e-6)).clamp(0.0, 1.0)
        target = torch.where(descending_crossing, torch.lerp(position, next_position, fraction), target)
        time = torch.where(descending_crossing, dt * (step + fraction), time)
        found = found | descending_crossing
        position = next_position
        velocity = next_velocity
    return target, time


class ReceiveInterceptionPolicy(nn.Module):
    def __init__(self, base, ready, swing_joints, lead, height, verticalize, anticipate, lift):
        super().__init__()
        self.base = base
        self.lead = lead
        self.height = height
        self.verticalize = verticalize
        self.anticipate = anticipate
        self.register_buffer("ready", ready)
        self.register_buffer("swing_joints", swing_joints)
        self.register_buffer("lift", lift)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        base_actions = self.base(observations)
        if observations.shape[0] == 0:
            return base_actions
        pos, vel, forward, left = shuttle_in_level_frame(observations)
        court_heading = observations[:, :2]
        court_vx = (court_heading[:, :1] * vel[:, :1] - court_heading[:, 1:2] * vel[:, 1:2])
        court_x = observations[:, 2:3] + court_heading[:, :1] * pos[:, :1] - court_heading[:, 1:2] * pos[:, 1:2]
        ball_height = pos[:, 2:3] + observations[:, 4:5]
        incoming = ((-court_vx - 0.10) / 0.22).clamp(0.0, 1.0)
        other_drop = ((court_x - 0.40) / 0.70).clamp(0.0, 1.0) * ((0.28 - court_vx) / 0.16).clamp(0.0, 1.0)
        receive = torch.maximum(incoming, other_drop)
        target, time = intercept_at_height(torch.cat((pos[:, :2], ball_height), dim=1), vel, self.height)
        across = ((0.92 - target[:, 1:2].abs()) / 0.40).clamp(0.0, 1.0)
        in_front = ((target[:, :1] + 0.16) / 0.32).clamp(0.0, 1.0)
        within_reach = ((1.43 - target[:, :1]) / 0.45).clamp(0.0, 1.0)
        within_time = ((self.lead - time) / 0.14).clamp(0.0, 1.0)
        above_floor = ((ball_height - 0.51) / 0.30).clamp(0.0, 1.0)
        swing = incoming * across * in_front * within_reach * within_time * above_floor

        swing_obs = observations.clone()
        if self.verticalize > 0:
            horizontal_velocity = forward * vel[:, :1] + left * vel[:, 1:2]
            swing_obs[:, 8:11] -= self.verticalize * horizontal_velocity
        if self.anticipate > 0:
            dx = target[:, :1].clamp(0.40, 1.10) - pos[:, :1]
            dy = target[:, 1:2] - pos[:, 1:2]
            swing_obs[:, 5:8] += self.anticipate * (dx * forward + dy * left)
        swing_actions = self.base(swing_obs) + self.lift * swing
        receiving_actions = torch.lerp(self.ready, swing_actions, swing * self.swing_joints)
        return torch.lerp(base_actions, receiving_actions, receive)
