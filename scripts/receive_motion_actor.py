"""A learned leg controller and its observation-based badminton routing."""

import torch
from torch import nn

from receive_interception_policy import shuttle_in_level_frame


def gait_observation(obs: torch.Tensor, goal: torch.Tensor, time: torch.Tensor,
                     idx: torch.Tensor, scale: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    hx, hy = obs[:, :1], obs[:, 1:2]
    dx, dy = goal[:, :1], goal[:, 1:2]
    relative = torch.cat((hx * dx + hy * dy, -hy * dx + hx * dy), dim=1)
    velocity = (relative / 0.58).clamp(-1.30, 1.30)
    alive = (torch.linalg.vector_norm(velocity, dim=1, keepdim=True) >= 0.065).float()
    step_phase = time * 6.28318530718
    position = obs[:, 51:74].index_select(1, idx) - offsets
    speed = obs[:, 74:97].index_select(1, idx)
    prior = (obs[:, 97:120].index_select(1, idx) * scale - offsets).clamp(-1, 1)
    return torch.cat((
        obs[:, 48:51], obs[:, 45:48], velocity, torch.zeros_like(time),
        step_phase.cos() * alive, step_phase.sin() * alive, position, 0.1 * speed, prior,
        relative, obs[:, 42:45], obs[:, 4:5],
    ), dim=1)


def calibrated_gait(vendor_action: torch.Tensor, obs: torch.Tensor, indices: torch.Tensor,
                    scale: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    current = obs[:, 51:74].index_select(1, indices)
    velocity = obs[:, 74:97].index_select(1, indices)
    target = vendor_action.clamp(-1, 1) + offsets
    calibrated = target + (0.64 * (target - current) - 0.018 * velocity).clamp(-0.60, 0.60)
    return calibrated / scale


class MotionActor(nn.Module):
    def __init__(self, vendor, residual, normalizer, idx, scale, offsets):
        super().__init__()
        self.vendor = vendor
        self.residual = residual
        self.normalizer = normalizer
        self.register_buffer("idx", idx)
        self.register_buffer("scale", scale)
        self.register_buffer("offsets", offsets)

    def forward(self, obs: torch.Tensor, goal: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        features = gait_observation(obs, goal, time, self.idx, self.scale, self.offsets)
        base = calibrated_gait(self.vendor(features[:, :47]), obs, self.idx, self.scale, self.offsets)
        learned = self.residual(self.normalizer(features)).clamp(-2, 2)
        return base + 0.50 * learned


class ReceiveMotionPolicy(nn.Module):
    def __init__(self, base, motion, indices, ready_x=-2.72, ready_y=0.32,
                 settle=0.13, reach_x=0.75, reach_y=-0.30, contact_height=1.03):
        super().__init__()
        self.base = base
        self.motion = motion
        self.register_buffer("indices", indices)
        self.ready_x = ready_x
        self.ready_y = ready_y
        self.settle = settle
        self.reach_x = reach_x
        self.reach_y = reach_y
        self.contact_height = contact_height

    def intercept(self, position: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        step = 0.058
        gravity = torch.zeros_like(position)
        gravity[:, 2] = -9.81
        time = torch.full_like(position[:, :1], 34.0 * step)
        reached = (position[:, 2:3] <= self.contact_height) & (velocity[:, 2:3] < 0.0)
        time = torch.where(reached, 0.0, time)
        target = position
        for index in range(34):
            force = gravity - 0.21195 * torch.linalg.vector_norm(velocity, dim=1, keepdim=True) * velocity
            middle = velocity + 0.5 * step * force
            end = position + step * middle
            hits = ((position[:, 2:3] >= self.contact_height) & (end[:, 2:3] <= self.contact_height) & ~reached)
            ratio = ((position[:, 2:3] - self.contact_height)
                     / (position[:, 2:3] - end[:, 2:3]).clamp_min(1e-6)).clamp(0, 1)
            target = torch.where(hits, torch.lerp(position, end, ratio), target)
            time = torch.where(hits, step * (index + ratio), time)
            reached = reached | hits
            velocity = velocity + step * (gravity - 0.21195 * torch.linalg.vector_norm(middle, dim=1, keepdim=True) * middle)
            position = end
        return torch.where(reached, target, position), time

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        ordinary = obs[:, :120]
        action = self.base(obs)
        pos, velocity, forward, left = shuttle_in_level_frame(ordinary)
        hx, hy = ordinary[:, :1], ordinary[:, 1:2]
        root = ordinary[:, 2:4]
        height = pos[:, 2:3] + ordinary[:, 4:5]
        ball_x = root[:, :1] + hx * pos[:, :1] - hy * pos[:, 1:2]
        ball_y = root[:, 1:2] + hy * pos[:, :1] + hx * pos[:, 1:2]
        vx = hx * velocity[:, :1] - hy * velocity[:, 1:2]
        vy = hy * velocity[:, :1] + hx * velocity[:, 1:2]
        waiting = ((ball_x - 2.55).abs() < 0.025) & (ball_y.abs() < 0.025)
        waiting = waiting & (vx.abs() < 0.08) & (vy.abs() < 0.08) & (velocity[:, 2:3] < 0.08)
        incoming = (vx < -0.17) & (height > 0.37)
        target, time = self.intercept(torch.cat((pos[:, :2], height), dim=1), velocity)
        own_motion = ordinary[:, 42:45]
        forward_speed = (own_motion * forward).sum(dim=1, keepdim=True)
        sideways_speed = (own_motion * left).sum(dim=1, keepdim=True)
        dx = target[:, :1] - self.reach_x - 0.16 * forward_speed
        dy = target[:, 1:2] - self.reach_y - 0.23 * sideways_speed
        tracked = torch.cat((hx * dx - hy * dy, hy * dx + hx * dy), dim=1)
        ready = torch.cat((self.ready_x - root[:, :1], self.ready_y - root[:, 1:2]), dim=1)
        target = torch.where(waiting, ready, tracked)
        drop_time = ((2.2 - height).clamp_min(0.0) / 4.4).sqrt()
        flight_time = 0.58 + (2.55 - ball_x).clamp_min(0) / ((-vx).clamp_min(1.15) + 1.18)
        clock = torch.where(waiting, drop_time, flight_time)
        amount = torch.where(waiting, 1.0, ((time - self.settle) / 0.21).clamp(0, 1) * incoming.float())
        command = self.motion(ordinary, target, clock)
        leg = torch.lerp(action.index_select(1, self.indices), command, amount)
        return action.index_copy(1, self.indices, leg)
