"""Neural receiving actor and observations for the curriculum and course play."""

import torch
from torch import nn

from receive_interception_policy import shuttle_in_level_frame, intercept_at_height
from serve_profile_policy import opening_coordinates, is_opening_drop
from receive_phase import receive_phase


def puck_features(observations: torch.Tensor) -> torch.Tensor:
    # Opponent joint angles did not transfer between opponents. Use the incoming
    # flight, own motion, and the measured relationship between racket and shuttle.
    return torch.cat((observations[:, 2:11], observations[:, 42:126]), dim=1)


class ReturnPrior(nn.Module):
    def __init__(self, opening, ready, heights, pose_profile, drop_curve):
        super().__init__()
        self.opening = opening
        self.ready = ready
        self.register_buffer("heights", heights)
        self.register_buffer("pose_profile", pose_profile)
        self.register_buffer("drop_curve", drop_curve)
        self.register_buffer("drop", torch.tensor([-2.55, 0.0, 2.2]))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        position, velocity, forward, left = shuttle_in_level_frame(obs)
        up = -obs[:, 48:51]
        ball_z = position[:, 2:3] + obs[:, 4:5]
        xyt = torch.cat((position[:, :2], ball_z), dim=1)
        target, t = intercept_at_height(xyt, velocity, 0.81)
        time = t[:, 0]
        frame = (time / 0.002).clamp(0, self.drop_curve.shape[0] - 1.0001)
        prev = frame.long()
        nxt = (prev + 1).clamp_max(self.drop_curve.shape[0] - 1)
        virtual = torch.lerp(self.drop_curve[prev], self.drop_curve[nxt], (frame - prev)[:, None])
        height, speed = virtual[:, 0].contiguous(), virtual[:, 1:2]
        height = height.clamp(self.heights[0], self.heights[-1])
        right = torch.searchsorted(self.heights, height, right=True).clamp(1, self.heights.numel() - 1)
        lo = right - 1
        ratio = (height - self.heights[lo]) / (self.heights[right] - self.heights[lo])
        modified = obs.clone()
        modified[:, 16:42] = torch.lerp(self.pose_profile[lo], self.pose_profile[right], ratio[:, None])
        modified[:, 5:8] = (
            forward * target[:, :1].clamp(0.12, 1.37)
            + left * target[:, 1:2].clamp(-0.86, 0.56)
            + up * (virtual[:, :1] - obs[:, 4:5])
        )
        modified[:, 8:11] = up * speed - obs[:, 42:45]
        proximity = ((1.59 - target[:, :1]) / 0.34).clamp(0, 1)
        proximity = proximity * ((1.00 - target[:, 1:2].abs()) / 0.30).clamp(0, 1)
        contact_window = ((0.92 - t) / 0.26).clamp(0, 1)
        swing = self.opening(modified)
        adapted = torch.lerp(self.ready(obs), swing, proximity * contact_window)
        world, world_velocity = opening_coordinates(obs)
        open_drop = is_opening_drop(world, world_velocity, self.drop)[:, None]
        return torch.where(open_drop, self.opening(obs), adapted)


class CurriculumActor(nn.Module):
    def __init__(self, serve, prior, actor, normalizer, joint_scale):
        super().__init__()
        self.serve = serve
        self.prior = prior
        self.actor = actor
        self.normalizer = normalizer
        self.register_buffer("joint_scale", joint_scale)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        ordinary = observations[:, :120]
        selected = receive_phase(ordinary)[:, None]
        correction = self.actor(self.normalizer(puck_features(observations))).clamp(-2.0, 2.0)
        received = self.prior(ordinary) + correction * self.joint_scale
        return torch.where(selected, received, self.serve(ordinary))


def observed_racket_state(env, asset_cfg, shuttle_cfg):
    # This term reads only the player's own articulation and the shared shuttle.
    from isaaclab.utils.math import quat_apply_inverse

    robot = env.scene[asset_cfg.name]
    shuttle = env.scene[shuttle_cfg.name]
    tip = asset_cfg.body_ids[0]
    gap = quat_apply_inverse(robot.data.root_quat_w, shuttle.data.root_pos_w - robot.data.body_pos_w[:, tip])
    speed = quat_apply_inverse(robot.data.root_quat_w, robot.data.body_lin_vel_w[:, tip])
    return torch.cat((gap, speed), dim=1)
