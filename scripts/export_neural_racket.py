"""Add a geometry-trained neural stroke on top of a verified receiving policy."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from receive_interception_policy import intercept_at_height, shuttle_in_level_frame
from receive_phase import receive_phase


class NeuralRacket(nn.Module):
    def __init__(self, base, inverse, arm_indices, height, lead, blend,
                 forward_speed=7.5, lift=5.8, lateral_bias=0.0, travel=0.205, release=0.074,
                 arm_seed=None, prepare_at=0.38):
        super().__init__()
        self.base = base
        self.inverse = inverse
        self.height = height
        self.lead = lead
        self.blend = blend
        self.forward_speed = forward_speed
        self.lift = lift
        self.lateral_bias = lateral_bias
        self.lateral_limit = 1.8 if lateral_bias == 0.0 else 2.6
        self.travel = travel
        self.release = release
        self.prepare_at = prepare_at
        self.seed_blend = 0.70 if arm_seed is not None else 0.0
        self.register_buffer("arm_indices", arm_indices)
        self.register_buffer("default", torch.tensor([0.2, 1.3, 0.0, 0.5]))
        self.register_buffer("arm_seed", torch.tensor(arm_seed if arm_seed is not None else (0.0, 0.0, 0.0, 0.0)))
        self.scale = 0.5 * 38.3 / (0.0282528 * (8.0 * torch.pi) ** 2)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        raw = observations[:, :120]
        actions = self.base(observations)
        pos, velocity, forward, left = shuttle_in_level_frame(raw)
        up = -raw[:, 48:51]
        height = pos[:, 2:3] + raw[:, 4:5]
        prospective, t = intercept_at_height(torch.cat((pos[:, :2], height), dim=1), velocity, self.height)
        hx, hy = raw[:, :1], raw[:, 1:2]
        court_vx = hx * velocity[:, :1] - hy * velocity[:, 1:2]
        court_y = raw[:, 3:4] + hy * prospective[:, :1] + hx * prospective[:, 1:2]
        exit_y = (-1.2 * court_y + self.lateral_bias).clamp(-self.lateral_limit, self.lateral_limit)
        exit_vx = self.forward_speed * hx + hy * exit_y
        exit_vy = -self.forward_speed * hy + hx * exit_y
        goal_velocity = forward * exit_vx + left * exit_vy + up * self.lift
        incoming_body = raw[:, 8:11] + raw[:, 42:45]
        face = torch.nn.functional.normalize(goal_velocity - incoming_body, dim=1)
        center = forward * prospective[:, :1] + left * prospective[:, 1:2] + up * (self.height - raw[:, 4:5])
        shift = self.travel * ((self.lead - t) / self.release).tanh()
        goal = center + shift * face
        advance = ((self.prepare_at - 0.38) / 0.11) * ((t - 0.20) / 0.23).clamp(0, 1)
        preparation = forward * 0.42 + left * 0.32 + up * (self.height - raw[:, 4:5]) - 0.09 * face
        goal = torch.lerp(goal, preparation, advance.clamp(0, 1))
        orient = torch.where(face[:, :1] >= 0, face, -face)
        joint = raw[:, 51:74].index_select(1, self.arm_indices) + self.default
        joint = torch.lerp(joint, self.arm_seed.expand_as(joint), self.seed_blend)
        target = (self.inverse(goal, orient, joint) - self.default) / self.scale
        reach = (prospective[:, :1] > 0.12) & (prospective[:, :1] < 1.06) & (prospective[:, 1:2].abs() < 0.83)
        ready = ((self.prepare_at - t) / (self.prepare_at - 0.20)).clamp(0.0, 1.0)
        approach = ((-court_vx - 0.20) / 0.62).clamp(0, 1)
        high_enough = ((height - 0.47) / 0.26).clamp(0, 1)
        eligible = reach | ((advance > 0.0) & (prospective[:, :1] < 1.55))
        contact = self.blend * ready * approach * high_enough * (eligible & receive_phase(raw)[:, None]).float()
        corrected = torch.lerp(actions.index_select(1, self.arm_indices), target, contact)
        return actions.index_copy(1, self.arm_indices, corrected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "base", "inverse", "layout", "opening_profile"):
        parser.add_argument(name, type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--power-search", action="store_true")
    variant.add_argument("--cross-body", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    joints = json.loads(args.layout.read_text())["joints"]
    arm = torch.tensor([joints.index(k) for k in (
        "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw"
    )])
    base = torch.jit.load(str(args.base), map_location="cpu").eval()
    inverse = torch.jit.load(str(args.inverse), map_location="cpu").eval()
    sample = torch.load(args.opening_profile, weights_only=True)["opening_example"]
    sample = torch.cat((sample, torch.zeros(1, 6)), dim=1)
    if args.cross_body:
        variants = (
            ("racket_cross_mid", 1.03, 0.17, 0.97, 7.9, 6.1, -1.3, 0.17, 0.072, (-0.86, 1.22, 1.28, 1.38)),
            ("racket_cross_low", 0.92, 0.14, 0.98, 7.8, 6.9, -1.1, 0.20, 0.075, (-0.77, 1.04, 1.30, 1.58)),
        )
    elif args.power_search:
        variants = (
            ("racket_high_forward", 1.12, 0.20, 0.96, 8.0, 6.1, -1.5, 0.24, 0.070),
            ("racket_drive", 1.03, 0.16, 0.96, 8.9, 6.5, -2.0, 0.30, 0.061),
            ("racket_lift", 0.94, 0.11, 0.96, 8.2, 7.3, -1.2, 0.27, 0.073),
        )
    else:
        variants = (
            ("racket_fast", 1.04, 0.18, 0.96), ("racket_high", 1.23, 0.21, 0.90),
            ("racket_low", 0.87, 0.14, 0.94),
        )
    for suffix, *settings in variants:
        candidate = torch.jit.script(NeuralRacket(base, inverse, arm, *settings).eval())
        with torch.inference_mode():
            for n in (1, 8, 64):
                opening = sample.repeat(n, 1)
                torch.testing.assert_close(candidate(opening), base(opening), rtol=0, atol=0)
                incoming = opening.clone()
                incoming[:, 8] -= 3.0
                assert torch.isfinite(candidate(incoming)).all()
        torch.jit.save(candidate, str(args.output / f"{suffix}.pt"))
        print(f"[RACKET] Exported {suffix}", flush=True)


if __name__ == "__main__":
    main()
