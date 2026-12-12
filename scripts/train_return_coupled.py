"""Fine-tune the complete receiver after movement and stroke training."""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--motion", required=True, type=Path)
parser.add_argument("--motion-layout", required=True, type=Path)
parser.add_argument("--other-serve", required=True, type=Path)
options, rest = parser.parse_known_args()
sys.argv = [sys.argv[0], *rest]

import train_return_strike as stroke
import torch
from torch import nn

from calibrate_receiving_legs import leg_mapping
from receive_motion_actor import ReceiveMotionPolicy


base = stroke.base
original_prior = base.ReturnPrior


def with_motion(*args):
    idx, _ = leg_mapping(options.motion_layout)
    motion = torch.jit.load(str(options.motion), map_location="cpu").eval()
    return ReceiveMotionPolicy(original_prior(*args), motion, idx)


class OpponentPool(nn.Module):
    def __init__(self, first, second, count, device):
        super().__init__()
        self.first = first
        self.second = second
        selection = torch.arange(count, device=device) % 5 >= 3
        self.register_buffer("variants", selection[:, None])

    def forward(self, obs):
        return torch.where(self.variants, self.second(obs), self.first(obs))


class CoupledTraining(stroke.StrokeTraining):
    def __init__(self, env, frozen_serve, prior, joint_scale):
        other = torch.jit.load(str(options.other_serve), map_location=env.device).eval()
        paired = OpponentPool(frozen_serve, other, env.num_envs, env.device)
        super().__init__(env, paired, prior, joint_scale)


def stages(updates):
    if updates < 430:
        return 0.78, 0.24, 0.37
    if updates < 520:
        return 0.94, 0.19, 0.49
    return 1.0, 0.14, 0.59


if __name__ == "__main__":
    base.ReturnPrior = with_motion
    base.Training = CoupledTraining
    base.CurriculumEnv = stroke.ReachableShotEnv
    base.stage_for = stages
    try:
        base.main()
    finally:
        base.match.simulation_app.close()
