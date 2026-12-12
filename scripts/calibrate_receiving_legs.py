"""Compensate leg target response in receiving while keeping the serving actor."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from receive_interception_policy import shuttle_in_level_frame
from receive_phase import receive_phase


def leg_mapping(layout):
    joints = json.loads(layout.read_text())["joints"]
    names = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
    indices = torch.tensor([joints.index(f"{leg}_{joint}") for leg in ("Left", "Right") for joint in names])
    torque = torch.tensor([98.8, 68.0, 68.0, 130.5, 76.0 * 1.7, 76.0 * 0.4])
    inertia = torch.tensor([0.0523908, 0.0478125, 0.0478125, 0.0636012, 0.0339552 * 2, 0.0339552 * 0.6])
    scale = (0.5 * torque / (inertia * (8.0 * torch.pi) ** 2)).repeat(2)
    return indices, scale


class CalibratedReceiver(nn.Module):
    def __init__(self, base, indices, scale, gain, damping):
        super().__init__()
        self.base = base
        self.register_buffer("indices", indices)
        self.register_buffer("scale", scale)
        self.gain = gain
        self.damping = damping

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        ordinary = obs[:, :120]
        action = self.base(obs)
        position, velocity, _, _ = shuttle_in_level_frame(ordinary)
        vertical = position[:, 2:3] + ordinary[:, 4:5]
        t = ((velocity[:, 2:3] + (velocity[:, 2:3].square() + 19.62 * (vertical - 1.05))
              .clamp_min(0).sqrt()) / 9.81).clamp(0, 1.35)
        amount = ((t - 0.16) / 0.29).clamp(0, 1) * receive_phase(ordinary)[:, None].float()
        source = action.index_select(1, self.indices)
        q = ordinary[:, 51:74].index_select(1, self.indices) / self.scale
        qdot = ordinary[:, 74:97].index_select(1, self.indices) / self.scale
        change = ((self.gain - 1.0) * (source - q) - self.damping * qdot).clamp(-1.1, 1.1)
        leg = source + amount * change
        return action.index_copy(1, self.indices, leg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "base", "layout", "profile"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    idx, scale = leg_mapping(args.layout)
    base = torch.jit.load(str(args.base)).eval()
    raw = torch.load(args.profile, weights_only=True)["opening_example"].repeat(8, 1)
    opening = torch.cat((raw, torch.zeros(8, 6)), dim=1)
    for name, gain, damping in (
        ("legs_150", 1.50, 0.015),
        ("legs_220", 2.20, 0.027),
        ("legs_310", 3.10, 0.036),
    ):
        actor = torch.jit.script(CalibratedReceiver(base, idx, scale, gain, damping).eval())
        with torch.inference_mode():
            torch.testing.assert_close(actor(opening), base(opening), rtol=0, atol=0)
        torch.jit.save(actor, str(args.output / f"{name}.pt"))


if __name__ == "__main__":
    main()
