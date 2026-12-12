"""Build a deterministic serving policy from the opening behavior of stance_1055."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import normalize


def opening_coordinates(observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Recover the court-frame shuttle state from the standard 120-D observation.
    up = normalize(-observations[:, 48:51], dim=1)
    body_forward = torch.zeros_like(up)
    body_forward[:, 0] = 1.0
    forward = normalize(body_forward - up[:, 0:1] * up, dim=1)
    left = torch.cross(up, forward, dim=1)
    heading = observations[:, :2]
    heading_left = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)

    relative = observations[:, 5:8]
    speed = observations[:, 8:11] + observations[:, 42:45]
    horizontal_position = (
        (relative * forward).sum(dim=1, keepdim=True) * heading
        + (relative * left).sum(dim=1, keepdim=True) * heading_left
    )
    position = observations[:, 2:5] + torch.cat(
        (horizontal_position, (relative * up).sum(dim=1, keepdim=True)), dim=1
    )
    velocity = torch.stack(((speed * forward).sum(dim=1), (speed * left).sum(dim=1), (speed * up).sum(dim=1)), dim=1)
    return position, velocity


def is_opening_drop(position: torch.Tensor, velocity: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
    return (
        ((position[:, :2] - drop[:2]).abs().amax(dim=1) < 0.018)
        & (velocity[:, :2].abs().amax(dim=1) < 0.08)
        & (velocity[:, 2] <= 0.08)
        & (position[:, 2] > 0.025)
        & (position[:, 2] <= drop[2] + 0.02)
    )


class OpeningPolicy(nn.Module):
    def __init__(self, base, heights, profile, drop, first_feature, observed_fraction):
        super().__init__()
        self.base = base
        self.register_buffer("heights", heights)
        self.register_buffer("profile", profile)
        self.register_buffer("drop", drop)
        self.first_feature = first_feature
        self.observed_fraction = observed_fraction

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        position, velocity = opening_coordinates(observations)
        opening = is_opening_drop(position, velocity, self.drop)
        height = position[:, 2].contiguous().clamp(self.heights[0], self.heights[-1])
        right = torch.searchsorted(self.heights, height, right=True).clamp(1, self.heights.numel() - 1)
        left = right - 1
        blend = ((height - self.heights[left]) / (self.heights[right] - self.heights[left])).unsqueeze(1)
        reference = torch.lerp(self.profile[left], self.profile[right], blend)
        actual = observations[:, self.first_feature:42]
        replacement = torch.lerp(reference, actual, self.observed_fraction)
        adjusted = observations.clone()
        adjusted[:, self.first_feature:42] = torch.where(opening[:, None], replacement, actual)
        return self.base(adjusted)


def export_policies(base_path, fit_path, output):
    payload = torch.load(fit_path, weights_only=True, map_location="cpu")
    with base_path.open("rb") as file:
        base = torch.jit.load(file, map_location="cpu").eval()
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, begin, residual in (
            ("serve_joints", 19, 0.0),
            ("serve_posture", 16, 0.0),
            ("serve_joints_blend", 19, 0.20),
            ("serve_opponent", 11, 0.0),
        ):
            model = OpeningPolicy(base, payload["heights"], payload["profile"][:, begin - 11:],
                                  payload["drop"], begin, residual)
            policy = torch.jit.script(model.eval())
            for size in (1, 8, 64):
                ordinary = payload["opening_example"].repeat(size, 1)
                ordinary[:, 5] += 0.5
                torch.testing.assert_close(policy(ordinary), base(ordinary), rtol=0, atol=0)
                opening = payload["opening_example"].repeat(size, 1)
                actions = policy(opening)
                assert actions.shape == (size, 23) and torch.isfinite(actions).all()
                if residual == 0:
                    changed = opening.clone()
                    changed[:, begin:42] += 0.25
                    torch.testing.assert_close(policy(changed), actions, rtol=0, atol=0)
            with (output / f"{name}.pt").open("wb") as file:
                torch.jit.save(policy, file)
            print(f"[EXPORT] {name} verified at batch sizes 1, 8, 64", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_policies(args.base, args.fit, args.output)
