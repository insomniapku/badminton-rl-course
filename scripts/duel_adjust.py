"""Combine validated serving actors with existing receiving and recovery heads."""

import argparse
from pathlib import Path

import torch
from torch import nn

from serve_profile_policy import opening_coordinates
from receive_phase import receive_phase


class DuelPolicy(nn.Module):
    def __init__(self, serve, receiver, recovery, recover):
        super().__init__()
        self.serve = serve
        self.receiver = receiver
        self.recovery = recovery
        self.recover = recover

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        standard = obs[:, :120]
        action = self.serve(standard)
        if self.recover:
            coordinate, speed = opening_coordinates(standard)
            toward_net = standard[:, :1] * speed[:, :1] - standard[:, 1:2] * speed[:, 1:2]
            departed = ((coordinate[:, :1] + 2.28) / 0.22).clamp(0, 1)
            left_racket = (toward_net > 0.45) & (coordinate[:, 2:3] > 0.25)
            action = torch.lerp(action, self.recovery(standard), departed * left_racket.float())
        return torch.where(receive_phase(standard)[:, None], self.receiver(obs), action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("serve", "receiver", "recovery", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    policies = []
    for path in (args.serve, args.receiver, args.recovery):
        with path.open("rb") as file:
            policies.append(torch.jit.load(file, map_location="cpu").eval())
    serve, receiver, recovery = policies
    sample = torch.load(args.profile, weights_only=True, map_location="cpu")["opening_example"]
    sample = torch.cat((sample, torch.zeros(sample.shape[0], 6)), dim=1)
    policy = torch.jit.script(DuelPolicy(serve, receiver, recovery, True).eval())
    with torch.inference_mode():
        for count in (1, 8, 64):
            obs = sample.repeat(count, 1)
            torch.testing.assert_close(policy(obs), serve(obs[:, :120]), rtol=0, atol=0)
            for velocity in (-4.0, 4.0):
                moving = obs.clone()
                moving[:, 8] += velocity
                actions = policy(moving)
                if actions.shape != (len(obs), 23) or not bool(torch.isfinite(actions).all()):
                    raise ValueError("Bad policy actions on a moving-shuttle observation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        torch.jit.save(policy, file)
    print(f"Exported {args.output}", flush=True)


if __name__ == "__main__":
    main()
