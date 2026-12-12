"""Export the course's RSL-RL 3.1.2 PPO actor with its trained normalization."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import torch
from torch import nn


OBSERVATIONS = 120
ACTIONS = 23


class MatchPolicy(nn.Module):
    clip_actions: Optional[float]

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, clip_actions: Optional[float]):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.clip_actions = clip_actions
        self.actor = nn.Sequential(
            nn.Linear(OBSERVATIONS, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, ACTIONS),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        actions = self.actor((observations - self.mean) / (self.std + 0.01))
        clip = self.clip_actions
        if clip is not None:
            actions = actions.clamp(-clip, clip)
        return actions


def check_policy(path: Path, expected: Optional[nn.Module] = None) -> None:
    with path.open("rb") as model_file:
        policy = torch.jit.load(model_file, map_location="cpu").eval()
    random = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        for batch_size in (1, 8, 64):
            obs = torch.randn(batch_size, OBSERVATIONS, generator=random)
            action = policy(obs)
            if action.shape != (batch_size, ACTIONS) or not torch.isfinite(action).all():
                raise RuntimeError(f"Unexpected output for batch size {batch_size}: {action.shape}")
            torch.testing.assert_close(action, policy(obs), rtol=0, atol=0)
            if expected is not None:
                torch.testing.assert_close(action, expected(obs))


def export_policy(checkpoint: Path, output: Path, clip_actions: Optional[float] = None) -> None:
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint_data["model_state_dict"]
    mean = state["actor_obs_normalizer._mean"]
    std = state["actor_obs_normalizer._std"]
    if mean.shape != (1, OBSERVATIONS) or std.shape != mean.shape:
        raise ValueError("The checkpoint must use the official 120-D normalized observations.")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError("Invalid observation normalization statistics.")
    policy = MatchPolicy(mean, std, clip_actions)
    policy.actor.load_state_dict({name[6:]: tensor for name, tensor in state.items() if name.startswith("actor.")})
    policy.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as temp:
        staging = Path(temp.name)
    try:
        with staging.open("wb") as model_file:
            torch.jit.save(torch.jit.script(policy), model_file)
        check_policy(staging, policy)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--clip-actions", type=float)
    check = commands.add_parser("check")
    check.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        if args.checkpoint.resolve() == args.output.resolve():
            parser.error("Use a separate output file for the TorchScript model.")
        if args.clip_actions is not None and args.clip_actions <= 0:
            parser.error("--clip-actions must be positive.")
        export_policy(args.checkpoint, args.output, args.clip_actions)
        model = args.output
    else:
        check_policy(args.model)
        model = args.model
    print(f"Verified {model}: finite deterministic 120 -> 23 inference on batches 1, 8, 64.")


if __name__ == "__main__":
    main()
