"""Build candidates for a constrained search in official play."""

import argparse
import json
from pathlib import Path

import torch

from guarded_recovery_policy import GuardedRecoveryPolicy


def recovery_trials():
    # delay, rise distance, arm blend, leg blend, pitch feedback, ankle feedback, roll feedback, knee extension
    return {
        "neutral_early": [0.018, 0.10, 0.85, 0.90, 0.0, 0.0, 0.0, 0.0],
        "neutral_fast": [0.035, 0.045, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "neutral_soft": [0.030, 0.18, 0.65, 0.70, 0.0, 0.0, 0.0, 0.0],
        "neutral_late": [0.15, 0.27, 0.9, 0.95, 0.0, 0.0, 0.0, 0.0],
        "legs_only": [0.025, 0.10, 0.08, 0.95, 0.0, 0.0, 0.0, 0.0],
        "arms_only": [0.025, 0.10, 0.95, 0.05, 0.0, 0.0, 0.0, 0.0],
        "extend_legs": [0.025, 0.10, 0.75, 0.95, 0.0, 0.0, 0.0, 0.25],
        "pitch_positive": [0.025, 0.10, 0.82, 0.95, 1.3, -0.75, 0.0, 0.12],
        "pitch_negative": [0.025, 0.10, 0.82, 0.95, -1.3, 0.75, 0.0, 0.12],
        "ankle_positive": [0.025, 0.085, 0.75, 0.95, -0.35, 1.25, 0.6, 0.23],
        "ankle_negative": [0.025, 0.085, 0.75, 0.95, 0.35, -1.25, -0.6, 0.23],
    }


def export_policy(opening, params, correction, layout, destination):
    delay, width, upper, lower, hip, ankle, roll, extend = params
    joints = layout["joints"]
    if len(joints) != 23:
        raise ValueError(f"Unexpected joint count: {len(joints)}")
    strengths = torch.empty(23)
    weights = torch.zeros(23, 6)
    bias = torch.zeros(23)
    opening_bias = torch.zeros(23)
    for idx, joint in enumerate(joints):
        leg = any(part in joint for part in ("Hip", "Ankle", "Knee"))
        strengths[idx] = lower if leg else upper
        if joint.endswith("Hip_Pitch"):
            weights[idx, [0, 3, 4]] = torch.tensor([1.0, 0.22, 0.15]) * hip
        if joint.endswith("Ankle_Pitch"):
            weights[idx, [0, 3, 4]] = torch.tensor([1.0, 0.14, 0.12]) * ankle
        if joint.endswith("Ankle_Roll"):
            weights[idx, [1, 2, 5]] = torch.tensor([1.0, -0.14, 0.10]) * roll
        if joint.endswith("Knee_Pitch"):
            bias[idx] = -extend
        if joint.endswith(("Hip_Pitch", "Ankle_Pitch")):
            bias[idx] = 0.5 * extend
    for joint, value in correction.items():
        opening_bias[joints.index(joint)] = value
    policy = GuardedRecoveryPolicy(opening, strengths, weights, bias, layout["drop_x"], delay, width, opening_bias).eval()
    compiled = torch.jit.script(policy)
    with torch.inference_mode():
        # A stationary opening drop with the same orientation and zero root velocity must disable recovery.
        rng = torch.Generator().manual_seed(72)
        obs = torch.randn(32, 120, generator=rng)
        obs[:, 0:5] = torch.tensor([1.0, 0.0, layout["drop_x"] - 0.8, 0.3, 0.7])
        obs[:, 5:11] = torch.tensor([0.8, -0.3, 1.5, 0.0, 0.0, -3.0])
        obs[:, 42:45] = 0
        obs[:, 48:51] = torch.tensor([0.0, 0.0, -1.0])
        torch.testing.assert_close(compiled.recovery_gate(obs), torch.zeros(32, 1), rtol=0, atol=0)
        torch.testing.assert_close(compiled(obs), opening(obs), rtol=0, atol=0)
        for batch_size in (1, 8, 64):
            sample = torch.randn(batch_size, 120, generator=rng)
            result = compiled(sample)
            if result.shape != (batch_size, 23) or not result.isfinite().all():
                raise ValueError("Invalid recovery policy output.")
    torch.jit.save(compiled, str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("opponent", type=Path)
    parser.add_argument("stance", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--parameters", type=Path, help="Optional named recovery vectors and opening corrections.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    opening = torch.jit.load(str(args.reference), map_location="cpu").eval()
    stance = json.loads(args.stance.read_text(encoding="utf-8"))
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    trials = {name: {"recovery": params, "opening": {}} for name, params in recovery_trials().items()}
    if args.parameters:
        trials = json.loads(args.parameters.read_text(encoding="utf-8"))
    variants = {"reference": args.reference}
    for name, trial in trials.items():
        output = args.output / f"{name}.pt"
        export_policy(opening, trial["recovery"], trial["opening"], layout, output)
        variants[name] = output
    pairs = []
    for name, model in variants.items():
        profile = trials.get(name, {}).get("stance", stance)
        pairs += [
            dict(name=f"{name}_p0", player0=str(model), player1=str(args.opponent), player0_stance=profile),
            dict(name=f"{name}_p1", player0=str(args.opponent), player1=str(model), player1_stance=profile),
        ]
    (args.output / "parameters.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")
    (args.output / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
