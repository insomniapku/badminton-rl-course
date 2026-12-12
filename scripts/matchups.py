"""Build paired side-swapped manifests and aggregate complete evaluations."""

import argparse
import json
import re
from pathlib import Path


def read_model(spec):
    label, path, width = spec
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or width not in ("120", "126"):
        raise ValueError(f"Expected a safe label, model path and observation width 120 or 126: {spec}")
    return label, str(Path(path).resolve(strict=True)), int(width)


def make(args):
    candidates = [read_model(spec) for spec in args.candidate]
    opponents = [read_model(spec) for spec in args.opponent or []]
    if args.self_play and opponents:
        raise ValueError("Use either --self-play or --opponent")
    if not args.self_play and not opponents:
        raise ValueError("Provide --opponent or --self-play")
    for models in (candidates, opponents):
        if len({label for label, _, _ in models}) != len(models):
            raise ValueError("Each candidate or opponent needs a distinct label")
    stance = json.loads(args.stance.read_text(encoding="utf-8")) if args.stance else {}
    groups = []
    for candidate, model, width in candidates:
        facing = [(candidate, model, width)] if args.self_play else opponents
        for opponent_index, (opponent, other_model, other_width) in enumerate(facing):
            for side in ((0,) if args.self_play else (0, 1)):
                groups.append({
                    "name": f"{candidate}_o{opponent_index}_p{side}",
                    "candidate": candidate,
                    "opponent": opponent,
                    "side": side,
                    "self_play": args.self_play,
                    f"player{side}": model,
                    f"player{side}_obs_dim": width,
                    f"player{side}_stance": stance,
                    f"player{1 - side}": other_model,
                    f"player{1 - side}_obs_dim": other_width,
                    f"player{1 - side}_stance": stance if args.self_play else {},
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")


def summarize(args):
    groups = json.loads(args.manifest.read_text(encoding="utf-8"))
    totals = {}
    observed_seeds = set()
    metrics = ("wins", "serves", "serves_over_net", "incoming_shots", "returns_over_net",
               "legal_hits", "low_root_rallies", "recovery_steps", "unstable_recovery_steps")
    for directory in args.results:
        run_settings = set()
        for group in groups:
            path = directory / group["name"] / "summary.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            count = record["completed"]
            if count <= 0 or count != record["requested"]:
                raise ValueError(f"Incomplete evaluation: {path}")
            run_settings.add((record["seed"], record["courts"], count))
            label = group["candidate"]
            total = totals.setdefault(label, {key: 0 for key in (*metrics, "rallies")})
            total["rallies"] += count
            if group.get("self_play", False):
                # Self-play counts both players' attempts and contact statistics.
                sides = record["per_side"]
            else:
                sides = [record["per_side"][group["side"]]]
            for key in metrics:
                total[key] += sum(side[key] for side in sides)
        if len(run_settings) != 1:
            raise ValueError(f"Mismatched rally budgets or seeds in {directory}")
        seed, _, _ = run_settings.pop()
        if seed in observed_seeds:
            raise ValueError(f"Duplicate evaluation seed: {seed}")
        observed_seeds.add(seed)
    print(json.dumps({"seeds": sorted(observed_seeds), "candidates": totals}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("make", help="create the matchup manifest")
    manifest.add_argument("output", type=Path)
    manifest.add_argument("--candidate", action="append", required=True, nargs=3, metavar=("LABEL", "MODEL", "OBS_DIM"))
    manifest.add_argument("--opponent", action="append", nargs=3, metavar=("LABEL", "MODEL", "OBS_DIM"))
    manifest.add_argument("--stance", type=Path)
    manifest.add_argument("--self-play", action="store_true")
    manifest.set_defaults(run=make)
    report = commands.add_parser("summarize", help="aggregate complete results across seeds")
    report.add_argument("manifest", type=Path)
    report.add_argument("results", nargs="+", type=Path)
    report.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
