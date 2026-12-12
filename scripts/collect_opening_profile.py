"""Fit a median opponent-pose profile from successful baseline opening serves."""

import json
import measure_match as match
import torch

from serve_profile_policy import is_opening_drop, opening_coordinates


@torch.inference_mode()
def main():
    if len(match.matches) != 1 or match.matches[0][1] != match.matches[0][2]:
        raise ValueError("Provide a single matchup with the same 120-D policy on both sides.")
    cfg = match.DualAgentBadmintonEnvCfg()
    cfg.seed = match.args.seed
    cfg.scene.num_envs = match.args.num_envs
    cfg.scene.terrain.visual_material = None
    if match.args.device is not None:
        cfg.sim.device = match.args.device
    match.configure_stances(cfg, match.stance_profiles)
    env = match.MeasuredEnv(cfg)
    try:
        obs, _ = env.reset()
        server = env.next_hitter.clone()
        first = match.matches[0][1]
        base = torch.jit.load(str(first), map_location=env.device).eval()
        select = torch.arange(env.num_envs, device=env.device)
        drop = torch.tensor(cfg.events.reset_shuttle_pose.params["canonical_position"], device=env.device)
        done = torch.zeros_like(server, dtype=torch.bool)
        successes = torch.zeros_like(done)
        records = []
        coord_error = 0.0
        for _ in range(match.args.max_control_steps):
            served = torch.stack([obs[f"player_{s}"] for s in (0, 1)], dim=1)[select, server]
            position, velocity = opening_coordinates(served)
            true_position = env._shuttle.data.root_pos_w - env.scene.env_origins
            true_position[:, :2] *= (1 - 2 * server[:, None])
            opening = ~done & (env._legal_hits.sum(dim=1) == 0)
            recognized = is_opening_drop(position, velocity, drop)
            if opening.any():
                coord_error = max(coord_error, float((position[opening] - true_position[opening]).abs().max()))
            assert not bool((opening & ~recognized).any()), "Opening classifier missed a free drop"
            records.append((position[:, 2].clone(), served[:, 11:42].clone(), opening.clone()))
            if len(records) == 1:
                opening_example = served[:1].cpu()
            obs, info = env.step(torch.cat(tuple(base(obs[f"player_{s}"]) for s in (0, 1)), dim=1))
            successes |= ~done & env._serve_crossed
            done |= info["rally_resolved"] | env._serve_crossed
            env.clear_measurements(info["rally_resolved"])
            if bool(done.all()):
                break
        assert bool(done.all()), "The collection step budget was insufficient"
        assert successes.sum() >= 8, "Too few baseline serves for the pose profile"
        assert coord_error < 0.002, coord_error
        heights = []
        poses = []
        for height, posture, opening in records:
            useful = opening & successes
            if bool(useful.any()):
                heights.append(height[useful].median())
                poses.append(posture[useful].median(dim=0).values)
        heights = torch.stack(heights).flip(0)
        poses = torch.stack(poses).flip(0)
        assert bool((heights[1:] > heights[:-1]).all()), "Expected a decreasing drop height"
        output = match.args.output
        output.mkdir(parents=True, exist_ok=True)
        torch.save(dict(heights=heights.cpu(), profile=poses.cpu(), drop=drop.cpu(),
                        opening_example=opening_example), output / "opening_profile.pt")
        result = dict(
            seed=match.args.seed, first_serves=env.num_envs, crossed=int(successes.sum()),
            crossed_by_side=[int((successes & (server == side)).sum()) for side in (0, 1)],
            profile_points=len(heights), max_coordinate_error_m=coord_error,
            profile_height_min=float(heights[0]), profile_height_max=float(heights[-1])
        )
        (output / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"[FIT] {json.dumps(result)}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        match.simulation_app.close()
