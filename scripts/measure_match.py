"""Measure a pair of TorchScript players in the official play environment."""

import argparse
import csv
import json
import re
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--player0_checkpoint", type=Path)
parser.add_argument("--player1_checkpoint", type=Path)
parser.add_argument("--pairs", type=Path, help="JSON list of {name, player0, player1} matchups.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_rallies", type=int, default=25)
parser.add_argument("--max_control_steps", type=int, default=15000)
parser.add_argument("--plain-floor", action="store_true")
parser.add_argument("--audit-serve", action="store_true", help="Record opening pose, racket clearance, and launch speed.")
parser.add_argument("--audit-receive", action="store_true", help="Record receiver posture and gap before the return.")
parser.add_argument("--audit-flight", action="store_true", help="Record trajectories for the receiving replay curriculum.")
parser.add_argument("--describe-layout", action="store_true", help="Record the joint order and canonical drop point, then exit.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, enable_cameras=False)
args = parser.parse_args()
if min(args.num_envs, args.num_rallies, args.max_control_steps) < 1:
    parser.error("Court count, rally count and step budget must be positive.")
if args.pairs:
    if args.player0_checkpoint or args.player1_checkpoint:
        parser.error("Use either --pairs or the two individual checkpoints.")
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    names = [pair["name"] for pair in pairs]
    if not names or len(set(names)) != len(names) or not all(re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        parser.error("The matchup list needs unique directory names.")
    matches = [
        (args.output / pair["name"], Path(pair["player0"]).resolve(), Path(pair["player1"]).resolve())
        for pair in pairs
    ]
    stance_profiles = [(pair.get("player0_stance", {}), pair.get("player1_stance", {})) for pair in pairs]
    observation_dims = [(pair.get("player0_obs_dim", 120), pair.get("player1_obs_dim", 120)) for pair in pairs]
else:
    if not (args.player0_checkpoint and args.player1_checkpoint):
        parser.error("Provide both player checkpoints or --pairs.")
    matches = [(args.output, args.player0_checkpoint.resolve(), args.player1_checkpoint.resolve())]
    stance_profiles = [({}, {})]
    observation_dims = [(120, 120)]
if any(dim not in (120, 126) for group in observation_dims for dim in group):
    parser.error("Matchup observation dimensions must be 120 or 126.")
for _, first, second in matches:
    if not (first.is_file() and second.is_file()):
        parser.error(f"Missing matchup model: {first}, {second}")
simulation_app = AppLauncher(args).app

import torch

import badmintonlab_game.tasks  # noqa: F401
from isaaclab.managers import SceneEntityCfg
from initial_stance import mirrored_stance
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import DualAgentBadmintonEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from serve_audit import ServeAudit
from receive_audit import ReceiveAudit
from flight_audit import FlightAudit
from return_curriculum_actor import observed_racket_state


class MeasuredEnv(DualAgentBadmintonEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._tracked_hitter = torch.full_like(self.last_hitter, -1)
        self._legal_hits = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.long)
        self._over_net = torch.zeros_like(self._legal_hits)
        self._low_root = torch.zeros_like(self._legal_hits, dtype=torch.bool)
        self._post_hit_steps = torch.zeros_like(self._legal_hits)
        self._post_hit_unstable_steps = torch.zeros_like(self._legal_hits)
        self._late_window = torch.zeros_like(self._low_root)
        self._late_low_root = torch.zeros_like(self._low_root)
        self._recovery_steps = round(0.60 / self.physics_dt)
        self._serve_crossed = torch.zeros_like(self.rally_resolved)
        self._crossed_this_shot = torch.zeros_like(self.rally_resolved)
        self._tracked_robots = [self.scene[f"robot_{side}"] for side in range(2)]
        self.serve_audit = ServeAudit(self) if args.audit_serve else None

    def _update_rally_result(self):
        active = ~self.rally_resolved
        new_hit = (self.last_hitter >= 0) & (self.last_hitter != self._tracked_hitter) & active
        if self.serve_audit is not None:
            self.serve_audit.record(active, new_hit)
        self._crossed_this_shot &= ~new_hit
        self._tracked_hitter.copy_(self.last_hitter)
        super()._update_rally_result()

        previous_x = self.prev_shuttle_pos_w[:, 0] - self.scene.env_origins[:, 0] - self.cfg.court.net_x
        current_x = self.curr_shuttle_pos_w[:, 0] - self.scene.env_origins[:, 0] - self.cfg.court.net_x
        for side, robot in enumerate(self._tracked_robots):
            self._legal_hits[:, side] += (new_hit & (self.last_hitter == side)).long()
            root_z = robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            self._low_root[:, side] |= active & (root_z < 0.55)
            late = active & (self._post_hit_steps[:, side] >= self._recovery_steps)
            self._late_window[:, side] |= late
            self._late_low_root[:, side] |= late & (root_z < 0.55)
            tracking = active & (self._legal_hits[:, side] > 0) & (self._post_hit_steps[:, side] < self._recovery_steps)
            unstable = (root_z < 0.55) | (robot.data.projected_gravity_b[:, 2] > -0.70710678)
            self._post_hit_steps[:, side] += tracking.long()
            self._post_hit_unstable_steps[:, side] += (tracking & unstable).long()
            sign = 1 if side == 0 else -1
            crossed = (previous_x * sign <= 0) & (current_x * sign > 0)
            crossed &= (self.last_hitter == side) & ~self.rally_resolved & ~self._crossed_this_shot
            self._over_net[:, side] += crossed.long()
            self._serve_crossed |= crossed & (self._legal_hits.sum(dim=1) == 1)
            self._crossed_this_shot |= crossed

    def clear_measurements(self, resolved):
        self._tracked_hitter.masked_fill_(resolved, -1)
        self._legal_hits.masked_fill_(resolved[:, None], 0)
        self._over_net.masked_fill_(resolved[:, None], 0)
        self._low_root.masked_fill_(resolved[:, None], False)
        self._post_hit_steps.masked_fill_(resolved[:, None], 0)
        self._post_hit_unstable_steps.masked_fill_(resolved[:, None], 0)
        self._late_window.masked_fill_(resolved[:, None], False)
        self._late_low_root.masked_fill_(resolved[:, None], False)
        self._serve_crossed.masked_fill_(resolved, False)
        self._crossed_this_shot.masked_fill_(resolved, False)
        if self.serve_audit is not None:
            self.serve_audit.clear(resolved)


def summarize(rows):
    sides = []
    for side in range(2):
        serves = [row for row in rows if row["server"] == side]
        sides.append(
            dict(
                wins=sum(row["winner"] == side for row in rows),
                serves=len(serves),
                serve_contacts=sum(row[f"hits{side}"] > 0 for row in serves),
                serves_over_net=sum(row["serve_over_net"] for row in serves),
                high_serves=sum(row["high_serve"] for row in serves),
                legal_hits=sum(row[f"hits{side}"] for row in rows),
                shots_over_net=sum(row[f"crossings{side}"] for row in rows),
                returns_over_net=sum(row[f"crossings{side}"] for row in rows)
                - sum(row["serve_over_net"] for row in serves),
                incoming_shots=sum(row[f"crossings{1 - side}"] for row in rows),
                low_root_rallies=sum(row[f"low_root{side}"] for row in rows),
                recovery_rallies=sum(row[f"recovery_steps{side}"] > 0 for row in rows),
                unstable_recovery_rallies=sum(row[f"unstable_steps{side}"] > 0 for row in rows),
                recovery_steps=sum(row[f"recovery_steps{side}"] for row in rows),
                unstable_recovery_steps=sum(row[f"unstable_steps{side}"] for row in rows),
                late_recovery_rallies=sum(row[f"late_window{side}"] for row in rows),
                late_low_root_rallies=sum(row[f"late_low_root{side}"] for row in rows),
                winning_serves=sum(row["serve_over_net"] and row["winner"] == side for row in serves),
            )
        )
    return sides


def configure_stances(cfg, groups):
    """Apply each matchup's own-player reset range via the original Isaac Lab event."""
    def reset_grouped(env, env_ids, asset_cfg, velocity_range, reset_function, pose_ranges, courts_per_group):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        group_ids = torch.div(env_ids, courts_per_group, rounding_mode="floor")
        for group, pose_range in enumerate(pose_ranges):
            selected = env_ids[group_ids == group]
            if selected.numel() > 0:
                reset_function(env, selected, pose_range=pose_range, velocity_range=velocity_range, asset_cfg=asset_cfg)

    for side in (0, 1):
        overrides = [mirrored_stance(pair[side], side) for pair in groups]
        if not any(overrides):
            continue
        event = getattr(cfg.events, f"reset_player_{side}_root")
        defaults = event.params.pop("pose_range")
        event.params.update(
            reset_function=event.func,
            pose_ranges=[{**defaults, **override} for override in overrides],
            courts_per_group=args.num_envs,
        )
        event.func = reset_grouped


@torch.inference_mode()
def main():
    cfg = DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = args.num_envs * len(matches)
    if args.plain_floor:
        cfg.scene.terrain.visual_material = None
    cfg.seed = args.seed
    if args.device is not None:
        cfg.sim.device = args.device
    configure_stances(cfg, stance_profiles)
    env = MeasuredEnv(cfg)
    if args.describe_layout:
        try:
            observations, _ = env.reset()
            action_terms = [env.action_manager.get_term(f"player_{side}") for side in range(2)]
            order = [term._joint_names for term in action_terms]
            if order[0] != order[1] or observations["player_0"].shape[1] != 120:
                raise ValueError("The recovery head requires the official symmetric 120-D observation layout.")
            payload = {"joints": order[0], "drop_x": cfg.events.reset_shuttle_pose.params["canonical_position"][0]}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        finally:
            env.close()
        return
    columns = [
        "court", "rally", "server", "winner", "high_serve", "double_hit", "serve_over_net",
        "hits0", "hits1", "crossings0", "crossings1", "low_root0", "low_root1",
        "recovery_steps0", "recovery_steps1", "unstable_steps0", "unstable_steps1",
        "late_window0", "late_window1", "late_low_root0", "late_low_root1",
    ]
    if env.serve_audit is not None:
        columns.extend(env.serve_audit.fields)
    audit_class = FlightAudit if args.audit_flight else ReceiveAudit
    receive_audit = audit_class(env) if args.audit_receive or args.audit_flight else None
    if receive_audit is not None:
        columns.extend(receive_audit.fields)
    rows = []
    completed = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    courts = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    steps = 0
    try:
        obs, _ = env.reset()
        server = env.next_hitter.clone()
        paths = {path for _, first, second in matches for path in (first, second)}
        policies = {path: torch.jit.load(str(path), map_location=env.device).eval() for path in paths}
        needs_racket = any(126 in dims for dims in observation_dims)
        if needs_racket:
            shuttle = SceneEntityCfg("shuttle")
            rackets = [SceneEntityCfg(f"robot_{side}", body_names="racket_sweet_spot") for side in (0, 1)]
            for entity in (shuttle, *rackets):
                entity.resolve(env.scene)
        batches = [
            (slice(index * args.num_envs, (index + 1) * args.num_envs), (policies[first], policies[second]), dims)
            for index, ((_, first, second), dims) in enumerate(zip(matches, observation_dims))
        ]
        for steps in range(1, args.max_control_steps + 1):
            if not simulation_app.is_running():
                break
            if receive_audit is not None:
                receive_audit.record(server)
            standard = [obs[f"player_{side}"] for side in (0, 1)]
            if needs_racket:
                inputs = [torch.cat((base, observed_racket_state(env, racket, shuttle)), dim=1)
                          for base, racket in zip(standard, rackets)]
            else:
                inputs = standard
            action = torch.cat([
                torch.cat([policy(values[group, :dim]) for policy, values, dim in zip(players, inputs, dims)], dim=1)
                for group, players, dims in batches
            ])
            obs, info = env.step(action)
            resolved = info["rally_resolved"]
            keep = resolved & (completed < args.num_rallies)
            if bool(keep.any()):
                completed += keep.long()
                fields = torch.column_stack((
                    courts, completed, server, info["rally_winner"], info["serve_height_fault"],
                    info["double_hit_fault"], env._serve_crossed, env._legal_hits, env._over_net, env._low_root,
                    env._post_hit_steps, env._post_hit_unstable_steps,
                    env._late_window, env._late_low_root,
                ))
                if env.serve_audit is not None:
                    fields = torch.cat((fields, env.serve_audit.columns()), dim=1)
                if receive_audit is not None:
                    fields = torch.cat((fields, receive_audit.columns()), dim=1)
                rows.extend(dict(zip(columns, row)) for row in fields[keep].tolist())
            server.copy_(torch.where(resolved, env.next_hitter, server))
            env.clear_measurements(resolved)
            if receive_audit is not None:
                receive_audit.clear(resolved)
            if bool((completed >= args.num_rallies).all()):
                break
            if steps % 100 == 0:
                print(f"[MATCH] step={steps} rallies={int(completed.sum())}/{env.num_envs * args.num_rallies}", flush=True)
    finally:
        env.close()

    groups = [[] for _ in matches]
    for row in rows:
        group, row["court"] = divmod(row["court"], args.num_envs)
        groups[group].append(row)
    for (output, first, second), group_rows, profiles in zip(matches, groups, stance_profiles):
        output.mkdir(parents=True, exist_ok=True)
        with (output / "rallies.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(group_rows)
        result = dict(
            checkpoints=[first.name, second.name],
            seed=args.seed,
            courts=args.num_envs,
            requested=args.num_rallies * args.num_envs,
            completed=len(group_rows),
            control_steps=steps,
            recovery_window_s=0.60,
            stances=profiles,
            double_hits=sum(row["double_hit"] for row in group_rows),
            per_side=summarize(group_rows),
        )
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[RESULT] {output}: {json.dumps(result)}", flush=True)
    if len(rows) != args.num_rallies * args.num_envs * len(matches):
        raise RuntimeError("Evaluation ended before the requested number of rallies.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
