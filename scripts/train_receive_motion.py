"""Learn the footwork needed to reach a target with the real course actuators."""

import argparse
import copy
import json
import sys
from pathlib import Path
from time import monotonic

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--vendor", type=Path, required=True)
parser.add_argument("--layout", type=Path, required=True)
parser.add_argument("--updates", type=int, default=200)
parser.add_argument("--wall-minutes", type=int, default=60)
local, extra = parser.parse_known_args()
sys.argv = [sys.argv[0], *extra]

import measure_match as match
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from calibrate_receiving_legs import leg_mapping
from receive_motion_actor import MotionActor, calibrated_gait, gait_observation


class ReachEnv(match.DualAgentBadmintonEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.robots = [self.scene[f"robot_{s}"] for s in (0, 1)]
        self.ids = torch.arange(self.num_envs, device=self.device)
        self.walker = self.ids % 2
        self.sign = (1 - 2 * self.walker).float()
        self.target = torch.zeros((self.num_envs, 2), device=self.device)
        self.start = torch.zeros_like(self.target)
        self.width = 0.46
        self.max_distance = 0.93

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, "walker"):
            return
        roots = torch.stack([r.data.root_pos_w - self.scene.env_origins for r in self.robots], dim=1)
        initial = roots[env_ids, self.walker[env_ids], :2] * self.sign[env_ids, None]
        sample = torch.rand((len(env_ids), 2), device=self.device)
        offset = torch.cat((0.28 + (self.max_distance - 0.28) * sample[:, :1],
                            self.width * (2.0 * sample[:, 1:] - 1.0)), dim=1)
        self.start[env_ids] = initial
        self.target[env_ids] = initial + offset
        # The robot dynamics remain the course dynamics; a high shuttle keeps
        # the normal rally reset from interrupting a short stepping drill.
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = self.scene.env_origins[env_ids]
        state[:, 0] += self.sign[env_ids] * 2.55
        state[:, 2] += 19.0
        state[:, 3] = 1.0
        self._shuttle.write_root_state_to_sim(state, env_ids=env_ids)
        self.prev_shuttle_pos_w[env_ids] = state[:, :3]
        self.curr_shuttle_pos_w[env_ids] = state[:, :3]


class TrainWalk(VecEnv):
    def __init__(self, env, vendor, idx, scale, offsets):
        self.env = env
        self.cfg, self.device, self.num_envs = env.cfg, env.device, env.num_envs
        self.num_actions, self.max_episode_length = 12, 72
        self.episode_length_buf = torch.zeros(env.num_envs, device=self.device, dtype=torch.long)
        self.min_dist = torch.full((env.num_envs,), 8.0, device=self.device)
        self.vendor, self.idx, self.scale, self.offsets = vendor, idx, scale, offsets
        self.observations, _ = env.reset()
        self.stats = torch.zeros(7, device=self.device)

    def raw(self):
        return torch.where(self.env.walker[:, None] == 0, self.observations["player_0"], self.observations["player_1"])

    def features(self, obs):
        t = self.episode_length_buf.float() * self.env.step_dt
        return gait_observation(obs, self.env.target - obs[:, 2:4], t[:, None], self.idx, self.scale, self.offsets)

    def get_observations(self):
        return TensorDict({"policy": self.features(self.raw())}, batch_size=[self.num_envs])

    def step(self, residual):
        obs = self.raw()
        before = torch.linalg.vector_norm(self.env.target - obs[:, 2:4], dim=1)
        input = self.features(obs)
        base = calibrated_gait(self.vendor(input[:, :47]), obs, self.idx, self.scale, self.offsets)
        legs = base + 0.50 * residual.clamp(-2, 2)
        commands = torch.zeros_like(obs[:, 97:120]).index_copy(1, self.idx, legs)
        control = torch.cat(tuple(torch.where((self.env.walker == s)[:, None], commands, 0.0) for s in (0, 1)), dim=1)
        self.observations, info = self.env.step(control)
        self.episode_length_buf += 1
        now = self.raw()
        distance = torch.linalg.vector_norm(self.env.target - now[:, 2:4], dim=1)
        self.min_dist = torch.minimum(distance, self.min_dist)
        upright = ((-now[:, 50] - 0.49) / 0.50).clamp(0, 1)
        fell = (now[:, 4] < 0.44) | (now[:, 50] > -0.48)
        expired = self.episode_length_buf >= self.max_episode_length
        ended = fell | expired | info["rally_resolved"]
        reached = expired & (distance <= 0.25) & ~fell
        close = torch.exp(-distance / 0.34)
        reward = 4.2 * (before - distance).clamp(-0.15, 0.15) + 0.13 * close + 0.047 * upright
        reward += 2.2 * reached.float() - 3.6 * fell.float()
        reward -= 0.025 * residual.square().mean(dim=1)
        forward = now[:, 2] - self.env.start[:, 0]
        self.stats += torch.stack(tuple(value.sum() for value in (
            ended.float(), (ended & fell).float(), reached.float(), distance * ended,
            self.min_dist * ended, forward * ended, (expired & (self.min_dist < 0.36) & ~fell).float(),
        )))
        if bool(ended.any()):
            env_ids = ended.nonzero(as_tuple=False).flatten()
            self.env._reset_idx(env_ids)
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.observations = self.env.observation_manager.compute(update_history=True)
            self.episode_length_buf.masked_fill_(ended, 0)
            self.min_dist.masked_fill_(ended, 8.0)
        return self.get_observations(), reward, ended.long(), {}


def main():
    cfg = match.DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = match.args.num_envs
    cfg.scene.terrain.visual_material = None
    cfg.seed, cfg.sim.device = match.args.seed, match.args.device
    match.configure_stances(cfg, match.stance_profiles)
    env = ReachEnv(cfg)
    out = match.args.output
    out.mkdir(parents=True, exist_ok=True)
    try:
        idx, scale = leg_mapping(local.layout)
        offsets = torch.tensor([0.0, 0.0, 0.0, 0.0, -0.05, 0.0]).repeat(2)
        vendor = torch.jit.load(str(local.vendor), map_location=env.device).eval()
        train = TrainWalk(env, vendor, idx.to(env.device), scale.to(env.device), offsets.to(env.device))
        with torch.inference_mode():
            for _ in range(78):
                train.step(torch.zeros((env.num_envs, 12), device=env.device))
        print("[MOTION] Base stepping " + json.dumps(train.stats.tolist()), flush=True)
        train.stats.zero_()
        params = dict(
            num_steps_per_env=24, save_interval=30, obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=dict(class_name="ActorCritic", actor_hidden_dims=[160, 96], critic_hidden_dims=[160, 96],
                        activation="elu", actor_obs_normalization=True, critic_obs_normalization=True,
                        init_noise_std=0.22, noise_std_type="log"),
            algorithm=dict(class_name="PPO", value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                           entropy_coef=0.002, num_learning_epochs=4, num_mini_batches=4, learning_rate=0.0004,
                           schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.015, max_grad_norm=1.0),
        )
        runner = OnPolicyRunner(train, params, log_dir=str(out), device=env.device)
        policy = runner.alg.policy
        last = [layer for layer in policy.actor.modules() if isinstance(layer, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        cpu_vendor = torch.jit.load(str(local.vendor), map_location="cpu").eval()
        elapsed = monotonic()
        done = 0
        while done < local.updates and monotonic() - elapsed < 60 * local.wall_minutes:
            env.width = 0.46 if done < 60 else 0.72
            env.max_distance = 0.93 if done < 60 else 1.28
            count = min(20, local.updates - done)
            runner.learn(count)
            done += count
            with torch.inference_mode():
                model = MotionActor(cpu_vendor, copy.deepcopy(policy.actor).cpu(),
                                    copy.deepcopy(policy.actor_obs_normalizer).cpu(), idx, scale, offsets).eval()
                torch.jit.save(torch.jit.script(model), str(out / "motion.tmp"))
                (out / "motion.tmp").replace(out / f"motion_{done:04d}.pt")
            stats = {"updates": done, "stats": train.stats.tolist(), "elapsed_s": round(monotonic() - elapsed)}
            with (out / "motion.jsonl").open("a") as file:
                file.write(json.dumps(stats) + "\n")
            print("[MOTION] " + json.dumps(stats), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        match.simulation_app.close()
