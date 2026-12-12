"""Train a recovery-only PPO residual against the official sample opponent."""

import argparse
import copy
import sys
from pathlib import Path


parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--guarded-model", required=True, type=Path)
parser.add_argument("--opponent-model", required=True, type=Path)
parser.add_argument("--iterations", default=60, type=int)
parser.add_argument("--strength", default=0.65, type=float)
parser.add_argument("--practice-feedback", action="store_true",
                    help="Train balance during late outgoing flight and while waiting for incoming shots.")
options, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]

import torch
from torch import nn
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from guarded_recovery_policy import canonical_ball
from measure_match import (
    DualAgentBadmintonEnvCfg,
    MeasuredEnv,
    args,
    configure_stances,
    simulation_app,
    stance_profiles,
)


def recovery_observation(obs: torch.Tensor) -> torch.Tensor:
    state = obs[:, 42:97]
    previous_action = obs[:, 97:120].clamp(-3.0, 3.0)
    ball = canonical_ball(obs)
    return torch.cat((state, previous_action, ball), dim=1)


class LearnedRecoveryPolicy(nn.Module):
    def __init__(self, guarded, actor, normalizer, strength):
        super().__init__()
        self.guarded = guarded
        self.actor = actor
        self.normalizer = normalizer
        self.strength = strength

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        state = self.normalizer(recovery_observation(observations))
        residual = self.actor(state).clamp(-1.25, 1.25)
        return self.guarded(observations) + self.strength * self.guarded.recovery_gate(observations) * residual


class RecoveryMatches(VecEnv):
    def __init__(self, env, base, opponent, strength, practice_feedback):
        self.env = env
        self.cfg = env.cfg
        self.device = env.device
        self.num_envs = env.num_envs
        self.num_actions = 23
        self.max_episode_length = 1600
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.court = torch.arange(self.num_envs, device=self.device)
        self.side = (self.court >= self.num_envs // 2).long()
        self.robots = [env.scene[f"robot_{side}"] for side in range(2)]
        self.base = base
        self.opponent = opponent
        self.strength = strength
        self.practice_feedback = practice_feedback
        self.obs, _ = env.reset()

    def policy_obs(self):
        return torch.where(self.side[:, None] == 0, self.obs["player_0"], self.obs["player_1"])

    def get_observations(self):
        return TensorDict({"policy": recovery_observation(self.policy_obs())}, batch_size=[self.num_envs])

    def step(self, action):
        obs = self.policy_obs()
        gate = self.base.recovery_gate(obs)
        command = self.base(obs) + self.strength * gate * action.clamp(-1.25, 1.25)
        first = torch.where(self.side[:, None] == 0, command, self.opponent(self.obs["player_0"]))
        second = torch.where(self.side[:, None] == 1, command, self.opponent(self.obs["player_1"]))
        hit_before = self.env._legal_hits[self.court, self.side] > 0
        fell_before = self.env._low_root[self.court, self.side].clone()
        steps_before = self.env._post_hit_unstable_steps[self.court, self.side].clone()
        if self.practice_feedback:
            crossings_before = self.env._over_net[self.court, self.side].clone()
            late_fall_before = self.env._late_low_root[self.court, self.side].clone()
        self.obs, info = self.env.step(torch.cat((first, second), dim=1))
        done = info["rally_resolved"]
        self.episode_length_buf = torch.where(done, 0, self.episode_length_buf + 1)
        hit = self.env._legal_hits[self.court, self.side] > 0
        fell = self.env._low_root[self.court, self.side] & ~fell_before
        unstable = (self.env._post_hit_unstable_steps[self.court, self.side] - steps_before).float() / 20
        height = self.policy_obs()[:, 4]
        gravity = self.policy_obs()[:, 50]
        low_cost = ((0.64 - height) / 0.13).clamp(0, 1).square()
        tilt_cost = ((1 + gravity) / 0.30).clamp(0, 1)
        reward = (hit & ~done).float() * (0.045 - 0.13 * low_cost - 0.08 * tilt_cost)
        reward -= 2.5 * (hit & fell).float() + 0.16 * unstable
        reward += 0.2 * (hit & ~hit_before).float()
        reward += 0.75 * (done & (info["rally_winner"] == self.side)).float()
        reward -= 2.0 * (done & info["double_hit_fault"] & (info["rally_winner"] != self.side)).float()
        if self.practice_feedback:
            active = gate[:, 0] > 0.05
            late_fell = self.env._late_low_root[self.court, self.side] & ~late_fall_before
            net_crossed = (self.env._over_net[self.court, self.side] - crossings_before).float()
            reward += (active & ~done).float() * (0.07 - 0.17 * low_cost - 0.09 * tilt_cost)
            reward -= 2.0 * (fell & active).float() + 1.5 * late_fell.float()
            reward += 1.1 * net_crossed
        self.env.clear_measurements(done)
        return self.get_observations(), reward, done.long(), {}


def main():
    if len(stance_profiles) != 2:
        raise ValueError("Recovery training requires the same matchup with the players swapped.")
    cfg = DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = 2 * args.num_envs
    cfg.seed = args.seed
    if args.device is not None:
        cfg.sim.device = args.device
    if args.plain_floor:
        cfg.scene.terrain.visual_material = None
    configure_stances(cfg, stance_profiles)
    env = MeasuredEnv(cfg)
    try:
        device = env.device
        base = torch.jit.load(str(options.guarded_model), map_location=device).eval()
        opponent = torch.jit.load(str(options.opponent_model), map_location=device).eval()
        learner_env = RecoveryMatches(env, base, opponent, options.strength, options.practice_feedback)
        config = dict(
            num_steps_per_env=24, save_interval=10, obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=dict(class_name="ActorCritic", actor_hidden_dims=[128, 64], critic_hidden_dims=[128, 64],
                        activation="elu", actor_obs_normalization=True, critic_obs_normalization=True,
                        init_noise_std=0.15, noise_std_type="log"),
            algorithm=dict(class_name="PPO", value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.15,
                           entropy_coef=0.001, num_learning_epochs=4, num_mini_batches=4, learning_rate=0.00035,
                           schedule="adaptive", gamma=0.985, lam=0.95, desired_kl=0.012, max_grad_norm=1.0),
        )
        runner = OnPolicyRunner(learner_env, config, log_dir=str(args.output), device=device)
        actor = runner.alg.policy
        last = [layer for layer in actor.actor.modules() if isinstance(layer, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        runner.learn(options.iterations)
        frozen = torch.jit.load(str(options.guarded_model), map_location="cpu").eval()
        policy = LearnedRecoveryPolicy(frozen, copy.deepcopy(actor.actor).cpu(),
                                       copy.deepcopy(actor.actor_obs_normalizer).cpu(), options.strength).eval()
        script = torch.jit.script(policy)
        torch.jit.save(script, str(args.output / "learned_recovery.pt"))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
