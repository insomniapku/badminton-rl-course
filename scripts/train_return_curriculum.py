"""Train on a progression from a known successful stroke to live opposing serves."""

import argparse
import copy
import json
import sys
from pathlib import Path
from time import monotonic

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--serve", required=True, type=Path)
parser.add_argument("--ready", required=True, type=Path)
parser.add_argument("--profile", required=True, type=Path)
parser.add_argument("--updates", type=int, default=850)
parser.add_argument("--wall-minutes", type=int, default=290)
parser.add_argument("--resume-state", type=Path)
local, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]

import measure_match as match
import torch
from isaaclab.managers import SceneEntityCfg
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from return_curriculum_actor import CurriculumActor, ReturnPrior, observed_racket_state, puck_features


class CurriculumEnv(match.MeasuredEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ids = torch.arange(self.num_envs, device=self.device)
        self.receivers = self.ids % 2
        self.sign = (1 - 2 * self.receivers).float()
        self.bin = torch.zeros_like(self.receivers)
        self.strength = 0.25
        self.easy_fraction = 0.65
        self.live_fraction = 0.0
        self.shot_velocity = torch.zeros((self.num_envs, 3), device=self.device)
        self.raw_contact = torch.zeros_like(self.rally_resolved)
        self.racket = [SceneEntityCfg(f"robot_{s}", body_names="racket_sweet_spot") for s in (0, 1)]
        for cfg in self.racket:
            cfg.resolve(self.scene)
        self.shuttle_cfg = SceneEntityCfg("shuttle")

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, "receivers"):
            return
        side = self.receivers[env_ids]
        sign = self.sign[env_ids, None]
        sample = torch.rand((len(env_ids), 9), device=self.device)
        live = sample[:, 0] < self.live_fraction
        easy = (sample[:, 0] >= self.live_fraction) & (sample[:, 0] < self.live_fraction + self.easy_fraction)
        self.bin[env_ids] = torch.where(live, 2, torch.where(easy, 0, 1))

        spread = 2.0 * sample[:, 1:] - 1.0
        strength = self.strength
        time = 0.60 + 0.13 * strength * spread[:, 0:1]
        terminal = torch.tensor([-2.55, 0.0, 0.81], device=self.device) + strength * spread[:, 1:4] * torch.tensor(
            [0.77, 0.76, 0.25], device=self.device
        )
        vel = torch.cat((-(0.21 + strength * (2.45 + spread[:, 4:5])),
                         strength * 0.52 * spread[:, 5:6], -4.05 + strength * 0.58 * spread[:, 6:7]), dim=1)
        step = time / 24.0
        gravity = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        local = terminal
        drag = 0.00110 / 0.00519
        for _ in range(24):
            acceleration = gravity - drag * torch.linalg.vector_norm(vel, dim=1, keepdim=True) * vel
            middle = vel - 0.5 * step * acceleration
            local = local - step * middle
            vel = vel - step * (gravity - drag * torch.linalg.vector_norm(middle, dim=1, keepdim=True) * middle)
        exact = torch.tensor([-2.55, 0.0, 2.2], device=self.device).expand_as(local)
        live_drop = torch.tensor([2.55, 0.0, 2.2], device=self.device).expand_as(local)
        local = torch.where(easy[:, None], exact, torch.where(live[:, None], live_drop, local))
        vel = torch.where((easy | live)[:, None], 0.0, vel)
        local[:, :2] *= sign
        vel[:, :2] *= sign
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = local + self.scene.env_origins[env_ids]
        state[:, 3] = 1
        state[:, 7:10] = vel
        self._shuttle.write_root_state_to_sim(state, env_ids=env_ids)
        self.prev_shuttle_pos_w[env_ids] = state[:, :3]
        self.curr_shuttle_pos_w[env_ids] = state[:, :3]
        self.next_hitter[env_ids] = torch.where(live, 1 - side, side)
        self.last_hitter[env_ids] = torch.where(live, -1, 1 - side)
        self.shot_velocity[env_ids] = 0
        self.raw_contact[env_ids] = False

    def mark_reset(self, done):
        self.clear_measurements(done)
        synthetic = done & (self.bin < 2)
        self._tracked_hitter[synthetic] = 1 - self.receivers[synthetic]

    def _update_rally_result(self):
        young = (self.last_hitter == self.receivers) & (self._tracked_hitter != self.receivers) & ~self.rally_resolved
        first = young & ~self.raw_contact
        self.shot_velocity.copy_(torch.where(first[:, None], self._shuttle.data.root_lin_vel_w, self.shot_velocity))
        self.raw_contact |= first
        super()._update_rally_result()

    def augmented(self, observations):
        state = []
        for i in (0, 1):
            kinematics = observed_racket_state(self, self.racket[i], self.shuttle_cfg)
            state.append(torch.cat((observations[f"player_{i}"], kinematics), dim=1))
        return torch.where(self.receivers[:, None] == 0, state[0], state[1])


class Training(VecEnv):
    def __init__(self, env, frozen_serve, prior, joint_scale):
        self.env = env
        self.cfg, self.device, self.num_envs = env.cfg, env.device, env.num_envs
        self.num_actions, self.max_episode_length = 23, 260
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.frozen_serve, self.prior, self.joint_scale = frozen_serve, prior, joint_scale
        self.obs, _ = env.reset()
        env.mark_reset(torch.ones_like(env.rally_resolved))
        self.own = env.augmented(self.obs)
        self.contact_in_episode = torch.zeros_like(env.rally_resolved)
        self.crossed_in_episode = self.contact_in_episode.clone()
        self.opportunity = self.contact_in_episode.clone()
        self.receiver_body = env.receivers
        self.rows = env.ids
        self.counter = torch.zeros((3, 5), device=self.device, dtype=torch.long)

    def get_observations(self):
        return TensorDict({"policy": puck_features(self.own)}, batch_size=[self.num_envs])

    def step(self, sampled):
        score_bin = self.env.bin.clone()
        our_side = self.receiver_body
        raw = self.own[:, :120]
        previous_gap = torch.linalg.vector_norm(self.own[:, 120:123], dim=1)
        correction = sampled.clamp(-2.0, 2.0) * self.joint_scale
        move = self.prior(raw) + correction
        actions = torch.cat(tuple(torch.where((our_side == s)[:, None], move, self.frozen_serve(self.obs[f"player_{s}"]))
                                  for s in (0, 1)), dim=1)
        hit_before = self.env._legal_hits[self.rows, our_side].clone()
        over_before = self.env._over_net[self.rows, our_side].clone()
        was_low = self.env._low_root[self.rows, our_side].clone()
        self.obs, info = self.env.step(actions)
        self.own = self.env.augmented(self.obs)
        ended = info["rally_resolved"]
        hits = self.env._legal_hits[self.rows, our_side]
        contact = (hits > hit_before) & ~self.contact_in_episode
        crossing = (self.env._over_net[self.rows, our_side] > over_before) & ~self.crossed_in_episode
        self.contact_in_episode |= contact
        self.crossed_in_episode |= crossing
        self.opportunity |= (score_bin < 2) | self.env._serve_crossed
        self.episode_length_buf = torch.where(ended, 0, self.episode_length_buf + 1)

        gap = torch.linalg.vector_norm(self.own[:, 120:123], dim=1)
        near = torch.exp(-gap.square() / 0.18)
        previous_near = torch.exp(-previous_gap.square() / 0.18)
        waiting = (~ended & ~self.contact_in_episode).float()
        upright = (-(self.own[:, 50] + 0.58) / 0.42).clamp(0, 1)
        raised = ((self.own[:, 4] - 0.49) / 0.20).clamp(0, 1)
        fallen = ~was_low & self.env._low_root[self.rows, our_side]
        impulse_x = (self.env.shot_velocity[:, 0] * self.env.sign / 7.0).clamp(0, 1)
        impulse_z = (self.env.shot_velocity[:, 2] / 6.0).clamp(0, 1)
        reward = waiting * (0.11 * near + 0.85 * (near - previous_near) + 0.065 * (upright * raised - 0.62))
        reward += contact.float() * (3.0 + 4.2 * impulse_x * impulse_z + 1.1 * impulse_x)
        reward += 16.0 * crossing.float()
        reward += 2.0 * (ended & self.crossed_in_episode & (info["rally_winner"] == our_side)).float()
        reward -= 1.25 * fallen.float() + 0.009 * correction.square().mean(dim=1)

        for band in range(3):
            selection = ended & (score_bin == band)
            self.counter[band] += torch.stack(tuple(mask.sum() for mask in (
                selection, selection & self.opportunity, selection & self.contact_in_episode,
                selection & self.crossed_in_episode,
                selection & self.crossed_in_episode & (info["rally_winner"] == our_side),
            )))
        self.contact_in_episode &= ~ended
        self.crossed_in_episode &= ~ended
        self.opportunity &= ~ended
        self.env.mark_reset(ended)
        return self.get_observations(), reward, ended.long(), {}


def drop_curve():
    drop, velocity = 2.2, 0.0
    flight = [(drop, velocity)]
    while drop > 0.81:
        v_next = velocity + 0.002 * (-9.81 - (0.00110 / 0.00519) * abs(velocity) * velocity)
        drop += 0.001 * (velocity + v_next)
        velocity = v_next
        flight.append((drop, velocity))
    return torch.tensor(flight[::-1])


def stage_for(updates):
    if updates < 44:
        return 0.26, 0.65, 0.0
    if updates < 115:
        return 0.51, 0.43, 0.06
    if updates < 210:
        return 0.77, 0.32, 0.15
    if updates < 340:
        return 0.97, 0.24, 0.27
    return 1.0, 0.18, 0.46


def main():
    cfg = match.DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = match.args.num_envs
    cfg.scene.terrain.visual_material = None
    cfg.seed, cfg.sim.device = match.args.seed, match.args.device
    match.configure_stances(cfg, match.stance_profiles)
    env = CurriculumEnv(cfg)
    directory = match.args.output
    directory.mkdir(parents=True, exist_ok=True)
    try:
        profile = torch.load(local.profile, weights_only=True)
        serve = torch.jit.load(str(local.serve), map_location="cpu").eval()
        ready = torch.jit.load(str(local.ready), map_location="cpu").eval()
        prior = ReturnPrior(serve, ready, profile["heights"], profile["profile"][:, 5:], drop_curve()).eval()
        # Upper body corrects the stroke. A smaller leg correction can move and stabilize the support base.
        names = env.action_manager.get_term("player_0")._joint_names
        joint_scale = torch.tensor([0.34 if any(key in k for key in ("Hip", "Ankle", "Knee")) else 0.64 for k in names])
        frozen = torch.jit.load(str(local.serve), map_location=env.device).eval()
        train = Training(env, frozen, copy.deepcopy(prior).to(env.device), joint_scale.to(env.device))
        params = dict(
            num_steps_per_env=24, save_interval=24, obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=dict(class_name="ActorCritic", actor_hidden_dims=[256, 128, 64], critic_hidden_dims=[256, 128],
                        activation="elu", actor_obs_normalization=True, critic_obs_normalization=True,
                        init_noise_std=0.27, noise_std_type="log"),
            algorithm=dict(class_name="PPO", value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                           entropy_coef=0.002, num_learning_epochs=4, num_mini_batches=4, learning_rate=0.0004,
                           schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.015, max_grad_norm=1.0),
        )
        runner = OnPolicyRunner(train, params, log_dir=str(directory), device=env.device)
        policy = runner.alg.policy
        last = [layer for layer in policy.actor.modules() if isinstance(layer, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        done = 0
        if local.resume_state:
            infos = runner.load(str(local.resume_state))
            done = int(infos["updates"])
        started = monotonic()
        while done < local.updates and monotonic() - started < local.wall_minutes * 60:
            run_for = min((8 if done == 0 else 20), local.updates - done)
            env.strength, env.easy_fraction, env.live_fraction = stage_for(done)
            runner.learn(run_for)
            done += run_for
            with torch.inference_mode():
                actor = CurriculumActor(serve, prior, copy.deepcopy(policy.actor).cpu(),
                                        copy.deepcopy(policy.actor_obs_normalizer).cpu(), joint_scale).eval()
                candidate = torch.jit.script(actor)
                check = torch.cat((profile["opening_example"], torch.zeros(1, 6)), dim=1)
                torch.testing.assert_close(candidate(check), serve(check[:, :120]), rtol=0, atol=0)
                tmp = directory / "policy.tmp"
                torch.jit.save(candidate, str(tmp))
                tmp.replace(directory / f"receive_{done:04d}.pt")
            runner.save(str(directory / "resume.tmp"), infos={"updates": done})
            (directory / "resume.tmp").replace(directory / "resume.pt")
            stats = train.counter.tolist()
            record = dict(updates=done, elapsed_s=round(monotonic() - started), easy=stats[0],
                          designed=stats[1], live=stats[2], strength=env.strength)
            with (directory / "curriculum.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print("[CURRICULUM] " + json.dumps(record), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        match.simulation_app.close()
