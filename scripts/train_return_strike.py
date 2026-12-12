"""Learn direction and lift with feasible incoming shots before full matches."""

import train_return_curriculum as base
import torch


class ReachableShotEnv(base.CurriculumEnv):
    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, "receivers"):
            return
        mask = (self.bin[env_ids] == 1) & (torch.rand(len(env_ids), device=self.device) < 0.77)
        fed = env_ids[mask]
        if not fed.numel():
            return
        start = self._shuttle.data.root_pos_w[fed] - self.scene.env_origins[fed]
        velocity = self._shuttle.data.root_lin_vel_w[fed].clone()
        sign = self.sign[fed, None]
        start[:, :2] *= sign
        velocity[:, :2] *= sign
        hit_height = 0.85
        found = torch.zeros(len(fed), device=self.device, dtype=torch.bool)
        target = start.clone()
        gravity = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        for _ in range(38):
            midpoint = velocity + 0.01 * (gravity - 0.21195 * velocity.norm(dim=1, keepdim=True) * velocity)
            end = start + 0.02 * midpoint
            crossing = ~found & (start[:, 2] >= hit_height) & (end[:, 2] <= hit_height)
            alpha = ((start[:, 2:3] - hit_height) / (start[:, 2:3] - end[:, 2:3]).clamp_min(1e-6)).clamp(0, 1)
            target = torch.where(crossing[:, None], torch.lerp(start, end, alpha), target)
            found |= crossing
            velocity = velocity + 0.02 * (gravity - 0.21195 * midpoint.norm(dim=1, keepdim=True) * midpoint)
            start = end
        aligned = target[:, :2] - torch.tensor([0.79, -0.29], device=self.device)
        aligned += 0.20 * (torch.rand_like(aligned) - 0.5)
        aligned[:, 0].clamp_(-5.45, -0.75)
        aligned[:, 1].clamp_(-2.30, 2.30)
        for side, robot in enumerate(self._tracked_robots):
            take = found & (self.receivers[fed] == side)
            ids = fed[take]
            if ids.numel():
                pose = robot.data.root_pose_w[ids].clone()
                pose[:, :2] = aligned[take] * sign[take] + self.scene.env_origins[ids, :2]
                robot.write_root_pose_to_sim(pose, env_ids=ids)


class StrokeTraining(base.Training):
    def step(self, sampled):
        contacted = self.env.raw_contact.clone()
        data, reward, ended, extra = super().step(sampled)
        strike = self.env.raw_contact & ~contacted & ~ended.bool()
        local = self.env._shuttle.data.root_pos_w - self.env.scene.env_origins
        forward = self.env.sign * self.env.shot_velocity[:, 0]
        vertical = self.env.shot_velocity[:, 2]
        distance = (-local[:, 0] * self.env.sign).clamp(0.1, 5.0)
        speed_decay = (0.21195 * self.env.shot_velocity.norm(dim=1)).clamp(0.05, 5)
        flight = torch.expm1((distance * speed_decay / forward.clamp_min(0.35)).clamp(0, 2.1)) / speed_decay
        estimated_net_z = local[:, 2] + vertical * distance / forward.clamp_min(0.35) - 4.905 * flight.square()
        clearance = ((estimated_net_z - 0.72) / 1.0).clamp(0, 1)
        direction = (forward / 6.0).clamp(0, 1)
        reward += strike.float() * 3.6 * direction * clearance
        return data, reward, ended, extra


def stages(updates):
    if updates < 290:
        return 0.54, 0.43, 0.08
    if updates < 350:
        return 0.74, 0.36, 0.10
    return 0.95, 0.29, 0.16


if __name__ == "__main__":
    base.Training = StrokeTraining
    base.CurriculumEnv = ReachableShotEnv
    base.stage_for = stages
    try:
        base.main()
    finally:
        base.match.simulation_app.close()
