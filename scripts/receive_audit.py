"""Measure the receiver's posture and closest racket approach in official play."""

import torch


class ReceiveAudit:
    fields = ("receiver_unstable_before_contact", "receiver_min_gap_mm")

    def __init__(self, env):
        self.env = env
        self.robots = [env.scene[f"robot_{side}"] for side in range(2)]
        self.rackets = [robot.find_bodies("racket_sweet_spot")[0][0] for robot in self.robots]
        self.unstable = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.min_gap = torch.full((env.num_envs,), 100.0, device=env.device)

    def record(self, server):
        env = self.env
        position = env._shuttle.data.root_pos_w
        for side, (robot, racket) in enumerate(zip(self.robots, self.rackets)):
            before = (server != side) & (env._legal_hits[:, side] == 0)
            height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
            tilted = robot.data.projected_gravity_b[:, 2] > -0.70710678
            self.unstable |= before & ((height < 0.55) | tilted)
            gap = torch.linalg.vector_norm(robot.data.body_pos_w[:, racket] - position, dim=1)
            self.min_gap = torch.where(before & env._serve_crossed, torch.minimum(gap, self.min_gap), self.min_gap)

    def columns(self):
        return torch.column_stack((self.unstable.long(), (1000 * self.min_gap).round().long()))

    def clear(self, resolved):
        self.unstable.masked_fill_(resolved, False)
        self.min_gap.masked_fill_(resolved, 100.0)
