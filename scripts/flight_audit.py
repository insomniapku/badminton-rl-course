"""Record incoming trajectories for the receiving replay curriculum."""

import torch

from receive_audit import ReceiveAudit


class FlightAudit(ReceiveAudit):
    fields = ReceiveAudit.fields + (
        "receiver_closest_dx_mm", "receiver_closest_dy_mm", "receiver_closest_dz_mm",
        "incoming_x_at_105cm_mm", "incoming_y_at_105cm_mm",
        "receiver_x_at_105cm_mm", "receiver_y_at_105cm_mm",
        "return_vx_mm_s", "return_vy_mm_s", "return_vz_mm_s", "return_sample_height_mm",
        "incoming_vx_at_105cm_mm_s", "incoming_vy_at_105cm_mm_s", "incoming_vz_at_105cm_mm_s",
        "incoming_sample_height_mm",
    )

    def __init__(self, env):
        super().__init__(env)
        self.ij = torch.arange(env.num_envs, device=env.device)
        self.delta = torch.zeros((env.num_envs, 3), device=env.device)
        self.arrival = torch.full((env.num_envs, 4), 100.0, device=env.device)
        self.return_sample = torch.full((env.num_envs, 4), 100.0, device=env.device)
        self.arrival_motion = torch.full((env.num_envs, 4), 100.0, device=env.device)

    def record(self, server):
        old_gap = self.min_gap.clone()
        super().record(server)
        receiver = 1 - server
        sign = (1 - 2 * receiver).float()[:, None]
        shuttle = self.env.scene["shuttle"]
        ball = shuttle.data.root_pos_w
        tip = torch.stack(tuple(robot.data.body_pos_w[:, index] for robot, index
                                in zip(self.robots, self.rackets)), dim=1)[self.ij, receiver]
        difference = ball - tip
        difference[:, :2] *= sign
        self.delta = torch.where((self.min_gap < old_gap)[:, None], difference, self.delta)
        xyz = ball - self.env.scene.env_origins
        velocity = shuttle.data.root_lin_vel_w
        arrival = (self.env._serve_crossed & (self.env._legal_hits[self.ij, receiver] == 0)
                   & (xyz[:, 2] <= 1.05) & (velocity[:, 2] < 0)
                   & (self.arrival[:, 0] == 100.0))
        roots = torch.stack(tuple(robot.data.root_pos_w for robot in self.robots), dim=1)
        receiver_root = roots[self.ij, receiver] - self.env.scene.env_origins
        arrival_state = torch.cat((xyz[:, :2], receiver_root[:, :2]), dim=1) * sign
        self.arrival = torch.where(arrival[:, None], arrival_state, self.arrival)
        canonical_speed = torch.cat((velocity[:, :2] * sign, velocity[:, 2:3]), dim=1)
        motion = torch.cat((canonical_speed, xyz[:, 2:3]), dim=1)
        self.arrival_motion = torch.where(arrival[:, None], motion, self.arrival_motion)
        observed_return = (self.env._serve_crossed & (self.env._legal_hits[self.ij, receiver] > 0)
                           & (self.return_sample[:, 3] == 100.0))
        shot = torch.cat((canonical_speed, xyz[:, 2:3]), dim=1)
        self.return_sample = torch.where(observed_return[:, None], shot, self.return_sample)

    def columns(self):
        return torch.cat((super().columns(), self.delta.mul(1000).round().long(),
                          self.arrival.mul(1000).round().long(), self.return_sample.mul(1000).round().long(),
                          self.arrival_motion.mul(1000).round().long()), dim=1)

    def clear(self, resolved):
        super().clear(resolved)
        self.delta.masked_fill_(resolved[:, None], 0.0)
        self.arrival.masked_fill_(resolved[:, None], 100.0)
        self.return_sample.masked_fill_(resolved[:, None], 100.0)
        self.arrival_motion.masked_fill_(resolved[:, None], 100.0)
