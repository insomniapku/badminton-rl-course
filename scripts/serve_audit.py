"""Record why opening shots miss without changing the official simulation."""

import torch
from isaaclab.utils.math import quat_apply


class ServeAudit:
    fields = (
        "opening_x_mm", "opening_y_mm", "opening_yaw_mrad", "opening_tip_gap_mm",
        "opening_nearest_ball_z_mm", "opening_vx_mm_s", "opening_vz_mm_s",
    )

    def __init__(self, env):
        self.env = env
        self.robots = [env.scene[f"robot_{side}"] for side in range(2)]
        self.tips = [robot.find_bodies("racket_sweet_spot")[0][0] for robot in self.robots]
        self.server = torch.zeros_like(env.next_hitter)
        self.recorded = torch.zeros_like(env.rally_resolved)
        self.root = torch.zeros((env.num_envs, 3), device=env.device)
        self.min_gap = torch.full_like(self.root[:, 0], 100.0)
        self.nearest_z = torch.zeros_like(self.min_gap)
        self.launch = torch.zeros_like(self.root[:, :2])
        self.launch_measured = torch.zeros_like(self.recorded)

    def record(self, active, new_hit):
        env = self.env
        fresh = active & ~self.recorded
        self.server.copy_(torch.where(fresh, env.next_hitter, self.server))
        self.recorded |= fresh
        sign = 1 - 2 * self.server
        origins = env.scene.env_origins
        ball = env._shuttle.data.root_pos_w
        z = ball[:, 2] - origins[:, 2]
        legal_window = active & (env.last_hitter < 0) & (z <= env.cfg.max_serve_height) & (z > 0.03)
        for side, robot in enumerate(self.robots):
            fresh_side = fresh & (self.server == side)
            self.root[:, :2] = torch.where(fresh_side[:, None], sign[:, None] * (robot.data.root_pos_w - origins)[:, :2], self.root[:, :2])
            forward = torch.zeros_like(ball)
            forward[:, 0] = 1.0
            heading = quat_apply(robot.data.root_quat_w, forward)[:, :2] * sign[:, None]
            self.root[:, 2] = torch.where(fresh_side, torch.atan2(heading[:, 1], heading[:, 0]), self.root[:, 2])
            gap = torch.linalg.vector_norm(robot.data.body_pos_w[:, self.tips[side]] - ball, dim=-1)
            nearer = legal_window & (self.server == side) & (gap < self.min_gap)
            self.min_gap.copy_(torch.where(nearer, gap, self.min_gap))
            self.nearest_z.copy_(torch.where(nearer, z, self.nearest_z))
        outgoing = new_hit & (self.server == env.last_hitter) & ~self.launch_measured
        velocity = env._shuttle.data.root_lin_vel_w
        self.launch[:, 0] = torch.where(outgoing, sign * velocity[:, 0], self.launch[:, 0])
        self.launch[:, 1] = torch.where(outgoing, velocity[:, 2], self.launch[:, 1])
        self.launch_measured |= outgoing

    def columns(self):
        return torch.column_stack((self.root, self.min_gap, self.nearest_z, self.launch)).mul(1000).round().long()

    def clear(self, resolved):
        self.recorded.masked_fill_(resolved, False)
        self.min_gap.masked_fill_(resolved, 100.0)
        self.nearest_z.masked_fill_(resolved, 0.0)
        self.launch.masked_fill_(resolved[:, None], 0.0)
        self.launch_measured.masked_fill_(resolved, False)
