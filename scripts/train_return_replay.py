"""Train a receiver using launch trajectories measured in course matches."""

import argparse
import csv
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--shots-from", nargs="+", required=True, type=Path)
parser.add_argument("--replay-ready-x", type=float, default=-2.38)
parser.add_argument("--replay-ready-y", type=float, default=0.42)
parser.add_argument("--racket-inverse", type=Path)
parser.add_argument("--style-start", type=int, default=0)
parser.add_argument("--align-reward", action="store_true")
options, rest = parser.parse_known_args()
sys.argv = [sys.argv[0], *rest]

import torch
import train_return_coupled as coupled
from isaaclab.utils.math import quat_apply
from receive_motion_actor import ReceiveMotionPolicy


base = coupled.base


def replay_prior(*args):
    indices, _ = coupled.leg_mapping(coupled.options.motion_layout)
    motion = torch.jit.load(str(coupled.options.motion), map_location="cpu").eval()
    prior = coupled.original_prior(*args)
    reach = (0.75, -0.30)
    if options.racket_inverse is not None:
        from export_neural_racket import NeuralRacket

        names = json.loads(coupled.options.motion_layout.read_text())["joints"]
        arm = torch.tensor([names.index(name) for name in (
            "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
        )])
        inverse = torch.jit.load(str(options.racket_inverse), map_location="cpu").eval()
        prior = NeuralRacket(prior, inverse, arm, 1.03, 0.17, 0.97, 7.9, 6.1, -1.3, 0.17, 0.072,
                             (-0.86, 1.22, 1.28, 1.38), 0.49)
        reach = (0.42, 0.32)
    return ReceiveMotionPolicy(prior, motion, indices, options.replay_ready_x, options.replay_ready_y, 0.08, *reach)


def read_arrivals(paths):
    fields = (
        "incoming_x_at_105cm_mm", "incoming_y_at_105cm_mm", "incoming_sample_height_mm",
        "incoming_vx_at_105cm_mm_s", "incoming_vy_at_105cm_mm_s", "incoming_vz_at_105cm_mm_s",
    )
    shots = set()
    for root in paths:
        for path in sorted(root.glob("*/rallies.csv")):
            side = int(path.parent.name[-1])
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if fields[-1] not in row or int(row["server"]) != 1 - side or row["serve_over_net"] != "1":
                        continue
                    x, y, z, vx, vy, vz = (int(row[field]) for field in fields)
                    on_court = -5750 < x < -90 and abs(y) < 2760
                    measured = 820 < z <= 1050 and -10500 < vx < -180 and -8500 < vz < -140
                    if on_court and measured:
                        shots.add((x, y, z, vx, vy, vz))
    if len(shots) < 12:
        raise ValueError(f"Need at least 12 valid measured shots, found {len(shots)}")
    return torch.tensor(sorted(shots), dtype=torch.float32).div_(1000.0)


class ReplayEnv(base.CurriculumEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.arrivals = read_arrivals(options.shots_from).to(self.device)
        grip = (0.42, 0.32) if options.racket_inverse is not None else (0.70, -0.30)
        self.grip = torch.tensor(grip, device=self.device)
        print(f"[REPLAY] {len(self.arrivals)} measured incoming trajectories", flush=True)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, "arrivals"):
            return
        replay = env_ids[self.bin[env_ids] == 1]
        if not replay.numel():
            return
        sample = torch.rand((len(replay), 8), device=self.device)
        rows = (sample[:, 0] * len(self.arrivals)).long()
        contact = self.arrivals[rows, :3].clone()
        velocity = self.arrivals[rows, 3:].clone()
        contact[:, :2] += 0.17 * (sample[:, 1:3] - 0.5)
        velocity += 0.32 * (sample[:, 3:6] - 0.5)
        time = 0.24 + 0.18 * sample[:, 6:7]
        to_net = (-contact[:, :1] - 0.07) / (1.65 * (-velocity[:, :1]).clamp_min(0.18))
        time = torch.minimum(time, to_net.clamp_min(0.07))
        step = time / 18.0
        gravity = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        position = contact.clone()
        for _ in range(18):
            middle = velocity - 0.5 * step * (gravity - 0.21195 * velocity.norm(dim=1, keepdim=True) * velocity)
            position -= step * middle
            velocity -= step * (gravity - 0.21195 * middle.norm(dim=1, keepdim=True) * middle)

        # Extremely fast shots can reverse past the tape when integrating backward.
        keep = (position[:, 0] < -0.06) & (position[:, 2] > 1.07) & (velocity.norm(dim=1) < 15.0)
        ids = replay[keep]
        if not ids.numel():
            return
        sign = self.sign[ids, None]
        state = torch.zeros((len(ids), 13), device=self.device)
        state[:, :3] = position[keep]
        state[:, :2] *= sign
        state[:, :3] += self.scene.env_origins[ids]
        state[:, 7:10] = velocity[keep]
        state[:, 7:9] *= sign
        state[:, 3] = 1.0
        self._shuttle.write_root_state_to_sim(state, env_ids=ids)
        self.prev_shuttle_pos_w[ids] = state[:, :3]
        self.curr_shuttle_pos_w[ids] = state[:, :3]

        aligned = contact[keep, :2] - self.grip
        aligned[:, 0].clamp_(-5.45, -0.94)
        aligned[:, 1].clamp_(-2.45, 2.45)
        support = (1.09 - 2.5 * (self.strength - 0.80) - 0.23 * sample[keep, 7:8]).clamp(0.38, 1.0)
        for side, robot in enumerate(self._tracked_robots):
            choose = self.receivers[ids] == side
            side_ids = ids[choose]
            if side_ids.numel():
                pose = robot.data.root_pose_w[side_ids].clone()
                target = aligned[choose] * sign[choose] + self.scene.env_origins[side_ids, :2]
                pose[:, :2] = torch.lerp(pose[:, :2], target, support[choose])
                robot.write_root_pose_to_sim(pose, env_ids=side_ids)


class AlignedTraining(coupled.CoupledTraining):
    def __init__(self, env, frozen_serve, prior, joint_scale):
        super().__init__(env, frozen_serve, prior, joint_scale)
        self.face_axis = torch.tensor([[1.0, 0.0, 0.0]], device=self.device)

    def step(self, sampled):
        data, reward, ended, extra = super().step(sampled)
        robot, ids, side = self.env._tracked_robots, self.rows, self.receiver_body
        rotations = torch.stack([part.data.body_quat_w[:, cfg.body_ids[0]]
                                 for part, cfg in zip(robot, self.env.racket)], dim=1)[ids, side]
        paddle = torch.stack([part.data.body_lin_vel_w[:, cfg.body_ids[0]]
                              for part, cfg in zip(robot, self.env.racket)], dim=1)[ids, side]
        face = quat_apply(rotations, self.face_axis.expand_as(paddle))
        incoming = self.env._shuttle.data.root_lin_vel_w
        local = self.env._shuttle.data.root_pos_w - self.env.scene.env_origins
        sign = self.env.sign
        reach = (-sign * local[:, 0]).clamp(0.0, 4.0)
        desired = torch.stack((6.1 * sign, (-1.25 * local[:, 1]).clamp(-1.9, 1.9), 4.9 + 0.37 * reach), dim=1)
        turn = torch.nn.functional.normalize(desired - incoming, dim=1)
        alignment = (turn * face).sum(dim=1)
        face = torch.where(alignment[:, None] < 0.0, -face, face)
        impact = (1.75 * ((paddle - incoming) * face).sum(dim=1, keepdim=True)).clamp_min(0.0)
        projected = incoming + impact * face
        drive = (sign * projected[:, 0] / 4.8).clamp(0, 1)
        lift = (projected[:, 2] / 4.7).clamp(0, 1)
        close = torch.exp(-self.own[:, 120:123].square().sum(dim=1) / 0.16)
        active = (~ended.bool() & ~self.contact_in_episode & (sign * incoming[:, 0] < -0.14)
                  & (sign * local[:, 0] < 0.04) & (local[:, 2] > 0.60))
        reward += active.float() * close * (0.27 * (alignment.abs() - 0.53).clamp_min(0) + 0.32 * drive * lift)
        return data, reward, ended, extra


def stages(updates):
    if options.racket_inverse is not None:
        fresh = updates - options.style_start
        if fresh < 40:
            return 0.80, 0.15, 0.22
        if fresh < 80:
            return 0.92, 0.12, 0.36
        return 1.0, 0.10, 0.50
    if updates < 426:
        return 0.80, 0.14, 0.25
    if updates < 486:
        return 0.90, 0.12, 0.39
    return 1.0, 0.10, 0.51


if __name__ == "__main__":
    base.ReturnPrior = replay_prior
    base.Training = AlignedTraining if options.align_reward else coupled.CoupledTraining
    base.CurriculumEnv = ReplayEnv
    base.stage_for = stages
    try:
        base.main()
    finally:
        base.match.simulation_app.close()
