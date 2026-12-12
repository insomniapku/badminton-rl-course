"""Train a small racket-position network with the course robot's arm geometry."""

import argparse
import math
from pathlib import Path
from xml.etree import ElementTree

import torch
from torch import nn


ARM = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")


def vector(node, name):
    return torch.tensor(tuple(map(float, node.attrib.get(name, "0 0 0").split())), dtype=torch.float32)


def skew(v):
    x, y, z = v.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*x.shape, 3, 3)


def rotation(axis, angle):
    cross = skew(axis)
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return eye + angle.sin()[..., None, None] * cross + (1.0 - angle.cos()[..., None, None]) * (cross @ cross)


class Geometry(nn.Module):
    def __init__(self, urdf):
        super().__init__()
        joints = {j.find("child").attrib["link"]: j for j in ElementTree.parse(urdf).getroot().findall("joint")}
        tip = "racket_sweet_spot"
        chain = []
        while tip != "Trunk":
            joint = joints[tip]
            chain.append(joint)
            tip = joint.find("parent").attrib["link"]
        chain.reverse()
        assert tuple(j.get("name") for j in chain if j.get("type") == "revolute") == ARM
        assert len(chain) == 6
        origins = []
        offsets = []
        axes = []
        eye = torch.eye(3)
        for j in chain:
            origin = j.find("origin")
            roll, pitch, yaw = vector(origin, "rpy")
            origins.append(rotation(eye[2], yaw) @ rotation(eye[1], pitch) @ rotation(eye[0], roll))
            offsets.append(vector(origin, "xyz"))
            if j.get("type") == "revolute":
                axes.append(vector(j.find("axis"), "xyz"))
        self.register_buffer("origins", torch.stack(origins))
        self.register_buffer("offsets", torch.stack(offsets))
        self.register_buffer("axes", torch.stack(axes))

    def forward(self, q):
        r = torch.eye(3, dtype=q.dtype, device=q.device).expand(q.shape[0], 3, 3)
        xyz = torch.zeros((q.shape[0], 3), dtype=q.dtype, device=q.device)
        for i in range(6):
            xyz = xyz + (r @ self.offsets[i]).squeeze(-1)
            r = r @ self.origins[i]
            if i < 4:
                r = r @ rotation(self.axes[i], q[:, i])
        return xyz, r[:, :, 0]


class RacketInverse(nn.Module):
    def __init__(self):
        super().__init__()
        low = torch.tensor([-2.93, 0.03, -2.00, -1.48])
        high = torch.tensor([0.96, 1.54, 2.00, 1.94])
        self.register_buffer("scale", (high - low) / 2)
        self.register_buffer("center", (high + low) / 2)
        self.layers = nn.Sequential(nn.Linear(10, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(),
                                    nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 4))

    def forward(self, point: torch.Tensor, normal: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        basis = torch.cat((2.0 * point, normal, (current - self.center) / self.scale), dim=1)
        return self.center + self.scale * self.layers(basis).tanh()


def front_normal(normal):
    return torch.where(normal[:, :1] >= 0, normal, -normal)


def data(geometry, model, n):
    q = model.center + model.scale * (2.0 * torch.rand(n, 4) - 1.0)
    point, normal = geometry(q)
    front = (point[:, 0] > 0.14) & (point[:, 2] > -0.43) & (point[:, 2] < 0.87)
    q, point, normal = q[front], point[front], front_normal(normal[front])
    seed = q + torch.randn_like(q) * 0.48
    seed_low, seed_high = model.center - model.scale, model.center + model.scale
    seed = seed.clamp(seed_low, seed_high)
    return q, point, normal, seed


def train(args):
    assert args.steps > 0
    torch.manual_seed(32947)
    torch.set_num_threads(args.threads)
    arm = Geometry(args.urdf).eval()
    model = RacketInverse()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00012)
    for i in range(args.steps):
        with torch.no_grad():
            q, point, normal, seed = data(arm, model, 3072)
            adjusted_point = point
            adjusted_normal = normal
            if i > args.steps // 3:
                adjusted_point = point + torch.randn_like(point) * 0.045
                adjusted_normal = front_normal(torch.nn.functional.normalize(normal + torch.randn_like(normal) * 0.14, dim=1))
        pred = model(adjusted_point, adjusted_normal, seed)
        achieved, face = arm(pred)
        position_loss = (achieved - adjusted_point).square().sum(dim=1)
        angular_loss = 1.0 - (face * adjusted_normal).sum(dim=1).abs()
        teacher_loss = (pred - q).square().mean(dim=1)
        loss = (16.0 * position_loss + 1.25 * angular_loss + (0.18 if i > args.steps // 3 else 0.64) * teacher_loss).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        optimizer.step()
        scheduler.step()
        if (i + 1) % 150 == 0 or i + 1 == args.steps:
            print(f"[IK] step={i + 1} position={position_loss.mean().sqrt().item():.4f} m", flush=True)

    with torch.inference_mode():
        _, point, normal, seed = data(arm, model, 30000)
        estimated, actual = arm(model(point, normal, seed))
        gap = torch.linalg.vector_norm(estimated - point, dim=1)
        angle = (actual * normal).sum(dim=1).abs().clamp(-1, 1).acos() * 180 / math.pi
        print(f"[IK] validation N={len(gap)} gap={gap.median().item():.4f} m angle={angle.median().item():.1f} deg", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.jit.save(torch.jit.script(model.eval()), str(args.output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1650)
    parser.add_argument("--threads", type=int, default=3)
    train(parser.parse_args())
