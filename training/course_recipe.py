"""Training settings for legal contacts, serve preparation and net clearance."""

import torch
from isaaclab.managers import RewardTermCfg

from .mdp.rewards import _event_scale, _hit_budget_mask


def legal_hit_reward(env, side: int):
    """Give sparse contact credit only for valid hits, subject to the rally budget."""
    return env.just_hit[:, side].float() * _hit_budget_mask(env, side, 0) * _event_scale(env)


def serve_setup_cost(env, side: int, target_height: float = 0.95):
    """Bring the racket near the fixed drop point while the ball is still too high to hit."""
    ball = env._shuttle.data.root_pos_w
    origins = env.scene.env_origins
    local_height = ball[:, 2] - origins[:, 2]
    setup = (
        (env.initial_hitter == side)
        & (env.last_hitter < 0)
        & (local_height > env.cfg.max_serve_height + 0.07)
        & ~env.rally_resolved
    )
    target = ball.clone()
    target[:, 0] += -0.10 if side == 0 else 0.10
    target[:, 2] = origins[:, 2] + target_height
    racket = env._robots[side].data.body_pos_w[:, env._sweet_spot_ids[side]]
    distance = torch.linalg.vector_norm(target - racket, dim=-1)
    return setup.float() * (1.0 - torch.exp(-distance / 0.35))


def over_net_reward(env, side: int):
    """Give one reward when a legal shot crosses toward the opponent."""
    return env.crossed_net[:, side].float() * _hit_budget_mask(env, side, 0) * _event_scale(env)


def outgoing_velocity_reward(env, side: int):
    """Reward the post-contact forward and upward components of a playable shot."""
    velocity = env._shuttle.data.root_lin_vel_w
    forward_sign = 1 if side == 0 else -1
    forward = (forward_sign * velocity[:, 0] / 7.5).clamp(0.0, 1.0)
    upward = (velocity[:, 2] / 5.0).clamp(0.0, 1.0)
    lateral = torch.exp(-torch.square(velocity[:, 1] / 3.0))
    quality = (0.50 * forward + 0.20 * upward + 0.30 * forward * upward) * lateral
    event = env.outgoing_eval_step[:, side] == env.episode_length_buf
    return event.float() * quality * _hit_budget_mask(env, side, 0) * _event_scale(env)


@torch.jit.script
def project_shot(position: torch.Tensor, velocity: torch.Tensor, drag: float, gravity_z: float):
    """Estimate first net crossing and landing in the player's canonical court."""
    x_at_landing = position[:, 0]
    y_at_landing = position[:, 1]
    net_height = torch.zeros_like(position[:, 0])
    airborne = position[:, 2] > 0.03
    passed_net = torch.zeros_like(airborne)
    gravity = torch.zeros_like(velocity)
    gravity[:, 2] = gravity_z
    dt = 0.025
    for _ in range(100):
        speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
        velocity = velocity + dt * (gravity - drag * speed * velocity)
        following = position + dt * velocity
        crossing = airborne & ~passed_net & (position[:, 0] < 0) & (following[:, 0] >= 0)
        fraction = (-position[:, 0] / (following[:, 0] - position[:, 0]).clamp_min(1e-6)).clamp(0, 1)
        height = position[:, 2] + fraction * (following[:, 2] - position[:, 2])
        net_height = torch.where(crossing, height, net_height)
        passed_net = passed_net | crossing
        x_at_landing = torch.where(airborne, following[:, 0], x_at_landing)
        y_at_landing = torch.where(airborne, following[:, 1], y_at_landing)
        airborne = airborne & (following[:, 2] > 0.03)
        position = following
    return net_height, x_at_landing, y_at_landing


def projected_serve_reward(env, side: int):
    """Shape the opening shot using predicted clearance and in-court travel."""
    valid = (
        (env.outgoing_eval_step[:, side] == env.episode_length_buf)
        & (env.initial_hitter == side)
        & (env.hit_count.sum(dim=1) == 1)
        & ~env.rally_resolved
    )
    indices = valid.nonzero(as_tuple=False).flatten()
    reward = torch.zeros_like(env.curr_shuttle_pos_w[:, 0])
    if len(indices) == 0:
        return reward
    sign = 1.0 if side == 0 else -1.0
    position = (env._shuttle.data.root_pos_w - env.scene.env_origins)[indices]
    velocity = env._shuttle.data.root_lin_vel_w[indices].clamp(-25.0, 25.0)
    position[:, :2] *= sign
    velocity[:, :2] *= sign
    net_height, land_x, land_y = project_shot(position, velocity, env._drag_k / env._mass, env.cfg.gravity_z)
    distance_to_net = (-position[:, 0]).clamp_min(0.1)
    travel = ((land_x - position[:, 0]) / (distance_to_net + 0.7)).clamp(0.0, 1.0)
    clearance = ((net_height - 0.9) / 0.8).clamp(0.0, 1.0)
    court = env.cfg.court
    outside = (land_y.abs() - (court.singles_half_width - 0.25)).clamp_min(0.0)
    outside += (land_x - (court.half_length - 0.25)).clamp_min(0.0)
    aim = torch.exp(-outside / 0.7)
    reward[indices] = (0.45 * travel + 0.55 * clearance) * aim
    return reward * _event_scale(env)


def recovery_cost(env, side: int):
    """Penalize worsening posture early and residual motion after contact."""
    robot = env._robots[side]
    height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    low = ((0.64 - height) / 0.17).clamp(0.0, 1.0).square()
    tilt = ((1.0 + robot.data.projected_gravity_b[:, 2]) / 0.30).clamp(0.0, 1.0)
    steps_since_hit = env.episode_length_buf - env.outgoing_eval_step[:, side] + 1
    if env.cfg.rally_balance:
        recovering = env.agent_state[:, side] == env.RECOVER
    else:
        recovering = (env.outgoing_eval_step[:, side] >= 0) & (steps_since_hit <= 30)
    speed = (torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=-1) / 1.2).clamp(0.0, 1.0)
    spin = (torch.linalg.vector_norm(robot.data.root_ang_vel_b[:, :2], dim=-1) / 2.5).clamp(0.0, 1.0)
    posture = 0.6 * low + 0.4 * tilt
    return posture + recovering.float() * (1.1 * posture + 0.18 * speed + 0.12 * spin)


def first_low_root_cost(env, side: int):
    """Apply one cost for the first low-root excursion, even late in a rally."""
    return env.first_low_root[:, side].float() * _event_scale(env)


def standing_serve_reward(env, side: int):
    """Reward a point from a legal opening shot while maintaining root height."""
    good = (
        env.rally_just_resolved
        & env.opening_cleared
        & (env.initial_hitter == side)
        & (env.rally_loser == 1 - side)
        & ~env.rally_had_low_root[:, side]
    )
    return good.float() * _event_scale(env)


def enable_game_recipe(
    env_cfg, physics_dt: float, stroke: bool = False, serve_recovery: bool = False, rally_balance: bool = False
):
    """Apply match rules and shaping while preserving control and actuator timing."""
    old_dt = env_cfg.sim.dt
    env_cfg.sim.dt = physics_dt
    substep_ratio = round(old_dt / env_cfg.sim.dt)
    env_cfg.decimation *= substep_ratio
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.match_rules = True
    env_cfg.rally_balance = rally_balance

    for side, rewards in enumerate((env_cfg.rewards, env_cfg.player_1_rewards)):
        robot = getattr(env_cfg.scene, f"robot_{side}")
        for actuator in robot.actuators.values():
            actuator.min_delay *= substep_ratio
            actuator.max_delay *= substep_ratio
        getattr(env_cfg.scene, f"racket_contact_{side}").history_length = env_cfg.decimation
        getattr(env_cfg.scene, f"racket_ground_contact_{side}").history_length *= substep_ratio

        rewards.anti_fall.weight = -0.35
        rewards.interval_approach.weight = -1.0
        rewards.legal_hit = RewardTermCfg(func=legal_hit_reward, weight=1.0, params={"side": side})
        rewards.serve_setup = RewardTermCfg(func=serve_setup_cost, weight=-2.0, params={"side": side})
        rewards.over_net = RewardTermCfg(func=over_net_reward, weight=2.0, params={"side": side})
        if stroke:
            rewards.anti_fall.weight = -1.25
            rewards.root_orientation.weight = -0.35
            rewards.legal_hit.weight = 0.5
            rewards.over_net.weight = 6.0
            rewards.outgoing_velocity = RewardTermCfg(
                func=outgoing_velocity_reward, weight=5.0, params={"side": side}
            )
        if serve_recovery:
            rewards.anti_fall.weight = -3.0
            rewards.root_orientation.weight = -0.6
            rewards.foot_slip.weight = -0.12
            rewards.action_rate.weight = -0.16
            rewards.rally_result.weight = 6.0
            rewards.over_net.weight = 16.0
            rewards.outgoing_velocity.weight = 3.0
            rewards.projected_serve = RewardTermCfg(func=projected_serve_reward, weight=8.0, params={"side": side})
            rewards.recovery = RewardTermCfg(func=recovery_cost, weight=-7.0, params={"side": side})
        if rally_balance:
            rewards.anti_fall.weight = -4.0
            rewards.over_net.weight = 22.0
            rewards.projected_serve.weight = 10.0
            rewards.first_low_root = RewardTermCfg(func=first_low_root_cost, weight=-5.0, params={"side": side})
            rewards.standing_serve = RewardTermCfg(func=standing_serve_reward, weight=12.0, params={"side": side})
