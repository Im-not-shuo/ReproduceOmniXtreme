from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.envs import ManagerBasedRlEnvCfg, ManagerBasedRlEnv
from mjlab.tasks.tracking import mdp

# from mjlab.envs import ObservationTermCfg, Unoise
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import torch


def get_history(env: ManagerBasedRlEnv, length: int) -> torch.Tensor:
    shape = 29 * 3 + 3
    if not hasattr(env, "observation_manager"):
        latest = torch.zeros((env.scene.num_envs, shape), device=env.device)
    else:
        latest = env.observation_manager.compute_group("proprioception_dagger")
    if not hasattr(env, "history") or not env.history or len(env.history) < length:
        env.history = [latest for i in range(length)]
    env.history.append(latest)
    env.history = env.history[1:]
    history = torch.stack(
        env.history, dim=0
    )  # (history_length, env_nums, proprioception_dim)
    return history.transpose(0, 1)  # (env_nums, history_length, proprioception_dim)


def get_env_cfg(play=False) -> ManagerBasedRlEnvCfg:
    env_cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=True, play=play)
    obs = env_cfg.observations

    proprioception_dagger_terms = {
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"biased": True},
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.5, n_max=0.5),
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    command_dagger_terms = {
        "motion_anchor_ori_b": ObservationTermCfg(
            func=mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "motion"}
        ),
    }

    history_dagger_terms = {
        "history": ObservationTermCfg(
            func=get_history,
            params={"length": 15},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
    }

    obs["proprioception_dagger"] = ObservationGroupCfg(
        terms=proprioception_dagger_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )

    obs["command_dagger"] = ObservationGroupCfg(
        terms=command_dagger_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )

    obs["history_dagger"] = ObservationGroupCfg(
        terms=history_dagger_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )

    env_cfg.observations = obs
    env_cfg.observations["actor"].enable_corruption = False
    env_cfg.events.pop("push_robot", None)

    # Disable RSI randomization.
    motion_cmd = env_cfg.commands["motion"]
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}

    if not play:
        env_cfg.episode_length_s = 4.0
    return env_cfg
