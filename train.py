from datetime import datetime
from pathlib import Path


from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from env_cfg import get_env_cfg
from on_policy_dagger_runner import get_train_cfg, OnPolicyDaggerRunner
from flowmatching import FlowMatching
import torch
from dagger import Dagger
from typing import Dict, Any


def run_train(
    env_cfg: ManagerBasedRlEnvCfg,
    agent_cfg: Dict[str, Any],
    log_dir: Path,
    student_path: str | None = None,
    teacher_path: str | None = None,
    device: str = "cuda:0",
) -> None:

    if teacher_path is None:
        raise ValueError("teacher_path must be provided")

    # Check if this is a tracking task by checking for motion command.
    is_tracking_task = "motion" in env_cfg.commands and isinstance(
        env_cfg.commands["motion"], MotionCommandCfg
    )

    if is_tracking_task:
        motion_cmd = env_cfg.commands["motion"]
        assert isinstance(motion_cmd, MotionCommandCfg)

        # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
        if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
            print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")
        else:
            raise ValueError(
                "For tracking tasks, provide either:\n"
                "  --env.commands.motion.motion-file /path/to/motion.npz (local file)"
            )

    # Enable NaN guard if requested.
    if agent_cfg["enable_nan_guard"]:
        env_cfg.sim.nan_guard.enabled = True
        print(
            f"[INFO] NaN guard enabled, output dir: {env_cfg.sim.nan_guard.output_dir}"
        )

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)

    env = RslRlVecEnvWrapper(env, clip_actions=None)
    obs = env.get_observations()
    stu = FlowMatching(obs, env.num_actions)
    if student_path:
        stu.load_state_dict(
            torch.load(student_path, map_location=device, weights_only=False)[
                "student_state_dict"
            ]
        )
    distribution_cfg = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
    }
    tea = MLPModel(
        obs,
        {"actor": ["actor"]},
        "actor",
        env.num_actions,
        [512, 256, 128],
        obs_normalization=True,
        distribution_cfg=distribution_cfg,
    )
    tea.load_state_dict(
        torch.load(teacher_path, map_location=device)["actor_state_dict"]
    )
    rollout = RolloutStorage(
        "distillation",
        env.num_envs,
        agent_cfg["num_steps_per_env"] + 1,
        obs,
        [env.num_actions],
        device,
    )
    # dagger = Dagger(stu, tea, rollout)
    dagger = Dagger(
        stu, tea, rollout, beta_schedule="constant", beta_start=0.0, beta_end=0.0
    )
    runner = OnPolicyDaggerRunner(env, agent_cfg, dagger, str(log_dir), device)

    runner.learn(
        num_learning_iterations=agent_cfg["max_iterations"], init_at_random_ep_len=True
    )

    env.close()


def main():
    log_root_path = Path("logs") / "rsl_rl" / "dagger"
    log_root_path.resolve()
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = log_root_path / log_dir_name

    env_cfg = get_env_cfg(play=False)
    env_cfg.scene.num_envs = 2048
    env_cfg.commands[
        "motion"
    ].motion_file = "/home/wts/omnixtreme_reproduce/datasets/fight1_subject2.npz"

    agent_cfg = get_train_cfg()

    student_path = None
    teacher_path = "/home/wts/omnixtreme_reproduce/models/fight1_subject2/model.pt"

    run_train(env_cfg, agent_cfg, log_dir, student_path, teacher_path)


if __name__ == "__main__":
    main()
