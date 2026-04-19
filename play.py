from mjlab.viewer import NativeMujocoViewer

from datetime import datetime
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from env_cfg import get_env_cfg
from on_policy_dagger_runner import get_train_cfg
from flowmatching import FlowMatching
import torch

from typing import Dict, Any
from mjlab.utils.torch import configure_torch_backends


def run_play(
    env_cfg: ManagerBasedRlEnvCfg,
    agent_cfg: Dict[str, Any],
    log_dir: Path,
    student_path: str,
    device: str = "cuda:0",
) -> None:
    configure_torch_backends()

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
    stu = stu.to(device)

    # runner.learn(
    #     num_learning_iterations=agent_cfg['max_iterations'], init_at_random_ep_len=True
    # )
    NativeMujocoViewer(env, stu).run()

    env.close()


def main():
    log_root_path = Path("logs") / "rsl_rl" / "dagger"
    log_root_path.resolve()
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = log_root_path / log_dir_name

    env_cfg = get_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.commands[
        "motion"
    ].motion_file = "/home/wts/omnixtreme_reproduce/datasets/fight1_subject2.npz"

    agent_cfg = get_train_cfg()

    student_path = "/home/wts/omnixtreme_reproduce/logs/rsl_rl/dagger/2026-04-19_19-19-38/model_100.pt"

    run_play(env_cfg, agent_cfg, log_dir, student_path, "cuda:0")


if __name__ == "__main__":
    main()
