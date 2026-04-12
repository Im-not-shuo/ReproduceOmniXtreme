# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups
from flowmatching import FlowMatching


class Dagger:
    """DAgger (Dataset Aggregation) algorithm for training a student model to mimic a teacher model.

    DAgger iteratively collects data using the student policy and aggregates it into a growing dataset,
    where each transition is labeled with the teacher's expert action. This allows the student to learn
    from its own state distribution while receiving expert supervision.

    Key features:
    - Student executes its own policy to collect data
    - Teacher provides expert action labels
    - Data is aggregated across iterations (not discarded)
    - Training occurs on the accumulated dataset
    """

    student: FlowMatching
    """The student model."""

    teacher: MLPModel
    """The teacher model."""

    teacher_loaded: bool = False
    """Indicates whether the teacher model parameters have been loaded."""

    aggregated_observations: TensorDict | None = None
    """Aggregated observations from all iterations."""

    aggregated_privileged_actions: torch.Tensor | None = None
    """Aggregated privileged (teacher) actions from all iterations."""

    aggregated_dones: torch.Tensor | None = None
    """Aggregated done flags from all iterations."""

    total_samples: int = 0
    """Total number of samples in the aggregated dataset."""

    def __init__(
        self,
        student: FlowMatching,
        teacher: MLPModel,
        storage: RolloutStorage,
        num_learning_epochs: int = 1,
        gradient_length: int = 15,
        learning_rate: float = 1e-3,
        max_grad_norm: float | None = None,
        loss_type: str = "mse",
        optimizer: str = "adam",
        device: str = "cpu",
        max_dataset_size: int | None = None,
        sample_ratio: float = 1.0,
        beta_schedule: str = "linear",
        beta_start: float = 1.0,
        beta_end: float = 0.0,
        beta_decay_steps: int = 1000,
        multi_gpu_cfg: dict | None = None,
        **kwargs: dict,
    ) -> None:
        """Initialize the DAgger algorithm with models, storage, and optimization settings.

        Args:
            student: The student model to be trained.
            teacher: The teacher model providing expert labels.
            storage: Rollout storage for collecting transitions.
            num_learning_epochs: Number of epochs per update.
            gradient_length: Number of steps before gradient update.
            learning_rate: Learning rate for the optimizer.
            max_grad_norm: Maximum gradient norm for clipping.
            loss_type: Loss function type ('mse' or 'huber').
            optimizer: Optimizer type ('adam', 'sgd', etc.).
            device: Device for computation.
            max_dataset_size: Maximum number of samples in aggregated dataset (None for unlimited).
            sample_ratio: Ratio of samples to use from aggregated dataset (0.0-1.0).
            beta_schedule: Schedule for mixing teacher/student actions ('linear', 'constant', 'exponential').
            beta_start: Initial probability of using teacher action.
            beta_end: Final probability of using teacher action.
            beta_decay_steps: Number of steps to decay beta.
            multi_gpu_cfg: Multi-GPU configuration.
            **kwargs: Additional unused config parameters.
        """
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.student = student.to(self.device)
        self.teacher = teacher.to(self.device)

        self.storage = storage
        self.transition = RolloutStorage.Transition()
        self.last_hidden_states = (None, None)

        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        loss_fn_dict = {
            "mse": nn.functional.mse_loss,
            "huber": nn.functional.huber_loss,
        }
        if loss_type in loss_fn_dict:
            self.loss_fn = loss_fn_dict[loss_type]
        else:
            raise ValueError(
                f"Unknown loss type: {loss_type}. Supported types are: {list(loss_fn_dict.keys())}"
            )

        self.max_dataset_size = max_dataset_size
        self.sample_ratio = sample_ratio
        self.beta_schedule = beta_schedule
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_decay_steps = beta_decay_steps

        self.num_updates = 0

    def get_beta(self) -> float:
        """Get the current beta value for mixing teacher/student actions.

        Beta controls the probability of using teacher actions vs student actions during data collection.
        - beta = 1.0: Always use teacher actions (pure behavior cloning)
        - beta = 0.0: Always use student actions (pure DAgger)

        Returns:
            Current beta value based on the schedule.
        """
        if self.beta_schedule == "constant":
            return self.beta_start
        elif self.beta_schedule == "linear":
            progress = min(self.num_updates / self.beta_decay_steps, 1.0)
            return self.beta_start + (self.beta_end - self.beta_start) * progress
        elif self.beta_schedule == "exponential":
            decay_rate = (self.beta_end / self.beta_start) ** (
                1.0 / self.beta_decay_steps
            )
            return self.beta_start * (decay_rate**self.num_updates)
        else:
            raise ValueError(f"Unknown beta schedule: {self.beta_schedule}")

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data with beta mixing.

        With probability beta, the teacher action is executed; otherwise, the student action is executed.
        The teacher action is always stored as the privileged action for training.
        """
        student_actions = self.student(obs).detach()
        teacher_actions = self.teacher(obs).detach()

        beta = self.get_beta()
        if beta > 0 and torch.rand(1).item() < beta:
            self.transition.actions = teacher_actions.clone()
        else:
            self.transition.actions = student_actions.clone()

        self.transition.privileged_actions = teacher_actions
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.student.update_normalization(obs)
        # Record the rewards and dones
        self.transition.rewards = rewards
        self.transition.dones = dones
        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.student.reset(dones)
        self.teacher.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        """No-op since distillation does not use return targets."""
        # Not needed for distillation
        pass

    def aggregate_data(self) -> None:
        """Aggregate new data from storage into the accumulated dataset.

        This is the core of DAgger: instead of discarding data after each update,
        we accumulate it into a growing dataset.
        """
        num_new_samples = self.storage.step

        if num_new_samples == 0:
            return

        new_observations = self.storage.observations[:num_new_samples].flatten(0, 1)
        new_privileged_actions = self.storage.privileged_actions[
            :num_new_samples
        ].flatten(0, 1)
        new_dones = self.storage.dones[:num_new_samples].flatten(0, 1)

        if self.aggregated_observations is None:
            self.aggregated_observations = new_observations
            self.aggregated_privileged_actions = new_privileged_actions
            self.aggregated_dones = new_dones
        else:
            self.aggregated_observations = torch.cat(
                [self.aggregated_observations, new_observations], dim=0
            )
            self.aggregated_privileged_actions = torch.cat(
                [self.aggregated_privileged_actions, new_privileged_actions], dim=0
            )
            self.aggregated_dones = torch.cat([self.aggregated_dones, new_dones], dim=0)

        self.total_samples = self.aggregated_observations.shape[0]

        if (
            self.max_dataset_size is not None
            and self.total_samples > self.max_dataset_size
        ):
            excess = self.total_samples - self.max_dataset_size
            self.aggregated_observations = self.aggregated_observations[excess:]
            self.aggregated_privileged_actions = self.aggregated_privileged_actions[
                excess:
            ]
            self.aggregated_dones = self.aggregated_dones[excess:]
            self.total_samples = self.max_dataset_size

    def update(self) -> dict[str, float]:
        """Run optimization epochs over aggregated dataset and return mean losses.

        This implements the DAgger update:
        1. Aggregate new data into the accumulated dataset
        2. Sample from the aggregated dataset
        3. Train the student on the sampled data
        """
        self.num_updates += 1

        self.aggregate_data()

        if self.total_samples == 0:
            return {"behavior": 0.0}

        mean_behavior_loss = 0
        loss = 0
        cnt = 0

        num_samples_to_use = int(self.total_samples * self.sample_ratio)
        indices = torch.randperm(self.total_samples, device=self.device)[
            :num_samples_to_use
        ]

        for epoch in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()

            for i in range(0, num_samples_to_use, self.gradient_length):
                batch_indices = indices[
                    i : min(i + self.gradient_length, num_samples_to_use)
                ]

                batch_observations = self.aggregated_observations[batch_indices]
                batch_privileged_actions = self.aggregated_privileged_actions[
                    batch_indices
                ]

                actions = self.student(batch_observations)

                behavior_loss = self.loss_fn(actions, batch_privileged_actions)

                loss = loss + behavior_loss
                mean_behavior_loss += behavior_loss.item()
                cnt += 1

                self.optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                if self.max_grad_norm:
                    nn.utils.clip_grad_norm_(
                        self.student.parameters(), self.max_grad_norm
                    )
                self.optimizer.step()
                self.student.detach_hidden_state()
                loss = 0

        mean_behavior_loss /= cnt if cnt > 0 else 1
        self.storage.clear()
        self.last_hidden_states = (
            self.student.get_hidden_state(),
            self.teacher.get_hidden_state(),
        )
        self.student.detach_hidden_state()

        loss_dict = {
            "behavior": mean_behavior_loss,
            "beta": self.get_beta(),
            "dataset_size": float(self.total_samples),
        }

        return loss_dict

    def train_mode(self) -> None:
        """Set train mode for the student and keep the teacher in eval mode."""
        self.student.train()
        # Teacher is always in eval mode
        self.teacher.eval()

    def eval_mode(self) -> None:
        """Set evaluation mode for student and teacher models."""
        self.student.eval()
        self.teacher.eval()

    def save(self) -> dict:
        """Return a dict of all models and aggregated dataset for saving."""
        saved_dict = {
            "student_state_dict": self.student.state_dict(),
            "teacher_state_dict": self.teacher.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "num_updates": self.num_updates,
        }

        if self.aggregated_observations is not None:
            saved_dict["aggregated_observations"] = self.aggregated_observations
            saved_dict[
                "aggregated_privileged_actions"
            ] = self.aggregated_privileged_actions
            saved_dict["aggregated_dones"] = self.aggregated_dones
            saved_dict["total_samples"] = self.total_samples

        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load specified models and aggregated dataset from a saved dict."""
        if load_cfg is None and any("actor_state_dict" in key for key in loaded_dict):
            load_cfg = {"teacher": True, "iteration": False}
        elif load_cfg is None:
            load_cfg = {
                "student": True,
                "teacher": True,
                "optimizer": True,
                "iteration": True,
                "aggregated_data": True,
            }

        if load_cfg.get("student"):
            self.student.load_state_dict(
                loaded_dict["student_state_dict"], strict=strict
            )
        if load_cfg.get("teacher"):
            self.teacher.load_state_dict(
                loaded_dict.get("teacher_state_dict")
                or loaded_dict["actor_state_dict"],
                strict=strict,
            )
            self.teacher_loaded = True
        if load_cfg.get("optimizer"):
            self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])

        if load_cfg.get("aggregated_data") and "aggregated_observations" in loaded_dict:
            self.aggregated_observations = loaded_dict["aggregated_observations"]
            self.aggregated_privileged_actions = loaded_dict[
                "aggregated_privileged_actions"
            ]
            self.aggregated_dones = loaded_dict["aggregated_dones"]
            self.total_samples = loaded_dict.get(
                "total_samples", self.aggregated_observations.shape[0]
            )

        if "num_updates" in loaded_dict:
            self.num_updates = loaded_dict["num_updates"]

        return load_cfg.get("iteration", False)

    def get_policy(self) -> MLPModel:
        """Get the policy model."""
        return self.student

    @staticmethod
    def construct_algorithm(
        obs: TensorDict, env: VecEnv, cfg: dict, device: str
    ) -> Dagger:
        """Construct the DAgger algorithm."""
        alg_class: type[Dagger] = resolve_callable(cfg["algorithm"].pop("class_name"))
        student_class: type[FlowMatching] = resolve_callable(
            cfg["student"].pop("class_name")
        )
        teacher_class: type[MLPModel] = resolve_callable(
            cfg["teacher"].pop("class_name")
        )

        default_sets = ["student", "teacher"]
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        if cfg["algorithm"].get("rnd_cfg") is not None:
            raise ValueError("The RND extension is not compatible with DAgger.")
        cfg["algorithm"]["rnd_cfg"] = None
        if cfg["algorithm"].get("symmetry_cfg") is not None:
            raise ValueError("The symmetry extension is not compatible with DAgger.")
        cfg["algorithm"]["symmetry_cfg"] = None

        student: FlowMatching = student_class(
            obs, cfg["obs_groups"], "student", env.num_actions, **cfg["student"]
        ).to(device)
        print(f"Student Model: {student}")
        teacher: MLPModel = teacher_class(
            obs, cfg["obs_groups"], "teacher", env.num_actions, **cfg["teacher"]
        ).to(device)
        print(f"Teacher Model: {teacher}")

        storage = RolloutStorage(
            "distillation",
            env.num_envs,
            cfg["num_steps_per_env"],
            obs,
            [env.num_actions],
            device,
        )

        alg: Dagger = alg_class(
            student,
            teacher,
            storage,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )

        return alg

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.student.state_dict(), self.teacher.state_dict()]
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.student.load_state_dict(model_params[0])
        self.teacher.load_state_dict(model_params[1])

    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [
            param.grad.view(-1)
            for param in self.student.parameters()
            if param.grad is not None
        ]
        all_grads = torch.cat(grads)
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in self.student.parameters():
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(
                    all_grads[offset : offset + numel].view_as(param.grad.data)
                )
                # Update the offset for the next parameter
                offset += numel
