import torch
import torch.nn as nn

from flow_matching.solver import ODESolver
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler
import math

from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(
            1
        )  # (max_len, 1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return x


class TimeEmbedding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(max_len) / d_model)
        )
        self.register_buffer("div_term", div_term)

    def forward(self, t):
        if t.dim() == 1:
            t = t.unsqueeze(-1)

        angle = t * self.div_term
        pe = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        return pe


class RobotStateEmbedding(nn.Module):
    def __init__(
        self,
        proprioception_dim: int,
        command_dim: int,
        output_dim: int,
        history_length: int,
    ):
        super().__init__()
        self.proprioception_dim = proprioception_dim
        self.command_dim = command_dim
        self.output_dim = output_dim
        self.history_length = history_length

        self.proprioception_projector = nn.Sequential(
            nn.LayerNorm(self.proprioception_dim),
            nn.Linear(self.proprioception_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.history_projector = nn.Sequential(
            nn.LayerNorm(self.proprioception_dim),
            nn.Linear(self.proprioception_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.command_projector = nn.Sequential(
            nn.LayerNorm(self.command_dim),
            nn.Linear(self.command_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(256, 4, 2048, 0.0, batch_first=True),
            num_layers=1,
        )

        # self.pos_encoding = PositionalEncoding1D(256)
        self.pos_encoding = PositionalEncoding(256, 100, 0)

        self.pooling = nn.AvgPool1d(self.history_length + 2)
        self.output_projector = nn.Linear(256, self.output_dim)

    def forward(
        self, proprioception: torch.Tensor, command: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        """
        proprioception: (batch_size, proprioception_dim)
        command: (batch_size, command_dim)
        history: (batch_size, history_length, proprioception_dim)
        """
        assert proprioception.shape[0] == command.shape[0] == history.shape[0]
        assert history.shape[1] == self.history_length

        proprioception = self.proprioception_projector(proprioception)[:, None, :]
        command = self.command_projector(command)[:, None, :]
        history = self.history_projector(history)

        x = torch.cat(
            [proprioception, command, history], dim=1
        )  # (batch_size, history_length+2, token_dim)
        x = self.pos_encoding(x)
        x = self.transformer_encoder(x)
        x = self.pooling(x.transpose(1, 2)).transpose(1, 2)
        x = x.squeeze(1)  # (batch_size, token_dim)

        x = self.output_projector(x)

        return x


class VelocityFieldEstimator(nn.Module):
    def __init__(
        self,
        proprioception_dim: int,
        command_dim: int,
        latent_dim: int,
        history_length: int,
        action_dim: int,
    ):
        super().__init__()
        self.state_embedding = RobotStateEmbedding(
            proprioception_dim, command_dim, latent_dim, history_length
        )
        self.action_projector = nn.Linear(action_dim, latent_dim)
        self.time_embedding = TimeEmbedding(latent_dim)

        self.mlp = nn.Sequential(
            nn.Linear(3 * latent_dim, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, action_dim),
        )

    def forward(self, state, x, t):
        proprioception, command, history = state
        state = self.state_embedding(proprioception, command, history)
        # print(list(torch.isnan(param).any() for param in self.action_projector.parameters()))
        x = self.action_projector(x)
        t = self.time_embedding(t)
        if len(t.shape) < len(x.shape):
            t = t.repeat(x.shape[0], 1)

        # print(state.shape, x.shape, t.shape)
        x = torch.cat([state, x, t], dim=-1)
        # print(torch.isnan(x).any())
        x = self.mlp(x)
        # print(torch.isnan(x).any())
        # print()
        return x


class FlowMatching(nn.Module):
    def __init__(
        self,
        obs: TensorDict,
        output_dim: int,
        obs_normalization: bool = False,
        lr: float = 1.0e-3,
    ) -> None:

        super().__init__()

        # Resolve observation groups and dimensions
        self.obs_groups = ["proprioception_dagger", "command_dagger", "history_dagger"]
        self.obs_dim_dict = self._get_obs_dim(obs, self.obs_groups)
        self.obs_dim_dict["action_dim"] = output_dim

        # Observation normalization
        self.obs_normalization = obs_normalization
        if obs_normalization:
            self.obs_normalizers = {
                obs_group: EmpiricalNormalization(self.obs_dim_dict[obs_group])
                for obs_group in self.obs_groups
            }
        else:
            self.obs_normalizers = {
                obs_group: torch.nn.Identity() for obs_group in self.obs_groups
            }

        # flow matching model
        self.vel_estimator = VelocityFieldEstimator(
            self.obs_dim_dict["proprioception_dagger"],
            self.obs_dim_dict["command_dagger"],
            1024,
            15,
            self.obs_dim_dict["action_dim"],
        )
        self.solver = ODESolver(self.vel_estimator)
        self.path = AffineProbPath(CondOTScheduler())
        self.learning_rate = lr
        self.optimiser = torch.optim.Adam(self.vel_estimator.parameters(), lr=lr)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: list[str]) -> dict[str, int]:
        return {group: obs[group].shape[-1] for group in obs_groups}

    def _get_obs_state(self, obs: TensorDict) -> list[torch.Tensor]:
        proprioception = obs["proprioception_dagger"]
        command = obs["command_dagger"]
        history = obs["history_dagger"]
        return [proprioception, command, history]

    def forward(self, obs: TensorDict) -> torch.Tensor:
        with torch.inference_mode():
            obs = self.get_normalized_obs(obs)
            state = self._get_obs_state(obs)
            batch_size = obs["proprioception_dagger"].shape[0]

            x = torch.randn(batch_size, self.obs_dim_dict["action_dim"]).to(
                obs["proprioception_dagger"].device
            )
            # x = torch.zeros(batch_size, self.obs_dim_dict["action_dim"]).to(obs["proprioception_dagger"].device)
            action = self.solver.sample(
                x_init=x, step_size=0.2, state=state, method="euler"
            )
            return action

    def update_once(self, obs: TensorDict, action_expert: torch.Tensor) -> torch.Tensor:
        assert (
            action_expert.shape[0] == obs.shape[0]
        ), "action_expert and obs must have the same batch size"

        obs = self.get_normalized_obs(obs)
        self.vel_estimator.train()
        self.optimiser.zero_grad()

        x_0 = torch.randn_like(action_expert).to(obs.device)
        # x_0 = torch.zeros_like(action_expert).to(obs.device)

        # sample time
        t = torch.rand(action_expert.shape[0]).to(obs.device)

        # sample probability path
        path_sample = self.path.sample(t=t, x_0=x_0, x_1=action_expert)

        # flow matching l2 loss
        state = self._get_obs_state(obs)
        loss = torch.pow(
            self.vel_estimator(state, path_sample.x_t, path_sample.t)
            - path_sample.dx_t,
            2,
        ).mean()

        # optimizer step
        loss.backward()  # backward

        # clip gradient
        nn.utils.clip_grad_norm_(self.vel_estimator.parameters(), max_norm=1.0)

        self.optimiser.step()  # update

        return loss

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            for obs_group in self.obs_groups:
                self.obs_normalizers[obs_group].update(obs[obs_group])

    def get_normalized_obs(self, obs: TensorDict) -> TensorDict:
        if self.obs_normalization:
            obs = obs.clone()
            for obs_group in self.obs_groups:
                obs[obs_group] = self.obs_normalizers[obs_group](obs[obs_group])
        return obs

    def get_hidden_state(self) -> None:
        pass

    def detach_hidden_state(self) -> None:
        pass

    def reset(
        self,
        dones: torch.Tensor | None = None,
        hidden_state: torch.Tensor | None = None,
    ) -> None:
        """Reset the internal state for recurrent models (no-op)."""
        pass
