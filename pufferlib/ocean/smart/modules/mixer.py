import torch
from torch import nn, Tensor
import pufferlib


class MixerBlock(nn.Module):

    def __init__(self, channel_size, hidden_size: int) -> None:
        super().__init__()

        self.mlp1 = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(channel_size, channel_size)),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
            pufferlib.pytorch.layer_init(nn.Linear(channel_size, channel_size)),
        )

        self.ln = nn.LayerNorm(hidden_size)
        self.mlp2 = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
        )

    def forward(self, x: Tensor) -> Tensor:

        y = self.mlp1(x.transpose(-1,-2))
        y = y.transpose(-1,-2) + x
        y = self.mlp2(self.ln(y)) + y

        return y


class RoadAgentMixer(nn.Module):

    def __init__(self, road_input_size: int, road_input_dim: int, agent_input_size: int, agent_input_dim: int, hidden_size: int) -> None:
        super().__init__()

        self.road_proj = pufferlib.pytorch.layer_init(nn.Linear(road_input_dim, hidden_size))
        self.agent_proj = pufferlib.pytorch.layer_init(nn.Linear(agent_input_dim, hidden_size))
        self.road_agent_mixer_layer = MixerBlock(road_input_size + 1, hidden_size)
        self.agent_mixer_layer = MixerBlock(agent_input_size, hidden_size)

    def forward(self, road: Tensor, agents: Tensor) -> Tensor:
        _, A, _ = agents.shape

        road = self.road_proj(road)[:, None].expand(-1, A, -1, -1)
        agents = self.agent_proj(agents)[:, :, None]

        agents = self.road_agent_mixer_layer(torch.cat([agents, road], dim=2))
        agents = agents[:, :, 0] # remove road tokens
        agents = self.agent_mixer_layer(agents)[:, 0] # remove all but one agent

        return agents



