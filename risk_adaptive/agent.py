"""Masked DQN / Double DQN agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AgentConfig, N_ACTIONS


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(128, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = obs_dim
        for width in hidden_sizes:
            layers.append(nn.Linear(last, int(width)))
            layers.append(nn.ReLU())
            last = int(width)
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        config: AgentConfig,
        n_actions: int = N_ACTIONS,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        torch.set_num_threads(1)
        self.device = torch.device(config.device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(obs_dim, n_actions, config.hidden_sizes).to(self.device)
        self.target = QNetwork(obs_dim, n_actions, config.hidden_sizes).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.updates = 0

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.online(tensor).cpu().numpy()[0]

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray | None = None,
        epsilon: float = 0.0,
    ) -> int:
        allowed = np.flatnonzero(np.asarray(mask) > 0.5) if mask is not None else np.arange(self.n_actions)
        if allowed.size == 0:
            allowed = np.arange(self.n_actions)
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(allowed))
        q_values = self.q_values(obs)
        return int(allowed[int(np.argmax(q_values[allowed]))])

    def _compute_targets(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        next_obs = batch["next_obs"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        terminated = batch["terminated"].to(self.device)
        with torch.no_grad():
            next_mask = next_obs[:, -self.n_actions:] > 0.5
            empty_rows = ~next_mask.any(dim=1)
            if empty_rows.any():
                next_mask[empty_rows] = True
            target_next = self.target(next_obs)
            if self.config.double_dqn:
                online_next = self.online(next_obs).masked_fill(~next_mask, -torch.inf)
                next_actions = online_next.argmax(dim=1, keepdim=True)
                next_values = target_next.gather(1, next_actions).squeeze(1)
            else:
                next_values = target_next.masked_fill(~next_mask, -torch.inf).max(dim=1).values
            return rewards + self.config.gamma * (1.0 - terminated) * next_values

    def update(self, batch: dict[str, torch.Tensor]) -> float:
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        q_values = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self._compute_targets(batch)

        loss = F.mse_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.gradient_clip > 0:
            nn.utils.clip_grad_norm_(self.online.parameters(), self.config.gradient_clip)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def epsilon_for(self, step: int, total_steps: int) -> float:
        decay_steps = max(1, int(self.config.epsilon_decay_fraction * total_steps))
        fraction = min(1.0, step / decay_steps)
        return float(
            self.config.epsilon_start
            + fraction * (self.config.epsilon_end - self.config.epsilon_start)
        )

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "agent_config": self.config.__dict__,
            "updates": self.updates,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, config: AgentConfig, seed: int = 0) -> DQNAgent:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            int(payload["obs_dim"]),
            config,
            n_actions=int(payload["n_actions"]),
            seed=seed,
        )
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        agent.updates = int(payload.get("updates", 0))
        return agent
