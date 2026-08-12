"""A2C (Advantage Actor-Critic) portfolio agent using PyTorch.

Custom implementation — the paper specifies a geometric pyramid architecture
that is not available in any standard RL library.

Architecture
------------
* **Actor**: ``input → 320 → 160 → 80`` (tanh) → mean head (tanh × 2) +
  std head (softplus).  Geometric ratio ω = 2.
* **Critic**: ``input → 64 → 16 → 4`` (tanh) → value head (ReLU).
  Geometric ratio ω = 4.

The actor models a multivariate Gaussian over raw portfolio logits; the
Gaussian samples are converted to long-only weights via softmax.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set random seeds for NumPy and PyTorch for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Network modules
# ---------------------------------------------------------------------------


class ActorNetwork(nn.Module):
    """Gaussian actor with a geometric pyramid trunk.

    The trunk uses tanh activations.  The mean head squashes output to
    (−2, 2) via ``tanh × 2``; the std head guarantees positivity via
    ``softplus + ε``.

    Default hidden sizes ``[320, 160, 80]`` follow a geometric decrease with
    ratio ω = 2 as specified in the paper.
    """

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        hidden_sizes: Optional[List[int]] = None,
    ) -> None:
        """Initialise the actor network.

        Parameters
        ----------
        input_dim:
            Observation dimension.
        n_assets:
            Number of portfolio assets (output logit dimension).
        hidden_sizes:
            Hidden layer widths.  Defaults to ``[320, 160, 80]``.
        """
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [320, 160, 80]

        self.n_assets: int = n_assets

        trunk_layers: List[nn.Module] = []
        in_dim: int = input_dim
        for h in hidden_sizes:
            trunk_layers.append(nn.Linear(in_dim, h))
            trunk_layers.append(nn.Tanh())
            in_dim = h
        self.trunk = nn.Sequential(*trunk_layers)

        self.mean_head = nn.Linear(in_dim, n_assets)
        self.std_head = nn.Linear(in_dim, n_assets)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Gaussian parameters for the action distribution.

        Parameters
        ----------
        x:
            Input tensor of shape ``(batch, input_dim)``.

        Returns
        -------
        mean:
            Action mean bounded in (−2, 2), shape ``(batch, n_assets)``.
        std:
            Action standard deviation (positive), shape ``(batch, n_assets)``.
        """
        h: torch.Tensor = self.trunk(x)
        mean: torch.Tensor = torch.tanh(self.mean_head(h)) * 2.0
        std: torch.Tensor = F.softplus(self.std_head(h)) + 1e-6
        return mean, std


class CriticNetwork(nn.Module):
    """State-value critic with a geometric pyramid trunk.

    The trunk uses tanh activations; the final value is passed through ReLU.
    Default hidden sizes ``[64, 16, 4]`` follow a geometric decrease with
    ratio ω = 4 as specified in the paper.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Optional[List[int]] = None,
    ) -> None:
        """Initialise the critic network.

        Parameters
        ----------
        input_dim:
            Observation dimension.
        hidden_sizes:
            Hidden layer widths.  Defaults to ``[64, 16, 4]``.
        """
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [64, 16, 4]

        layers: List[nn.Module] = []
        in_dim: int = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate the state value.

        Parameters
        ----------
        x:
            Input tensor of shape ``(batch, input_dim)``.

        Returns
        -------
        torch.Tensor
            Value estimates of shape ``(batch, 1)``.
        """
        return self.net(x)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class A2CAgent:
    """A2C (Advantage Actor-Critic) agent for portfolio optimisation.

    Uses a Gaussian policy over raw logit actions.  Sampled logits are
    converted to long-only portfolio weights via softmax when interacting with
    the environment.  The critic provides a baseline value estimate to reduce
    variance in the policy gradient.
    """

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        device: str = "cpu",
    ) -> None:
        """Initialise the A2C agent.

        Parameters
        ----------
        input_dim:
            Observation dimension.
        n_assets:
            Number of portfolio assets.
        lr_actor:
            Adam learning rate for the actor.
        lr_critic:
            Adam learning rate for the critic.
        gamma:
            Discount factor for future rewards.
        entropy_coef:
            Weight on the entropy bonus to encourage exploration.
        device:
            PyTorch device string (``'cpu'`` or ``'cuda'``).
        """
        self.n_assets: int = n_assets
        self.gamma: float = gamma
        self.entropy_coef: float = entropy_coef
        self.device: torch.device = torch.device(device)

        self.actor: ActorNetwork = ActorNetwork(input_dim, n_assets).to(self.device)
        self.critic: CriticNetwork = CriticNetwork(input_dim).to(self.device)

        self.actor_optimizer: torch.optim.Adam = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor
        )
        self.critic_optimizer: torch.optim.Adam = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        """Convert a NumPy array to a float tensor on the agent's device."""
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """Choose portfolio weights for the given observation.

        Parameters
        ----------
        obs:
            Observation array of shape ``(obs_dim,)``.
        deterministic:
            If ``True``, use the mean action without sampling.

        Returns
        -------
        portfolio_weights:
            Long-only weights summing to 1, shape ``(N,)``.
        log_prob:
            Log-probability of the sampled (or mean) action under the policy.
        value:
            Scalar state-value estimate from the critic.
        """
        obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            mean, std = self.actor(obs_t)
            value: float = self.critic(obs_t).item()

        dist = Normal(mean, std)
        action: torch.Tensor = mean if deterministic else dist.sample()
        log_prob: float = dist.log_prob(action).sum(dim=-1).item()
        weights: np.ndarray = (
            F.softmax(action.squeeze(0), dim=-1).cpu().numpy()
        )
        return weights, log_prob, value

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> Dict[str, float]:
        """Perform one A2C gradient update using a collected batch.

        Parameters
        ----------
        obs:
            Batch of observations, shape ``(T, obs_dim)``.
        actions:
            Batch of raw logit actions, shape ``(T, n_assets)``.
        rewards:
            Batch of scalar rewards, shape ``(T,)``.
        next_obs:
            Batch of next observations, shape ``(T, obs_dim)``.
        dones:
            Batch of episode-termination flags, shape ``(T,)``.

        Returns
        -------
        dict
            ``{'actor_loss': float, 'critic_loss': float, 'entropy': float}``.
        """
        obs_t: torch.Tensor = self._to_tensor(obs)
        actions_t: torch.Tensor = self._to_tensor(actions)
        rewards_t: torch.Tensor = self._to_tensor(rewards).unsqueeze(1)
        next_obs_t: torch.Tensor = self._to_tensor(next_obs)
        dones_t: torch.Tensor = self._to_tensor(dones.astype(np.float32)).unsqueeze(1)

        # ---- Critic update -----------------------------------------------
        with torch.no_grad():
            next_values: torch.Tensor = self.critic(next_obs_t)
            targets: torch.Tensor = rewards_t + self.gamma * next_values * (1.0 - dones_t)

        values: torch.Tensor = self.critic(obs_t)
        critic_loss: torch.Tensor = F.mse_loss(values, targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
        self.critic_optimizer.step()

        # ---- Actor update ------------------------------------------------
        advantages: torch.Tensor = (targets - values).detach()

        mean, std = self.actor(obs_t)
        dist = Normal(mean, std)
        log_probs: torch.Tensor = dist.log_prob(actions_t).sum(dim=-1, keepdim=True)
        entropy: torch.Tensor = dist.entropy().sum(dim=-1).mean()

        actor_loss: torch.Tensor = (
            -(log_probs * advantages).mean() - self.entropy_coef * entropy
        )

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
        self.actor_optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item(),
        }

    def train_on_env(
        self,
        env: "PortfolioEnv",  # noqa: F821 — imported at call-site to avoid circular dep
        n_epochs: int = 50,
        steps_per_epoch: int = 256,
    ) -> List[float]:
        """Train the A2C agent on a portfolio environment.

        Collects ``steps_per_epoch`` environment transitions per epoch,
        performs one gradient update, and records the summed reward.

        Parameters
        ----------
        env:
            :class:`~src.environment.PortfolioEnv` instance.
        n_epochs:
            Number of training epochs.
        steps_per_epoch:
            Environment steps collected before each gradient update.

        Returns
        -------
        list of float
            Summed (undiscounted) reward for each epoch.
        """
        obs, _ = env.reset()
        episode_rewards: List[float] = []

        for _ in range(n_epochs):
            obs_buf: List[np.ndarray] = []
            act_buf: List[np.ndarray] = []
            rew_buf: List[float] = []
            next_obs_buf: List[np.ndarray] = []
            done_buf: List[float] = []
            epoch_reward: float = 0.0

            for _ in range(steps_per_epoch):
                obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
                with torch.no_grad():
                    mean, std = self.actor(obs_t)
                    dist = Normal(mean, std)
                    raw_action: np.ndarray = (
                        dist.sample().squeeze(0).cpu().numpy()
                    )

                next_obs, reward, terminated, truncated, _ = env.step(raw_action)
                done: bool = terminated or truncated

                obs_buf.append(obs)
                act_buf.append(raw_action)
                rew_buf.append(float(reward))
                next_obs_buf.append(next_obs)
                done_buf.append(float(done))
                epoch_reward += float(reward)

                obs = next_obs
                if done:
                    obs, _ = env.reset()

            self.update(
                np.array(obs_buf, dtype=np.float32),
                np.array(act_buf, dtype=np.float32),
                np.array(rew_buf, dtype=np.float32),
                np.array(next_obs_buf, dtype=np.float32),
                np.array(done_buf, dtype=np.float32),
            )
            episode_rewards.append(epoch_reward)

        return episode_rewards

    def get_weights(self, obs: np.ndarray) -> np.ndarray:
        """Return deterministic portfolio weights for an observation.

        Equivalent to ``softmax(actor_mean(obs))`` — no sampling.

        Parameters
        ----------
        obs:
            Observation array of shape ``(obs_dim,)``.

        Returns
        -------
        np.ndarray
            Portfolio weights summing to 1, shape ``(N,)``.
        """
        obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            mean, _ = self.actor(obs_t)
            weights: np.ndarray = (
                F.softmax(mean, dim=-1).squeeze(0).cpu().numpy()
            )
        return weights

    def save(self, path: str) -> None:
        """Persist agent parameters to disk.

        Parameters
        ----------
        path:
            Destination file path (e.g. ``'checkpoints/a2c.pt'``).
        """
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        """Restore agent parameters from a checkpoint.

        Parameters
        ----------
        path:
            Source file path written by :meth:`save`.
        """
        ckpt: Dict = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
