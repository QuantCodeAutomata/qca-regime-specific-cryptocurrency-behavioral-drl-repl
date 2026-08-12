"""DDPG (Deep Deterministic Policy Gradient) portfolio agent using PyTorch.

Custom implementation — the paper specifies a geometric pyramid architecture
that is not available in any standard RL library.

Architecture
------------
* **Actor**: identical to the A2C actor trunk (``input → 320 → 160 → 80``,
  tanh); only the mean head is used (deterministic policy, no std head).
  The mean head output is passed through ``tanh × 2``.
* **Critic (Q-network)**: takes ``(state ‖ action)`` concatenated as input,
  then ``→ 64 → 16 → 4`` (tanh) ``→ 1``.  Using the same hidden-layer sizes
  as the A2C critic (ω = 4) but with the DDPG-standard Q(s, a) formulation
  so that gradients can flow back through the critic to the actor.

DDPG specifics
--------------
* Experience replay buffer (capacity 10 000).
* Separate frozen target networks for actor and critic.
* Soft target updates with τ = 0.005.
* Deterministic actor with additive Gaussian exploration noise.
"""

import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .a2c import ActorNetwork


# ---------------------------------------------------------------------------
# DDPG-specific critic: Q(state, action)
# ---------------------------------------------------------------------------


class DDPGCriticNetwork(nn.Module):
    """Q-value network that takes a state–action pair as input.

    The state and action (portfolio weights after softmax) are concatenated
    before the first hidden layer.  Hidden sizes ``[64, 16, 4]`` follow the
    same geometric pyramid (ω = 4) as the A2C critic; no ReLU is applied at
    the output because Q-values can be negative.
    """

    def __init__(
        self,
        state_dim: int,
        n_assets: int,
        hidden_sizes: Optional[List[int]] = None,
    ) -> None:
        """Initialise the DDPG critic network.

        Parameters
        ----------
        state_dim:
            Dimension of the observation / state vector.
        n_assets:
            Number of portfolio assets (dimension of the action vector).
        hidden_sizes:
            Hidden layer widths.  Defaults to ``[64, 16, 4]``.
        """
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [64, 16, 4]

        layers: List[nn.Module] = []
        in_dim: int = state_dim + n_assets  # state ‖ action
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))  # no output activation for Q
        self.net = nn.Sequential(*layers)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Estimate Q(state, action).

        Parameters
        ----------
        state:
            State tensor of shape ``(batch, state_dim)``.
        action:
            Action tensor of shape ``(batch, n_assets)`` — portfolio weights
            (i.e. after softmax).

        Returns
        -------
        torch.Tensor
            Q-value estimates of shape ``(batch, 1)``.
        """
        x: torch.Tensor = torch.cat([state, action], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Experience replay buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Fixed-capacity FIFO experience replay buffer.

    Stores ``(obs, action, reward, next_obs, done)`` tuples and returns
    random mini-batches for off-policy training.
    """

    def __init__(self, capacity: int = 10_000) -> None:
        """Initialise the replay buffer.

        Parameters
        ----------
        capacity:
            Maximum number of transitions to store before the oldest entries
            are overwritten (FIFO).
        """
        self._buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: float,
    ) -> None:
        """Store one transition.

        Parameters
        ----------
        obs:
            Observation at the current step.
        action:
            Raw logit action taken at the current step.
        reward:
            Scalar reward received.
        next_obs:
            Observation at the next step.
        done:
            1.0 if the episode terminated after this step, else 0.0.
        """
        self._buffer.append(
            (
                np.array(obs, dtype=np.float32),
                np.array(action, dtype=np.float32),
                float(reward),
                np.array(next_obs, dtype=np.float32),
                float(done),
            )
        )

    def sample(self, batch_size: int) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """Sample a random mini-batch of transitions.

        Parameters
        ----------
        batch_size:
            Number of transitions to return.

        Returns
        -------
        tuple of np.ndarray
            ``(obs, actions, rewards, next_obs, dones)`` each with a leading
            batch dimension.
        """
        batch = random.sample(self._buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        """Return the current number of stored transitions."""
        return len(self._buffer)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class DDPGAgent:
    """DDPG agent for portfolio optimisation.

    Uses a deterministic actor and a Q(s, a) critic with separate target
    networks updated via soft (Polyak) averaging.  An experience replay buffer
    enables off-policy learning with random mini-batches.

    The actor outputs raw logits which are converted to long-only portfolio
    weights via softmax before being fed to the critic.  Gaussian exploration
    noise is added to the logits during environment interaction.
    """

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        lr_actor: float = 1e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        noise_std: float = 0.1,
        device: str = "cpu",
    ) -> None:
        """Initialise the DDPG agent.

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
            Discount factor.
        tau:
            Soft target-update coefficient (Polyak averaging).
        noise_std:
            Standard deviation of the Gaussian exploration noise added to
            actor logits during training.
        device:
            PyTorch device string.
        """
        self.n_assets: int = n_assets
        self.gamma: float = gamma
        self.tau: float = tau
        self.noise_std: float = noise_std
        self.device: torch.device = torch.device(device)

        # ---- Online networks -------------------------------------------
        self.actor: ActorNetwork = ActorNetwork(input_dim, n_assets).to(self.device)
        self.critic: DDPGCriticNetwork = DDPGCriticNetwork(input_dim, n_assets).to(
            self.device
        )

        # ---- Target networks (frozen copies) ---------------------------
        self.actor_target: ActorNetwork = ActorNetwork(input_dim, n_assets).to(
            self.device
        )
        self.critic_target: DDPGCriticNetwork = DDPGCriticNetwork(
            input_dim, n_assets
        ).to(self.device)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.actor_target.parameters():
            p.requires_grad = False
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # ---- Optimisers ------------------------------------------------
        self.actor_optimizer: torch.optim.Adam = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor
        )
        self.critic_optimizer: torch.optim.Adam = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic
        )

        self.buffer: ReplayBuffer = ReplayBuffer(capacity=10_000)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        """Convert a NumPy array to a float tensor on the agent's device."""
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _soft_update(self, online: nn.Module, target: nn.Module) -> None:
        """Perform Polyak soft-update: θ_target ← τ θ_online + (1−τ) θ_target."""
        for p_online, p_target in zip(online.parameters(), target.parameters()):
            p_target.data.mul_(1.0 - self.tau)
            p_target.data.add_(self.tau * p_online.data)

    def _logits_to_weights(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply softmax to convert actor logits to portfolio weights."""
        return F.softmax(logits, dim=-1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(
        self, obs: np.ndarray, add_noise: bool = True
    ) -> np.ndarray:
        """Return portfolio weights for the given observation.

        Gaussian exploration noise is added to the actor's logit output and
        the result is renormalised through softmax.

        Parameters
        ----------
        obs:
            Observation array of shape ``(obs_dim,)``.
        add_noise:
            If ``True``, add Gaussian noise to logits before softmax.

        Returns
        -------
        np.ndarray
            Long-only portfolio weights summing to 1, shape ``(N,)``.
        """
        obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            mean, _ = self.actor(obs_t)
            logits: np.ndarray = mean.squeeze(0).cpu().numpy()

        if add_noise:
            logits = logits + np.random.normal(
                0.0, self.noise_std, size=logits.shape
            ).astype(np.float32)

        # Numerically stable softmax for the returned weights.
        shifted = logits - logits.max()
        exp_l = np.exp(shifted)
        weights: np.ndarray = exp_l / (exp_l.sum() + 1e-10)
        return weights.astype(np.float32)

    def update(self, batch_size: int = 64) -> Optional[Dict[str, float]]:
        """Sample a mini-batch and update actor and critic.

        Returns ``None`` if the replay buffer contains fewer than
        ``batch_size`` transitions.

        Parameters
        ----------
        batch_size:
            Number of transitions to sample for the gradient update.

        Returns
        -------
        dict or None
            ``{'actor_loss': float, 'critic_loss': float}`` after a successful
            update, or ``None`` if the buffer is not yet large enough.
        """
        if len(self.buffer) < batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(batch_size)

        obs_t: torch.Tensor = self._to_tensor(obs)
        actions_t: torch.Tensor = self._to_tensor(actions)
        rewards_t: torch.Tensor = self._to_tensor(rewards).unsqueeze(1)
        next_obs_t: torch.Tensor = self._to_tensor(next_obs)
        dones_t: torch.Tensor = self._to_tensor(dones).unsqueeze(1)

        # ---- Critic update -------------------------------------------
        with torch.no_grad():
            next_mean, _ = self.actor_target(next_obs_t)
            next_weights: torch.Tensor = self._logits_to_weights(next_mean)
            next_q: torch.Tensor = self.critic_target(next_obs_t, next_weights)
            targets: torch.Tensor = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        # Current-action Q-values from stored (potentially noisy) logits.
        current_weights: torch.Tensor = self._logits_to_weights(actions_t)
        q_values: torch.Tensor = self.critic(obs_t, current_weights)
        critic_loss: torch.Tensor = F.mse_loss(q_values, targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # ---- Actor update --------------------------------------------
        # Maximise Q(s, actor(s)) — gradients flow critic→softmax→actor.
        actor_mean, _ = self.actor(obs_t)
        actor_weights: torch.Tensor = self._logits_to_weights(actor_mean)
        actor_loss: torch.Tensor = -self.critic(obs_t, actor_weights).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # ---- Soft target updates ------------------------------------
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
        }

    def train_on_env(
        self,
        env: "PortfolioEnv",  # noqa: F821
        n_epochs: int = 50,
        steps_per_epoch: int = 256,
        batch_size: int = 64,
    ) -> List[float]:
        """Train the DDPG agent on a portfolio environment.

        At each step the agent stores a transition in the replay buffer and
        attempts one gradient update (skipped until the buffer has at least
        ``batch_size`` transitions).

        Parameters
        ----------
        env:
            :class:`~src.environment.PortfolioEnv` instance.
        n_epochs:
            Number of training epochs.
        steps_per_epoch:
            Environment steps collected per epoch.
        batch_size:
            Mini-batch size for gradient updates.

        Returns
        -------
        list of float
            Summed (undiscounted) reward for each epoch.
        """
        obs, _ = env.reset()
        episode_rewards: List[float] = []

        for _ in range(n_epochs):
            epoch_reward: float = 0.0

            for _ in range(steps_per_epoch):
                obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
                with torch.no_grad():
                    mean, _ = self.actor(obs_t)
                    logits: np.ndarray = mean.squeeze(0).cpu().numpy()

                # Add exploration noise in logit space before passing to env.
                noisy_logits: np.ndarray = (
                    logits
                    + np.random.normal(
                        0.0, self.noise_std, size=logits.shape
                    ).astype(np.float32)
                )

                next_obs, reward, terminated, truncated, _ = env.step(noisy_logits)
                done: bool = terminated or truncated

                self.buffer.push(obs, noisy_logits, reward, next_obs, float(done))
                self.update(batch_size=batch_size)

                epoch_reward += float(reward)
                obs = next_obs
                if done:
                    obs, _ = env.reset()

            episode_rewards.append(epoch_reward)

        return episode_rewards

    def get_weights(self, obs: np.ndarray) -> np.ndarray:
        """Return deterministic portfolio weights (no noise) for an observation.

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
            Destination file path (e.g. ``'checkpoints/ddpg.pt'``).
        """
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic_target": self.critic_target.state_dict(),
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
        self.actor_target.load_state_dict(ckpt["actor_target"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
