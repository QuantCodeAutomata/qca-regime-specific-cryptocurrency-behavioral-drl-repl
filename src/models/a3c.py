"""A3C (Asynchronous Advantage Actor-Critic) portfolio agent using PyTorch.

Custom implementation — ``stable-baselines3`` does not provide A3C.

Implementation note
-------------------
Full asynchronous A3C requires OS-level multiprocessing with shared memory
for gradient communication across workers.  Running multiple Python processes
inside a container is fragile and not portable.

**This module implements A3C-sync**: a synchronous, single-process
approximation that is functionally equivalent to A3C in terms of gradient
diversity.  ``n_workers`` parallel environment rollouts are collected
*sequentially* in a single process; the resulting gradients are accumulated
and averaged before a single shared-parameter update is applied.

This is identical to parallel A2C and is the approach used by OpenAI's
"A3C without asynchrony" baseline.  The behaviour converges to true A3C as
wall-clock timing constraints are relaxed.

Architecture
------------
Same as A2C:
* **Actor**: ``input → 320 → 160 → 80`` (tanh) → mean (tanh × 2) + std
  (softplus).
* **Critic**: ``input → 64 → 16 → 4`` (tanh) → value (ReLU).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .a2c import ActorNetwork, CriticNetwork


class A3CAgent:
    """A3C-sync agent for portfolio optimisation.

    Maintains a single shared set of actor and critic parameters.  During
    training, ``n_workers`` environment rollouts are collected sequentially
    and their gradients are accumulated (averaged) before each parameter
    update — reproducing the diversity benefit of asynchronous workers without
    OS-level multiprocessing.

    Notes
    -----
    Documented as: *'A3C implemented as synchronous parallel A2C (A3C-sync)'*.
    No ``torch.multiprocessing`` is used.  Worker parallelism is simulated by
    sequential rollout collection followed by averaged gradient application.
    """

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        n_workers: int = 4,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        device: str = "cpu",
    ) -> None:
        """Initialise the A3C-sync agent.

        Parameters
        ----------
        input_dim:
            Observation dimension.
        n_assets:
            Number of portfolio assets.
        n_workers:
            Number of simulated parallel workers (sequential rollout
            collection; no actual multiprocessing).
        lr_actor:
            Adam learning rate for the shared actor.
        lr_critic:
            Adam learning rate for the shared critic.
        gamma:
            Discount factor for future rewards.
        entropy_coef:
            Weight on the entropy bonus to encourage exploration.
        device:
            PyTorch device string (``'cpu'`` or ``'cuda'``).
        """
        self.n_assets: int = n_assets
        self.n_workers: int = max(1, n_workers)
        self.gamma: float = gamma
        self.entropy_coef: float = entropy_coef
        self.device: torch.device = torch.device(device)

        # Shared parameters — updated by accumulated multi-worker gradients.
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

    def _collect_rollout(
        self,
        env: "PortfolioEnv",  # noqa: F821
        obs: np.ndarray,
        steps: int,
    ) -> Tuple[
        List[np.ndarray],
        List[np.ndarray],
        List[float],
        List[np.ndarray],
        List[float],
        np.ndarray,
        bool,
    ]:
        """Collect ``steps`` transitions from one environment.

        Parameters
        ----------
        env:
            Environment to interact with.
        obs:
            Current observation (carried across calls for continuous rollouts).
        steps:
            Number of steps to collect.

        Returns
        -------
        obs_buf, act_buf, rew_buf, next_obs_buf, done_buf:
            Collected transition components.
        final_obs:
            Observation after the last step.
        episode_ended:
            Whether the episode was reset during collection.
        """
        obs_buf: List[np.ndarray] = []
        act_buf: List[np.ndarray] = []
        rew_buf: List[float] = []
        next_obs_buf: List[np.ndarray] = []
        done_buf: List[float] = []
        episode_ended: bool = False

        for _ in range(steps):
            obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
            with torch.no_grad():
                mean, std = self.actor(obs_t)
                dist = Normal(mean, std)
                raw_action: np.ndarray = dist.sample().squeeze(0).cpu().numpy()

            next_obs, reward, terminated, truncated, _ = env.step(raw_action)
            done: bool = terminated or truncated

            obs_buf.append(obs)
            act_buf.append(raw_action)
            rew_buf.append(float(reward))
            next_obs_buf.append(next_obs)
            done_buf.append(float(done))

            obs = next_obs
            if done:
                obs, _ = env.reset()
                episode_ended = True

        return obs_buf, act_buf, rew_buf, next_obs_buf, done_buf, obs, episode_ended

    def _compute_losses(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute actor loss, critic loss, and entropy for one worker's batch.

        Parameters
        ----------
        obs, actions, rewards, next_obs, dones:
            Batched transition arrays from a single worker rollout.

        Returns
        -------
        actor_loss, critic_loss, entropy:
            Scalar tensors ready for ``.backward()``.
        """
        obs_t = self._to_tensor(obs)
        actions_t = self._to_tensor(actions)
        rewards_t = self._to_tensor(rewards).unsqueeze(1)
        next_obs_t = self._to_tensor(next_obs)
        dones_t = self._to_tensor(dones).unsqueeze(1)

        with torch.no_grad():
            next_values = self.critic(next_obs_t)
            targets = rewards_t + self.gamma * next_values * (1.0 - dones_t)

        values = self.critic(obs_t)
        advantages = (targets - values).detach()
        critic_loss: torch.Tensor = F.mse_loss(values, targets)

        mean, std = self.actor(obs_t)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions_t).sum(dim=-1, keepdim=True)
        entropy: torch.Tensor = dist.entropy().sum(dim=-1).mean()
        actor_loss: torch.Tensor = (
            -(log_probs * advantages).mean() - self.entropy_coef * entropy
        )

        return actor_loss, critic_loss, entropy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Choose portfolio weights for the given observation.

        Parameters
        ----------
        obs:
            Observation array of shape ``(obs_dim,)``.
        deterministic:
            If ``True``, use the mean action without sampling.

        Returns
        -------
        np.ndarray
            Long-only portfolio weights summing to 1, shape ``(N,)``.
        """
        obs_t: torch.Tensor = self._to_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            mean, std = self.actor(obs_t)

        if deterministic:
            action: torch.Tensor = mean
        else:
            dist = Normal(mean, std)
            action = dist.sample()

        weights: np.ndarray = F.softmax(action.squeeze(0), dim=-1).cpu().numpy()
        return weights

    def update_parallel(
        self,
        envs: List["PortfolioEnv"],  # noqa: F821
        steps: int = 64,
    ) -> Dict[str, float]:
        """Collect rollouts from all worker environments and update shared parameters.

        Gradients from all workers are accumulated and averaged before a
        single optimiser step is applied — the synchronous A3C update rule.

        Parameters
        ----------
        envs:
            List of :class:`~src.environment.PortfolioEnv` instances, one per
            worker.  Each env maintains its own episode state independently.
        steps:
            Number of environment steps to collect from each worker.

        Returns
        -------
        dict
            ``{'actor_loss': float, 'critic_loss': float, 'entropy': float}``
            averaged across workers.
        """
        n_workers: int = len(envs)
        total_actor_loss: float = 0.0
        total_critic_loss: float = 0.0
        total_entropy: float = 0.0

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()

        for worker_id, env in enumerate(envs):
            # Each worker starts from the environment's current state.
            obs, _ = env.reset()

            (
                obs_buf, act_buf, rew_buf, next_obs_buf, done_buf,
                _, _
            ) = self._collect_rollout(env, obs, steps)

            actor_loss, critic_loss, entropy = self._compute_losses(
                np.array(obs_buf, dtype=np.float32),
                np.array(act_buf, dtype=np.float32),
                np.array(rew_buf, dtype=np.float32),
                np.array(next_obs_buf, dtype=np.float32),
                np.array(done_buf, dtype=np.float32),
            )

            # Accumulate scaled gradients (will average by dividing after loop).
            (actor_loss / n_workers).backward()
            (critic_loss / n_workers).backward()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += entropy.item()

        # Single shared-parameter update after all workers have contributed.
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        return {
            "actor_loss": total_actor_loss / n_workers,
            "critic_loss": total_critic_loss / n_workers,
            "entropy": total_entropy / n_workers,
        }

    def train_on_env(
        self,
        env: "PortfolioEnv",  # noqa: F821
        n_epochs: int = 50,
        steps_per_epoch: int = 256,
    ) -> List[float]:
        """Train the A3C-sync agent on a single environment.

        When ``n_workers == 1`` this is equivalent to A2C.  For
        ``n_workers > 1`` the single env is reset ``n_workers`` times per
        epoch so that each simulated worker contributes an independent rollout
        (from the start of the episode), preserving gradient diversity.

        Parameters
        ----------
        env:
            :class:`~src.environment.PortfolioEnv` instance.
        n_epochs:
            Number of training epochs.
        steps_per_epoch:
            Total environment steps per epoch split across workers
            (``steps_per_epoch // n_workers`` per worker).

        Returns
        -------
        list of float
            Summed (undiscounted) reward for each epoch, averaged across
            workers.
        """
        steps_per_worker: int = max(1, steps_per_epoch // self.n_workers)
        episode_rewards: List[float] = []

        for _ in range(n_epochs):
            # Build worker envs by reusing the single env: collect independent
            # rollouts sequentially, each starting from a fresh reset.
            total_reward: float = 0.0

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()

            total_actor_loss: float = 0.0
            total_critic_loss: float = 0.0
            total_entropy: float = 0.0

            for _ in range(self.n_workers):
                obs, _ = env.reset()

                (
                    obs_buf, act_buf, rew_buf, next_obs_buf, done_buf,
                    _, _
                ) = self._collect_rollout(env, obs, steps_per_worker)

                total_reward += float(np.sum(rew_buf))

                actor_loss, critic_loss, entropy = self._compute_losses(
                    np.array(obs_buf, dtype=np.float32),
                    np.array(act_buf, dtype=np.float32),
                    np.array(rew_buf, dtype=np.float32),
                    np.array(next_obs_buf, dtype=np.float32),
                    np.array(done_buf, dtype=np.float32),
                )

                (actor_loss / self.n_workers).backward()
                (critic_loss / self.n_workers).backward()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()

            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
            self.actor_optimizer.step()
            self.critic_optimizer.step()

            episode_rewards.append(total_reward / self.n_workers)

        return episode_rewards

    def get_weights(self, obs: np.ndarray) -> np.ndarray:
        """Return deterministic portfolio weights (softmax of actor mean).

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
        """Persist shared network parameters to disk.

        Parameters
        ----------
        path:
            Destination file path (e.g. ``'checkpoints/a3c.pt'``).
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
        """Restore shared network parameters from a checkpoint.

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
