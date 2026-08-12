"""Tests for src/models: A2CAgent, A3CAgent, DDPGAgent, ReplayBuffer."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import A2CAgent, A3CAgent, DDPGAgent
from src.models.ddpg import ReplayBuffer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _obs(dim: int) -> np.ndarray:
    """Random observation vector."""
    rng = np.random.default_rng(0)
    return rng.standard_normal(dim).astype(np.float32)


# ---------------------------------------------------------------------------
# A2CAgent
# ---------------------------------------------------------------------------

class TestA2CAgent:
    """Tests for A2CAgent."""

    def test_get_weights_shape(self) -> None:
        """get_weights must return an array of shape (n_assets,)."""
        agent = A2CAgent(input_dim=10, n_assets=4, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert w.shape == (4,)

    def test_weights_sum_to_one(self) -> None:
        """Softmax output must sum to 1.0."""
        agent = A2CAgent(input_dim=8, n_assets=3, device="cpu")
        obs   = _obs(8)
        w     = agent.get_weights(obs)
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-5)

    def test_weights_non_negative(self) -> None:
        """All portfolio weights must be ≥ 0 (long-only constraint)."""
        agent = A2CAgent(input_dim=8, n_assets=5, device="cpu")
        obs   = _obs(8)
        w     = agent.get_weights(obs)
        assert np.all(w >= 0.0)

    def test_select_action_returns_tuple(self) -> None:
        """select_action must return (weights, log_prob, value)."""
        agent  = A2CAgent(input_dim=6, n_assets=3, device="cpu")
        obs    = _obs(6)
        result = agent.select_action(obs)
        assert len(result) == 3
        weights, log_prob, value = result
        assert weights.shape == (3,)
        assert isinstance(float(log_prob), float)
        assert isinstance(float(value), float)

    def test_select_action_deterministic_shape(self) -> None:
        """Deterministic select_action must return the same shape."""
        agent  = A2CAgent(input_dim=6, n_assets=3, device="cpu")
        obs    = _obs(6)
        w, _, _ = agent.select_action(obs, deterministic=True)
        assert w.shape == (3,)

    def test_save_and_load(self) -> None:
        """Saved and reloaded agent must produce identical weights."""
        agent  = A2CAgent(input_dim=12, n_assets=4, device="cpu")
        obs    = _obs(12)
        w_orig = agent.get_weights(obs).copy()

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            agent.save(ckpt_path)
            agent2 = A2CAgent(input_dim=12, n_assets=4, device="cpu")
            agent2.load(ckpt_path)
            w_loaded = agent2.get_weights(obs)
            np.testing.assert_allclose(w_orig, w_loaded, rtol=1e-5)
        finally:
            Path(ckpt_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# A3CAgent
# ---------------------------------------------------------------------------

class TestA3CAgent:
    """Tests for A3CAgent."""

    def test_get_weights_shape(self) -> None:
        """get_weights must return an array of shape (n_assets,)."""
        agent = A3CAgent(input_dim=10, n_assets=5, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert w.shape == (5,)

    def test_weights_sum_to_one(self) -> None:
        """Output weights must sum to 1.0."""
        agent = A3CAgent(input_dim=10, n_assets=5, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-5)

    def test_weights_non_negative(self) -> None:
        """All weights must be non-negative."""
        agent = A3CAgent(input_dim=10, n_assets=5, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert np.all(w >= 0.0)

    def test_save_and_load(self) -> None:
        """Checkpoint round-trip must preserve weights exactly."""
        agent  = A3CAgent(input_dim=8, n_assets=3, device="cpu")
        obs    = _obs(8)
        w_orig = agent.get_weights(obs).copy()

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            agent.save(ckpt_path)
            agent2 = A3CAgent(input_dim=8, n_assets=3, device="cpu")
            agent2.load(ckpt_path)
            w_loaded = agent2.get_weights(obs)
            np.testing.assert_allclose(w_orig, w_loaded, rtol=1e-5)
        finally:
            Path(ckpt_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# DDPGAgent
# ---------------------------------------------------------------------------

class TestDDPGAgent:
    """Tests for DDPGAgent."""

    def test_get_weights_shape(self) -> None:
        """get_weights must return an array of shape (n_assets,)."""
        agent = DDPGAgent(input_dim=10, n_assets=4, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert w.shape == (4,)

    def test_weights_non_negative(self) -> None:
        """DDPG weights must be non-negative (softmax output)."""
        agent = DDPGAgent(input_dim=10, n_assets=4, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert np.all(w >= 0.0)

    def test_weights_sum_to_one(self) -> None:
        """DDPG portfolio weights must sum to 1.0."""
        agent = DDPGAgent(input_dim=10, n_assets=4, device="cpu")
        obs   = _obs(10)
        w     = agent.get_weights(obs)
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-5)

    def test_save_and_load(self) -> None:
        """Checkpoint round-trip preserves get_weights output."""
        agent  = DDPGAgent(input_dim=8, n_assets=3, device="cpu")
        obs    = _obs(8)
        w_orig = agent.get_weights(obs).copy()

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            agent.save(ckpt_path)
            agent2 = DDPGAgent(input_dim=8, n_assets=3, device="cpu")
            agent2.load(ckpt_path)
            w_loaded = agent2.get_weights(obs)
            np.testing.assert_allclose(w_orig, w_loaded, rtol=1e-5)
        finally:
            Path(ckpt_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# ReplayBuffer
# ---------------------------------------------------------------------------

class TestReplayBuffer:
    """Tests for DDPG ReplayBuffer."""

    def _make_transition(self, obs_dim: int, act_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        obs      = rng.standard_normal(obs_dim).astype(np.float32)
        action   = rng.standard_normal(act_dim).astype(np.float32)
        reward   = float(rng.standard_normal())
        next_obs = rng.standard_normal(obs_dim).astype(np.float32)
        done     = 0.0
        return obs, action, reward, next_obs, done

    def test_push_increases_length(self) -> None:
        """Each push must increment the buffer length by 1."""
        buf = ReplayBuffer(capacity=100)
        assert len(buf) == 0
        obs, action, reward, next_obs, done = self._make_transition(8, 4)
        buf.push(obs, action, reward, next_obs, done)
        assert len(buf) == 1
        buf.push(obs, action, reward, next_obs, done)
        assert len(buf) == 2

    def test_sample_shapes(self) -> None:
        """Sampled batch must have the correct leading batch dimension."""
        obs_dim, act_dim, batch_size = 10, 5, 4
        buf = ReplayBuffer(capacity=50)
        for i in range(20):
            t = self._make_transition(obs_dim, act_dim, seed=i)
            buf.push(*t)

        obs_b, act_b, rew_b, nobs_b, done_b = buf.sample(batch_size)
        assert obs_b.shape  == (batch_size, obs_dim)
        assert act_b.shape  == (batch_size, act_dim)
        assert rew_b.shape  == (batch_size,)
        assert nobs_b.shape == (batch_size, obs_dim)
        assert done_b.shape == (batch_size,)

    def test_capacity_limit(self) -> None:
        """Buffer must not exceed its declared capacity."""
        cap = 5
        buf = ReplayBuffer(capacity=cap)
        obs, action, reward, next_obs, done = self._make_transition(4, 2)
        for _ in range(20):
            buf.push(obs, action, reward, next_obs, done)
        assert len(buf) == cap

    def test_sample_returns_float32(self) -> None:
        """Sampled arrays must have dtype float32."""
        buf = ReplayBuffer(capacity=50)
        for i in range(10):
            t = self._make_transition(6, 3, seed=i)
            buf.push(*t)
        obs_b, act_b, rew_b, nobs_b, done_b = buf.sample(5)
        for arr in (obs_b, act_b, rew_b, nobs_b, done_b):
            assert arr.dtype == np.float32

    def test_sample_raises_when_buffer_too_small(self) -> None:
        """Sampling more items than stored must raise an error."""
        buf = ReplayBuffer(capacity=100)
        buf.push(*self._make_transition(4, 2))   # only 1 item
        with pytest.raises(Exception):
            buf.sample(10)   # asking for 10 from a buffer of 1
