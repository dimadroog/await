"""RND intrinsic reward as Gymnasium Decorator (game-neutral)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _RunningMeanStd:
    """Welford running mean/variance for intrinsic reward normalization."""

    def __init__(self) -> None:
        self.mean = 0.0
        self._m2 = 0.0
        self.count = 0.0

    def update(self, x: float) -> None:
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self._m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2.0:
            return 1.0
        return float(np.sqrt(max(self._m2 / self.count, 1e-8)))


class _MlpEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RndIntrinsicWrapper(gym.Wrapper):
    """Intrinsic reward via Random Network Distillation (target frozen, predictor trained).

    Incoming env reward is treated as extrinsic. Scalar reward for the algorithm:

        reward = intrinsic_coef * scaled_intrinsic + extrinsic_coef * extrinsic

    Phase gating uses ``phase_intrinsic_scale`` from the caller (no hard-coded phase ids).
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        intrinsic_coef: float = 1.0,
        extrinsic_coef: float = 0.0,
        phase_intrinsic_scale: Mapping[str, float] | None = None,
        default_phase_scale: float = 1.0,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        grid_size: int = 14,
        learning_rate: float = 1e-3,
        reward_norm_clip: float = 5.0,
        device: str = "cpu",
    ) -> None:
        super().__init__(env)
        self.intrinsic_coef = float(intrinsic_coef)
        self.extrinsic_coef = float(extrinsic_coef)
        self.phase_intrinsic_scale = {str(k): float(v) for k, v in dict(phase_intrinsic_scale or {}).items()}
        self.default_phase_scale = float(default_phase_scale)
        self.grid_size = int(grid_size)
        self.reward_norm_clip = float(reward_norm_clip)
        self.device = torch.device(device)

        self._obs_mode, self._feature_dim = self._resolve_obs_layout(
            env.observation_space, self.grid_size
        )
        self._target = _MlpEncoder(self._feature_dim, hidden_dim, embedding_dim).to(self.device)
        self._predictor = _MlpEncoder(self._feature_dim, hidden_dim, embedding_dim).to(self.device)
        self._target.eval()
        for p in self._target.parameters():
            p.requires_grad_(False)
        self._optimizer = torch.optim.Adam(self._predictor.parameters(), lr=learning_rate)
        self._err_stats = _RunningMeanStd()
        self.episode_intrinsic = 0.0

    @staticmethod
    def _resolve_obs_layout(space: gym.Space, grid_size: int) -> tuple[str, int]:
        if not isinstance(space, gym.spaces.Box):
            raise TypeError(f"RndIntrinsicWrapper expects Box observation_space, got {type(space)}")
        shape = tuple(int(x) for x in space.shape)
        if len(shape) == 1:
            return "vector", shape[0]
        if len(shape) == 3:
            return "chw", grid_size * grid_size
        raise ValueError(f"unsupported observation shape {shape}; expected rank-1 or (C,H,W)")

    def _phase_scale(self, info: dict[str, Any]) -> float:
        phase_id = info.get("phase_id")
        if phase_id is None:
            return self.default_phase_scale
        key = str(phase_id)
        if key in self.phase_intrinsic_scale:
            return self.phase_intrinsic_scale[key]
        return self.default_phase_scale

    def _features_from_obs(self, obs: np.ndarray) -> torch.Tensor:
        arr = np.asarray(obs, dtype=np.float32)
        if self._obs_mode == "vector":
            flat = arr.reshape(-1)
            if flat.shape[0] != self._feature_dim:
                raise ValueError(
                    f"vector obs length {flat.shape[0]} != expected {self._feature_dim}"
                )
            return torch.as_tensor(flat, device=self.device).unsqueeze(0)

        if arr.ndim != 3:
            raise ValueError(f"expected (C,H,W) obs, got shape {arr.shape}")
        # Last channel/frame of stack.
        frame = arr[-1]
        # (1, 1, H, W) for adaptive avg pool → grid_size×grid_size
        t = torch.as_tensor(frame, device=self.device).unsqueeze(0).unsqueeze(0)
        pooled = F.adaptive_avg_pool2d(t, (self.grid_size, self.grid_size))
        return pooled.reshape(1, -1)

    def _prediction_error(self, obs: np.ndarray) -> float:
        feats = self._features_from_obs(obs)
        with torch.no_grad():
            target = self._target(feats)
        pred = self._predictor(feats)
        loss = F.mse_loss(pred, target)
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._optimizer.step()
        return float(loss.detach().cpu().item())

    def _normalize_error(self, raw_error: float) -> float:
        self._err_stats.update(raw_error)
        # MSE >= 0; divide by running std (no mean subtract) so early steps stay positive.
        normed = raw_error / self._err_stats.std
        return float(np.clip(normed, 0.0, self.reward_norm_clip))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode_intrinsic = 0.0
        info = dict(info)
        info.setdefault("reward_intrinsic", 0.0)
        info.setdefault("reward_extrinsic", 0.0)
        info.setdefault("rnd_prediction_error", 0.0)
        info.setdefault("rnd_intrinsic_scale", self._phase_scale(info))
        return obs, info

    def step(self, action):
        obs, extrinsic, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        extrinsic_f = float(extrinsic)

        raw_error = self._prediction_error(obs)
        novelty = self._normalize_error(raw_error)
        scale = self._phase_scale(info)
        reward_intrinsic = scale * novelty

        reward = self.intrinsic_coef * reward_intrinsic + self.extrinsic_coef * extrinsic_f
        self.episode_intrinsic += reward_intrinsic

        info["reward_extrinsic"] = extrinsic_f
        info["reward_intrinsic"] = reward_intrinsic
        info["rnd_prediction_error"] = raw_error
        info["rnd_intrinsic_scale"] = scale
        info["episode_intrinsic"] = self.episode_intrinsic
        return obs, float(reward), terminated, truncated, info


def load_rnd_section(game_id: str) -> dict[str, Any]:
    """Read optional ``rnd:`` block from games/<id>/env_config.yaml (no game literals)."""
    from project_paths import game_dir, load_yaml

    path = game_dir(game_id) / "env_config.yaml"
    if not path.is_file():
        return {}
    root = load_yaml(path) or {}
    section = root.get("rnd")
    return dict(section) if isinstance(section, dict) else {}


def resolve_rnd_wrapper_kwargs(
    game_id: str,
    *,
    intrinsic_coef: float | None = None,
    extrinsic_coef: float | None = None,
) -> dict[str, Any]:
    """Merge plugin ``rnd:`` with optional CLI overrides into RndIntrinsicWrapper kwargs."""
    section = load_rnd_section(game_id)
    phase_raw = section.get("phase_intrinsic_scale") or {}
    phase_scale = {str(k): float(v) for k, v in dict(phase_raw).items()} if isinstance(phase_raw, dict) else {}

    i_coef = float(intrinsic_coef) if intrinsic_coef is not None else float(section.get("intrinsic_coef", 1.0))
    e_coef = float(extrinsic_coef) if extrinsic_coef is not None else float(section.get("extrinsic_coef", 0.0))

    kwargs: dict[str, Any] = {
        "intrinsic_coef": i_coef,
        "extrinsic_coef": e_coef,
        "phase_intrinsic_scale": phase_scale,
        "default_phase_scale": float(section.get("default_phase_scale", 1.0)),
    }
    for key in ("embedding_dim", "hidden_dim", "grid_size", "learning_rate", "reward_norm_clip"):
        if key in section:
            kwargs[key] = section[key]
    if "device" in section:
        kwargs["device"] = str(section["device"])
    return kwargs


def maybe_wrap_rnd(
    env: gym.Env,
    game_id: str,
    *,
    enabled: bool = True,
    intrinsic_coef: float | None = None,
    extrinsic_coef: float | None = None,
) -> gym.Env:
    """Apply RndIntrinsicWrapper when enabled; otherwise return env unchanged."""
    if not enabled:
        return env
    kwargs = resolve_rnd_wrapper_kwargs(
        game_id,
        intrinsic_coef=intrinsic_coef,
        extrinsic_coef=extrinsic_coef,
    )
    return RndIntrinsicWrapper(env, **kwargs)
