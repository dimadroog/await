"""RndIntrinsicWrapper: info keys, mix, phase scale, predictor learns; config resolve."""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from rewards.rnd_wrapper import (
    RndIntrinsicWrapper,
    maybe_wrap_rnd,
    resolve_rnd_wrapper_kwargs,
)

OBS_SHAPE = (4, 28, 28)


class _DummyObsEnv(gym.Env):
    """Minimal env: controllable obs, phase_id, and base (extrinsic) reward."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(0.0, 1.0, OBS_SHAPE, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(1)
        self._obs = np.zeros(OBS_SHAPE, dtype=np.float32)
        self._phase_id = "gameplay"
        self._base_reward = 0.0

    def set_obs(self, obs: np.ndarray) -> None:
        self._obs = np.asarray(obs, dtype=np.float32)

    def set_phase(self, phase_id: str) -> None:
        self._phase_id = phase_id

    def set_base_reward(self, reward: float) -> None:
        self._base_reward = float(reward)

    def reset(self, *, seed=None, options=None):
        return self._obs.copy(), {"phase_id": self._phase_id}

    def step(self, action):
        return (
            self._obs.copy(),
            self._base_reward,
            False,
            False,
            {"phase_id": self._phase_id},
        )


def _wrap(**kwargs) -> tuple[RndIntrinsicWrapper, _DummyObsEnv]:
    inner = _DummyObsEnv()
    wrapped = RndIntrinsicWrapper(inner, **kwargs)
    return wrapped, inner


def test_info_keys_present() -> None:
    env, _ = _wrap()
    env.reset()
    _, _, _, _, info = env.step(0)
    assert "reward_intrinsic" in info
    assert "reward_extrinsic" in info
    assert "rnd_prediction_error" in info
    assert "rnd_intrinsic_scale" in info


def test_extrinsic_coef_zero_keeps_extrinsic_in_info() -> None:
    env, inner = _wrap(extrinsic_coef=0.0, intrinsic_coef=1.0)
    env.reset()
    inner.set_base_reward(42.0)
    # Distinct obs so novelty is non-trivial.
    inner.set_obs(np.random.default_rng(0).random(OBS_SHAPE, dtype=np.float32))
    _, reward, _, _, info = env.step(0)
    assert info["reward_extrinsic"] == 42.0
    assert abs(reward - info["reward_intrinsic"]) < 1e-6


def test_phase_scale_zeros_intrinsic_on_title() -> None:
    env, inner = _wrap(
        phase_intrinsic_scale={"title": 0.0},
        default_phase_scale=1.0,
        extrinsic_coef=0.0,
    )
    # Warm up stats / nets on gameplay so later title step has a defined path.
    inner.set_phase("gameplay")
    inner.set_obs(np.random.default_rng(1).random(OBS_SHAPE, dtype=np.float32))
    env.reset()
    _, _, _, _, info_play = env.step(0)
    assert info_play["rnd_intrinsic_scale"] == 1.0
    assert info_play["reward_intrinsic"] > 0.0

    inner.set_phase("title")
    inner.set_obs(np.random.default_rng(2).random(OBS_SHAPE, dtype=np.float32))
    _, reward, _, _, info_title = env.step(0)
    assert info_title["rnd_intrinsic_scale"] == 0.0
    assert info_title["reward_intrinsic"] == 0.0
    assert reward == 0.0
    # Raw error still computed (predictor trains), only scale gates the reward.
    assert info_title["rnd_prediction_error"] >= 0.0


def test_prediction_error_drops_on_repeated_obs() -> None:
    env, inner = _wrap(extrinsic_coef=0.0, learning_rate=1e-2)
    fixed = np.random.default_rng(3).random(OBS_SHAPE, dtype=np.float32)
    inner.set_obs(fixed)
    inner.set_phase("gameplay")
    env.reset()

    errors: list[float] = []
    for _ in range(40):
        _, _, _, _, info = env.step(0)
        errors.append(float(info["rnd_prediction_error"]))

    early = float(np.mean(errors[:8]))
    late = float(np.mean(errors[-8:]))
    assert late < early, f"expected predictor to fit fixed obs: early={early} late={late}"


def test_resolve_rnd_kwargs_from_env_config(tmp_path: Path, monkeypatch) -> None:
    game = tmp_path / "games" / "demo_game"
    game.mkdir(parents=True)
    (game / "env_config.yaml").write_text(
        yaml.dump(
            {
                "rnd": {
                    "intrinsic_coef": 0.5,
                    "extrinsic_coef": 0.1,
                    "phase_intrinsic_scale": {"title": 0.0, "intro": 0.0},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "project_paths.game_dir",
        lambda game_id: tmp_path / "games" / game_id,
    )
    kw = resolve_rnd_wrapper_kwargs("demo_game")
    assert kw["intrinsic_coef"] == 0.5
    assert kw["extrinsic_coef"] == 0.1
    assert kw["phase_intrinsic_scale"] == {"title": 0.0, "intro": 0.0}

    kw_cli = resolve_rnd_wrapper_kwargs("demo_game", intrinsic_coef=2.0, extrinsic_coef=0.0)
    assert kw_cli["intrinsic_coef"] == 2.0
    assert kw_cli["extrinsic_coef"] == 0.0


def test_maybe_wrap_rnd_enabled_disabled(tmp_path: Path, monkeypatch) -> None:
    game = tmp_path / "games" / "demo_game"
    game.mkdir(parents=True)
    (game / "env_config.yaml").write_text("rnd: {}\n", encoding="utf-8")
    monkeypatch.setattr(
        "project_paths.game_dir",
        lambda game_id: tmp_path / "games" / game_id,
    )
    inner = _DummyObsEnv()
    wrapped = maybe_wrap_rnd(inner, "demo_game", enabled=True)
    assert isinstance(wrapped, RndIntrinsicWrapper)
    plain = maybe_wrap_rnd(inner, "demo_game", enabled=False)
    assert plain is inner


def test_train_ppo_rnd_cli_defaults() -> None:
    from train.train_ppo import build_parser

    args = build_parser().parse_args([])
    assert args.rnd is True
    assert args.rnd_intrinsic_coef is None
    assert args.rnd_extrinsic_coef is None
    args_off = build_parser().parse_args(["--no-rnd"])
    assert args_off.rnd is False
