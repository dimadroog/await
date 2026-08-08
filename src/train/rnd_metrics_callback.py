"""Метрики RND в таблице SB3 (секция rnd/)."""
from __future__ import annotations

from typing import Any

from stable_baselines3.common.callbacks import BaseCallback


class RndMetricsCallback(BaseCallback):
    """Средние intrinsic / extrinsic / prediction error за rollout → logger ``rnd/``.

    Читает ключи из ``info``, которые пишет ``RndIntrinsicWrapper``:
    ``reward_intrinsic``, ``reward_extrinsic``, ``rnd_prediction_error``.
    """

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self._reset_acc()

    def _reset_acc(self) -> None:
        self._n = 0
        self._sum_intrinsic = 0.0
        self._sum_extrinsic = 0.0
        self._sum_pred_error = 0.0

    def _accumulate_infos(self, infos: Any) -> None:
        if not infos:
            return
        for info in infos:
            if not isinstance(info, dict):
                continue
            if "rnd_prediction_error" not in info and "reward_intrinsic" not in info:
                continue
            self._n += 1
            self._sum_intrinsic += float(info.get("reward_intrinsic", 0.0) or 0.0)
            self._sum_extrinsic += float(info.get("reward_extrinsic", 0.0) or 0.0)
            self._sum_pred_error += float(info.get("rnd_prediction_error", 0.0) or 0.0)

    def _on_step(self) -> bool:
        self._accumulate_infos(self.locals.get("infos"))
        return True

    def _on_rollout_end(self) -> None:
        if self._n <= 0:
            self._reset_acc()
            return
        n = float(self._n)
        self.logger.record(
            "rnd/intrinsic_mean",
            round(self._sum_intrinsic / n, 6),
            exclude="tensorboard",
        )
        self.logger.record(
            "rnd/extrinsic_mean",
            round(self._sum_extrinsic / n, 6),
            exclude="tensorboard",
        )
        self.logger.record(
            "rnd/prediction_error_mean",
            round(self._sum_pred_error / n, 6),
            exclude="tensorboard",
        )
        self._reset_acc()
