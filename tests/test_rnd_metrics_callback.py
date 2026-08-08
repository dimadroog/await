from unittest.mock import MagicMock

from train.rnd_metrics_callback import RndMetricsCallback


def test_rnd_metrics_callback_averages_over_rollout() -> None:
    cb = RndMetricsCallback()
    model = MagicMock()
    model.logger = MagicMock()
    cb.model = model
    cb.locals = {
        "infos": [
            {
                "reward_intrinsic": 2.0,
                "reward_extrinsic": 10.0,
                "rnd_prediction_error": 0.4,
            },
            {
                "reward_intrinsic": 4.0,
                "reward_extrinsic": 0.0,
                "rnd_prediction_error": 0.6,
            },
        ]
    }
    assert cb._on_step() is True
    cb.locals = {
        "infos": [
            {
                "reward_intrinsic": 0.0,
                "reward_extrinsic": 5.0,
                "rnd_prediction_error": 0.2,
            }
        ]
    }
    assert cb._on_step() is True

    cb._on_rollout_end()

    # means: intrinsic (2+4+0)/3=2, extrinsic (10+0+5)/3=5, err (0.4+0.6+0.2)/3=0.4
    model.logger.record.assert_any_call("rnd/intrinsic_mean", 2.0, exclude="tensorboard")
    model.logger.record.assert_any_call("rnd/extrinsic_mean", 5.0, exclude="tensorboard")
    model.logger.record.assert_any_call(
        "rnd/prediction_error_mean", 0.4, exclude="tensorboard"
    )


def test_rnd_metrics_callback_skips_infos_without_rnd_keys() -> None:
    cb = RndMetricsCallback()
    model = MagicMock()
    model.logger = MagicMock()
    cb.model = model
    cb.locals = {"infos": [{"phase_id": "gameplay"}, {"max_checkpoint": 1}]}
    cb._on_step()
    cb._on_rollout_end()
    model.logger.record.assert_not_called()


def test_rnd_metrics_callback_resets_between_rollouts() -> None:
    cb = RndMetricsCallback()
    model = MagicMock()
    model.logger = MagicMock()
    cb.model = model
    cb.locals = {
        "infos": [
            {
                "reward_intrinsic": 1.0,
                "reward_extrinsic": 0.0,
                "rnd_prediction_error": 1.0,
            }
        ]
    }
    cb._on_step()
    cb._on_rollout_end()
    model.logger.record.reset_mock()
    cb.locals = {
        "infos": [
            {
                "reward_intrinsic": 3.0,
                "reward_extrinsic": 0.0,
                "rnd_prediction_error": 0.5,
            }
        ]
    }
    cb._on_step()
    cb._on_rollout_end()
    model.logger.record.assert_any_call("rnd/intrinsic_mean", 3.0, exclude="tensorboard")
    model.logger.record.assert_any_call(
        "rnd/prediction_error_mean", 0.5, exclude="tensorboard"
    )
