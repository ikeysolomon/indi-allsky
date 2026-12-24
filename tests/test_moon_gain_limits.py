from types import SimpleNamespace

import pytest

from indi_allsky.exposure.autogain_exposurepriority_dB import (
    IndiAllSky_Exposure_AutoGain_ExposurePriority_dB_Base,
)


@pytest.mark.parametrize(
    ('night', 'moonmode', 'expected_min', 'expected_max'),
    [
        (False, False, 1, 1),
        (False, True, 1, 1),  # stale Moon Mode flag must not affect daytime limits
        (True, False, 2, 20),
        (True, True, 3, 30),
    ],
)
def test_gain_limits_follow_active_day_night_and_moon_profile(
    night, moonmode, expected_min, expected_max,
):
    exposure = object.__new__(IndiAllSky_Exposure_AutoGain_ExposurePriority_dB_Base)
    exposure.night_av = [int(night), int(moonmode)]
    exposure._expUtils = SimpleNamespace(
        GAIN_MIN_DAY=1,
        GAIN_MAX_DAY=1,
        GAIN_MIN_NIGHT=2,
        GAIN_MAX_NIGHT=20,
        GAIN_MIN_MOONMODE=3,
        GAIN_MAX_MOONMODE=30,
    )

    assert exposure.gain_min == expected_min
    assert exposure.gain_max == expected_max


@pytest.mark.parametrize(
    ('night', 'moonmode', 'configured_gain', 'expected_gain'),
    [
        (False, False, 20, 1),
        (False, True, 20, 1),  # stale Moon Mode flag must not affect daytime gain
        (True, False, 30, 20),
        (True, True, 2, 3),
    ],
)
def test_initial_gain_is_clamped_before_current_and_next_are_set(
    night, moonmode, configured_gain, expected_gain,
):
    # Exercise the same initialization operation used by CaptureWorker.
    from indi_allsky.capture import CaptureWorker

    worker = object.__new__(CaptureWorker)
    worker.night_av = [int(night), int(moonmode)]
    worker._expUtils = SimpleNamespace(
        GAIN_MIN_DAY=1,
        GAIN_MAX_DAY=1,
        GAIN_MIN_NIGHT=2,
        GAIN_MAX_NIGHT=20,
        GAIN_MIN_MOONMODE=3,
        GAIN_MAX_MOONMODE=30,
        GAIN_CURRENT=-1,
        GAIN_NEXT=-1,
    )

    worker._setInitialGain(configured_gain)

    assert worker._expUtils.GAIN_CURRENT == expected_gain
    assert worker._expUtils.GAIN_NEXT == expected_gain
