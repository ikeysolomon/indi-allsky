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
