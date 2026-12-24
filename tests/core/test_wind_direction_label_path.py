"""MISOL reading -> sensor worker -> image label, using the real code at each step.

Needs the image processing libraries, so it has its own CI job.
"""
import multiprocessing
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import pytest

if sys.version_info < (3, 11):
    pytest.skip('misol-wind-vane requires Python 3.11+', allow_module_level=True)

pytest.importorskip('cv2', reason='image processing libraries are not installed')

from misol_vane import integration  # noqa: E402
from misol_vane.vane import DirectionTable  # noqa: E402


class FakeADC:
    ratio = dict(DirectionTable.from_resistances().entries)[90.0]

    def __init__(self, args):
        pass

    def read_voltage(self, channel):
        return 3.3 * self.ratio

    def close(self):
        pass


def test_sensor_heading_reaches_image_label(monkeypatch, tmp_path):
    monkeypatch.setenv('MISOL_VANE_CALIBRATION', str(tmp_path / 'calibration.json'))
    monkeypatch.setattr(integration, 'make_adc', FakeADC)
    monkeypatch.setitem(sys.modules, 'dbus', mock.MagicMock())  # system library, unused here

    from indi_allsky import constants
    from indi_allsky.processing import ImageProcessor
    from indi_allsky.sensor import SensorWorker

    sensors_user_av = multiprocessing.Array('f', [0.0] * 110)
    config = {
        'IMAGE_LABEL_TEMPLATE': '{wind_dir}',
        'TEMP_SENSOR': {'A_CLASSNAME': 'blinka_wind_direction_sensor_misol_ads1115'},
    }
    worker = SensorWorker(0, config, None, None, None, sensors_user_av, [0.0], [0.0])
    worker.init_sensors()

    processor = ImageProcessor.__new__(ImageProcessor)
    processor.config = config
    processor.sensors_user_av = sensors_user_av
    processor.sensors_temp_av = [0.0] * 60
    processor.position_av = [0.0] * 5
    processor.night_av = [False, False]
    processor.stack_count = 1
    processor._camera_sqm_raw_mag = 0.0
    processor._astrometric_data = defaultdict(float)
    processor.get_extra_text = lambda: []
    processor.get_adsb_aircraft_text = lambda aircraft: []
    processor.get_satellite_tracking_text = lambda: []

    image_ref = SimpleNamespace(
        exposure=1.0, exp_date=None, exp_date_utc=None, day_date=None, gain=1,
        sqm_value=0.0, stars=[], lines=[], owner='', location='', kpindex=0,
        ovation_max=0, aurora_mag_bt=0, aurora_mag_gsm_bz=0, aurora_plasma_density=0,
        aurora_plasma_speed=0, aurora_plasma_temp=0, aurora_n_hemi_gw=0,
        aurora_s_hemi_gw=0, smoke_rating=0,
    )

    worker.update_sensors()
    assert sensors_user_av[constants.SENSOR_USER_WIND_DIR] == 90.0
    assert processor.get_image_label(image_ref, [], {}) == 'E'

    worker.sensors[0].adc.ratio = 1.0  # open circuit
    worker.update_sensors()
    assert processor.get_image_label(image_ref, [], {}) == 'Error'
