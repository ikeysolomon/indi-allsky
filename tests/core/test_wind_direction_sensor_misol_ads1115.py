import math

import pytest

integration = pytest.importorskip('misol_vane.integration')

from misol_vane.vane import DirectionTable  # noqa: E402

from indi_allsky.devices.exceptions import DeviceControlException  # noqa: E402
from indi_allsky.devices.sensors import windDirectionSensorMisolAds1115 as misol  # noqa: E402


class FakeADC:
    ratio = dict(DirectionTable.from_resistances().entries)[90.0]

    def __init__(self, args):
        self.args = args
        self.closed = False

    def read_voltage(self, channel):
        return 3.3 * self.ratio

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_hardware(monkeypatch, tmp_path):
    monkeypatch.setenv('MISOL_VANE_CALIBRATION', str(tmp_path / 'calibration.json'))
    monkeypatch.setattr(integration, 'make_adc', FakeADC)


def make_sensor(**kwargs):
    settings = {'pin_1_name': '', 'pin_2_name': '', 'i2c_address': '0x48'}
    settings.update(kwargs)
    return misol.WindDirectionSensorMisolAds1115({}, 'MISOL', None, None, **settings)


def test_reads_heading():
    sensor = make_sensor(pin_1_name='A2', i2c_address='0x49')
    assert (sensor.adc.args.address, sensor.adc.args.channel) == (0x49, 2)
    assert sensor.update() == {'wind_degrees': 90.0, 'data': (90.0,)}


@pytest.mark.parametrize('ratio', [0.0, 1.0])
def test_fault_gives_nan(ratio):
    sensor = make_sensor()
    sensor.adc.ratio = ratio
    assert math.isnan(sensor.update()['wind_degrees'])


def test_read_error_gives_nan():
    sensor = make_sensor()

    def fail(channel):
        raise OSError('bus error')

    sensor.adc.read_voltage = fail
    assert math.isnan(sensor.update()['wind_degrees'])


@pytest.mark.parametrize('settings', [{'pin_1_name': 'D5'}, {'i2c_address': 'zz'}])
def test_bad_settings_raise_device_exception(settings):
    with pytest.raises(DeviceControlException):
        make_sensor(**settings)


def test_bad_calibration_update_keeps_last_good():
    sensor = make_sensor()
    adc = sensor.adc
    sensor.calibration_file.write_text('{')
    assert sensor.update()['wind_degrees'] == 90.0
    assert sensor.adc is adc


def test_transient_reload_failure_is_retried(monkeypatch):
    sensor = make_sensor()
    old_adc = sensor.adc
    table = DirectionTable.from_resistances().to_json()
    sensor.calibration_file.write_text(table)

    def fail(args):
        raise OSError('bus busy')

    monkeypatch.setattr(integration, 'make_adc', fail)
    sensor.update()
    assert sensor.adc is old_adc

    monkeypatch.setattr(integration, 'make_adc', FakeADC)
    sensor.update()
    assert sensor.adc is not old_adc
    assert old_adc.closed


def test_direction_type_maps_to_degrees_and_wind_direction():
    from indi_allsky import constants
    from indi_allsky.sensors_mapping import resolve_type_unit_map, TYPE_DEVICE_CLASS_MAP
    assert resolve_type_unit_map({})[constants.SENSOR_DIRECTION_AZIMUTH] == '°'
    assert TYPE_DEVICE_CLASS_MAP[constants.SENSOR_DIRECTION_AZIMUTH] == 'wind_direction'
