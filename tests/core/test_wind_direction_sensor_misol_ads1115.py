import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from indi_allsky.devices.sensors import windDirectionSensorMisolAds1115 as misol


def test_calibration_path_matches_standalone_tool(monkeypatch, tmp_path):
    monkeypatch.setenv('MISOL_VANE_CALIBRATION', '~/calibration.json')
    assert misol.calibration_path() == Path('~/calibration.json').expanduser()
    monkeypatch.delenv('MISOL_VANE_CALIBRATION')
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    assert misol.calibration_path() == tmp_path / 'misol-vane' / 'calibration.json'


def test_missing_calibration_uses_published_table(tmp_path):
    table, metadata, calibrated = misol.load_calibration(tmp_path / 'missing.json')
    assert len(table) == 16
    assert metadata == {}
    assert calibrated is False
    for heading, ratio in table:
        assert misol.match_ratio(table, ratio) == (heading, None)


def test_loads_exact_standalone_calibration_format(tmp_path):
    path = tmp_path / 'calibration.json'
    data = {'entries': [
        {'heading_deg': 0.0, 'ratio': 0.2},
        {'heading_deg': 90.0, 'ratio': 0.4},
        {'heading_deg': 180.0, 'ratio': 0.6},
        {'heading_deg': 270.0, 'ratio': 0.8},
    ], 'metadata': {'i2c_address': 72, 'vane_channel': 0, 'supply_sensing_channel': 1}}
    path.write_text(json.dumps(data), encoding='utf-8')
    assert misol.load_calibration(path) == (
        [(0.0, 0.2), (90.0, 0.4), (180.0, 0.6), (270.0, 0.8)],
        data['metadata'], True,
    )


@pytest.mark.parametrize('data', [
    [],
    {'entries': []},
    {'entries': [{'heading_deg': 0, 'ratio': 0.2}]},
    {'entries': [{'heading_deg': 0, 'ratio': 0.2}, {'heading_deg': 90, 'ratio': 1.0}]},
    {'entries': [{'heading_deg': 0, 'ratio': 0.2}, {'heading_deg': 360, 'ratio': 0.4}]},
    {'entries': [{'heading_deg': 0, 'ratio': 0.2}, {'heading_deg': 90, 'ratio': 0.2}]},
])
def test_rejects_invalid_calibration(tmp_path, data):
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError):
        misol.load_calibration(path)


@pytest.mark.parametrize('ratio,fault', [(0.0, 'short'), (0.99, 'open')])
def test_detects_open_and_short_faults(ratio, fault):
    assert misol.match_ratio([(0, 0.2), (90, 0.4), (180, 0.6), (270, 0.8)], ratio) == (None, fault)


def test_sensor_uses_calibration_metadata_and_returns_wind_degrees(monkeypatch, tmp_path):
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps({
        'entries': [
            {'heading_deg': 0.0, 'ratio': 0.2},
            {'heading_deg': 90.0, 'ratio': 0.4},
            {'heading_deg': 180.0, 'ratio': 0.6},
            {'heading_deg': 270.0, 'ratio': 0.8},
        ],
        'metadata': {
            'bus': 1, 'i2c_address': 73, 'vane_channel': 2,
            'supply_sensing_channel': 3, 'full_scale': 2.048,
            'supply_voltage': 3.3, 'declination_deg': 5.0,
        },
    }), encoding='utf-8')
    monkeypatch.setenv('MISOL_VANE_CALIBRATION', str(path))

    ads_instance = SimpleNamespace(gain=None)
    ads_factory = Mock(return_value=ads_instance)

    class FakeAnalogIn:
        def __init__(self, ads, pin):
            self.ads = ads
            self.pin = pin
            self.voltage = {2: 1.32, 3: 3.3}[pin]

    ads_module = ModuleType('adafruit_ads1x15.ads1115')
    ads_module.ADS1115 = ads_factory
    ads_module.P0, ads_module.P1, ads_module.P2, ads_module.P3 = 0, 1, 2, 3
    package = ModuleType('adafruit_ads1x15')
    package.__path__ = []
    analog_module = ModuleType('adafruit_ads1x15.analog_in')
    analog_module.AnalogIn = FakeAnalogIn
    board_module = ModuleType('board')
    board_module.I2C = Mock(return_value='i2c')
    monkeypatch.setitem(sys.modules, 'board', board_module)
    monkeypatch.setitem(sys.modules, 'adafruit_ads1x15', package)
    monkeypatch.setitem(sys.modules, 'adafruit_ads1x15.ads1115', ads_module)
    monkeypatch.setitem(sys.modules, 'adafruit_ads1x15.analog_in', analog_module)

    sensor = misol.WindDirectionSensorMisolAds1115(
        {'TEMP_SENSOR': {}}, 'MISOL', None, None,
        pin_1_name='P0', pin_2_name='notdefined', i2c_address='0x48',
    )
    assert ads_factory.call_args.args == ('i2c',)
    assert ads_factory.call_args.kwargs == {'address': 73}
    assert ads_instance.gain == 2
    assert sensor.vane_input.pin == 2
    assert sensor.supply_input.pin == 3
    assert sensor.update() == {'wind_degrees': 95.0, 'data': (95.0,)}


def test_direction_type_maps_to_degrees_and_wind_direction():
    from indi_allsky import constants
    from indi_allsky.sensors_mapping import resolve_type_unit_map, TYPE_DEVICE_CLASS_MAP
    assert resolve_type_unit_map({})[constants.SENSOR_DIRECTION_AZIMUTH] == '°'
    assert TYPE_DEVICE_CLASS_MAP[constants.SENSOR_DIRECTION_AZIMUTH] == 'wind_direction'
