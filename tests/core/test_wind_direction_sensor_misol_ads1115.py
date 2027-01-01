import io
import json
import logging
import math
import sys

import pytest

if sys.version_info < (3, 11):
    pytest.skip('misol-wind-vane requires Python 3.11+', allow_module_level=True)

# a missing package on 3.11+ must fail the run, not skip it
from misol_vane import integration  # noqa: E402
from misol_vane.cli import main as misol_cli_main  # noqa: E402
from misol_vane.vane import DirectionTable  # noqa: E402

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


def test_read_failure_invalidates_previous_heading_and_recovers(monkeypatch):
    sensor = make_sensor()
    monkeypatch.setattr(misol.time, 'sleep', lambda seconds: None)
    read_voltage = sensor.adc.read_voltage

    assert sensor.update()['wind_degrees'] == 90.0

    def fail(channel):
        raise OSError('temporary bus error')

    sensor.adc.read_voltage = fail
    failed = sensor.update()
    assert math.isnan(failed['wind_degrees'])
    assert math.isnan(failed['data'][0])

    sensor.adc.read_voltage = read_voltage
    recovered = sensor.update()
    assert recovered == {'wind_degrees': 90.0, 'data': (90.0,)}


@pytest.mark.parametrize('settings', [{'pin_1_name': 'D5'}, {'i2c_address': 'zz'}])
def test_bad_settings_give_nan(settings):
    assert math.isnan(make_sensor(**settings).update()['wind_degrees'])


def test_bad_calibration_update_keeps_last_good():
    sensor = make_sensor()
    adc = sensor.adc
    sensor.calibration_file.write_text('{')
    assert sensor.update()['wind_degrees'] == 90.0
    assert sensor.adc is adc


def test_transient_reload_failure_is_retried(monkeypatch, caplog):
    sensor = make_sensor()
    old_adc = sensor.adc
    table = DirectionTable.from_resistances().to_json()
    sensor.calibration_file.write_text(table)

    def fail(args):
        raise OSError('bus busy')

    monkeypatch.setattr(integration, 'make_adc', fail)
    sensor.update()
    assert sensor.adc is old_adc

    # A valid reading from the old instance must not clear the reload failure.
    sensor.update()
    assert sensor.adc is old_adc
    assert caplog.text.count('MISOL vane load failed') == 1

    monkeypatch.setattr(integration, 'make_adc', FakeADC)
    sensor.update()
    assert sensor.adc is not old_adc
    assert old_adc.closed


def test_direction_type_maps_to_degrees_and_wind_direction():
    from indi_allsky import constants
    from indi_allsky.sensors_mapping import resolve_type_unit_map, TYPE_DEVICE_CLASS_MAP
    assert resolve_type_unit_map({})[constants.SENSOR_DIRECTION_AZIMUTH] == '°'
    assert TYPE_DEVICE_CLASS_MAP[constants.SENSOR_DIRECTION_AZIMUTH] == 'wind_direction'


def write_calibration(sensor, rotation=0.0, **metadata):
    data = json.loads(DirectionTable.from_resistances().to_json())
    for entry in data['entries']:
        entry['heading_deg'] = (entry['heading_deg'] + rotation) % 360.0
    data['metadata'] = metadata
    sensor.calibration_file.write_text(json.dumps(data))


class SupplyADC(FakeADC):
    supply = 3.3

    def read_voltage(self, channel):
        if channel == self.args.supply_channel:
            return self.supply
        return self.supply * self.ratio


def test_supply_sensing_is_used_and_validated(monkeypatch):
    monkeypatch.setattr(integration, 'make_adc', SupplyADC)
    sensor = make_sensor(pin_2_name='A1')
    assert sensor.adc.args.supply_channel == 1

    sensor.adc.supply = 3.2  # measured value is used, not the assumed 3.3 V
    assert sensor.update()['wind_degrees'] == 90.0

    sensor.adc.supply = 0.5  # out of range
    assert math.isnan(sensor.update()['wind_degrees'])


def test_supply_channel_cannot_be_vane_channel():
    sensor = make_sensor(pin_1_name='A1', pin_2_name='A1')
    assert math.isnan(sensor.update()['wind_degrees'])


def test_calibration_metadata_restores_bus_and_adc_settings():
    sensor = make_sensor()
    write_calibration(
        sensor, bus=3, i2c_address=73, vane_channel=2,
        supply_sensing_channel=None, full_scale=6.144, supply_voltage=5.0,
    )
    sensor.update()
    args = sensor.adc.args
    assert (args.bus, args.address, args.channel) == (3, 73, 2)
    assert (args.full_scale, args.supply_voltage) == (6.144, 5.0)


def test_reload_changes_heading():
    sensor = make_sensor()
    assert sensor.update()['wind_degrees'] == 90.0
    write_calibration(sensor, rotation=45.0)
    assert sensor.update()['wind_degrees'] == 135.0


def test_deleted_calibration_falls_back_to_nominal():
    sensor = make_sensor()
    write_calibration(sensor, rotation=45.0)
    assert sensor.update()['wind_degrees'] == 135.0
    sensor.calibration_file.unlink()
    assert sensor.update()['wind_degrees'] == 90.0


@pytest.fixture
def broken_vane(monkeypatch):
    """Fail after the ADC is open, and record every ADC created."""
    created = []

    def make_adc(args):
        created.append(FakeADC(args))
        return created[-1]

    def make_vane(*args):
        raise RuntimeError('vane setup failed')

    def install():
        monkeypatch.setattr(integration, 'make_adc', make_adc)
        monkeypatch.setattr(integration, 'make_vane', make_vane)
        return created

    return install


def test_adc_closed_when_initialization_fails(broken_vane):
    created = broken_vane()
    sensor = make_sensor()
    assert sensor.vane is None
    assert [adc.closed for adc in created] == [True]


def test_adc_closed_when_reload_fails(broken_vane):
    sensor = make_sensor()
    old_adc = sensor.adc
    created = broken_vane()
    write_calibration(sensor, rotation=45.0)
    assert sensor.update()['wind_degrees'] == 90.0
    assert [adc.closed for adc in created] == [True]
    assert sensor.adc is old_adc
    assert not old_adc.closed


@pytest.mark.parametrize('metadata,warned', [
    (None, True),  # no calibration file
    ({'table_source': 'nominal'}, True),
    ({}, False),
])
def test_uncalibrated_table_is_logged(caplog, metadata, warned):
    if metadata is not None:
        data = json.loads(DirectionTable.from_resistances().to_json())
        data['metadata'] = metadata
        integration.default_calibration_path().write_text(json.dumps(data))

    make_sensor()
    assert ('uncalibrated nominal table' in caplog.text) is warned


def test_warning_after_calibration_is_deleted(caplog):
    integration.default_calibration_path().write_text(DirectionTable.from_resistances().to_json())
    sensor = make_sensor()
    assert 'uncalibrated nominal table' not in caplog.text
    sensor.calibration_file.unlink()
    sensor.update()
    assert 'uncalibrated nominal table' in caplog.text


def named_sensors(heading, classname='blinka_wind_direction_sensor_misol_ads1115'):
    from indi_allsky.sensors_mapping import format_named_sensors

    config = {'TEMP_SENSOR': {'A_CLASSNAME': classname, 'A_USER_VAR_SLOT': 'sensor_user_10'}}
    values = [0.0] * 60
    values[6] = values[10] = heading
    return format_named_sensors([0.0] * 60, values, config)


def test_due_north_is_kept():
    values = {v['slot']: v['value'] for v in named_sensors(0.0).values()}
    assert (values[6], values[10]) == (0.0, 0.0)


def test_zero_wind_direction_stays_hidden_without_a_vane():
    assert 6 not in [v['slot'] for v in named_sensors(0.0, classname='').values()]


def test_due_north_and_dry_rain_gauge_are_both_reported():
    from indi_allsky.sensors_mapping import format_named_sensors

    config = {'TEMP_SENSOR': {
        'A_CLASSNAME': 'blinka_wind_direction_sensor_misol_ads1115',
        'A_USER_VAR_SLOT': 'sensor_user_10',
        'B_CLASSNAME': 'blinka_rain_sensor_wh_sp_rg',
        'B_USER_VAR_SLOT': 'sensor_user_20',
    }}
    named = format_named_sensors([0.0] * 60, [0.0] * 60, config)

    assert named['wind_direction']['value'] == 0.0
    assert named['sensor_a_wind_direction']['value'] == 0.0
    assert named['sensor_b_rain_rate']['value'] == 0.0
    assert named['sensor_b_rain_24h']['value'] == 0.0
    assert named['sensor_b_rain_rate']['unit'] == 'mm/h'
    assert named['sensor_b_rain_24h']['unit'] == 'mm'


def test_configured_non_direction_sensor_zero_is_reported(monkeypatch):
    from indi_allsky.devices import sensors as indi_allsky_sensors
    from indi_allsky import constants
    from indi_allsky.sensors_mapping import format_named_sensors

    class DummyTemperatureSensor:
        METADATA = {
            'name': 'Regression temperature sensor',
            'count': 1,
            'labels': ('Temperature',),
            'types': (constants.SENSOR_TEMPERATURE,),
        }

        @classmethod
        def get_labels(cls, pin_1_name=''):
            return ('Temperature',)

    monkeypatch.setattr(
        indi_allsky_sensors,
        'test_regression_temperature_sensor',
        DummyTemperatureSensor,
        raising=False,
    )
    config = {
        'TEMP_SENSOR': {
            'A_CLASSNAME': 'test_regression_temperature_sensor',
            'A_USER_VAR_SLOT': 'sensor_user_10',
        },
    }
    values = [0.0] * 60

    named = format_named_sensors([0.0] * 60, values, config)

    assert named['sensor_a_temperature']['value'] == 0.0
    assert 'wind_direction' not in named


def test_invalid_calibration_at_startup_is_not_reloaded_until_changed(monkeypatch):
    path = integration.default_calibration_path()
    path.write_text('{')
    calls = []
    original_load_vane = integration.load_vane

    def counted_load_vane(**kwargs):
        calls.append(kwargs)
        return original_load_vane(**kwargs)

    monkeypatch.setattr(integration, 'load_vane', counted_load_vane)
    sensor = make_sensor()
    assert len(calls) == 1

    sensor.update()
    sensor.update()
    assert len(calls) == 1

    path.write_text(DirectionTable.from_resistances().to_json())
    assert sensor.update()['wind_degrees'] == 90.0
    assert len(calls) == 2


def test_bad_calibration_at_startup_recovers_when_fixed():
    path = integration.default_calibration_path()
    path.write_text('{')
    sensor = make_sensor()
    result = sensor.update()
    assert math.isnan(result['wind_degrees']) and math.isnan(result['data'][0])

    path.write_text(DirectionTable.from_resistances().to_json())
    assert sensor.update()['wind_degrees'] == 90.0


def test_bus_failure_at_startup_is_retried(monkeypatch):
    def fail(args):
        raise OSError('no bus')

    monkeypatch.setattr(integration, 'make_adc', fail)
    sensor = make_sensor()
    assert math.isnan(sensor.update()['wind_degrees'])

    monkeypatch.setattr(integration, 'make_adc', FakeADC)
    assert sensor.update()['wind_degrees'] == 90.0


def test_missing_package_gives_nan(monkeypatch):
    monkeypatch.setitem(sys.modules, 'misol_vane', None)
    assert math.isnan(make_sensor().update()['wind_degrees'])


def test_reload_keeps_new_adc_when_old_close_fails():
    sensor = make_sensor()
    old_adc = sensor.adc

    def fail_close():
        raise OSError('device busy')

    old_adc.close = fail_close
    write_calibration(sensor, rotation=45.0)

    assert sensor.update()['wind_degrees'] == 135.0
    assert sensor.adc is not old_adc


@pytest.mark.parametrize('pin_1,pin_2', [
    ('notdefined', 'NOTDEFINED'),
    ('NOTDEFINED', ''),
])
def test_notdefined_channels_use_defaults(pin_1, pin_2):
    sensor = make_sensor(pin_1_name=pin_1, pin_2_name=pin_2)

    assert sensor.adc.args.channel == 0
    assert sensor.adc.args.supply_channel is None


def test_deinit_logs_adc_close_failure(caplog):
    sensor = make_sensor()

    def fail_close():
        raise OSError('device busy')

    sensor.adc.close = fail_close
    sensor.deinit()

    assert 'Could not close MISOL ADC during shutdown' in caplog.text
    assert sensor.adc is None


def test_repeated_read_failure_logs_once_with_traceback_and_context(caplog):
    sensor = make_sensor(pin_1_name='A2', pin_2_name='A1')

    def fail():
        raise OSError('I2C bus timeout')

    sensor.vane.read = fail
    sensor.update()
    sensor.update()

    assert caplog.text.count('MISOL wind vane read failed') == 1
    assert 'I2C address=0x48' in caplog.text
    assert 'vane channel=A2' in caplog.text
    assert 'supply channel=A1' in caplog.text
    assert 'I2C bus timeout' in caplog.text
    assert 'Traceback' in caplog.text


def test_uninitialized_error_is_not_repeated_after_invalid_startup(caplog):
    caplog.set_level(logging.INFO)
    integration.default_calibration_path().write_text('{')
    sensor = make_sensor()

    sensor.update()
    sensor.update()

    assert caplog.text.count('MISOL wind vane is not initialized') == 1

    integration.default_calibration_path().write_text(
        DirectionTable.from_resistances().to_json()
    )
    sensor.update()

    assert 'MISOL vane recovered' in caplog.text


def test_install_defaults_preserves_existing_calibration():
    """A package reinstall must not replace a user's calibrated JSON."""
    path = integration.default_calibration_path()
    data = json.loads(DirectionTable.from_resistances().to_json())
    for entry in data['entries']:
        entry['heading_deg'] = (entry['heading_deg'] + 37.0) % 360.0
    data['metadata'] = {
        'table_source': 'calibrated',
        'bus': 1,
        'i2c_address': 0x48,
        'vane_channel': 0,
        'supply_sensing_channel': None,
        'full_scale': 4.096,
        'supply_voltage': 3.3,
    }
    original = json.dumps(data, indent=2) + '\n'
    path.write_text(original)

    output = io.StringIO()
    errors = io.StringIO()
    assert misol_cli_main(['install-defaults'], out=output, err=errors) == 0

    assert path.read_text() == original
    assert 'was not overwritten' in output.getvalue()


def test_broken_calibration_edit_is_not_reported_as_recovered(caplog):
    sensor = make_sensor()
    sensor.calibration_file.parent.mkdir(parents=True, exist_ok=True)
    sensor.calibration_file.write_text('{')

    with caplog.at_level('INFO', logger='indi_allsky'):
        sensor.update()
        sensor.update()

    assert caplog.text.count('Invalid MISOL calibration') == 1
    assert 'recovered' not in caplog.text


def test_varying_supply_fault_is_logged_once_without_traceback(monkeypatch, caplog):
    class NoisySupply(FakeADC):
        voltage = 0.01

        def read_voltage(self, channel):
            if channel != 1:
                return super().read_voltage(channel)

            self.voltage += 0.001
            return self.voltage

    monkeypatch.setattr(integration, 'make_adc', NoisySupply)
    sensor = make_sensor(pin_2_name='A1')

    with caplog.at_level('INFO', logger='indi_allsky'):
        for _ in range(3):
            assert math.isnan(sensor.update()['wind_degrees'])

    failures = [r for r in caplog.records if 'read failed' in r.getMessage()]
    assert len(failures) == 1
    assert not failures[0].exc_info


@pytest.mark.parametrize('error_type,message', [
    (OSError, 'bus error'),
    ('ads1115', 'ADC read failed'),
])
@pytest.mark.parametrize('failures,heading', [(1, 90.0), (2, 90.0), (3, None)])
def test_read_retries_adc_errors(monkeypatch, error_type, message, failures, heading):
    if error_type == 'ads1115':
        from misol_vane import ADS1115Error
        error_type = ADS1115Error

    monkeypatch.setattr(misol.time, 'sleep', lambda seconds: None)
    sensor = make_sensor()
    read_voltage = sensor.adc.read_voltage
    calls = []

    def flaky(channel):
        calls.append(channel)
        if len(calls) <= failures:
            raise error_type(message)
        return read_voltage(channel)

    sensor.adc.read_voltage = flaky
    result = sensor.update()['wind_degrees']
    assert math.isnan(result) if heading is None else result == heading
    assert len(calls) == min(failures + 1, 3)


def test_sensor_worker_applies_changed_settings_on_reload():
    """A reload starts a new worker, which builds its sensors from the saved config."""
    from indi_allsky.sensor import SensorWorker

    def start_sensor(**settings):
        config = {'TEMP_SENSOR': {
            'A_CLASSNAME': 'blinka_wind_direction_sensor_misol_ads1115',
            **settings,
        }}
        worker = SensorWorker(0, config, None, None, None, None, [0.0], [0.0])
        worker.init_sensors()
        args = worker.sensors[0].adc.args
        return args.address, args.channel, args.supply_channel

    assert start_sensor(A_I2C_ADDRESS='0x49', A_PIN_1='A2', A_PIN_2='P3') == (0x49, 2, 3)
    assert start_sensor(A_I2C_ADDRESS='0x4A', A_PIN_1='A1', A_PIN_2='') == (0x4A, 1, None)


def test_default_channel_values_are_parsed():
    """The default channel names resolve to vane A0 and supply A1."""
    sensor = make_sensor(pin_1_name='A0', pin_2_name='A1')

    assert sensor.adc.args.channel == 0
    assert sensor.adc.args.supply_channel == 1


@pytest.mark.parametrize('heading,expected', [
    (0.0, 'N'),
    (90.0, 'E'),
    (180.0, 'S'),
    (270.0, 'W'),
    (360.0, 'N'),
    (float('nan'), 'Error'),
    (-1.0, 'Error'),
    (361.0, 'Error'),
])
def test_image_wind_direction_formatter_validates_heading(heading, expected):
    from indi_allsky.wind_direction import format_wind_direction

    assert format_wind_direction(heading) == expected
