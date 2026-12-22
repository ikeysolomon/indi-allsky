"""MISOL MS-WH-SP-WD wind vane using an ADS1115.

Reads the calibration JSON directly from the standalone misol-vane tool.
"""
import json
import logging
import math
import os
from pathlib import Path

from .sensorBase import SensorBase
from ... import constants
from ..exceptions import DeviceControlException, SensorReadException

logger = logging.getLogger('indi_allsky')
DEFAULT_PULLUP_OHMS = 4700.0
DEFAULT_SUPPLY_VOLTAGE = 3.3
DEFAULT_FULL_SCALE = 4.096
NOMINAL_RESISTANCES = (
    (0.0, 33000.0), (22.5, 6570.0), (45.0, 8200.0), (67.5, 891.0),
    (90.0, 1000.0), (112.5, 688.0), (135.0, 2200.0), (157.5, 1410.0),
    (180.0, 3900.0), (202.5, 3140.0), (225.0, 16000.0), (247.5, 14120.0),
    (270.0, 120000.0), (292.5, 42120.0), (315.0, 64900.0), (337.5, 21880.0),
)
GAIN_MAP = {6.144: 2 / 3, 4.096: 1, 2.048: 2, 1.024: 4, 0.512: 8, 0.256: 16}


def calibration_path():
    """Use the exact default path and overrides used by misol-vane."""
    configured = os.environ.get('MISOL_VANE_CALIBRATION')
    if configured:
        return Path(configured).expanduser()
    config_home = os.environ.get('XDG_CONFIG_HOME')
    root = Path(config_home).expanduser() if config_home else Path.home() / '.config'
    return root / 'misol-vane' / 'calibration.json'


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be finite')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f'{name} must be finite') from e
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _channel(value, name):
    if isinstance(value, int) and not isinstance(value, bool):
        result = value
    else:
        label = str(value or '').strip().upper()
        if len(label) != 2 or label[0] not in ('A', 'P') or label[1] not in '0123':
            raise ValueError(f'{name} must be one of P0-P3')
        result = int(label[1])
    if result not in range(4):
        raise ValueError(f'{name} must be between 0 and 3')
    return result


def nominal_table(pullup_ohms=DEFAULT_PULLUP_OHMS):
    """Convert the published heading/resistance table to divider ratios."""
    pullup_ohms = _finite(pullup_ohms, 'pullup_resistor_ohms')
    if pullup_ohms <= 0:
        raise ValueError('pullup_resistor_ohms must be positive')
    return sorted(
        ((heading, resistance / (resistance + pullup_ohms))
         for heading, resistance in NOMINAL_RESISTANCES),
        key=lambda item: item[1],
    )


def load_calibration(path=None):
    """Read the standalone tool's existing entries/metadata JSON structure."""
    path = Path(path) if path else calibration_path()
    try:
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return nominal_table(), {}, False

    if not isinstance(data, dict):
        raise ValueError('calibration file must contain a JSON object')
    entries = data.get('entries')
    if not isinstance(entries, list) or len(entries) < 2:
        raise ValueError('calibration entries must be an array with at least two positions')

    table, headings, ratios = [], set(), set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or 'heading_deg' not in entry or 'ratio' not in entry:
            raise ValueError(f'calibration entries[{index}] needs heading_deg and ratio')
        heading = _finite(entry['heading_deg'], f'entries[{index}].heading_deg') % 360.0
        ratio = _finite(entry['ratio'], f'entries[{index}].ratio')
        if not 0.0 < ratio < 1.0:
            raise ValueError(f'calibration entries[{index}].ratio must be between 0 and 1')
        if heading in headings or ratio in ratios:
            raise ValueError('calibration headings and ratios must be unique')
        headings.add(heading)
        ratios.add(ratio)
        table.append((heading, ratio))

    metadata = data.get('metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError('calibration metadata must be an object')
    return sorted(table, key=lambda item: item[1]), metadata, True


def match_ratio(table, ratio):
    """Use the same nearest-ratio and open/short thresholds as DirectionTable."""
    ratio = _finite(ratio, 'ratio')
    if not table:
        raise ValueError('calibration table is empty')
    if ratio <= table[0][1] / 2.0:
        return None, 'short'
    if ratio >= (table[-1][1] + 1.0) / 2.0:
        return None, 'open'
    heading, _ = min(table, key=lambda item: abs(item[1] - ratio))
    return heading, None


class WindDirectionSensorMisolAds1115(SensorBase):
    METADATA = {
        'name': 'MISOL MS-WH-SP-WD Wind Vane - ADS1115',
        'description': 'MISOL analogue wind direction vane via ADS1115 I2C ADC',
        'count': 1,
        'labels': ('Wind Direction',),
        'types': (constants.SENSOR_DIRECTION_AZIMUTH,),
    }

    def __init__(self, *args, **kwargs):
        super(WindDirectionSensorMisolAds1115, self).__init__(*args, **kwargs)
        self.calibration_file = calibration_path()
        self._configured_address = int(kwargs.get('i2c_address', '0x48'), 16)
        self._configured_channel = _channel(kwargs.get('pin_1_name') or 'P0', 'vane channel')
        pin_2 = kwargs.get('pin_2_name')
        self._configured_supply_channel = (
            None if not pin_2 or str(pin_2).lower() == 'notdefined'
            else _channel(pin_2, 'supply channel')
        )

        try:
            import board
            import adafruit_ads1x15.ads1115 as ADS
            from adafruit_ads1x15.analog_in import AnalogIn

            self._i2c = board.I2C()
            self._ads_module = ADS
            self._analog_in = AnalogIn
            self._calibration_token = None
            self._load_and_apply_calibration()
        except Exception as e:
            logger.error('[%s] MISOL ADS1115 initialization failed: %s', self.name, str(e))
            raise DeviceControlException from e

    def _file_token(self):
        try:
            stat = self.calibration_file.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _load_and_apply_calibration(self):
        table, metadata, calibrated = load_calibration(self.calibration_file)
        bus = int(metadata.get('bus', 1))
        if bus != 1:
            raise ValueError(f'calibration uses I2C bus {bus}; Indi-AllSky uses the default board.I2C() bus')

        address = int(metadata.get('i2c_address', self._configured_address))
        if not 0x03 <= address <= 0x77:
            raise ValueError('calibration i2c_address must be a 7-bit address')
        channel = _channel(metadata.get('vane_channel', self._configured_channel), 'vane_channel')

        if 'supply_sensing_channel' in metadata:
            supply_value = metadata['supply_sensing_channel']
            supply_channel = None if supply_value is None else _channel(supply_value, 'supply_sensing_channel')
        else:
            supply_channel = self._configured_supply_channel
        if supply_channel == channel:
            raise ValueError('supply_sensing_channel must differ from vane_channel')

        full_scale = _finite(metadata.get('full_scale', DEFAULT_FULL_SCALE), 'full_scale')
        if full_scale not in GAIN_MAP:
            raise ValueError(f'unsupported ADS1115 full_scale: {full_scale}')
        supply_voltage = _finite(metadata.get('supply_voltage', DEFAULT_SUPPLY_VOLTAGE), 'supply_voltage')
        if supply_voltage <= 0 or full_scale <= supply_voltage:
            raise ValueError('full_scale must exceed a positive supply_voltage')
        declination = _finite(metadata.get('declination_deg', 0.0), 'declination_deg')

        ads = self._ads_module.ADS1115(self._i2c, address=address)
        ads.gain = GAIN_MAP[full_scale]
        vane_input = self._analog_in(ads, getattr(self._ads_module, f'P{channel}'))
        supply_input = (
            self._analog_in(ads, getattr(self._ads_module, f'P{supply_channel}'))
            if supply_channel is not None else None
        )

        self.ads = ads
        self.vane_input = vane_input
        self.supply_input = supply_input
        self.table = table
        self.declination_deg = declination
        self._calibration_metadata = metadata
        self._calibration_token = self._file_token()

        if calibrated:
            logger.info('[%s] Loaded MISOL calibration from %s', self.name, self.calibration_file)
        else:
            logger.warning('[%s] No MISOL calibration at %s; using published nominal data',
                           self.name, self.calibration_file)

    def _reload_calibration_if_changed(self):
        token = self._file_token()
        if token == self._calibration_token:
            return
        try:
            self._load_and_apply_calibration()
            logger.info('[%s] Reloaded updated MISOL calibration', self.name)
        except Exception as e:
            self._calibration_token = token
            logger.error('[%s] Ignoring invalid updated MISOL calibration: %s', self.name, str(e))

    def update(self):
        self._reload_calibration_if_changed()
        try:
            voltage = _finite(self.vane_input.voltage, 'vane voltage')
            if self.supply_input is not None:
                supply = _finite(self.supply_input.voltage, 'supply voltage')
            else:
                supply = _finite(
                    self._calibration_metadata.get('supply_voltage', DEFAULT_SUPPLY_VOLTAGE),
                    'supply_voltage',
                )
            if supply <= 0:
                raise ValueError('supply voltage must be positive')

            heading, fault = match_ratio(self.table, voltage / supply)
            if fault:
                logger.warning('[%s] MISOL vane reports %s circuit', self.name, fault)
                return {'wind_degrees': None, 'data': (None,)}
            heading = (heading + self.declination_deg) % 360.0
        except Exception as e:
            raise SensorReadException(f'MISOL wind vane read failed: {e}') from e

        logger.info('[%s] MISOL wind direction: %.1f degrees', self.name, heading)
        return {'wind_degrees': heading, 'data': (heading,)}

    def deinit(self):
        # board.I2C() is shared with other Indi-AllSky sensors.
        super(WindDirectionSensorMisolAds1115, self).deinit()
