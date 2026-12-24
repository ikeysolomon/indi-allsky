"""MISOL MS-WH-SP-WD wind vane using an ADS1115.

A thin adapter over the misol-wind-vane package, which does the calibration
loading, ADC access and decoding:
https://github.com/ikeysolomon/misol-wind-vane-ads1115
"""
import logging
import time

from .sensorBase import SensorBase
from ... import constants

logger = logging.getLogger('indi_allsky')

# a single I2C glitch should not blank the heading
_IO_RETRIES = 2
_RETRY_DELAY_SECONDS = 0.1


def _parse_ads1115_channel(value, default):
    """Normalize blank/NOTDEFINED or A0-A3/P0-P3 names to an integer channel.

    Blank and NOTDEFINED use the supplied default; A and P prefixes are
    equivalent because both identify the same ADS1115 input number.
    """
    channel_name = str(value or '').strip()
    if channel_name.lower() in ('', 'notdefined'):
        return default

    normalized_name = channel_name.upper()
    if normalized_name not in ('A0', 'A1', 'A2', 'A3', 'P0', 'P1', 'P2', 'P3'):
        raise ValueError(
            'Pin/Port must be blank, A0-A3 or P0-P3, not {0:s}'.format(channel_name)
        )
    return int(normalized_name[1])


class WindDirectionSensorMisolAds1115(SensorBase):
    METADATA = {
        'name' : 'MISOL MS-WH-SP-WD Wind Vane - ADS1115',
        'description' : 'MISOL analogue wind direction vane via ADS1115 I2C ADC',
        'count' : 1,
        'labels' : ('Wind Direction',),
        'types' : (constants.SENSOR_DIRECTION_AZIMUTH,),
    }


    def __init__(self, *args, **kwargs):
        super(WindDirectionSensorMisolAds1115, self).__init__(*args, **kwargs)

        self.vane = None
        self.adc = None
        self._integration = None
        self._token = None
        self._invalid_token = object()
        self._logged_states = set()

        # Do not raise: the worker would substitute the simulator, which leaves
        # the wind direction slot at 0.0 (due north)
        try:
            from misol_vane import ADS1115Error
            from misol_vane import ADS1115TimeoutError
            from misol_vane import integration

            # wiring faults and timeouts reported by the ADC, which do not need a traceback
            self._adc_error = ADS1115Error
            self._retry_errors = (OSError, ADS1115TimeoutError)

            self._settings = {
                'address' : int(kwargs.get('i2c_address') or '0x48', 16),
                'channel' : _parse_ads1115_channel(kwargs.get('pin_1_name'), 0),
                'supply_channel' : _parse_ads1115_channel(kwargs.get('pin_2_name'), None),
            }
            self.calibration_file = integration.default_calibration_path()
            self._integration = integration
        except Exception as e:
            logger.exception(
                '[%s] MISOL wind vane initialization failed (%s)',
                self.name,
                'configuration unavailable',
            )
            return

        self._reload_if_changed()


    def _diagnostic_context(self):
        """Return the hardware and calibration settings useful for diagnosis."""
        if not hasattr(self, '_settings'):
            return 'configuration unavailable'

        return (
            'I2C address=0x{address:02X}, vane channel=A{channel}, '
            'supply channel={supply}, calibration={calibration}'
        ).format(
            address=self._settings['address'],
            channel=self._settings['channel'],
            supply=(
                'disabled' if self._settings['supply_channel'] is None
                else 'A{0}'.format(self._settings['supply_channel'])
            ),
            calibration=self.calibration_file,
        )


    def _log_state_once(self, level, key, message, *args, **kwargs):
        """Log a fault once until its state changes or a reading recovers."""
        if key in self._logged_states:
            return

        self._logged_states.add(key)
        log_method = getattr(logger, level)
        log_method(message, *args, **kwargs)


    def _file_token(self):
        try:
            stat = self.calibration_file.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size


    def _warn_if_uncalibrated(self):
        if not self._integration.calibration_is_nominal():
            return

        logger.warning(
            '[%s] MISOL vane is using the uncalibrated nominal table, headings may be rotated. '
            'Run misol-vane setup (calibration file: %s)',
            self.name,
            self.calibration_file,
        )


    def _reload_if_changed(self):
        # token is taken before loading, so a write during the load is seen next time
        if self._integration is None:
            return  # bad settings or missing package: needs a restart

        token = self._file_token()
        if token == self._invalid_token:
            return  # unchanged invalid file: do not parse and log it on every update
        if self.vane is not None and token == self._token:
            return

        try:
            vane, adc = self._integration.load_vane(**self._settings)
        except ValueError as e:
            self._invalid_token = token  # retry only after the file changes
            self._log_state_once(
                'error', ('invalid_calibration', token),
                '[%s] Invalid MISOL calibration or settings (%s): %s',
                self.name, self._diagnostic_context(), e,
            )
            return
        except Exception as e:  # catch all, retry on the next update
            self._log_state_once(
                'error', ('load_failure', type(e), str(e)),
                '[%s] MISOL vane load failed (%s): %s',
                self.name, self._diagnostic_context(), e, exc_info=True,
            )
            return

        old_adc = self.adc
        self.vane, self.adc, self._token = vane, adc, token
        self._invalid_token = object()
        if old_adc is not None:
            try:
                old_adc.close()
            except Exception as e:
                # The new ADC is already active; a failed old-handle close must not discard it.
                logger.warning(
                    '[%s] Could not close previous MISOL ADC after reload (%s): %s',
                    self.name,
                    self._diagnostic_context(),
                    e,
                    exc_info=True,
                )
        if self._logged_states:
            logger.info('[%s] MISOL vane recovered; calibration loaded (%s)',
                        self.name, self._diagnostic_context())
        self._logged_states.clear()
        logger.info('[%s] Loaded MISOL calibration (%s)',
                    self.name, self._diagnostic_context())

        try:
            self._warn_if_uncalibrated()
        except (OSError, ValueError) as e:  # file changed again since it was loaded
            logger.warning(
                '[%s] Could not re-read MISOL calibration (%s): %s',
                self.name,
                self._diagnostic_context(),
                e,
                exc_info=True,
            )


    def _read_vane(self):
        """Read the vane, retrying I2C errors and conversion timeouts."""
        for attempt in range(_IO_RETRIES):
            try:
                return self.vane.read()
            except self._retry_errors as e:
                logger.debug('[%s] MISOL vane read retry %d/%d: %s',
                             self.name, attempt + 1, _IO_RETRIES, e)
                time.sleep(_RETRY_DELAY_SECONDS)

        return self.vane.read()  # last attempt, errors go to the caller


    def _read_heading(self):
        """Heading in degrees, or NaN so a fault replaces the last heading."""
        if self.vane is None:
            self._log_state_once(
                'error', 'not_initialized',
                '[%s] MISOL wind vane is not initialized (%s)',
                self.name, self._diagnostic_context(),
            )
            return float('nan')

        try:
            reading = self._read_vane()
            if reading.fault:
                self._log_state_once(
                    'warning', ('circuit_fault', reading.fault),
                    '[%s] MISOL vane reports %s circuit (%s)',
                    self.name, reading.fault, self._diagnostic_context(),
                )
                return float('nan')

            # A successful reading from the old vane does not mean a failed reload recovered.
            reload_failures = {
                key for key in self._logged_states
                if isinstance(key, tuple) and key[0] in ('invalid_calibration', 'load_failure')
            }
            if self._logged_states - reload_failures:
                logger.info('[%s] MISOL vane recovered; valid heading received (%s)',
                            self.name, self._diagnostic_context())
            self._logged_states = reload_failures
            logger.debug('[%s] MISOL wind direction: %.1f degrees',
                         self.name, reading.heading_deg)
            return reading.heading_deg
        except Exception as e:  # catch all, the sensor worker must keep running
            self._log_state_once(
                'error', ('read_failure', type(e)),  # messages can include a varying voltage
                '[%s] MISOL wind vane read failed (%s): %s',
                self.name, self._diagnostic_context(), e,
                exc_info=not isinstance(e, self._adc_error),
            )
            return float('nan')


    def update(self):
        self._reload_if_changed()

        heading = self._read_heading()

        return {
            'wind_degrees' : heading,
            'data' : (heading,),
        }


    def deinit(self):
        if self.adc is not None:
            try:
                self.adc.close()
            except Exception as e:
                logger.warning(
                    '[%s] Could not close MISOL ADC during shutdown (%s): %s',
                    self.name,
                    self._diagnostic_context(),
                    e,
                    exc_info=True,
                )
            finally:
                self.adc = None
