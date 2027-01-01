"""VirtualSky alignment and ephemeris guidance for the Moon compositor."""

from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import tempfile
import time

import cv2
import ephem
import numpy

from .lens_solver import IndiAllSkyLensSolver, applySolvedValuesToConfig
from .lens_solver.calibration import displacement, pipelineSignature, validateCalibration
from .lens_solver.projection import cameraAltAz, projectToPixels
from .maskProcessing import MaskProcessor
from .moon_constants import (
    MOON_DEFAULT_SEARCH_MARGIN, MOON_MINIMUM_SEARCH_MARGIN_PX,
    MOON_ALIGNMENT_CONTEXT_TOLERANCE_DEGREES, MOON_LIMB_SAMPLE_COUNT,
    MOON_SKY_GUIDE_RETRY_SECONDS, MOON_ALIGNMENT_REFINED_TOLERANCE_FACTOR,
    MOON_LOCK_TOLERANCE_RADIUS_MULTIPLIER, MOON_MIN_RESOLVABLE_RADIUS_PX,
)


logger = logging.getLogger('indi_allsky')

# Reuse the lunar limb sampling grid across frames; search_region runs repeatedly.
_MOON_LIMB_ANGLES = numpy.linspace(0, 2 * math.pi, MOON_LIMB_SAMPLE_COUNT, endpoint=False)
_MOON_LIMB_COS = numpy.cos(_MOON_LIMB_ANGLES)
_MOON_LIMB_SIN = numpy.sin(_MOON_LIMB_ANGLES)


def alignment_values(config):
    sky = config.get('VIRTUALSKY', {})
    return {
        'AZIMUTH_ANGLE': config.get('LENS_AZIMUTH', 0.0),
        'LENS_ALTITUDE': config.get('LENS_ALTITUDE', 90.0),
        'POINTING_AZIMUTH': sky.get('POINTING_AZIMUTH', 0.0),
        'LATITUDE_OFFSET': sky.get('LATITUDE_OFFSET', 0.0),
        'LONGITUDE_OFFSET': sky.get('LONGITUDE_OFFSET', 0.0),
        'IMAGE_CIRCLE_DIAMETER': sky.get('IMAGE_CIRCLE_DIAMETER', 3500),
        'OFFSET_X': sky.get('OFFSET_X', 0),
        'OFFSET_Y': sky.get('OFFSET_Y', 0),
        'RADIAL_DISTORTION': sky.get('RADIAL_DISTORTION', 0.0),
        'PRECESSION': sky.get('PRECESSION', False),
    }


def has_saved_alignment(config):
    return bool(config.get('VIRTUALSKY', {}).get('ALIGNMENT'))


def has_user_settings(config):
    """True when VirtualSky was calibrated or adjusted before alignment records existed."""
    if config.get('VIRTUALSKY', {}).get('CALIBRATION'):
        return True
    return alignment_values(config) != alignment_values({})


def image_geometry(config, sensor_shape, binning):
    processor = MaskProcessor(config)
    processor.image = numpy.zeros(sensor_shape, numpy.uint8)
    processor.binning = binning
    processor.rotate_90()
    processor.rotate_angle()
    processor.flip_v()
    processor.flip_h()
    processor.crop_image()
    if not processor.image.size:
        raise ValueError('VirtualSky image crop is empty')
    if config.get('IMAGE_SCALE', 100) != 100:
        processor.scale_image()
    processor.add_border()
    matrix = numpy.asarray(processor.sensor_to_image, dtype=float)
    if (matrix.shape != (3, 3) or not numpy.isfinite(matrix).all()
            or abs(numpy.linalg.det(matrix[:2, :2])) < 1e-10):
        raise ValueError('VirtualSky image transform is invalid or singular')
    return matrix, processor.image.shape


def exposure_midpoint(header, ended_at, exposure, elapsed):
    date_obs = header.get('DATE-OBS')
    if date_obs:
        date = datetime.fromisoformat(str(date_obs).replace('Z', '+00:00'))
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        timestamp = date.timestamp() + exposure / 2
    else:
        if ended_at is None:
            raise ValueError('Exposure timestamp is missing')
        timestamp = float(ended_at) - elapsed + exposure / 2
        logger.debug('Moon alignment/position uses estimated exposure midpoint (no DATE-OBS)')
    if not math.isfinite(timestamp):
        raise ValueError('Exposure timestamp is invalid')
    return timestamp


class MoonSkyGuide:
    retry_seconds = MOON_SKY_GUIDE_RETRY_SECONDS

    def __init__(self, config):
        self.config = config
        self._retry_after = 0
        self._geometry_key = None
        self._geometry = None
        self._validated_model = None
        self.expected_position = None
        self.expected_radius = None
        self._lock = None
        self._lock_key = None
        self._prediction = None

    def record_lock(self, position):
        if self._prediction is None:
            raise ValueError('Moon lock requires a current ephemeris prediction')
        offset = numpy.asarray(position, dtype=float) - self._prediction
        if offset.shape != (2,) or not numpy.isfinite(offset).all():
            raise ValueError('Moon lock position is invalid')
        self._lock = (offset, time.monotonic())
        logger.info('Moon position locked: sensor correction=(%.1f, %.1f)', *offset)

    def is_aligned(self, i_ref, latitude=None, longitude=None):
        # User-edited geometry is not proof that the camera has been aligned.
        # Require an explicit saved alignment record before using ephemeris guidance.
        if not has_saved_alignment(self.config):
            return False
        saved = self.config.get('VIRTUALSKY', {}).get('ALIGNMENT', {})
        if saved.get('pipeline') != pipelineSignature(self.config):
            return False
        if saved.get('geometry', alignment_values(self.config)) != alignment_values(self.config):
            return False
        if saved.get('camera_uuid', i_ref.camera_uuid) != i_ref.camera_uuid:
            return False
        if latitude is not None and longitude is not None and saved.get('source') == 'automatic':
            try:
                if (abs(float(saved['latitude']) - latitude) > MOON_ALIGNMENT_CONTEXT_TOLERANCE_DEGREES
                        or abs(float(saved['longitude']) - longitude) > MOON_ALIGNMENT_CONTEXT_TOLERANCE_DEGREES):
                    return False
            except (KeyError, TypeError, ValueError, OverflowError):
                return False
        shape = i_ref.hdulist[0].data.shape[-2:]
        reference_shape = saved.get('sensor_shape', shape)
        reference_binning = saved.get('binning', i_ref.binning)
        try:
            if (len(reference_shape) != 2 or len(shape) != 2
                    or any(type(value) is not int or value <= 0 for value in reference_shape)
                    or any(type(value) is not int or value <= 0 for value in shape)
                    or type(reference_binning) is not int or reference_binning <= 0
                    or type(i_ref.binning) is not int or i_ref.binning <= 0):
                return False
            return all(a * reference_binning == b * i_ref.binning
                       for a, b in zip(reference_shape, shape))
        except (TypeError, ValueError, OverflowError):
            return False

    def align_first_image(self, image, i_ref, latitude, longitude, persist):
        if self.is_aligned(i_ref, latitude, longitude) or time.monotonic() < self._retry_after:
            return
        self._retry_after = time.monotonic() + self.retry_seconds
        saved = self.config.get('VIRTUALSKY', {}).get('ALIGNMENT', {})
        if not saved and has_user_settings(self.config):
            logger.warning(
                'Moon compositing requires a saved VirtualSky alignment; '
                'existing manual settings are preserved. Save or recalibrate VirtualSky first'
            )
            return
        if saved and saved.get('source') != 'automatic':
            logger.warning('Saved VirtualSky alignment does not match this image; '
                           'keeping it. Re-save VirtualSky to enable Moon compositing')
            return
        logger.info('Aligning VirtualSky from the first eligible Moon-recovery sky image')
        initial = alignment_values(self.config)
        if not has_saved_alignment(self.config):
            initial['IMAGE_CIRCLE_DIAMETER'] = int(round(
                self.config.get('LENS_IMAGE_CIRCLE', 3500) / i_ref.binning
                * self.config.get('IMAGE_SCALE', 100) / 100
            ))
        initial.update(PRECESSION=True, CALIBRATION_ENABLED=True)
        sensor_shape = i_ref.hdulist[0].data.shape[-2:]
        timestamp = exposure_midpoint(
            i_ref.hdulist[0].header, i_ref.exp_date.timestamp(), i_ref.exposure, i_ref.exp_elapsed,
        )
        # Use this exact frame, never a mutable "latest" image from another worker.
        with tempfile.TemporaryDirectory(prefix='indi-allsky-moon-solve-') as directory:
            filename = Path(directory).joinpath('sky.png')
            if not cv2.imwrite(str(filename), image):
                raise OSError('Unable to write the first-image VirtualSky solve input')
            result = IndiAllSkyLensSolver(self.config).solve(
                filename, latitude, longitude, timestamp, initial,
                lens_altitude=initial['LENS_ALTITUDE'],
                pointing_azimuth=initial['POINTING_AZIMUTH'],
                sensor_shape=sensor_shape, binning=i_ref.binning,
            )
        if not result['success'] or result.get('partial'):
            logger.warning('Automatic Moon alignment failed: %s; retrying in %d seconds',
                           result['message'], self.retry_seconds)
            return
        values = {**initial, **result['values']}
        values['CALIBRATION'] = result.get('calibration')
        if values['CALIBRATION']:
            values['CALIBRATION']['camera_uuid'] = i_ref.camera_uuid
        record = {
            'source': 'automatic', 'camera_uuid': i_ref.camera_uuid,
            'pipeline': pipelineSignature(self.config),
            'sensor_shape': list(sensor_shape), 'image_size': list(image.shape[1::-1]),
            'binning': i_ref.binning, 'latitude': latitude, 'longitude': longitude,
            'timestamp': timestamp, 'quality': result['quality'],
            'geometry': {key: values[key] for key in alignment_values(self.config)},
        }
        if not persist(values, record):
            logger.warning('Automatic Moon alignment was not saved; no new alignment applied')
            return
        applySolvedValuesToConfig(self.config, values)
        self.config['VIRTUALSKY']['ALIGNMENT'] = record
        self._retry_after = 0
        logger.info('Saved automatic VirtualSky Moon alignment: %s', result['message'])

    def search_region(self, frame, i_ref, header, latitude, longitude, elevation, expanded=False):
        if not self.is_aligned(i_ref, latitude, longitude):
            raise ValueError('VirtualSky alignment is unavailable or stale')
        values = alignment_values(self.config)
        saved = self.config.get('VIRTUALSKY', {}).get('ALIGNMENT', {})
        model = self.config.get('VIRTUALSKY', {}).get('CALIBRATION')
        shape = tuple(saved.get('sensor_shape', i_ref.hdulist[0].data.shape[-2:]))
        binning = saved.get('binning', i_ref.binning)
        if (len(shape) != 2 or any(type(value) is not int or value <= 0 for value in shape)
                or type(binning) is not int or binning <= 0):
            raise ValueError('Saved VirtualSky sensor dimensions or binning are invalid')
        key = (pipelineSignature(self.config), shape, binning)
        if key != self._geometry_key:
            self._geometry = image_geometry(self.config, shape, binning)
            self._geometry_key = key
        matrix, (height, width) = self._geometry
        if saved.get('image_size', [width, height]) != [width, height]:
            raise ValueError('VirtualSky alignment image geometry differs')
        timestamp = exposure_midpoint(
            header, frame.get('exp_time'), frame['exposure'], frame.get('exp_elapsed', frame['exposure']),
        )
        obs = ephem.Observer()
        obs.lat = math.radians(latitude + values['LATITUDE_OFFSET'])
        obs.lon = math.radians(longitude + values['LONGITUDE_OFFSET'])
        obs.elevation = elevation
        obs.pressure = 0
        try:
            obs.date = datetime.fromtimestamp(timestamp, timezone.utc)
        except (OverflowError, OSError) as e:
            raise ValueError('Short-exposure timestamp is outside the supported date range') from e
        moon = ephem.Moon(obs)
        alt, az = float(moon.alt), float(moon.az)
        if alt < 0 or cameraAltAz(
            alt, az, values['LENS_ALTITUDE'], values['POINTING_AZIMUTH'],
        )[0] < 0:
            raise ValueError('Predicted Moon is below the horizon or outside the lens hemisphere')
        params = [values[key] for key in (
            'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET',
            'IMAGE_CIRCLE_DIAMETER', 'OFFSET_X', 'OFFSET_Y', 'RADIAL_DISTORTION',
        )]
        angular_radius = math.radians(float(moon.size) / 3600 / 2)
        if not math.isfinite(angular_radius) or angular_radius <= 0:
            raise ValueError('Predicted lunar angular size is invalid')
        direction = numpy.array([math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)])
        axis = [1, 0, 0] if abs(direction[2]) > 0.9 else [0, 0, 1]
        tangent = numpy.cross(direction, axis)
        tangent /= numpy.linalg.norm(tangent)
        across = numpy.cross(direction, tangent)
        # Sample the full small-circle limb, not just four tangent axes.
        # Off-axis fisheye projection is anisotropic; four samples can miss
        # the major axis and underestimate the conservative sensor radius.
        # 256 samples keep the maximum-radius discretisation error negligible
        # for the Moon's small angular diameter, including near the fisheye rim.
        limb_vectors = (_MOON_LIMB_COS[:, None] * tangent
                        + _MOON_LIMB_SIN[:, None] * across)
        limb_rays = (direction * math.cos(angular_radius)
                     + limb_vectors * math.sin(angular_radius))
        rays = numpy.vstack([direction, limb_rays])
        altitudes = numpy.arctan2(rays[:, 2], numpy.hypot(rays[:, 0], rays[:, 1]))
        azimuths = numpy.arctan2(rays[:, 0], rays[:, 1])
        x, y = projectToPixels(
            altitudes, azimuths, params, width, height, lens_altitude=values['LENS_ALTITUDE'],
            pointing_azimuth=values['POINTING_AZIMUTH'],
        )
        if self.config.get('VIRTUALSKY', {}).get('CALIBRATION_ENABLED') and model:
            geometry = params[:6] + [values['LENS_ALTITUDE'], values['POINTING_AZIMUTH'],
                                    values['RADIAL_DISTORTION'], int(values['PRECESSION'])]
            if model is not self._validated_model:
                if not validateCalibration(model):
                    raise ValueError('Saved VirtualSky distortion calibration is invalid')
                self._validated_model = model
            model_geometry = model['geometry'] + ([0, 0] if model['version'] == 1 else [])
            if (model['pipeline'] != key[0] or model['camera_uuid'] != i_ref.camera_uuid
                    or model['image_size'] != [width, height] or model_geometry != geometry
                    or not numpy.allclose(model['context'][:2], [latitude, longitude], atol=MOON_ALIGNMENT_CONTEXT_TOLERANCE_DEGREES, rtol=0)):
                raise ValueError('Saved VirtualSky distortion calibration is stale')
            center = numpy.array([width / 2 + params[4], height / 2 - params[5]])
            radius = params[3] / 2
            xy = numpy.column_stack([x, y])
            xy += displacement((xy - center) / radius, model) * radius
            x, y = xy.T
        points = numpy.linalg.solve(matrix, numpy.vstack([x, y, numpy.ones(len(x))])).T
        scale = binning / i_ref.binning
        points[:, :2] = (points[:, :2] + 0.5) * scale - 0.5
        point = points[0]
        self._prediction = point[:2].copy()
        limb_offsets = points[1:, :2] - point[:2]
        sampled_radius = float(numpy.linalg.norm(limb_offsets, axis=1).max())
        # Inflate by the maximum chord-to-arc sagitta for one sampling interval.
        # This prevents the sampled polygon from under-sizing the predicted disk.
        self.expected_radius = sampled_radius / math.cos(math.pi / len(limb_offsets))
        sensor_height, sensor_width = i_ref.hdulist[0].data.shape[-2:]
        if (numpy.any(points[1:, 0] < 0) or numpy.any(points[1:, 0] >= sensor_width)
                or numpy.any(points[1:, 1] < 0) or numpy.any(points[1:, 1] >= sensor_height)):
            raise ValueError('Predicted lunar limb extends beyond the sensor image')
        if self.expected_radius < MOON_MIN_RESOLVABLE_RADIUS_PX:
            raise ValueError('Predicted Moon is too small to resolve surface detail at this sensor scale')
        margin = self.config.get('MOON_COMPOSITE', {}).get('SEARCH_MARGIN', MOON_DEFAULT_SEARCH_MARGIN)
        maximum_tolerance = max(
            MOON_MINIMUM_SEARCH_MARGIN_PX, params[3] * margin * numpy.linalg.norm(numpy.linalg.inv(matrix[:2, :2]), ord=2)
            * scale,
        )
        tolerance = max(MOON_MINIMUM_SEARCH_MARGIN_PX, maximum_tolerance * (1 if expanded else MOON_ALIGNMENT_REFINED_TOLERANCE_FACTOR))
        lock_key = (
            i_ref.camera_uuid, key, i_ref.binning, sensor_height, sensor_width,
            tuple(values.values()), latitude, longitude, elevation, margin,
            id(self._validated_model),
        )
        if lock_key != self._lock_key:
            self._lock = None
            self._lock_key = lock_key
        if self._lock is not None and time.monotonic() - self._lock[1] >= self.retry_seconds:
            self._lock = None
        if self._lock is not None and not expanded:
            point = point.copy()
            point[:2] += self._lock[0]
            tolerance = min(tolerance, max(MOON_MINIMUM_SEARCH_MARGIN_PX, self.expected_radius * MOON_LOCK_TOLERANCE_RADIUS_MULTIPLIER))
        self.expected_position = tuple(float(value) for value in point[:2])
        if not numpy.isfinite(point).all() or not 0 <= point[0] < sensor_width or not 0 <= point[1] < sensor_height:
            raise ValueError('Predicted Moon is outside the sensor image')
        bounds = (
            max(0, math.floor(max(point[0] - tolerance, self._prediction[0] - maximum_tolerance) / 2) * 2),
            max(0, math.floor(max(point[1] - tolerance, self._prediction[1] - maximum_tolerance) / 2) * 2),
            min(sensor_width, math.ceil(min(point[0] + tolerance, self._prediction[0] + maximum_tolerance) / 2) * 2),
            min(sensor_height, math.ceil(min(point[1] + tolerance, self._prediction[1] + maximum_tolerance) / 2) * 2),
        )
        logger.info(
            'Predicted Moon sensor position=(%.1f, %.1f), radius=%.1f, search=%s, maximum margin=%.0f%%',
            *point[:2], self.expected_radius, bounds, margin * 100,
        )
        return bounds
