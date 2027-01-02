import copy
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import cv2
import numpy
import pytest

from indi_allsky import constants, moon, moon_sky
from indi_allsky.exceptions import ConfigSaveException
from indi_allsky.lens_solver import applySolvedValuesToConfig
from indi_allsky.lens_solver.calibration import pipelineSignature
from indi_allsky.moon_sky import MoonSkyGuide, image_geometry
from test_moon_composite import isolated_class


def config():
    return {
        'IMAGE_SCALE': 100, 'LENS_AZIMUTH': 0.0, 'LENS_ALTITUDE': 90.0,
        'MOON_COMPOSITE': {'ENABLE': True, 'EXPOSURE': 0.001},
        'VIRTUALSKY': {},
    }


def projected_moon(diameter=220, radius=12, altitude=math.pi / 2):
    return SimpleNamespace(
        alt=altitude, az=0,
        size=math.degrees(4 * math.asin(math.sqrt(2) * radius / diameter)) * 3600,
    )


def reference(shape=(240, 320), binning=1):
    return SimpleNamespace(
        camera_uuid='camera-1', binning=binning,
        hdulist=[SimpleNamespace(data=numpy.zeros(shape, numpy.uint8), header={})],
        exposure=0.1, exp_elapsed=0.1,
        exp_date=datetime(2026, 10, 24, 10, tzinfo=timezone.utc),
    )


def manual(cfg):
    cfg['VIRTUALSKY']['ALIGNMENT'] = {'source': 'manual', 'pipeline': pipelineSignature(cfg)}


def solved():
    return {
        'success': True, 'partial': False, 'message': 'Matched 100 stars',
        'quality': {'rms_px': 0.5, 'stars_matched': 100},
        'values': {
            'AZIMUTH_ANGLE': 25.0, 'LENS_ALTITUDE': 90.0, 'POINTING_AZIMUTH': 0.0,
            'LATITUDE_OFFSET': 0.0, 'LONGITUDE_OFFSET': 0.0,
            'IMAGE_CIRCLE_DIAMETER': 220, 'OFFSET_X': 0, 'OFFSET_Y': 0,
            'RADIAL_DISTORTION': 0.0, 'PRECESSION': True,
        },
    }


@pytest.mark.parametrize('changes', [
    {}, {'IMAGE_ROTATE': 'ROTATE_90_CLOCKWISE'},
    {'IMAGE_ROTATE': 'ROTATE_90_COUNTERCLOCKWISE'}, {'IMAGE_ROTATE': 'ROTATE_180'},
    {'IMAGE_FLIP_H': True}, {'IMAGE_FLIP_V': True},
    {'IMAGE_ROTATE_ANGLE': 19}, {'IMAGE_ROTATE_ANGLE': -27, 'IMAGE_ROTATE_KEEP_SIZE': True},
    {'IMAGE_CROP_ROI': [20, 30, 540, 400]},
    {'IMAGE_CROP_IMAGE_CIRCLE': True, 'LENS_IMAGE_CIRCLE': 180, 'LENS_OFFSET_X': 12, 'LENS_OFFSET_Y': -8},
    {'IMAGE_ROTATE': 'ROTATE_90_CLOCKWISE', 'IMAGE_ROTATE_ANGLE': 19,
     'IMAGE_FLIP_H': True, 'IMAGE_FLIP_V': True, 'IMAGE_SCALE': 73,
     'IMAGE_BORDER': {'TOP': 8, 'LEFT': 12, 'RIGHT': 4, 'BOTTOM': 6}},
])
def test_sensor_to_overlay_matrix_matches_real_image_pipeline(changes):
    cfg = {**config(), **changes}
    cls = isolated_class('processing.py', 'ImageProcessor', {
        'rotate_90', '_rotate_90', 'rotate_angle', '_rotate_angle', 'flip_v', 'flip_h', '_flip',
        'crop_image', '_crop_image', 'scale_image', '_scale_image', 'add_border', '_add_border',
    }, {'numpy': numpy, 'cv2': cv2, 'logger': logging.getLogger('indi_allsky')})
    processor = cls()
    processor.config = cfg
    processor.focus_mode = False
    processor.getLatestImage = lambda: reference(binning=2)
    processor.image = numpy.zeros((240, 320, 3), numpy.uint8)
    cv2.circle(processor.image, (160, 120), 4, (255, 255, 255), -1)
    matrix, shape = image_geometry(cfg, (240, 320), 2)
    processor.rotate_90()
    processor.rotate_angle()
    processor.flip_v()
    processor.flip_h()
    processor.crop_image()
    processor.scale_image()
    processor.add_border()
    assert processor.image.shape[:2] == shape
    weights = processor.image[:, :, 0].astype(float)
    yy, xx = numpy.indices(shape)
    actual = [(xx * weights).sum() / weights.sum(), (yy * weights).sum() / weights.sum()]
    expected = (matrix @ [160, 120, 1])[:2]
    numpy.testing.assert_allclose(actual, expected, atol=0.5)
    numpy.testing.assert_allclose(numpy.linalg.solve(matrix, [*expected, 1]), [160, 120, 1], atol=1e-8)


def test_first_image_solve_is_exact_persistent_and_not_repeated(monkeypatch):
    cfg, ref = config(), reference()
    guide = MoonSkyGuide(cfg)
    inputs = []

    def solve(self, filename, latitude, longitude, timestamp, initial, **kwargs):
        assert Path(filename).is_file()
        inputs.append(Path(filename))
        assert timestamp == pytest.approx(ref.exp_date.timestamp() - 0.05)
        assert kwargs['sensor_shape'] == (240, 320)
        assert initial['CALIBRATION_ENABLED'] and initial['PRECESSION']
        numpy.testing.assert_array_equal(cv2.imread(str(filename), 0), numpy.full((240, 320), 25, numpy.uint8))
        return solved()

    monkeypatch.setattr(moon_sky.IndiAllSkyLensSolver, 'solve', solve)
    persist = mock.Mock(return_value=True)
    guide.align_first_image(numpy.full((240, 320), 25, numpy.uint8), ref, 40.1, -75.4, persist)
    persist.assert_called_once()
    assert not inputs[0].exists()
    values, saved = persist.call_args.args
    assert saved['source'] == 'automatic'
    assert saved['camera_uuid'] == ref.camera_uuid
    assert saved['image_size'] == [320, 240]
    assert cfg['LENS_AZIMUTH'] == 25
    restarted = MoonSkyGuide(copy.deepcopy(cfg))
    assert restarted.is_aligned(ref)
    restarted.align_first_image(numpy.zeros((240, 320), numpy.uint8), ref, 40.1, -75.4, persist)
    assert len(inputs) == 1


@pytest.mark.parametrize('failure', ['cloud', 'partial', 'save'])
def test_failed_alignment_keeps_config_unchanged_and_backs_off(monkeypatch, caplog, failure):
    cfg, ref = config(), reference()
    original = copy.deepcopy(cfg)
    result = solved()
    if failure == 'cloud':
        result.update(success=False, message='Only 0 stars detected')
    elif failure == 'partial':
        result.update(partial=True, message='Incomplete pointing')
    solve = mock.Mock(return_value=result)
    monkeypatch.setattr(moon_sky.IndiAllSkyLensSolver, 'solve', solve)
    persist = mock.Mock(return_value=False)
    guide = MoonSkyGuide(cfg)
    for _ in range(2):
        guide.align_first_image(numpy.zeros((240, 320), numpy.uint8), ref, 40.1, -75.4, persist)
    solve.assert_called_once()
    assert persist.call_count == (1 if failure == 'save' else 0)
    assert cfg == original
    assert 'failed' in caplog.text or 'not saved' in caplog.text
    assert not guide.is_aligned(ref)


def test_actual_cloudy_first_image_reports_solver_failure(caplog):
    cfg = config()
    guide = MoonSkyGuide(cfg)
    persist = mock.Mock()
    guide.align_first_image(numpy.full((240, 320), 10, numpy.uint8), reference(), 40.1, -75.4, persist)
    persist.assert_not_called()
    assert 'Automatic Moon alignment failed' in caplog.text
    assert 'stars detected' in caplog.text


def test_actual_first_image_star_solve_and_restart_reuse():
    from indi_allsky.lens_solver import predictAltAz, projectToPixels
    from indi_allsky.lens_solver.projection import precessCatalog

    cfg = {**config(), 'LENS_IMAGE_CIRCLE': 1700}
    ref = reference((1920, 1920))
    guide = MoonSkyGuide(cfg)
    stars = moon_sky.IndiAllSkyLensSolver(cfg).loadCatalog()
    timestamp = ref.exp_date.timestamp() - 0.05
    stars = precessCatalog(stars, timestamp)
    alt, az = predictAltAz(stars, 40.1, -75.4, timestamp)
    keep = alt > numpy.radians(10)
    x, y = projectToPixels(alt[keep], az[keep], [15, 0, 0, 1700, 0, 0], 1920, 1920)
    image = numpy.full((1920, 1920), 10, numpy.uint8)
    for sx, sy in zip(x, y):
        if 5 < sx < 1915 and 5 < sy < 1915:
            cv2.circle(image, (round(sx), round(sy)), 2, 220, -1)
    image = cv2.GaussianBlur(image, (5, 5), 1.1)
    persist = mock.Mock(return_value=True)
    guide.align_first_image(image, ref, 40.1, -75.4, persist)
    persist.assert_called_once()
    assert abs(cfg['LENS_AZIMUTH'] - 15) < 1
    assert abs(cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] - 1700) < 20
    assert cfg['VIRTUALSKY']['ALIGNMENT']['quality']['stars_matched'] >= 30
    assert MoonSkyGuide(copy.deepcopy(cfg)).is_aligned(ref)


@pytest.mark.parametrize('kind', ['recorded', 'unrecorded', 'stale', 'untouched', 'stale-automatic'])
def test_automatic_solve_never_replaces_user_settings(monkeypatch, kind):
    cfg = config()
    if kind == 'unrecorded':
        cfg['VIRTUALSKY']['OFFSET_X'] = 15
    elif kind != 'untouched':
        manual(cfg)
    if kind.startswith('stale'):
        cfg['IMAGE_FLIP_H'] = True
    if kind == 'stale-automatic':
        cfg['VIRTUALSKY']['ALIGNMENT']['source'] = 'automatic'
    solve = mock.Mock(return_value=solved())
    monkeypatch.setattr(moon_sky.IndiAllSkyLensSolver, 'solve', solve)
    guide = MoonSkyGuide(cfg)
    guide.align_first_image(numpy.zeros((240, 320), numpy.uint8), reference(), 40.1, -75.4, mock.Mock())
    assert solve.call_count == (1 if kind in ('untouched', 'stale-automatic') else 0)
    if kind == 'unrecorded':
        assert not guide.is_aligned(reference())


@pytest.mark.parametrize('date_obs', ['2026-10-24T10:00:00Z', '2026-10-24T10:00:00', '2026-10-24T20:00:00+10:00', None])
def test_guidance_uses_short_exposure_time_not_processing_time(monkeypatch, date_obs):
    cfg, ref = config(), reference()
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 220
    manual(cfg)
    observed = []

    def moon_at(obs):
        observed.append(obs.date.datetime().replace(tzinfo=timezone.utc).timestamp())
        return projected_moon()

    monkeypatch.setattr(moon_sky.ephem, 'Moon', moon_at)
    frame = {'exposure': 0.002, 'exp_time': ref.exp_date.timestamp() + 0.002}
    header = {'DATE-OBS': date_obs} if date_obs else {}
    bounds = MoonSkyGuide(cfg).search_region(frame, ref, header, 40.1, -75.4, 100)
    assert observed[0] == pytest.approx(ref.exp_date.timestamp() + 0.001, abs=1e-4)
    assert bounds[0] < 160 < bounds[2] and bounds[1] < 120 < bounds[3]
    assert all(value % 2 == 0 for value in bounds)


def test_guided_search_ignores_brighter_circular_streetlights_elsewhere(monkeypatch):
    cfg, ref = config(), reference((800, 1000))
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 700
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=700))
    search = MoonSkyGuide(cfg).search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    sensor = numpy.full((800, 1000), 3, numpy.uint8)
    cv2.circle(sensor, (100, 100), 30, 255, -1)
    cv2.circle(sensor, (850, 600), 25, 240, -1)
    cv2.circle(sensor, (500, 400), 12, 100, -1)
    roi = moon.find_moon(sensor, search=search, bayer=True)
    assert roi is not None
    x1, y1, x2, y2 = roi
    assert x1 < 500 < x2 and y1 < 400 < y2
    image = numpy.full_like(sensor, 25)
    assert moon.blend(image, sensor[y1:y2, x1:x2], roi)
    assert image[400, 500] == 100
    assert image[100, 100] == 25


def test_saved_reference_binning_and_pipeline_are_inverted(monkeypatch):
    cfg = {**config(), 'IMAGE_ROTATE': 'ROTATE_90_CLOCKWISE',
           'IMAGE_FLIP_H': True, 'IMAGE_SCALE': 73, 'IMAGE_BORDER': {'TOP': 8, 'LEFT': 12}}
    ref = reference((240, 320))
    matrix, (height, width) = image_geometry(cfg, (240, 320), 1)
    target = matrix @ [180, 100, 1]
    cfg['VIRTUALSKY'].update(
        IMAGE_CIRCLE_DIAMETER=150, OFFSET_X=target[0] - width / 2,
        OFFSET_Y=height / 2 - target[1],
        ALIGNMENT={
            'source': 'automatic', 'pipeline': pipelineSignature(cfg), 'camera_uuid': ref.camera_uuid,
            'binning': 1, 'sensor_shape': [240, 320], 'image_size': [width, height],
            'latitude': 40.1, 'longitude': -75.4,
        },
    )
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=150))
    current = reference((120, 160), binning=2)
    guide = MoonSkyGuide(cfg)
    bounds = guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, current, {}, 40.1, -75.4, 0,
    )
    assert bounds[0] < 90 < bounds[2] and bounds[1] < 50 < bounds[3]
    assert abs((bounds[0] + bounds[2]) / 2 - 89.75) < 2
    assert abs((bounds[1] + bounds[3]) / 2 - 49.75) < 2
    assert guide.expected_radius == pytest.approx(
        12 * numpy.linalg.norm(numpy.linalg.inv(matrix[:2, :2]), ord=2) / 2, abs=0.01,
    )


@pytest.mark.parametrize('failure', ['below-horizon', 'outside', 'missing-time', 'invalid-time', 'stale'])
def test_bad_predictions_are_explicit_and_never_fall_back_to_whole_frame(monkeypatch, failure):
    cfg, ref = config(), reference()
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 220
    manual(cfg)
    altitude = -0.1 if failure == 'below-horizon' else math.pi / 2
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(altitude=altitude))
    if failure == 'outside':
        cfg['VIRTUALSKY']['OFFSET_X'] = 1000
    if failure == 'stale':
        cfg['IMAGE_FLIP_H'] = True
    frame = {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}
    if failure == 'missing-time':
        del frame['exp_time']
    if failure == 'invalid-time':
        frame['exp_time'] = float('nan')
    with pytest.raises(ValueError):
        MoonSkyGuide(cfg).search_region(frame, ref, {}, 40.1, -75.4, 0)


@pytest.mark.parametrize('margin', [0.01, 0.05, 0.1, 0.2])
def test_search_margin_is_a_hard_limit_in_sensor_coordinates(monkeypatch, margin):
    cfg, ref = config(), reference((1200, 1600))
    cfg['MOON_COMPOSITE']['SEARCH_MARGIN'] = margin
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1000
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=1000))
    guide = MoonSkyGuide(cfg)
    frame = {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}
    first = guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    expanded = guide.search_region(frame, ref, {}, 40.1, -75.4, 0, expanded=True)
    tolerance = max(24, 1000 * margin)
    initial_tolerance = max(24, 1000 * margin / 2)
    assert first[2] - first[0] == pytest.approx(2 * initial_tolerance, abs=2)
    assert expanded[2] - expanded[0] == pytest.approx(2 * tolerance, abs=2)
    numpy.testing.assert_allclose(guide.expected_position, (800, 600), atol=0.01)
    assert guide.expected_radius == pytest.approx(12, abs=0.01)


def test_default_search_acquires_moon_within_twenty_percent_position_error(monkeypatch):
    cfg, ref = config(), reference((1200, 1600))
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1000
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=1000))
    guide = MoonSkyGuide(cfg)
    frame = {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}
    bounds = guide.search_region(frame, ref, {}, 40.1, -75.4, 0, expanded=True)
    assert bounds == (600, 400, 1000, 800)
    sensor = numpy.full((1200, 1600), 3, numpy.uint8)
    cv2.circle(sensor, (980, 600), 12, 180, -1)
    assert moon.find_moon(
        sensor, search=bounds, expected=guide.expected_position, expected_radius=guide.expected_radius,
    ) is not None
    sensor[:] = 3
    cv2.circle(sensor, (1040, 600), 12, 180, -1)
    assert moon.find_moon(
        sensor, search=bounds, expected=guide.expected_position, expected_radius=guide.expected_radius,
    ) is None


@pytest.mark.parametrize('invalidate', ['timeout', 'geometry', 'camera', 'binning'])
def test_lock_refines_manual_prediction_and_reacquires_within_original_bounds(monkeypatch, invalidate):
    cfg, ref = config(), reference((1200, 1600))
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1000
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=1000))
    clock = mock.Mock(return_value=1000)
    monkeypatch.setattr(moon_sky.time, 'monotonic', clock)
    guide = MoonSkyGuide(cfg)
    frame = {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}
    guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    guide.record_lock((940, 620))
    locked = guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    numpy.testing.assert_allclose(guide.expected_position, (940, 620), atol=0.01)
    assert locked[2] - locked[0] == pytest.approx(8 * guide.expected_radius, abs=4)
    expanded = guide.search_region(frame, ref, {}, 40.1, -75.4, 0, expanded=True)
    assert expanded == (600, 400, 1000, 800)
    # A refined lock is an absolute correction, not accumulated frame to frame.
    guide.record_lock((942, 621))
    guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    numpy.testing.assert_allclose(guide.expected_position, (942, 621), atol=0.01)
    if invalidate == 'timeout':
        clock.return_value += guide.retry_seconds
    elif invalidate == 'geometry':
        cfg['VIRTUALSKY']['OFFSET_X'] = 10
    elif invalidate == 'camera':
        ref.camera_uuid = 'camera-2'
    else:
        ref = reference((600, 800), binning=2)
    guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    assert guide._lock is None


def test_lock_requires_a_finite_current_prediction():
    guide = MoonSkyGuide(config())
    with pytest.raises(ValueError, match='current ephemeris'):
        guide.record_lock((10, 20))
    guide._prediction = numpy.array([10, 20])
    with pytest.raises(ValueError, match='invalid'):
        guide.record_lock((float('nan'), 20))


@pytest.mark.parametrize('margin,position', [(0.01, (820, 600)), (0.2, (990, 600))])
def test_refined_lock_never_expands_beyond_configured_prediction_window(monkeypatch, margin, position):
    cfg, ref = config(), reference((1200, 1600))
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1000
    cfg['MOON_COMPOSITE']['SEARCH_MARGIN'] = margin
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon(diameter=1000))
    guide = MoonSkyGuide(cfg)
    frame = {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}
    broad = guide.search_region(frame, ref, {}, 40.1, -75.4, 0, expanded=True)
    guide.record_lock(position)
    locked = guide.search_region(frame, ref, {}, 40.1, -75.4, 0)
    assert broad[0] <= locked[0] < locked[2] <= broad[2]
    assert broad[1] <= locked[1] < locked[3] <= broad[3]
    assert all(value % 2 == 0 for value in locked)


def test_real_apparent_moon_size_rejects_unresolved_prediction(monkeypatch):
    cfg, ref = config(), reference()
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 220
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: SimpleNamespace(alt=math.pi / 2, az=0, size=1800))
    with pytest.raises(ValueError, match='too small to resolve'):
        MoonSkyGuide(cfg).search_region(
            {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
        )


def test_real_half_degree_moon_projects_to_resolved_sensor_radius(monkeypatch):
    cfg, ref = config(), reference((3600, 3600))
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 3000
    manual(cfg)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: SimpleNamespace(alt=math.pi / 2, az=0, size=1800))
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    radius = 1500 * math.sin(math.radians(0.5 / 4)) / math.sin(math.pi / 4)
    assert guide.expected_radius == pytest.approx(radius, abs=0.001)
    assert guide.expected_radius == pytest.approx(4.628, abs=0.001)


def dense_projected_limb(altitude, azimuth, angular_radius, params, width, height,
                         lens_altitude=90.0, pointing_azimuth=0.0, samples=720):
    """Independent dense limb reference for checking MoonSkyGuide's radius."""
    from indi_allsky.lens_solver.projection import projectToPixels

    direction = numpy.array([
        math.cos(altitude) * math.sin(azimuth),
        math.cos(altitude) * math.cos(azimuth),
        math.sin(altitude),
    ])
    axis = numpy.array([1.0, 0.0, 0.0]) if abs(direction[2]) > 0.9 else numpy.array([0.0, 0.0, 1.0])
    tangent = numpy.cross(direction, axis)
    tangent /= numpy.linalg.norm(tangent)
    across = numpy.cross(direction, tangent)
    angles = numpy.linspace(0, 2 * math.pi, samples, endpoint=False)
    vectors = numpy.cos(angles)[:, None] * tangent + numpy.sin(angles)[:, None] * across
    rays = direction * math.cos(angular_radius) + vectors * math.sin(angular_radius)
    altitudes = numpy.arctan2(rays[:, 2], numpy.hypot(rays[:, 0], rays[:, 1]))
    azimuths = numpy.arctan2(rays[:, 0], rays[:, 1])
    x, y = projectToPixels(
        altitudes, azimuths, params, width, height,
        lens_altitude=lens_altitude, pointing_azimuth=pointing_azimuth,
    )
    return numpy.column_stack([x, y])


@pytest.mark.parametrize('altitude', [85.0, 60.0, 35.0, 15.0])
@pytest.mark.parametrize('radial_distortion', [-0.25, 0.0, 0.35])
@pytest.mark.parametrize('diameter_arcsec', [1760, 1800, 2040])
def test_predicted_moon_radius_encloses_dense_limb_across_fisheye(
        monkeypatch, altitude, radial_distortion, diameter_arcsec):
    cfg, ref = config(), reference((3600, 3600))
    cfg['VIRTUALSKY'].update(IMAGE_CIRCLE_DIAMETER=3000, RADIAL_DISTORTION=radial_distortion)
    manual(cfg)
    azimuth = math.radians(37.0)
    altitude_rad = math.radians(altitude)
    angular_radius = math.radians(diameter_arcsec / 3600 / 2)
    monkeypatch.setattr(
        moon_sky.ephem, 'Moon',
        lambda obs: SimpleNamespace(alt=altitude_rad, az=azimuth, size=diameter_arcsec),
    )
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    from indi_allsky.lens_solver.projection import projectToPixels
    values = moon_sky.alignment_values(cfg)
    params = [values[key] for key in (
        'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET',
        'IMAGE_CIRCLE_DIAMETER', 'OFFSET_X', 'OFFSET_Y', 'RADIAL_DISTORTION',
    )]
    centre_x, centre_y = projectToPixels(
        altitude_rad, azimuth, params, 3600, 3600,
        lens_altitude=values['LENS_ALTITUDE'], pointing_azimuth=values['POINTING_AZIMUTH'],
    )
    limb = dense_projected_limb(
        altitude_rad, azimuth, angular_radius, params, 3600, 3600,
        lens_altitude=values['LENS_ALTITUDE'], pointing_azimuth=values['POINTING_AZIMUTH'],
    )
    limb_radii = numpy.linalg.norm(limb - [centre_x, centre_y], axis=1)
    reference_radius = limb_radii.max()
    if altitude == 15.0:
        # Near the fisheye rim the projected lunar outline is measurably
        # elliptical; do not accidentally regress to a circular pixel radius.
        assert limb_radii.max() > limb_radii.min() * 1.1
    assert guide.expected_radius == pytest.approx(reference_radius, abs=0.03)
    assert guide.expected_radius >= reference_radius - 0.03


def test_empirical_distortion_keeps_predicted_radius_conservative_off_axis(monkeypatch):
    from tests.lens_solver.test_calibration import saved_model
    from indi_allsky.lens_solver.projection import projectToPixels
    from indi_allsky.lens_solver.calibration import displacement

    cfg, ref = config(), reference((3600, 3600))
    cfg['VIRTUALSKY'].update(IMAGE_CIRCLE_DIAMETER=3000, CALIBRATION_ENABLED=True)
    manual(cfg)
    values = moon_sky.alignment_values(cfg)
    model = saved_model(version=2)
    coefficients = numpy.zeros((10, 2))
    coefficients[0] = [0.002, -0.001]
    coefficients[1] = [0.006, 0.002]
    coefficients[2] = [-0.002, 0.005]
    model.update(
        coefficients=coefficients.tolist(), image_size=[3600, 3600], camera_uuid=ref.camera_uuid,
        pipeline=pipelineSignature(cfg), context=[40.1, -75.4, 0],
        geometry=[values[key] for key in (
            'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET', 'IMAGE_CIRCLE_DIAMETER',
            'OFFSET_X', 'OFFSET_Y', 'LENS_ALTITUDE', 'POINTING_AZIMUTH', 'RADIAL_DISTORTION',
        )] + [int(values['PRECESSION'])],
    )
    assert moon_sky.validateCalibration(model)
    cfg['VIRTUALSKY']['CALIBRATION'] = model
    altitude, azimuth = math.radians(25), math.radians(125)
    angular_radius = math.radians(1800 / 3600 / 2)
    monkeypatch.setattr(
        moon_sky.ephem, 'Moon',
        lambda obs: SimpleNamespace(alt=altitude, az=azimuth, size=1800),
    )
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    params = [values[key] for key in (
        'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET',
        'IMAGE_CIRCLE_DIAMETER', 'OFFSET_X', 'OFFSET_Y', 'RADIAL_DISTORTION',
    )]
    centre = numpy.array(projectToPixels(altitude, azimuth, params, 3600, 3600)).reshape(2)
    limb = dense_projected_limb(altitude, azimuth, angular_radius, params, 3600, 3600)
    circle_centre = numpy.array([1800, 1800])
    circle_radius = 1500
    centre += displacement(((centre - circle_centre) / circle_radius).reshape(1, 2), model)[0] * circle_radius
    limb += displacement((limb - circle_centre) / circle_radius, model) * circle_radius
    reference_radius = numpy.linalg.norm(limb - centre, axis=1).max()
    assert guide.expected_radius == pytest.approx(reference_radius, abs=0.04)
    assert guide.expected_radius >= reference_radius - 0.04


def test_tilted_lens_geometry_projects_lunar_centre_and_limb(monkeypatch):
    from indi_allsky.lens_solver.projection import projectToPixels

    cfg, ref = config(), reference((3600, 3600))
    cfg['VIRTUALSKY'].update(
        IMAGE_CIRCLE_DIAMETER=3000, POINTING_AZIMUTH=115.0,
    )
    cfg['LENS_ALTITUDE'] = 78.0
    manual(cfg)
    altitude, azimuth = math.radians(58), math.radians(82)
    angular_radius = math.radians(1900 / 3600 / 2)
    monkeypatch.setattr(
        moon_sky.ephem, 'Moon',
        lambda obs: SimpleNamespace(alt=altitude, az=azimuth, size=1900),
    )
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    values = moon_sky.alignment_values(cfg)
    params = [values[key] for key in (
        'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET',
        'IMAGE_CIRCLE_DIAMETER', 'OFFSET_X', 'OFFSET_Y', 'RADIAL_DISTORTION',
    )]
    centre = numpy.array(projectToPixels(
        altitude, azimuth, params, 3600, 3600,
        lens_altitude=values['LENS_ALTITUDE'], pointing_azimuth=values['POINTING_AZIMUTH'],
    ))
    limb = dense_projected_limb(
        altitude, azimuth, angular_radius, params, 3600, 3600,
        lens_altitude=values['LENS_ALTITUDE'], pointing_azimuth=values['POINTING_AZIMUTH'],
    )
    reference_radius = numpy.linalg.norm(limb - centre, axis=1).max()
    assert guide.expected_position == pytest.approx(centre, abs=0.02)
    assert guide.expected_radius == pytest.approx(reference_radius, abs=0.03)


@pytest.mark.parametrize('current_binning', [1, 2])
def test_moon_radius_is_transformed_back_to_sensor_coordinates(monkeypatch, current_binning):
    cfg = config()
    cfg.update(
        IMAGE_ROTATE_ANGLE=19, IMAGE_FLIP_H=True, IMAGE_SCALE=73,
        IMAGE_BORDER={'TOP': 8, 'LEFT': 12, 'RIGHT': 4, 'BOTTOM': 6},
    )
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1500
    manual(cfg)
    matrix, (height, width) = image_geometry(cfg, (1800, 1800), 1)
    cfg['VIRTUALSKY']['ALIGNMENT'].update(
        sensor_shape=[1800, 1800], binning=1, image_size=[width, height],
    )
    ref = reference((1800 // current_binning, 1800 // current_binning), binning=current_binning)
    altitude, azimuth = math.radians(48), math.radians(22)
    moon_size = 1800 if current_binning == 1 else 3600
    angular_radius = math.radians(moon_size / 3600 / 2)
    monkeypatch.setattr(
        moon_sky.ephem, 'Moon',
        lambda obs: SimpleNamespace(alt=altitude, az=azimuth, size=moon_size),
    )
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    values = moon_sky.alignment_values(cfg)
    params = [values[key] for key in (
        'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET',
        'IMAGE_CIRCLE_DIAMETER', 'OFFSET_X', 'OFFSET_Y', 'RADIAL_DISTORTION',
    )]
    from indi_allsky.lens_solver.projection import projectToPixels
    centre = numpy.array(projectToPixels(altitude, azimuth, params, width, height))
    limb = dense_projected_limb(
        altitude, azimuth, angular_radius, params, width, height,
    )
    inverse = numpy.linalg.inv(matrix)
    centre_sensor = (inverse @ [centre[0], centre[1], 1])[:2]
    limb_sensor = (inverse @ numpy.column_stack([limb, numpy.ones(len(limb))]).T).T[:, :2]
    scale = 1 / current_binning
    centre_sensor = (centre_sensor + 0.5) * scale - 0.5
    limb_sensor = (limb_sensor + 0.5) * scale - 0.5
    reference_radius = numpy.linalg.norm(limb_sensor - centre_sensor, axis=1).max()
    assert guide.expected_radius == pytest.approx(reference_radius, abs=0.04)
    assert guide.expected_position == pytest.approx(centre_sensor, abs=0.02)


def test_empirical_distortion_applies_to_both_moon_position_and_apparent_radius(monkeypatch):
    from tests.lens_solver.test_calibration import saved_model

    cfg, ref = config(), reference()
    cfg['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 220
    manual(cfg)
    values = moon_sky.alignment_values(cfg)
    model = saved_model(version=2)
    coefficients = numpy.zeros((10, 2))
    coefficients[0, 0] = 0.01
    coefficients[1, 0] = coefficients[2, 1] = 0.01
    model.update(
        coefficients=coefficients.tolist(), image_size=[320, 240], camera_uuid=ref.camera_uuid,
        pipeline=pipelineSignature(cfg), context=[40.1, -75.4, 0],
        geometry=[values[key] for key in (
            'AZIMUTH_ANGLE', 'LATITUDE_OFFSET', 'LONGITUDE_OFFSET', 'IMAGE_CIRCLE_DIAMETER',
            'OFFSET_X', 'OFFSET_Y', 'LENS_ALTITUDE', 'POINTING_AZIMUTH', 'RADIAL_DISTORTION',
        )] + [int(values['PRECESSION'])],
    )
    assert moon_sky.validateCalibration(model)
    cfg['VIRTUALSKY'].update(CALIBRATION_ENABLED=True, CALIBRATION=model)
    monkeypatch.setattr(moon_sky.ephem, 'Moon', lambda obs: projected_moon())
    guide = MoonSkyGuide(cfg)
    guide.search_region(
        {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
    )
    numpy.testing.assert_allclose(guide.expected_position, (161.1, 120), atol=0.01)
    assert guide.expected_radius == pytest.approx(12.12, abs=0.01)


@pytest.mark.parametrize('failure', [None, 'concurrent', 'save'])
def test_worker_persists_latest_config_and_camera_metadata_atomically(monkeypatch, caplog, failure):
    cfg = config()
    latest = SimpleNamespace(config=copy.deepcopy(cfg), save=mock.Mock())
    if failure == 'concurrent':
        latest.config['VIRTUALSKY']['OFFSET_X'] = 30
    if failure == 'save':
        latest.config = cfg.copy()
        latest.save.side_effect = ConfigSaveException('database rejected configuration')
    module = ModuleType('indi_allsky.config')
    module.IndiAllSkyConfig = lambda: latest
    monkeypatch.setitem(sys.modules, module.__name__, module)
    database = SimpleNamespace(session=mock.Mock())
    cls = isolated_class('image.py', 'ImageWorker', {'save_moon_sky_alignment'}, {
        '__name__': 'indi_allsky.image', '__package__': 'indi_allsky',
        'logger': logging.getLogger('indi_allsky'), 'db': database,
    })
    worker = cls()
    worker.config = cfg
    camera = SimpleNamespace(az=0, alt=90, data={'unrelated': 'retained'})
    values = {**solved()['values'], 'CALIBRATION_ENABLED': True, 'CALIBRATION': None}
    record = {'source': 'automatic'}
    assert worker.save_moon_sky_alignment(values, record, camera) is (failure is None)
    if failure == 'concurrent':
        latest.save.assert_not_called()
        assert worker.config['VIRTUALSKY']['OFFSET_X'] == 30
    elif failure == 'save':
        database.session.rollback.assert_called_once()
        assert 'Unable to persist' in caplog.text
        assert cfg == config()
    else:
        latest.save.assert_called_once_with('system', 'Automatic first-image VirtualSky alignment for Moon recovery')
        assert latest.config['VIRTUALSKY']['ALIGNMENT'] == record
        assert camera.data['vs_image_circle_diameter'] == 220
        assert camera.data['unrelated'] == 'retained'
        assert camera.az == 25


def test_worker_alignment_is_gated_outside_enabled_night_capture():
    cls = isolated_class('image.py', 'ImageWorker', {'moon_sky_guide'}, {
        '__name__': 'indi_allsky.image', '__package__': 'indi_allsky', 'constants': constants,
    })
    worker = cls()
    worker.config = config()
    worker.night_av = {constants.NIGHT_NIGHT: False}
    assert worker.moon_sky_guide() is None
    worker.night_av[constants.NIGHT_NIGHT] = True
    worker.config['FOCUS_MODE'] = True
    assert worker.moon_sky_guide() is None
    worker.config['FOCUS_MODE'] = False
    worker.config['MOON_COMPOSITE']['ENABLE'] = False
    assert worker.moon_sky_guide() is None


@pytest.mark.parametrize('bad_record', [
    {'source': 'automatic', 'latitude': None, 'longitude': -75.4},
    {'source': 'automatic', 'latitude': 40.1, 'longitude': None},
    {'source': 'automatic', 'latitude': 40.1, 'longitude': -75.4, 'sensor_shape': [240]},
    {'source': 'automatic', 'latitude': 40.1, 'longitude': -75.4, 'sensor_shape': [240, 320],
     'binning': 0},
])
def test_malformed_saved_alignment_is_rejected_without_leaking_exceptions(bad_record):
    cfg, ref = config(), reference()
    record = {
        'pipeline': pipelineSignature(cfg),
        'geometry': moon_sky.alignment_values(cfg),
        'camera_uuid': ref.camera_uuid,
        'source': 'automatic',
        'latitude': 40.1,
        'longitude': -75.4,
    }
    record.update(bad_record)
    cfg['VIRTUALSKY']['ALIGNMENT'] = record
    assert not MoonSkyGuide(cfg).is_aligned(ref, 40.1, -75.4)


def test_predicted_lunar_limb_must_fit_inside_sensor(monkeypatch):
    cfg, ref = config(), reference((3600, 3600))
    cfg['VIRTUALSKY'].update(IMAGE_CIRCLE_DIAMETER=3000, OFFSET_X=1796)
    manual(cfg)
    monkeypatch.setattr(
        moon_sky.ephem, 'Moon',
        lambda obs: SimpleNamespace(alt=math.pi / 2, az=0, size=1800),
    )
    with pytest.raises(ValueError, match='limb extends beyond'):
        MoonSkyGuide(cfg).search_region(
            {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
        )


def test_prediction_rejects_invalid_saved_binning_before_geometry_use():
    cfg, ref = config(), reference()
    manual(cfg)
    cfg['VIRTUALSKY']['ALIGNMENT'] = {
        'source': 'manual', 'pipeline': pipelineSignature(cfg),
        'camera_uuid': ref.camera_uuid, 'sensor_shape': [240, 320],
        'binning': 0,
    }
    with pytest.raises(ValueError, match='unavailable or stale'):
        MoonSkyGuide(cfg).search_region(
            {'exposure': 0.001, 'exp_time': ref.exp_date.timestamp()}, ref, {}, 40.1, -75.4, 0,
        )


@pytest.mark.parametrize('curvature', [-0.25, 0.0, 0.25])
def test_projection_curvature_changes_off_axis_radius_symmetrically(curvature):
    from indi_allsky.lens_solver.projection import projectToPixels

    alt = numpy.radians(numpy.array([65.0, 65.0]))
    az = numpy.radians(numpy.array([0.0, 90.0]))
    base = [0, 0, 0, 3000, 0, 0]
    x, y = projectToPixels(alt, az, base + [curvature], 3600, 3600)
    radii = numpy.hypot(x - 1800, y - 1800)
    theta = math.pi / 2 - alt[0]
    equisolid = 1500 * math.sin(theta / 2) / math.sin(math.pi / 4)
    if curvature == 0:
        numpy.testing.assert_allclose(radii, [equisolid, equisolid], atol=1e-9)
    else:
        assert numpy.all(numpy.isfinite(radii))
        assert radii[0] == pytest.approx(radii[1], abs=1e-9)
        assert radii[0] != pytest.approx(equisolid, abs=1e-3)


def test_image_geometry_rejects_singular_transform(monkeypatch):
    class SingularProcessor:
        def __init__(self, config):
            self.image = None
            self.sensor_to_image = numpy.array([
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ])

        def rotate_90(self):
            pass

        def rotate_angle(self):
            pass

        def flip_v(self):
            pass

        def flip_h(self):
            pass

        def crop_image(self):
            pass

        def add_border(self):
            pass

    monkeypatch.setattr(moon_sky, 'MaskProcessor', SingularProcessor)
    with pytest.raises(ValueError, match='invalid or singular'):
        image_geometry(config(), (240, 320), 1)
