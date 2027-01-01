import ast
import copy
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy
import pytest

from indi_allsky.lens_solver.projection import predictAltAz
from indi_allsky.lens_solver.projection import precessCatalog
from indi_allsky.lens_solver.projection import projectToPixels
from indi_allsky.lens_solver.calibration import displacement, pipelineSignature, validateCalibration
from indi_allsky.milkyway import IndiAllskyMilkyWayStretch
from indi_allsky.milkyway import _galactic_plane_catalog


def test_milkyway_import_and_skipped_frames_do_not_load_lens_dependencies():
    script = '''
import sys
import numpy
from indi_allsky.milkyway import IndiAllskyMilkyWayStretch

def assert_dependencies_unloaded():
    assert not any(name == 'astropy' or name.startswith('astropy.')
                   or name == 'scipy' or name.startswith('scipy.')
                   or name.startswith('indi_allsky.lens_solver') for name in sys.modules)

assert_dependencies_unloaded()
image = numpy.full((32, 32, 3), 40, dtype=numpy.uint8)
for enabled, is_night, moonmode, gamma, diameter in (
    (False, True, False, 2.2, 30),
    (True, False, False, 2.2, 30),
    (True, True, True, 2.2, 30),
    (True, True, False, 1.0, 30),
    (True, True, False, 2.2, 0),
):
    config = {'IMAGE_STRETCH': {'MILKYWAY_ENABLE': enabled, 'MILKYWAY_GAMMA': gamma},
              'VIRTUALSKY': {'IMAGE_CIRCLE_DIAMETER': diameter}}
    enhancer = IndiAllskyMilkyWayStretch(config)
    assert enhancer.apply(image, -27.0, 153.0, 1767225600.0,
                          is_night=is_night, moonmode=moonmode) is image
    assert_dependencies_unloaded()
'''
    result = subprocess.run(
        [sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_views_do_not_import_lens_solver_at_module_scope():
    source = Path(__file__).resolve().parents[1] / 'indi_allsky' / 'flask' / 'views.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    assert not any(isinstance(node, ast.ImportFrom)
                   and (node.module or '').startswith('lens_solver') for node in tree.body)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('template,form_name,script_template,end_marker', [
    ('config/image.html', 'form_config', 'config.html', '<!-- SCNR, Noise Reduction'),
    ('imageprocessing.html', 'form_image_processing', 'imageprocessing.html', '<div class="tw:divider'),
])
def test_milkyway_settings_visibility_preserves_values(enabled, template, form_name, script_template, end_marker):
    from jinja2 import Environment
    from wtforms import BooleanField, FloatField, Form

    templates = Path(__file__).resolve().parents[1] / 'indi_allsky' / 'flask' / 'templates'
    source = (templates / template).read_text(encoding='utf-8')
    start = source.index('<div id="milkyway-enhancement-panel"')
    card = source[start:source.index(end_marker, start)]

    class MilkyWayForm(Form):
        IMAGE_STRETCH__MILKYWAY_ENABLE = BooleanField('Milky Way enhancement')
        IMAGE_STRETCH__MILKYWAY_MOONMODE = BooleanField('Moon Mode override')
        IMAGE_STRETCH__MILKYWAY_GAMMA = FloatField('Gamma')
        IMAGE_STRETCH__MILKYWAY_BAND_WIDTH = FloatField('Band width')
        IMAGE_STRETCH__MILKYWAY_FEATHER = FloatField('Feather')

    values = {
        'IMAGE_STRETCH__MILKYWAY_ENABLE': enabled,
        'IMAGE_STRETCH__MILKYWAY_MOONMODE': True,
        'IMAGE_STRETCH__MILKYWAY_GAMMA': 2.4,
        'IMAGE_STRETCH__MILKYWAY_BAND_WIDTH': 12.0,
        'IMAGE_STRETCH__MILKYWAY_FEATHER': 80.0,
    }
    rendered = Environment(autoescape=True).from_string(card).render(**{form_name: MilkyWayForm(data=values)})
    before, settings = rendered.split('id="milkyway-enhancement-settings"', 1)
    assert 'id="IMAGE_STRETCH__MILKYWAY_ENABLE"' in before
    assert 'Calibrate these values first; inaccurate geometry will place the enhancement incorrectly.' in before
    assert 'aria-controls="milkyway-enhancement-settings"' in before
    assert 'aria-expanded="{0}"'.format(str(enabled).lower()) in before
    assert 'tw:sm:grid-cols-2' in settings.split('>', 1)[0]
    assert ('style="display: none;"' in settings.split('>', 1)[0]) is not enabled
    for name in values:
        if name == 'IMAGE_STRETCH__MILKYWAY_ENABLE':
            continue
        assert 'id="' + name + '"' not in before
        field = settings.split('id="' + name + '"', 1)[1].split('>', 1)[0]
        assert 'disabled' not in field
        if name == 'IMAGE_STRETCH__MILKYWAY_MOONMODE':
            assert 'checked' in settings.split('id="' + name + '"', 1)[0].rsplit('<input', 1)[1]
        else:
            assert 'value="{0}"'.format(values[name]) in field

    script = (templates / script_template).read_text(encoding='utf-8')
    assert ".on('change', updateMilkyWaySettingsVisibility)" in script
    assert 'updateMilkyWaySettingsVisibility();' in script
    assert "$('#milkyway-enhancement-settings').toggle(enabled);" in script
    assert "$('#IMAGE_STRETCH__MILKYWAY_ENABLE').attr('aria-expanded', String(enabled));" in script


def test_missing_lens_dependencies_leave_image_unchanged(monkeypatch, caplog):
    import builtins

    original_import = builtins.__import__

    def import_without_lens_dependencies(name, *args, **kwargs):
        if name.startswith('lens_solver'):
            raise ImportError('lens dependencies unavailable')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', import_without_lens_dependencies)
    image = numpy.full((32, 32, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(_config())
    assert enhancer.apply(image, -27.0, 153.0, 1767225600.0) is image
    assert enhancer.last_elapsed_ms == 0.0
    assert 'lens dependencies unavailable' in caplog.text


def test_galactic_plane_catalog_matches_known_galactic_center():
    # l=0, b=0 (galactic center) is the 181st sampled longitude (-180..180
    # step 1) and has well known equatorial coordinates; this guards the
    # equatorial<->galactic rotation matrix/multiplication order against
    # silent regressions (e.g. wrong transpose or a non-orthogonal matrix).
    ra, dec = _galactic_plane_catalog()[180]
    assert ra == pytest.approx(266.405, abs=0.05)
    assert dec == pytest.approx(-28.936, abs=0.05)


def test_galactic_plane_catalog_matches_known_anticenter():
    # l=180, b=0 (galactic anticenter) has well known equatorial coordinates
    # (~RA 85.5deg, Dec +28.9deg); this is the catalog's other pole from the
    # galactic center and guards the same rotation matrix from a different
    # angle (literally) of the sky.
    ra, dec = _galactic_plane_catalog()[0]
    assert ra == pytest.approx(86.405, abs=0.5)
    assert dec == pytest.approx(28.936, abs=0.05)


def test_galactic_plane_catalog_antipodal_longitudes_are_consistent():
    # for any l, the point at l+180 must be antipodal on the galactic
    # equator: RA differs by exactly 180deg and Dec has the opposite sign
    # with the same magnitude. This is a structural invariant of the
    # rotation (independent of any external reference value), so it catches
    # a wrong transpose/sign regression at *every* sampled longitude, not
    # just the two named ones above.
    for l in (30, 60, 90, 120, 150):
        ra_a, dec_a = _galactic_plane_catalog()[l + 180]
        ra_b, dec_b = _galactic_plane_catalog()[l]  # l - 180, i.e. the antipode
        assert (ra_a - ra_b) % 360.0 == pytest.approx(180.0, abs=0.05)
        assert dec_a == pytest.approx(-dec_b, abs=0.05)


def test_galactic_plane_partially_below_horizon_for_typical_frame():
    # a typical mid-latitude frame must show *some* of the plane below the
    # horizon and *some* above it -- if every point were visible (or none
    # were), the alt >= -2deg cutoff used by _apply's visibility mask would
    # not actually be filtering anything, silently.
    alt, _ = predictAltAz(_galactic_plane_catalog(), 45.0, -93.0, 1767225600.0)
    visible = alt >= numpy.radians(-2.0)
    assert visible.any()
    assert not visible.all()


def test_predict_alt_az_hemisphere_sign_convention_is_consistent_across_a_day():
    # a star 5deg from the north celestial pole must be circumpolar (always
    # above the horizon) from a matching-sign (northern) latitude, and never
    # rise from the opposite-sign (southern) latitude of the same
    # magnitude, at every hour of the day. A sign error in the
    # latitude/declination handling would flip this for at least some hours.
    catalog = numpy.array([[0.0, 85.0]])
    base_obstime = 1767225600.0
    for hours in range(0, 24, 3):
        obstime = base_obstime + hours * 3600.0
        alt_north, _ = predictAltAz(catalog, 50.0, 0.0, obstime)
        alt_south, _ = predictAltAz(catalog, -50.0, 0.0, obstime)
        assert alt_north[0] > 0.0
        assert alt_south[0] < 0.0


def _config(enabled=True):
    return {
        'LENS_AZIMUTH': 0.0,
        'VIRTUALSKY': {
            'IMAGE_CIRCLE_DIAMETER': 1700,
            'LATITUDE_OFFSET': 0.0,
            'LONGITUDE_OFFSET': 0.0,
            'OFFSET_X': 0,
            'OFFSET_Y': 0,
        },
        'IMAGE_STRETCH': {
            'MILKYWAY_ENABLE': enabled,
            'MILKYWAY_MOONMODE': False,
            'MILKYWAY_GAMMA': 2.2,
            'MILKYWAY_BAND_WIDTH': 10.0,
            'MILKYWAY_FEATHER': 60.0,
        },
    }


def test_rendered_pixel_matches_shared_projection_end_to_end():
    # end-to-end regression anchor: the earlier tests prove the catalog and
    # the alt/az math are each internally consistent, but not that the full
    # chain -- Galactic catalog -> predictAltAz -> projectToPixels -> pixels
    # actually blended into the frame -- lands where the shared projection
    # module independently says it should. Galactic Centre is well above
    # the horizon at this lat/lon/time (unlike -93deg longitude used
    # elsewhere in this file, where it's below the horizon).
    lat, lon, obstime = -27.0, 153.0, 1767225600.0
    config = _config()
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)

    galactic_center = numpy.array([[266.405, -28.936]])
    alt, az = predictAltAz(galactic_center, lat, lon, obstime)
    params = (
        config['LENS_AZIMUTH'],
        config['VIRTUALSKY']['LATITUDE_OFFSET'],
        config['VIRTUALSKY']['LONGITUDE_OFFSET'],
        config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'],
        config['VIRTUALSKY']['OFFSET_X'],
        config['VIRTUALSKY']['OFFSET_Y'],
    )
    expected_x, expected_y = projectToPixels(alt, az, params, 1920, 1080)
    ex, ey = int(round(expected_x[0])), int(round(expected_y[0]))
    assert 0 <= ex < 1920 and 0 <= ey < 1080  # sanity: must land on-frame

    result = IndiAllskyMilkyWayStretch(config).apply(image, lat, lon, obstime)

    assert result[ey, ex].astype(int).sum() > image[ey, ex].astype(int).sum()
    # a corner well outside the band's feather radius must be untouched
    assert numpy.array_equal(result[50, 50], image[50, 50])


def test_enhancement_never_extends_past_the_image_circle():
    # regression guard: the -2deg horizon allowance lets a near-horizon
    # catalog point stay "visible" even though it projects past the edge
    # of the configured sky circle (fisheye radius grows without bound
    # past the horizon). This index/lat/lon/time is a known case of that:
    # alt is just above -2deg, but its pixel radius exceeds the 500px
    # (1000px diameter) circle while still landing inside the frame. The
    # enhancement must never touch it.
    lat, lon, obstime = -27.0, 153.0, 1767225600.0
    config = _config()
    config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1000
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)

    near_horizon_point = _galactic_plane_catalog()[84:85]
    alt, az = predictAltAz(near_horizon_point, lat, lon, obstime)
    assert numpy.radians(-2.0) <= alt[0] < 0.0  # confirms this is the case being guarded

    params = (
        config['LENS_AZIMUTH'],
        config['VIRTUALSKY']['LATITUDE_OFFSET'],
        config['VIRTUALSKY']['LONGITUDE_OFFSET'],
        config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'],
        config['VIRTUALSKY']['OFFSET_X'],
        config['VIRTUALSKY']['OFFSET_Y'],
    )
    x, y = projectToPixels(alt, az, params, 1920, 1080)
    radius = numpy.hypot(x[0] - 960.0, y[0] - 540.0)
    assert radius > 500.0  # confirms it does land outside the 1000px-diameter circle
    assert 0 <= x[0] < 1920 and 0 <= y[0] < 1080  # and still on-frame

    ex, ey = int(round(x[0])), int(round(y[0]))
    result = IndiAllskyMilkyWayStretch(config).apply(image, lat, lon, obstime)

    assert numpy.array_equal(result[ey, ex], image[ey, ex])


def test_enhancement_never_leaks_past_full_resolution_circle_boundary():
    lat, lon, obstime = -27.0, 153.0, 1767225600.0
    config = _config()
    config['IMAGE_STRETCH'].update({
        'MILKYWAY_GAMMA': 4.0,
        'MILKYWAY_BAND_WIDTH': 45.0,
        'MILKYWAY_FEATHER': 500.0,
    })
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)

    result = IndiAllskyMilkyWayStretch(config).apply(image, lat, lon, obstime)
    changed_y, changed_x = numpy.nonzero(numpy.any(result != image, axis=2))
    radius = numpy.hypot(changed_x - 960.0, changed_y - 540.0)

    assert changed_x.size > 0
    assert numpy.all(radius <= 850.0)


def test_milkyway_stretch_never_raises_on_mono_image():
    image = numpy.full((1080, 1920), 40, dtype=numpy.uint8)
    result = IndiAllskyMilkyWayStretch(_config()).apply(image, -27.0, 153.0, 1767225600.0)
    assert numpy.any(result != image)


def test_milkyway_stretch_is_opt_in_and_localized():
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    disabled = IndiAllskyMilkyWayStretch(_config(enabled=False))
    assert disabled.apply(image, 45.0, -93.0, 1767225600.0) is image

    enabled = IndiAllskyMilkyWayStretch(_config())
    result = enabled.apply(image, 45.0, -93.0, 1767225600.0)

    assert numpy.any(result != image)
    assert numpy.any(result == image)
    assert enabled.last_elapsed_ms > 0.0


def test_milkyway_stretch_is_disabled_during_moonmode_by_default():
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(_config())

    assert enhancer.apply(image, 45.0, -93.0, 1767225600.0, moonmode=True) is image
    assert numpy.any(enhancer.apply(image, 45.0, -93.0, 1767225600.0, moonmode=False) != image)


def test_milkyway_stretch_moonmode_toggle_allows_it_through():
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    config = _config()
    config['IMAGE_STRETCH']['MILKYWAY_MOONMODE'] = True
    enhancer = IndiAllskyMilkyWayStretch(config)

    result = enhancer.apply(image, 45.0, -93.0, 1767225600.0, moonmode=True)
    assert numpy.any(result != image)


def test_milkyway_band_tracks_sidereal_time():
    # the whole point of piggybacking on the lens solution is that the band
    # follows the sky; sampling six hours apart must move it, not just
    # change it by coincidence of noise.
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(_config())

    result_a = enhancer.apply(image, 45.0, -93.0, 1767225600.0)
    result_b = enhancer.apply(image, 45.0, -93.0, 1767225600.0 + 6 * 3600)

    assert not numpy.array_equal(result_a, result_b)


def test_milkyway_gamma_brightens_the_masked_region_monotonically():
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)

    config_mild = _config()
    config_mild['IMAGE_STRETCH']['MILKYWAY_GAMMA'] = 1.1
    config_strong = _config()
    config_strong['IMAGE_STRETCH']['MILKYWAY_GAMMA'] = 3.0

    mild = IndiAllskyMilkyWayStretch(config_mild).apply(image, 45.0, -93.0, 1767225600.0)
    strong = IndiAllskyMilkyWayStretch(config_strong).apply(image, 45.0, -93.0, 1767225600.0)

    assert strong.astype(numpy.int32).sum() > mild.astype(numpy.int32).sum() > image.astype(numpy.int32).sum()


def test_milkyway_stretch_respects_binning():
    # binned frames are smaller and use a proportionally smaller image
    # circle; this must not raise or silently no-op.
    image = numpy.full((540, 960, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(_config())
    result = enhancer.apply(image, 45.0, -93.0, 1767225600.0, binning=2)
    assert numpy.any(result != image)


def _run_and_time(enhancer, image):
    enhancer.apply(image, 45.0, -93.0, 1767225600.0)
    return enhancer.last_elapsed_ms


def test_milkyway_stretch_records_steady_state_timing():
    # Keep a representative 4K benchmark in the suite, but do not impose a
    # wall-clock deadline on shared CI runners. Timing is useful diagnostic
    # data; correctness must not depend on runner load or CPU generation.
    image = numpy.full((2160, 3840, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(_config())
    for _ in range(2):
        _run_and_time(enhancer, image)
    timings_ms = [_run_and_time(enhancer, image) for _ in range(3)]
    assert all(numpy.isfinite(timing) and timing > 0.0 for timing in timings_ms)


def test_milkyway_stretch_never_raises_on_bad_config():
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    config = _config()
    config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 'not-a-number'
    enhancer = IndiAllskyMilkyWayStretch(config)
    assert enhancer.apply(image, 45.0, -93.0, 1767225600.0) is image


@pytest.mark.parametrize('settings,is_night,is_moonmode,has_base_stretch,expected', [
    ({'MOONMODE': False}, True, True, True, False),
    ({'MOONMODE': True}, True, True, True, True),
    ({'DAYTIME': True}, False, False, True, True),
    ({}, True, False, False, False),
    ({}, True, False, True, True),
    ({}, False, False, True, False),
])
def test_base_stretch_gating_uses_processing_method(settings, is_night, is_moonmode, has_base_stretch, expected):
    from indi_allsky import constants

    source = Path(__file__).resolve().parents[1] / 'indi_allsky' / 'processing.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    processor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ImageProcessor')
    method = next(node for node in processor.body if isinstance(node, ast.FunctionDef) and node.name == 'stretch')
    namespace = {'constants': constants}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    calls = []
    worker = SimpleNamespace(
        focus_mode=False, config={'IMAGE_STRETCH': settings},
        night_av={constants.NIGHT_NIGHT: is_night, constants.NIGHT_MOONMODE: is_moonmode},
        _stretch_o=object() if has_base_stretch else None, image='original',
        getLatestImage=lambda: object(),
        _stretch=lambda image_ref: calls.append(image_ref) or 'stretched',
    )
    namespace['stretch'](worker)
    assert bool(calls) is expected
    assert worker.image == ('stretched' if expected else 'original')


@pytest.mark.parametrize('altitude,heading,radial,precession', [
    (54.0, 123.0, 0.0, False),
    (90.0, 0.0, 0.5, False),
    (54.0, 123.0, 0.2, True),
])
def test_band_matches_extended_lens_projection(altitude, heading, radial, precession):
    config = _config()
    config['LENS_ALTITUDE'] = altitude
    config['VIRTUALSKY'].update(POINTING_AZIMUTH=heading, RADIAL_DISTORTION=radial,
                               PRECESSION=precession)
    config['IMAGE_STRETCH'].update(MILKYWAY_BAND_WIDTH=1.0, MILKYWAY_FEATHER=0.0)
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)
    catalog = _galactic_plane_catalog()
    timestamp = 1767225600.0
    if precession:
        catalog = precessCatalog(catalog, timestamp)
    alt, az = predictAltAz(catalog, -27.0, 153.0, timestamp)
    params = (0.0, 0.0, 0.0, 1700.0, 0.0, 0.0, radial)
    x, y = projectToPixels(alt, az, params, 1920, 1080,
                          lens_altitude=altitude, pointing_azimuth=heading)
    keep = ((alt > numpy.radians(10.0)) & (numpy.hypot(x - 960, y - 540) < 800)
            & (x > 20) & (x < 1900) & (y > 20) & (y < 1060))
    assert keep.sum() > 10
    result = IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, timestamp)
    assert numpy.all(result[numpy.rint(y[keep]).astype(int), numpy.rint(x[keep]).astype(int), 0] > 40)


def test_preview_applies_enhancement_before_colormap_with_exposure_date():
    source = Path(__file__).resolve().parents[1] / 'indi_allsky' / 'flask' / 'views.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    view = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == 'JsonImageProcessingView')
    calls = [node for node in ast.walk(view) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name)
             and node.func.value.id == 'image_processor']
    enhancement = next(node for node in calls if node.func.attr == 'milkyway_stretch')
    colormap = next(node for node in calls if node.func.attr == 'colormap')
    assert enhancement.lineno < colormap.lineno
    for node in calls:
        if node.func.attr == 'add':
            assert isinstance(node.args[4], ast.Name)
            assert node.args[4].id in ('image_date', 'pre_image_date')


@pytest.mark.parametrize('time_offset,has_date', [(0, True), (7200, True), (-18000, True), (7200, False)])
def test_preview_milkyway_uses_effective_time_without_changing_capture_time(time_offset, has_date):
    from indi_allsky import constants

    root = Path(__file__).resolve().parents[1] / 'indi_allsky'
    tree = ast.parse((root / 'flask' / 'views.py').read_text(encoding='utf-8'))
    view = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == 'JsonImageProcessingView')
    call = next(node for node in ast.walk(view) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'milkyway_stretch')
    offset = next(keyword.value for keyword in call.keywords if keyword.arg == 'time_offset')
    timestamp = 1767225600.0
    image_date = datetime.fromtimestamp(timestamp, timezone.utc)
    preview_offset = eval(compile(ast.Expression(body=offset), str(root / 'flask' / 'views.py'), 'eval'),
                          {'self': SimpleNamespace(camera_time_offset=time_offset),
                           'fits_entry': SimpleNamespace(createDate=image_date if has_date else None)})
    tree = ast.parse((root / 'processing.py').read_text(encoding='utf-8'))
    processor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ImageProcessor')
    method = next(node for node in processor.body if isinstance(node, ast.FunctionDef) and node.name == 'milkyway_stretch')
    namespace = {'constants': constants}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(root / 'processing.py'), 'exec'), namespace)
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    config = _config()
    worker = SimpleNamespace(
        focus_mode=False, config=config, image=image,
        position_av={constants.POSITION_LATITUDE: -27.0, constants.POSITION_LONGITUDE: 153.0},
        night_av={constants.NIGHT_NIGHT: True, constants.NIGHT_MOONMODE: False},
        getLatestImage=lambda: SimpleNamespace(exp_date_utc=image_date, binning=1),
        _milkyway_stretch=IndiAllskyMilkyWayStretch(config),
    )
    namespace['milkyway_stretch'](worker)
    assert numpy.array_equal(worker.image, IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, timestamp))
    worker.image = image
    namespace['milkyway_stretch'](worker, time_offset=preview_offset)
    expected_time = timestamp - time_offset if has_date else timestamp
    expected = IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, expected_time)
    assert numpy.any(expected != image)
    assert numpy.array_equal(worker.image, expected)
    if time_offset and has_date:
        assert not numpy.array_equal(worker.image, IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, timestamp))


@pytest.mark.parametrize('shape,scale,border', [
    ((1080, 1920), 50, {'TOP': 10, 'RIGHT': 70, 'BOTTOM': 30, 'LEFT': 20}),
    ((1081, 1923), 33, {'TOP': 5, 'RIGHT': 17, 'BOTTOM': 30, 'LEFT': 11}),
])
def test_band_undoes_saved_image_scale_and_asymmetric_border(shape, scale, border):
    config = _config()
    config.update(IMAGE_SCALE=scale, IMAGE_BORDER=border)
    config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'] = 1700 * scale / 100
    config['IMAGE_STRETCH'].update(MILKYWAY_BAND_WIDTH=1.0, MILKYWAY_FEATHER=0.0)
    height, width = shape
    image = numpy.full((height, width, 3), 40, dtype=numpy.uint8)
    scaled_width = int(width * scale / 100)
    scaled_width -= scaled_width % 2
    scaled_height = int(height * scale / 100)
    scaled_height -= scaled_height % 2
    alt, az = predictAltAz(_galactic_plane_catalog(), -27.0, 153.0, 1767225600.0)
    params = (0.0, 0.0, 0.0, config['VIRTUALSKY']['IMAGE_CIRCLE_DIAMETER'], 0.0, 0.0)
    x, y = projectToPixels(alt, az, params, scaled_width + border['LEFT'] + border['RIGHT'],
                          scaled_height + border['TOP'] + border['BOTTOM'])
    x = (x - border['LEFT']) * width / scaled_width
    y = (y - border['TOP']) * height / scaled_height
    keep = ((alt > numpy.radians(10)) & (x > 20) & (x < width - 20)
            & (y > 20) & (y < height - 20))
    assert keep.sum() > 10
    result = IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, 1767225600.0)
    assert numpy.all(result[numpy.rint(y[keep]).astype(int), numpy.rint(x[keep]).astype(int), 0] > 40)


def test_band_applies_calibration_correction_and_rejects_stale_models():
    config = _config()
    config['IMAGE_STRETCH'].update(MILKYWAY_BAND_WIDTH=1.0, MILKYWAY_FEATHER=0.0)
    coefficients = numpy.zeros((10, 2))
    coefficients[0] = [0.03, 0.0]
    model = dict(version=2, coefficients=coefficients.tolist(), bounds=[-1, -1, 1, 1],
                 geometry=[0, 0, 0, 1700, 0, 0, 90, 0, 0, 0], image_size=[1920, 1080],
                 context=[-27, 153, 0], camera_uuid='', summary='', pipeline=pipelineSignature(config))
    assert validateCalibration(model)
    config['VIRTUALSKY'].update(CALIBRATION_ENABLED=True, CALIBRATION=model)
    image = numpy.full((1080, 1920, 3), 40, dtype=numpy.uint8)
    enhancer = IndiAllskyMilkyWayStretch(config)
    alt, az = predictAltAz(_galactic_plane_catalog(), -27.0, 153.0, 1767225600.0)
    x, y = projectToPixels(alt, az, model['geometry'][:6], 1920, 1080)
    points = numpy.column_stack((x, y))
    points += displacement((points - [960, 540]) / 850, model) * 850
    x, y = points.T
    keep = ((alt > numpy.radians(10)) & (numpy.hypot(x - 960, y - 540) < 800)
            & (x > 20) & (x < 1900) & (y > 20) & (y < 1060))
    assert keep.sum() > 10
    result = enhancer.apply(image, -27.0, 153.0, 1767225600.0)
    assert numpy.all(result[numpy.rint(y[keep]).astype(int), numpy.rint(x[keep]).astype(int), 0] > 40)
    config['VIRTUALSKY']['CALIBRATION_ENABLED'] = False
    uncorrected = enhancer.apply(image, -27.0, 153.0, 1767225600.0)
    assert not numpy.array_equal(result, uncorrected)
    config['VIRTUALSKY']['CALIBRATION_ENABLED'] = True
    model['pipeline'] = '0' * 64
    assert enhancer.apply(image, -27.0, 153.0, 1767225600.0) is image
    assert enhancer.last_elapsed_ms == 0.0


@pytest.mark.parametrize('key', ['MILKYWAY_GAMMA', 'MILKYWAY_BAND_WIDTH', 'MILKYWAY_FEATHER'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_settings_are_rejected_by_form_and_runtime(key, value):
    source = Path(__file__).resolve().parents[1] / 'indi_allsky' / 'flask' / 'forms.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    name = 'IMAGE_STRETCH__' + key + '_validator'
    validator = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {'math': math, 'ValidationError': ValueError}
    exec(compile(ast.Module(body=[validator], type_ignores=[]), str(source), 'exec'), namespace)
    with pytest.raises(ValueError):
        namespace[name](None, SimpleNamespace(data=value))
    config = _config()
    config['IMAGE_STRETCH'][key] = value
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    assert IndiAllskyMilkyWayStretch(config).apply(image, -27.0, 153.0, 1767225600.0) is image


def test_circle_cache_is_bounded_when_geometry_changes():
    config = _config()
    enhancer = IndiAllskyMilkyWayStretch(config)
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    for offset in (0, 10, 20):
        config['VIRTUALSKY']['OFFSET_X'] = offset
        enhancer.apply(image, -27.0, 153.0, 1767225600.0)
        assert len(enhancer.mask_builder._image_circle_mask_cache) == 1



@pytest.mark.parametrize('shape,dtype', [
    ((721, 1283), numpy.uint16),
    ((721, 1283, 3), numpy.uint16),
    ((721, 1283, 3), numpy.uint8),
])
def test_milkyway_stretch_preserves_integer_dtype_and_odd_dimensions(shape, dtype):
    # Exercise full-resolution blending with 16-bit mono/colour and odd
    # dimensions; these are common sources of OpenCV dtype/shape regressions.
    y, x = numpy.indices(shape[:2])
    plane = (1000 + (x * 7 + y * 11) % 20000).astype(dtype)
    if len(shape) == 3:
        image = numpy.stack((plane, plane // 2, plane // 3), axis=2)
    else:
        image = plane

    result = IndiAllskyMilkyWayStretch(_config()).apply(
        image, -27.0, 153.0, 1767225600.0)

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert numpy.any(result != image)


def test_milkyway_stretch_processes_bundled_real_sky_image():
    # This repository image gives the enhancement a non-uniform, noisy
    # astronomical input rather than another constant synthetic frame.
    image_path = (Path(__file__).resolve().parents[1] / 'examples'
                  / 'DENOISE PR TEST ENVIRONMENT' / 'milkyway_noisy_test.jpg')
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert image is not None, 'bundled Milky Way test image could not be loaded'

    result = IndiAllskyMilkyWayStretch(_config()).apply(
        image, -27.0, 153.0, 1767225600.0)

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert numpy.any(result != image)
    # The image-circle boundary remains protected on real image content too.
    yy, xx = numpy.ogrid[:image.shape[0], :image.shape[1]]
    outside = ((xx - image.shape[1] / 2.0) ** 2
               + (yy - image.shape[0] / 2.0) ** 2 > (1700.0 / 2.0) ** 2)
    assert numpy.array_equal(result[outside], image[outside])


def test_real_sky_quality_controls_have_measurable_local_effects():
    # Use the bundled astronomical frame to guard perceptual behaviour, not
    # just that the processing function returns a different array. These
    # are relative assertions so harmless codec/OpenCV rounding changes do
    # not make the test depend on a brittle pixel-perfect reference image.
    image_path = (Path(__file__).resolve().parents[1] / 'examples'
                  / 'DENOISE PR TEST ENVIRONMENT' / 'milkyway_noisy_test.jpg')
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert image is not None, 'bundled Milky Way test image could not be loaded'

    def render(**settings):
        config = _config()
        config['IMAGE_STRETCH'].update(settings)
        return IndiAllskyMilkyWayStretch(config).apply(
            image, -27.0, 153.0, 1767225600.0)

    baseline = render()
    stronger_gamma = render(MILKYWAY_GAMMA=3.0)
    wider_band = render(MILKYWAY_BAND_WIDTH=20.0)
    softer_falloff = render(MILKYWAY_FEATHER=120.0)

    # Increasing gamma must produce a measurable additional lift on the
    # same projected band, rather than silently having no visual effect.
    assert stronger_gamma.astype(numpy.float32).mean() > baseline.astype(numpy.float32).mean()

    # A wider band and a longer feather should affect more sky pixels. Count
    # pixels with any visible change, avoiding dependence on exact values.
    def changed_pixel_count(output):
        return numpy.count_nonzero(numpy.any(output != image, axis=2))

    assert changed_pixel_count(wider_band) > changed_pixel_count(baseline)
    assert changed_pixel_count(softer_falloff) > changed_pixel_count(baseline)

    # The enhancement remains local: most of the real frame must be
    # unchanged, preventing a regression to a global stretch.
    changed_mask = numpy.any(baseline != image, axis=2)
    assert changed_mask.sum() < image.shape[0] * image.shape[1] * 0.5


@pytest.mark.parametrize('dtype,channels', [
    (numpy.uint8, 1),
    (numpy.uint8, 3),
    (numpy.uint16, 1),
    (numpy.uint16, 3),
])
def test_masked_gamma_blending_matches_full_frame_reference(dtype, channels):
    # The ROI implementation must preserve the previous full-frame result
    # exactly while leaving pixels outside the mask unchanged.
    height, width = 173, 281
    y, x = numpy.ogrid[:height, :width]
    plane = ((x * 37 + y * 19) % (numpy.iinfo(dtype).max + 1)).astype(dtype)
    image = plane if channels == 1 else numpy.stack((plane, plane // 2, plane // 3), axis=2)
    mask = numpy.zeros((height, width), dtype=numpy.uint8)
    mask[31:139, 47:226] = 255
    mask[45:120, 60:210:3] = 96
    gamma = 2.2

    alpha = mask.astype(numpy.float32) / 255.0
    if dtype == numpy.uint8:
        lut = numpy.clip(
            numpy.power(numpy.arange(256, dtype=numpy.float32) / 255.0, 1.0 / gamma) * 255.0,
            0.0, 255.0).astype(numpy.uint8)
        enhanced = cv2.LUT(image, lut)
        expected = cv2.blendLinear(image, enhanced, 1.0 - alpha, alpha)
    else:
        dtype_max = numpy.iinfo(dtype).max
        normalized = image.astype(numpy.float32) / dtype_max
        enhanced = numpy.power(normalized, 1.0 / gamma) * dtype_max
        if channels == 3:
            alpha = alpha[:, :, numpy.newaxis]
        expected = numpy.clip(
            image.astype(numpy.float32) * (1.0 - alpha) + enhanced * alpha,
            0.0, dtype_max).astype(dtype)

    x0, y0, roi_width, roi_height = cv2.boundingRect(mask)
    source = image[y0:y0 + roi_height, x0:x0 + roi_width]
    roi_alpha = mask[y0:y0 + roi_height, x0:x0 + roi_width].astype(numpy.float32) / 255.0
    actual = image.copy()
    if dtype == numpy.uint8:
        roi_enhanced = cv2.LUT(source, lut)
        actual[y0:y0 + roi_height, x0:x0 + roi_width] = cv2.blendLinear(
            source, roi_enhanced, 1.0 - roi_alpha, roi_alpha)
    else:
        if channels == 3:
            roi_alpha = roi_alpha[:, :, numpy.newaxis]
        roi_normalized = source.astype(numpy.float32) / dtype_max
        roi_enhanced = numpy.power(roi_normalized, 1.0 / gamma) * dtype_max
        actual[y0:y0 + roi_height, x0:x0 + roi_width] = numpy.clip(
            source.astype(numpy.float32) * (1.0 - roi_alpha) + roi_enhanced * roi_alpha,
            0.0, dtype_max).astype(dtype)

    assert numpy.array_equal(actual, expected)
    assert numpy.array_equal(actual[mask == 0], image[mask == 0])

@pytest.mark.parametrize('latitude,longitude,timestamp,binning', [
    (float('nan'), 153.0, 1767225600.0, 1),
    (-27.0, float('inf'), 1767225600.0, 1),
    (-27.0, 153.0, float('nan'), 1),
    (-27.0, 153.0, 1767225600.0, 0),
])
def test_invalid_observation_inputs_leave_image_unchanged(latitude, longitude, timestamp, binning):
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    before = image.copy()

    result = IndiAllskyMilkyWayStretch(_config()).apply(
        image, latitude, longitude, timestamp, binning=binning)

    assert result is image
    numpy.testing.assert_array_equal(image, before)


def test_zero_strength_milkyway_enhancement_preserves_image_identity():
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    config = _config()
    config['IMAGE_STRETCH']['MILKYWAY_GAMMA'] = 1.0

    result = IndiAllskyMilkyWayStretch(config).apply(
        image, -27.0, 153.0, 1767225600.0)

    assert result is image


def test_empty_milkyway_mask_preserves_image_identity(monkeypatch):
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)
    monkeypatch.setattr(cv2, 'polylines', lambda *args, **kwargs: None)

    result = IndiAllskyMilkyWayStretch(_config()).apply(
        image, -27.0, 153.0, 1767225600.0)

    assert result is image
    assert numpy.all(image == 40)


def test_no_projected_galactic_plane_inside_image_preserves_image_identity(monkeypatch):
    image = numpy.full((720, 1280, 3), 40, dtype=numpy.uint8)

    def below_horizon(catalog, latitude, longitude, obstime_unix):
        return (
            numpy.full(len(catalog), numpy.radians(-10.0)),
            numpy.zeros(len(catalog)),
        )

    monkeypatch.setattr(
        'indi_allsky.lens_solver.projection.predictAltAz', below_horizon)

    result = IndiAllskyMilkyWayStretch(_config()).apply(
        image, -27.0, 153.0, 1767225600.0)

    assert result is image
    assert numpy.all(image == 40)
