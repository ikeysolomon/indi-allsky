"""Focused Moon composite capture lifecycle tests."""

import ast
import io
import logging
import math
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
import tempfile
import time
from threading import RLock
from types import SimpleNamespace
from unittest import mock

from astropy.io import fits
import pytest

from indi_allsky import moon
from test_moon_composite import ROOT, isolated_class, lunar_patch


def capture_worker():
    cls = isolated_class('capture.py', 'CaptureWorker', {'shoot'}, {
        'logger': logging.getLogger('indi_allsky'),
        '__name__': 'indi_allsky.capture', '__package__': 'indi_allsky',
    })
    worker = cls()
    worker.config = {'CAMERA_INTERFACE': 'indi', 'MOON_COMPOSITE': {'ENABLE': True, 'EXPOSURE': 0.001}}
    worker.indiclient = mock.Mock()
    worker._continueMoonComposite = lambda: worker.indiclient.continueMoonComposite()
    worker.night = True
    worker.moonmode = True
    worker.focus_mode = False
    worker.moon_composite_suspended = False
    worker.moon_composite_retry_blocked = False
    worker.moon_composite_failures = 0
    return worker


def test_capture_requests_long_frame_before_short_at_same_gain_and_binning():
    worker = capture_worker()
    worker.shoot(15.0, 75, 1, sync=False)
    worker.indiclient.beginMoonComposite.assert_called_once_with(15.0, 75, 1)
    worker.indiclient.setCcdExposure.assert_called_once_with(
        15.0, 75, 1, sync=False, timeout=None, sqm_exposure=False,
    )

    tree = ast.parse((ROOT / 'indi_allsky' / 'capture.py').read_text(encoding='utf-8'))
    waiting = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
        and node.test.id == 'waiting_for_frame'
    )
    # Execute the actual loop continuation, including its continue statement.
    continuation = ast.Module(body=[
        ast.For(
            target=ast.Name(id='_', ctx=ast.Store()),
            iter=ast.Tuple(elts=[ast.Constant(True)], ctx=ast.Load()),
            body=[waiting.body[0]], orelse=[],
        ),
    ], type_ignores=[])
    worker._shutdown = False
    scope = {'self': worker, 'now_time': 123.0, 'frame_start_time': 100.0}
    exec(compile(ast.fix_missing_locations(continuation), 'capture.py', 'exec'), scope)
    worker.indiclient.continueMoonComposite.assert_called_once_with()
    assert scope['frame_start_time'] == 100.0
    assert scope['camera_ready'] is False


@pytest.mark.parametrize('gate', ['day', 'moon_below', 'focus', 'sqm', 'sync', 'disabled', 'suspended', 'stacking'])
def test_capture_gates_preserve_normal_exposure(gate):
    worker = capture_worker()
    if gate == 'day':
        worker.night = False
    elif gate == 'moon_below':
        worker.moonmode = False
    elif gate == 'focus':
        worker.focus_mode = True
    elif gate == 'disabled':
        worker.config['MOON_COMPOSITE']['ENABLE'] = False
    elif gate == 'suspended':
        worker.moon_composite_suspended = True
    elif gate == 'stacking':
        worker.config.update(IMAGE_STACK_MOONMODE=True, IMAGE_STACK_COUNT=3)
    worker.shoot(15.0, 75, 1, sync=gate == 'sync', sqm_exposure=gate == 'sqm')
    worker.indiclient.beginMoonComposite.assert_not_called()
    assert worker.indiclient.setCcdExposure.call_args.args[0] == 15.0


def indi_client():
    cls = isolated_class(Path('camera') / 'indi.py', 'IndiClient', {
        'processBlob', '_processBlob', 'clearMoonComposite', 'getCcdExposureStatus',
    }, {
        'time': time, 'io': io, 'tempfile': tempfile, 'Path': Path, 'math': math,
        'datetime': datetime, 'logger': logging.getLogger('indi_allsky'),
        '__package__': 'indi_allsky.camera',
    })
    client = cls()
    client._moon_capture = moon.MoonCapture(1, (15.0, 75, 1), phase='long', status='waiting')
    client._moon_composite_lock = RLock()
    client.config = {'MOON_COMPOSITE': {'ENABLE': True}}
    client.exposureStartTime = time.time()
    client.exposure = 15.0
    client._expUtils = SimpleNamespace(EXPOSURE_CURRENT=15.0)
    client.gain = 75
    client.binning = 1
    client.sqm_exposure = False
    client.camera_id = 7
    client.indi_allsky_camera_name = 'test'
    client._filename_t = 'test'
    client.image_q = SimpleQueue()
    client._ctl_ccd_exposure = None
    client.ctl_ready = lambda _: (True, 'OK')
    return client


def test_pairing_waits_for_blobs_and_queues_one_job():
    client = indi_client()
    stream = io.BytesIO()
    fits.PrimaryHDU(lunar_patch(), header=fits.Header({'EXPTIME': 15.0})).writeto(stream)
    blob = SimpleNamespace(getblobdata=stream.getvalue)
    assert client.getCcdExposureStatus()[0] is False
    client.processBlob(blob)
    long = client._moon_capture.long_frame
    try:
        assert client.image_q.empty()
        assert client.getCcdExposureStatus()[0] is True
        client._moon_capture.phase = 'short'
        client.exposure = 0.001
        client._moon_capture.status = 'waiting'
        assert client.getCcdExposureStatus()[0] is False
        stream = io.BytesIO()
        fits.PrimaryHDU(lunar_patch(), header=fits.Header({'EXPTIME': 0.001})).writeto(stream)
        blob = SimpleNamespace(getblobdata=stream.getvalue)
        client.processBlob(blob)
        job = client.image_q.get_nowait()
        try:
            assert job['filename'] == long['filename']
            assert job['exposure'] == 15.0
            assert job['moon_composite']['exposure'] == 0.001
            assert client.getCcdExposureStatus()[0] is True
            assert client._moon_capture.short_frame is None
            assert client._moon_capture.status == 'complete'
        finally:
            Path(job['filename']).unlink()
            Path(job['moon_composite']['filename']).unlink()
    finally:
        Path(long['filename']).unlink(missing_ok=True)


def test_first_bracket_cannot_overtake_a_previous_normal_blob():
    client = indi_client()
    client._moon_capture = moon.MoonCapture(0, status='waiting')
    assert client.getCcdExposureStatus()[0] is False
    client._moon_capture.status = 'complete'
    assert client.getCcdExposureStatus()[0] is True


def test_abandoned_pair_deletes_short_frame(tmp_path):
    client = indi_client()
    filename = tmp_path / 'moon.fit'
    filename.write_bytes(b'test')
    client._moon_capture.short_frame = {'filename': str(filename)}
    client.clearMoonComposite()
    assert not filename.exists()
    assert client._moon_capture.status == 'cancelled'
    assert client._moon_capture.short_frame is None


@pytest.mark.parametrize('fail', [False, True])
def test_worker_always_cleans_short_file(tmp_path, fail):
    cls = isolated_class('image.py', 'ImageWorker', {'processImage'}, {'Path': Path})
    worker = cls()
    filename = tmp_path / 'moon.fit'
    filename.write_bytes(b'test')
    worker._processImage = mock.Mock(side_effect=ValueError('bad long frame') if fail else None)
    job = {'moon_composite': {'filename': str(filename)}}
    if fail:
        with pytest.raises(ValueError):
            worker.processImage(job)
    else:
        worker.processImage(job)
    assert not filename.exists()
