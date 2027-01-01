"""Fast, lens-solution aligned Milky Way enhancement."""

import logging
import time

from .milkyway_constants import (
    MILKYWAY_DEFAULT_GAMMA, MILKYWAY_DEFAULT_BAND_WIDTH_DEGREES,
    MILKYWAY_DEFAULT_FEATHER_PIXELS, MILKYWAY_MIN_GAMMA, MILKYWAY_MAX_GAMMA,
    MILKYWAY_MIN_BAND_WIDTH_DEGREES, MILKYWAY_MAX_BAND_WIDTH_DEGREES,
    MILKYWAY_MIN_FEATHER_PIXELS, MILKYWAY_MAX_FEATHER_PIXELS,
)

import cv2
import numpy

from .milkyway_mask import MilkyWayMaskBuilder, _galactic_plane_catalog


logger = logging.getLogger('indi_allsky')


class IndiAllskyMilkyWayStretch(object):
    """Apply a feathered Galactic-plane enhancement to image data."""

    def __init__(self, config):
        self.config = config
        self.last_elapsed_ms = 0.0
        self.mask_builder = MilkyWayMaskBuilder(config)

    def apply(self, image, latitude, longitude, obstime_unix, binning=1, moonmode=False, is_night=True):
        """Apply the enhancement, never raising -- any failure returns
        ``image`` unchanged so a bad frame/config cannot break capture.
        """
        self.last_elapsed_ms = 0.0
        settings = self.config.get('IMAGE_STRETCH', {})
        if not settings.get('MILKYWAY_ENABLE', False):
            return image

        # Use the currently configured VirtualSky geometry. The enhancement
        # does not track or modify the shared lens-solver state; calibration
        # remains the user's responsibility.
        # the Milky Way is never visible in daylight; this must be checked
        # independently of the base stretch's own daytime toggle
        if not is_night:
            return image

        # moonlight washes out the Milky Way; skip unless the user opted
        # in via its own toggle, independent of the base stretch's Moon
        # Mode setting.
        if moonmode and not settings.get('MILKYWAY_MOONMODE', False):
            logger.debug('Milky Way enhancement skipped: moon mode active')
            return image

        try:
            return self._apply(image, settings, latitude, longitude, obstime_unix, binning)
        except Exception as e:
            logger.warning('Milky Way enhancement skipped: %s', str(e))
            return image

    def _apply(self, image, settings, latitude, longitude, obstime_unix, binning):
        t_start = time.monotonic()
        gamma = float(settings.get('MILKYWAY_GAMMA', MILKYWAY_DEFAULT_GAMMA))
        band_width_deg = float(settings.get('MILKYWAY_BAND_WIDTH', MILKYWAY_DEFAULT_BAND_WIDTH_DEGREES))
        feather = float(settings.get('MILKYWAY_FEATHER', MILKYWAY_DEFAULT_FEATHER_PIXELS))
        if not (numpy.isfinite([gamma, band_width_deg, feather]).all()
                and MILKYWAY_MIN_GAMMA <= gamma <= MILKYWAY_MAX_GAMMA
                and MILKYWAY_MIN_BAND_WIDTH_DEGREES <= band_width_deg <= MILKYWAY_MAX_BAND_WIDTH_DEGREES
                and MILKYWAY_MIN_FEATHER_PIXELS <= feather <= MILKYWAY_MAX_FEATHER_PIXELS):
            raise ValueError('invalid Milky Way enhancement settings')
        if gamma == 1.0:
            return image
        mask = self.mask_builder.build(
            image, latitude, longitude, obstime_unix, binning, band_width_deg, feather)
        if mask is None:
            return image

        # The enhancement mask is usually a narrow band. Restrict gamma,
        # blending and their temporary arrays to its non-zero bounding box;
        # retain a full-size output because callers expect the original shape.
        x, y, width, height = cv2.boundingRect(mask)
        if width <= 0 or height <= 0:
            return image

        source = image[y:y + height, x:x + width]
        alpha = mask[y:y + height, x:x + width].astype(numpy.float32) / 255.0
        result = image.copy()

        if image.dtype == numpy.uint8:
            lut = numpy.clip(
                numpy.power(numpy.arange(256, dtype=numpy.float32) / 255.0, 1.0 / gamma) * 255.0,
                0.0, 255.0).astype(numpy.uint8)

            # Keep full-resolution detail; only the affected region is
            # enhanced, so no image-quality loss is introduced by resizing.
            enhanced = cv2.LUT(source, lut)
            result[y:y + height, x:x + width] = cv2.blendLinear(
                source, enhanced, 1.0 - alpha, alpha)
            self.last_elapsed_ms = (time.monotonic() - t_start) * 1000.0
            return result

        dtype_max = numpy.iinfo(image.dtype).max if numpy.issubdtype(image.dtype, numpy.integer) else 1.0
        normalized = source.astype(numpy.float32) / dtype_max
        enhanced = numpy.power(normalized, 1.0 / gamma) * dtype_max
        if image.ndim == 3:
            alpha = alpha[:, :, numpy.newaxis]
        blended = source.astype(numpy.float32) * (1.0 - alpha) + enhanced * alpha
        result[y:y + height, x:x + width] = numpy.clip(
            blended, 0.0, dtype_max).astype(image.dtype)
        self.last_elapsed_ms = (time.monotonic() - t_start) * 1000.0
        return result
