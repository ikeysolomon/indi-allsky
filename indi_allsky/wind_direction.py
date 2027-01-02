"""Small, dependency-free helpers for wind-direction display."""

import math


CARDINAL_DIRECTIONS = (
    'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
    'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW', 'N',
)


def format_wind_direction(degrees):
    """Return a 16-point compass label, or Error for an invalid heading."""
    try:
        if not math.isfinite(degrees) or not 0.0 <= degrees <= 360.0:
            return 'Error'

        direction_index = round(degrees / (360.0 / (len(CARDINAL_DIRECTIONS) - 1)))
        return CARDINAL_DIRECTIONS[direction_index]
    except (IndexError, TypeError, ValueError):
        return 'Error'
