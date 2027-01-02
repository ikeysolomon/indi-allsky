"""Shared defaults for the MISOL ADS1115 wind-direction sensor.

The supply-sense channel is optional at runtime. Config suggests A1 for the
common jumper wiring, but a blank saved channel remains disabled.
"""

MISOL_ADS1115_DEFAULT_I2C_ADDRESS = '0x48'
MISOL_ADS1115_DEFAULT_VANE_CHANNEL = 0
MISOL_ADS1115_DEFAULT_SUPPLY_CHANNEL = None
MISOL_ADS1115_UI_SUPPLY_CHANNEL_SUGGESTION = 1
