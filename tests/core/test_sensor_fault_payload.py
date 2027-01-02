"""A faulted sensor is stored as None and must not blank the other readings."""
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

from indi_allsky import sensors_mapping


def test_latest_payload_keeps_other_readings_when_one_is_none():
    latest = SimpleNamespace(
        createDate=datetime.now(),
        data={'sensor_user_6': None, 'sensor_user_10': 21.5},
    )
    model = mock.MagicMock()
    model.query.order_by.return_value.first.return_value = latest
    models = SimpleNamespace(IndiAllSkyDbImageTable=model)

    with mock.patch.dict('sys.modules', {'indi_allsky.flask.models': models}):
        payload = sensors_mapping.get_latest_sensors_payload({})

    assert payload['sensor_user'][6] is None
    assert payload['sensor_user'][10] == 21.5
