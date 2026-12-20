import os
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment


ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "indi_allsky" / "flask" / "templates"


def test_processing_visibility_groups_cover_complete_fields():
    processing = (TEMPLATES / "config" / "processing.html").read_text(encoding="utf-8")
    Environment().parse(processing)

    star_groups = (
        ("DETECT_STARS_THOLD_settings", "DETECT_STARS_THOLD", "== 'sep'"),
        ("DETECT_STARS_SEP_THOLD_settings", "DETECT_STARS_SEP_THOLD", "!= 'sep'"),
        (
            "DETECT_STARS_SEP_MAX_RADIUS_settings",
            "DETECT_STARS_SEP_MAX_RADIUS",
            "!= 'sep'",
        ),
    )
    for group_id, field, condition in star_groups:
        start = processing.index(f'id="{group_id}"')
        end = processing.index("</div>", start)
        group = processing[start:end]
        assert f"form_config.{field}" in group
        assert "tw:hidden" in group
        assert "form_config.DETECT_STARS_METHOD.data" in group
        assert condition in group

    circular_start = processing.index('id="circular-display-settings"')
    circular_end = processing.index('<!-- Capture & Save Hooks -->', circular_start)
    circular = processing[circular_start:circular_end]
    assert "form_config.CIRCULAR_DISPLAY__RESOLUTION" in circular
    assert "form_config.CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER" in circular
    assert "CIRCULAR_DISPLAY__ENABLE.data" in circular

    before_circular = processing[:circular_start]
    assert "CIRCULAR_DISPLAY__ENABLE" in before_circular.split("<!-- Circular Display Options -->")[-1]

    alignment_start = processing.index('id="image-stack-align-settings"')
    alignment_end = processing.index('<!-- Stack Toggles (Moonmode & Day) -->', alignment_start)
    alignment = processing[alignment_start:alignment_end]
    for field in (
        "IMAGE_ALIGN_DETECTSIGMA",
        "IMAGE_ALIGN_POINTS",
        "IMAGE_ALIGN_SOURCEMINAREA",
    ):
        assert f"form_config.{field}" in alignment
    assert "IMAGE_STACK_ALIGN.data" in alignment

    before_alignment = processing[:alignment_start]
    assert "IMAGE_STACK_ALIGN" in before_alignment.split(
        "<!-- Image Stacking & Alignment Card -->",
    )[-1]


def test_processing_visibility_uses_hidden_groups_and_preserves_submission_values():
    config = (TEMPLATES / "config.html").read_text(encoding="utf-8")

    assert "toggleClass('tw:hidden', useSep)" in config
    assert "toggleClass('tw:hidden', !useSep)" in config
    assert "function updateCircularDisplayVisibility()" in config
    assert "$('#CIRCULAR_DISPLAY__ENABLE').on('change', updateCircularDisplayVisibility);" in config
    assert "updateCircularDisplayVisibility();" in config
    assert "function updateImageStackAlignVisibility()" in config
    assert "$('#IMAGE_STACK_ALIGN').on('change', updateImageStackAlignVisibility);" in config
    assert "updateImageStackAlignVisibility();" in config
    assert "group_on_ready('CIRCULAR_DISPLAY__ENABLE'" not in config
    assert "group_on_change('CIRCULAR_DISPLAY__ENABLE'" not in config

    for field in (
        "DETECT_STARS_THOLD",
        "DETECT_STARS_SEP_THOLD",
        "DETECT_STARS_SEP_MAX_RADIUS",
        "CIRCULAR_DISPLAY__RESOLUTION",
        "CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER",
        "IMAGE_ALIGN_DETECTSIGMA",
        "IMAGE_ALIGN_POINTS",
        "IMAGE_ALIGN_SOURCEMINAREA",
    ):
        assert f"'{field}'" in config


def test_processing_visibility_javascript():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("Node.js must be available when processing visibility tests run in CI")
        pytest.skip("Node.js is required to run the processing visibility tests")

    result = subprocess.run(
        [node, "--test", str(Path(__file__).with_name("processing_visibility.test.cjs"))],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
