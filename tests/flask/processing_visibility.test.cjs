const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(
    path.join(__dirname, '../../indi_allsky/flask/templates/config.html'),
    'utf8',
).replace(/\r\n/g, '\n');

function extractFunction(name) {
    const match = source.match(new RegExp(
        'function ' + name + '\\([^)]*\\) \\{([\\s\\S]*?)\\n\\}',
    ));
    assert.ok(match, `${name} must exist`);
    return match;
}

function createPage(
    method = 'template',
    circularEnabled = false,
    alignmentEnabled = false,
    focused = false,
    fitsEnabled = false,
    exportType = '',
    cameraSqmEnabled = false,
    startrailsEnabled = false,
    longtermKeogramEnabled = false,
    startrailsCircleMaskEnabled = false,
) {
    const elements = new Map();
    const $ = (selector) => {
        if (!elements.has(selector)) {
            elements.set(selector, {
                checked: false,
                disabled: false,
                readonly: false,
                value: '',
                visible: true,
                prop(name) {
                    return this[name];
                },
                val() {
                    return this.value;
                },
                toggleClass(className, hidden) {
                    assert.equal(className, 'tw:hidden');
                    this.visible = !hidden;
                    return this;
                },
            });
        }
        return elements.get(selector);
    };
    $('#DETECT_STARS_METHOD').value = method;
    $('#CIRCULAR_DISPLAY__ENABLE').checked = circularEnabled;
    $('#IMAGE_STACK_ALIGN').checked = alignmentEnabled;
    $('#FOCUS_MODE').checked = focused;
    $('#IMAGE_SAVE_FITS').checked = fitsEnabled;
    $('#IMAGE_EXPORT_RAW').value = exportType;
    $('#CAMERA_SQM__ENABLE').checked = cameraSqmEnabled;
    $('#STARTRAILS_TIMELAPSE').checked = startrailsEnabled;
    $('#LONGTERM_KEOGRAM__ENABLE').checked = longtermKeogramEnabled;
    $('#STARTRAILS__IMAGE_CIRCLE_MASK_ENABLE').checked = startrailsCircleMaskEnabled;
    $('#DETECT_STARS_THOLD').value = '0.55';
    $('#DETECT_STARS_SEP_THOLD').value = '4.5';
    $('#DETECT_STARS_SEP_MAX_RADIUS').value = '9';
    $('#CIRCULAR_DISPLAY__RESOLUTION').value = '1080';
    $('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER').value = '2100';
    $('#IMAGE_ALIGN_DETECTSIGMA').value = '5.0';
    $('#IMAGE_ALIGN_POINTS').value = '120';
    $('#IMAGE_ALIGN_SOURCEMINAREA').value = '4';
    $('#FOCUS_DELAY').value = '2.5';
    $('#IMAGE_SAVE_FITS_PERIOD').value = '300';
    $('#IMAGE_SAVE_FITS_PRE_DARK').checked = true;
    $('#FITSHEADERS__0__KEY').value = 'TEST';
    $('#FITSHEADERS__0__VAL').value = 'VALUE';
    $('#IMAGE_EXPORT_FOLDER').value = '/exports';
    $('#IMAGE_EXPORT_FLIP_V').checked = true;
    $('#IMAGE_EXPORT_FLIP_H').checked = false;
    $('#CAMERA_SQM__EXPOSURE').value = '20';
    $('#CAMERA_SQM__GAIN').value = '1.0';
    $('#CAMERA_SQM__BINNING').value = '1';
    $('#CAMERA_SQM__EXPOSURE_PERIOD').value = '300';
    $('#CAMERA_SQM__MAGNITUDE_OFFSET').value = '0.25';
    $('#CAMERA_SQM__ENABLE_DAY').checked = false;
    $('#STARTRAILS_TIMELAPSE_MINFRAMES').value = '10';
    $('#STARTRAILS__IMAGE_CIRCLE_MASK_DIAMETER').value = '1900';
    $('#STARTRAILS__IMAGE_CIRCLE_MASK_BLUR').value = '8';
    $('#STARTRAILS__IMAGE_CIRCLE_MASK_OPACITY').value = '50';
    $('#LONGTERM_KEOGRAM__OFFSET_X').value = '12';
    $('#LONGTERM_KEOGRAM__OFFSET_Y').value = '34';
    $('#LONGTERM_KEOGRAM__MONTH_LABEL_TEMPLATE').value = '{month:%B}';
    $('#LONGTERM_KEOGRAM__PIL_FONT_SIZE').value = '32';
    $('#LONGTERM_KEOGRAM__OPENCV_FONT_SCALE').value = '0.8';

    const context = vm.createContext({ $ });
    const stars = extractFunction('applyDetectStarsMethod');
    const circular = extractFunction('updateCircularDisplayVisibility');
    const alignment = extractFunction('updateImageStackAlignVisibility');
    const focus = extractFunction('updateFocusVisibility');
    const fits = extractFunction('updateFitsVisibility');
    const imageExport = extractFunction('updateImageExportVisibility');
    const cameraSqm = extractFunction('updateCameraSqmVisibility');
    const startrails = extractFunction('updateStartrailsTimelapseVisibility');
    const longtermKeogram = extractFunction('updateLongtermKeogramVisibility');
    const startrailsMask = extractFunction('updateStartrailsCircleMaskVisibility');
    vm.runInContext(`apply = function${stars[0].slice(stars[0].indexOf('('))}`, context);
    vm.runInContext(`circular = function${circular[0].slice(circular[0].indexOf('('))}`, context);
    vm.runInContext(`alignment = function${alignment[0].slice(alignment[0].indexOf('('))}`, context);
    vm.runInContext(`focus = function${focus[0].slice(focus[0].indexOf('('))}`, context);
    vm.runInContext(`fits = function${fits[0].slice(fits[0].indexOf('('))}`, context);
    vm.runInContext(`imageExport = function${imageExport[0].slice(imageExport[0].indexOf('('))}`, context);
    vm.runInContext(`cameraSqm = function${cameraSqm[0].slice(cameraSqm[0].indexOf('('))}`, context);
    vm.runInContext(`startrails = function${startrails[0].slice(startrails[0].indexOf('('))}`, context);
    vm.runInContext(`longtermKeogram = function${longtermKeogram[0].slice(longtermKeogram[0].indexOf('('))}`, context);
    vm.runInContext(`startrailsMask = function${startrailsMask[0].slice(startrailsMask[0].indexOf('('))}`, context);
    return {
        $, apply: context.apply, circular: context.circular, alignment: context.alignment,
        focus: context.focus, fits: context.fits, imageExport: context.imageExport,
        cameraSqm: context.cameraSqm, startrails: context.startrails,
        longtermKeogram: context.longtermKeogram, startrailsMask: context.startrailsMask,
    };
}

function savedValues(page) {
    return {
        template: page.$('#DETECT_STARS_THOLD').value,
        sep: page.$('#DETECT_STARS_SEP_THOLD').value,
        radius: page.$('#DETECT_STARS_SEP_MAX_RADIUS').value,
        resolution: page.$('#CIRCULAR_DISPLAY__RESOLUTION').value,
        diameter: page.$('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER').value,
        detectSigma: page.$('#IMAGE_ALIGN_DETECTSIGMA').value,
        points: page.$('#IMAGE_ALIGN_POINTS').value,
        sourceMinArea: page.$('#IMAGE_ALIGN_SOURCEMINAREA').value,
        focusDelay: page.$('#FOCUS_DELAY').value,
        fitsPeriod: page.$('#IMAGE_SAVE_FITS_PERIOD').value,
        fitsHeaderKey: page.$('#FITSHEADERS__0__KEY').value,
        fitsHeaderValue: page.$('#FITSHEADERS__0__VAL').value,
        exportFolder: page.$('#IMAGE_EXPORT_FOLDER').value,
        exportFlipV: page.$('#IMAGE_EXPORT_FLIP_V').checked,
        exportFlipH: page.$('#IMAGE_EXPORT_FLIP_H').checked,
        sqmExposure: page.$('#CAMERA_SQM__EXPOSURE').value,
        sqmGain: page.$('#CAMERA_SQM__GAIN').value,
        sqmBinning: page.$('#CAMERA_SQM__BINNING').value,
        sqmPeriod: page.$('#CAMERA_SQM__EXPOSURE_PERIOD').value,
        sqmOffset: page.$('#CAMERA_SQM__MAGNITUDE_OFFSET').value,
        startrailsMinFrames: page.$('#STARTRAILS_TIMELAPSE_MINFRAMES').value,
        startrailsMaskDiameter: page.$('#STARTRAILS__IMAGE_CIRCLE_MASK_DIAMETER').value,
        startrailsMaskBlur: page.$('#STARTRAILS__IMAGE_CIRCLE_MASK_BLUR').value,
        startrailsMaskOpacity: page.$('#STARTRAILS__IMAGE_CIRCLE_MASK_OPACITY').value,
        longtermOffsetX: page.$('#LONGTERM_KEOGRAM__OFFSET_X').value,
        longtermOffsetY: page.$('#LONGTERM_KEOGRAM__OFFSET_Y').value,
        longtermMonthTemplate: page.$('#LONGTERM_KEOGRAM__MONTH_LABEL_TEMPLATE').value,
        longtermPilFont: page.$('#LONGTERM_KEOGRAM__PIL_FONT_SIZE').value,
        longtermOpencvFont: page.$('#LONGTERM_KEOGRAM__OPENCV_FONT_SCALE').value,
    };
}

test('star method visibility changes without altering either set of values', () => {
    const page = createPage('sep');
    const values = savedValues(page);

    page.apply(page.$('#DETECT_STARS_METHOD').value);
    assert.equal(page.$('#DETECT_STARS_THOLD_settings').visible, false);
    assert.equal(page.$('#DETECT_STARS_SEP_THOLD_settings').visible, true);
    assert.equal(page.$('#DETECT_STARS_SEP_MAX_RADIUS_settings').visible, true);

    page.$('#DETECT_STARS_METHOD').value = 'template';
    page.apply(page.$('#DETECT_STARS_METHOD').value);
    assert.equal(page.$('#DETECT_STARS_THOLD_settings').visible, true);
    assert.equal(page.$('#DETECT_STARS_SEP_THOLD_settings').visible, false);
    assert.equal(page.$('#DETECT_STARS_SEP_MAX_RADIUS_settings').visible, false);
    assert.deepEqual(savedValues(page), values);
});

test('existing dependency groups hide and reveal without altering values', () => {
    const first = createPage('sep', false, false, true, true, 'png', true, true, true, true);
    first.focus();
    first.fits();
    first.imageExport();
    first.cameraSqm();
    first.startrails();
    first.longtermKeogram();
    first.startrailsMask();
    const payload = savedValues(first);

    for (const selector of [
        '#focus-delay-settings', '#fits-pre-dark-settings', '#fits-period-settings',
        '#fits-header-settings', '#image-export-settings', '#camera-sqm-day-settings',
        '#camera-sqm-settings', '#startrails-timelapse-minframes-settings',
        '#startrails-timelapse-mask-settings',
        '#longterm-keogram-settings', '#startrails-circle-mask-settings',
    ]) {
        assert.equal(first.$(selector).visible, true);
    }

    first.$('#FOCUS_MODE').checked = false;
    first.$('#IMAGE_SAVE_FITS').checked = false;
    first.$('#IMAGE_EXPORT_RAW').value = '';
    first.$('#CAMERA_SQM__ENABLE').checked = false;
    first.$('#STARTRAILS_TIMELAPSE').checked = false;
    first.$('#LONGTERM_KEOGRAM__ENABLE').checked = false;
    first.$('#STARTRAILS__IMAGE_CIRCLE_MASK_ENABLE').checked = false;
    first.focus();
    first.fits();
    first.imageExport();
    first.cameraSqm();
    first.startrails();
    first.longtermKeogram();
    first.startrailsMask();

    for (const selector of [
        '#focus-delay-settings', '#fits-pre-dark-settings', '#fits-period-settings',
        '#fits-header-settings', '#image-export-settings', '#camera-sqm-day-settings',
        '#camera-sqm-settings', '#startrails-timelapse-minframes-settings',
        '#startrails-timelapse-mask-settings',
        '#longterm-keogram-settings', '#startrails-circle-mask-settings',
    ]) {
        assert.equal(first.$(selector).visible, false);
    }
    assert.deepEqual(savedValues(first), payload);
});

test('circle mask visibility honors its initial disabled state', () => {
    const page = createPage('template', false, false, false, false, '', false, true, true, false);
    const values = savedValues(page);

    page.startrails();
    page.startrailsMask();

    assert.equal(page.$('#startrails-timelapse-mask-settings').visible, true);
    assert.equal(page.$('#startrails-circle-mask-settings').visible, false);
    assert.deepEqual(savedValues(page), values);
});

test('conditional processing settings survive simulated save and reload', () => {
    const first = createPage('sep', true, true);
    first.apply('sep');
    first.circular();
    first.alignment();
    const payload = savedValues(first);
    assert.equal(first.$('#circular-display-settings').visible, true);
    assert.equal(first.$('#image-stack-align-settings').visible, true);

    first.$('#DETECT_STARS_METHOD').value = 'template';
    first.$('#CIRCULAR_DISPLAY__ENABLE').checked = false;
    first.$('#IMAGE_STACK_ALIGN').checked = false;
    first.apply('template');
    first.circular();
    first.alignment();
    assert.deepEqual(savedValues(first), payload);
    assert.equal(first.$('#circular-display-settings').visible, false);
    assert.equal(first.$('#image-stack-align-settings').visible, false);

    const reloaded = createPage('template', false, false);
    Object.assign(reloaded.$('#DETECT_STARS_THOLD'), { value: payload.template });
    Object.assign(reloaded.$('#DETECT_STARS_SEP_THOLD'), { value: payload.sep });
    Object.assign(reloaded.$('#DETECT_STARS_SEP_MAX_RADIUS'), { value: payload.radius });
    Object.assign(reloaded.$('#CIRCULAR_DISPLAY__RESOLUTION'), { value: payload.resolution });
    Object.assign(reloaded.$('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER'), { value: payload.diameter });
    Object.assign(reloaded.$('#IMAGE_ALIGN_DETECTSIGMA'), { value: payload.detectSigma });
    Object.assign(reloaded.$('#IMAGE_ALIGN_POINTS'), { value: payload.points });
    Object.assign(reloaded.$('#IMAGE_ALIGN_SOURCEMINAREA'), { value: payload.sourceMinArea });
    reloaded.apply('template');
    reloaded.circular();
    reloaded.alignment();

    assert.deepEqual(savedValues(reloaded), payload);
    for (const selector of [
        '#DETECT_STARS_THOLD', '#DETECT_STARS_SEP_THOLD', '#DETECT_STARS_SEP_MAX_RADIUS',
        '#CIRCULAR_DISPLAY__RESOLUTION', '#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER',
        '#IMAGE_ALIGN_DETECTSIGMA', '#IMAGE_ALIGN_POINTS', '#IMAGE_ALIGN_SOURCEMINAREA',
    ]) {
        assert.equal(reloaded.$(selector).disabled, false);
        assert.equal(reloaded.$(selector).readonly, false);
    }
});
