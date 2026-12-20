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

function createPage(method = 'template', circularEnabled = false) {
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
    $('#DETECT_STARS_THOLD').value = '0.55';
    $('#DETECT_STARS_SEP_THOLD').value = '4.5';
    $('#DETECT_STARS_SEP_MAX_RADIUS').value = '9';
    $('#CIRCULAR_DISPLAY__RESOLUTION').value = '1080';
    $('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER').value = '2100';

    const context = vm.createContext({ $ });
    const stars = extractFunction('applyDetectStarsMethod');
    const circular = extractFunction('updateCircularDisplayVisibility');
    vm.runInContext(`apply = function${stars[0].slice(stars[0].indexOf('('))}`, context);
    vm.runInContext(`circular = function${circular[0].slice(circular[0].indexOf('('))}`, context);
    return { $, apply: context.apply, circular: context.circular };
}

function savedValues(page) {
    return {
        template: page.$('#DETECT_STARS_THOLD').value,
        sep: page.$('#DETECT_STARS_SEP_THOLD').value,
        radius: page.$('#DETECT_STARS_SEP_MAX_RADIUS').value,
        resolution: page.$('#CIRCULAR_DISPLAY__RESOLUTION').value,
        diameter: page.$('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER').value,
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

test('star and circular settings survive simulated save and reload', () => {
    const first = createPage('sep', true);
    first.apply('sep');
    first.circular();
    const payload = savedValues(first);
    assert.equal(first.$('#circular-display-settings').visible, true);

    first.$('#DETECT_STARS_METHOD').value = 'template';
    first.$('#CIRCULAR_DISPLAY__ENABLE').checked = false;
    first.apply('template');
    first.circular();
    assert.deepEqual(savedValues(first), payload);
    assert.equal(first.$('#circular-display-settings').visible, false);

    const reloaded = createPage('template', false);
    Object.assign(reloaded.$('#DETECT_STARS_THOLD'), { value: payload.template });
    Object.assign(reloaded.$('#DETECT_STARS_SEP_THOLD'), { value: payload.sep });
    Object.assign(reloaded.$('#DETECT_STARS_SEP_MAX_RADIUS'), { value: payload.radius });
    Object.assign(reloaded.$('#CIRCULAR_DISPLAY__RESOLUTION'), { value: payload.resolution });
    Object.assign(reloaded.$('#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER'), { value: payload.diameter });
    reloaded.apply('template');
    reloaded.circular();

    assert.deepEqual(savedValues(reloaded), payload);
    for (const selector of [
        '#DETECT_STARS_THOLD', '#DETECT_STARS_SEP_THOLD', '#DETECT_STARS_SEP_MAX_RADIUS',
        '#CIRCULAR_DISPLAY__RESOLUTION', '#CIRCULAR_DISPLAY__IMAGE_CIRCLE_DIAMETER',
    ]) {
        assert.equal(reloaded.$(selector).disabled, false);
        assert.equal(reloaded.$(selector).readonly, false);
    }
});
