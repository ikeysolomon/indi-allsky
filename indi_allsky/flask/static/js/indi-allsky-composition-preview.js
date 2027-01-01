(function() {
    // Keep zero-based visibility IDs aligned with one-based renderer bounds keys.
    window.IndiAllSkyTextGroups = {
        getVisibilityIds: function(template) {
            const normalizedTemplate = template.replace(/\\n/g, '\\n');
            const matches = Array.from(normalizedTemplate.matchAll(/^\s*#\s*xy\s*:/gim));
            if (!matches.length) return [0];

            const preamble = normalizedTemplate.slice(0, matches[0].index);
            const hasPreamble = preamble.split(/\r?\n/).some(function(line) {
                const trimmed = line.trim();
                return trimmed && !trimmed.startsWith('#');
            });
            const firstGroupId = hasPreamble ? 1 : 0;
            const positionedGroupIds = matches.map(function(match, index) {
                return index + firstGroupId;
            });
            return hasPreamble ? [0].concat(positionedGroupIds) : positionedGroupIds;
        },
        getTemplateIndex: function(boundsKey) {
            const match = /^text_(\d+)$/.exec(boundsKey);
            return match ? Number(match[1]) - 1 : -1;
        }
    };
    // Geometry and collision rules are shared by dragging, keyboard movement and flick snapping.
    class OverlayPlacementEngine {
        constructor(image) {
            this.image = image;
            this.bounds = [];
        }

        clampOverlay(rect) {
            const imageWidth = this.image.naturalWidth;
            const imageHeight = this.image.naturalHeight;
            return Object.assign({}, rect, {
                x: Math.max(0, Math.min(Math.round(rect.x), Math.max(0, imageWidth - rect.width))),
                y: Math.max(0, Math.min(Math.round(rect.y), Math.max(0, imageHeight - rect.height)))
            });
        }

        rectFromBounds(bounds) {
            return { x: bounds[0], y: bounds[1], width: bounds[2], height: bounds[3] };
        }

        setBounds(bounds) {
            this.bounds = Object.entries(bounds || {}).map(function(entry) {
                return { key: entry[0], rect: entry[1] };
            });
        }

        rectanglesOverlap(first, second, gap = 4) {
            return first.x < second.x + second.width + gap
                && first.x + first.width + gap > second.x
                && first.y < second.y + second.height + gap
                && first.y + first.height + gap > second.y;
        }

        hasCollision(key, rect) {
            return this.bounds.some((entry) => {
                return entry.key !== key && this.rectanglesOverlap(rect, entry.rect);
            });
        }

        findNearestAvailablePosition(key, requestedRect) {
            const imageWidth = this.image.naturalWidth;
            const imageHeight = this.image.naturalHeight;
            if (!imageWidth || !imageHeight) return null;

            const requested = this.clampOverlay(requestedRect);
            if (!this.hasCollision(key, requested)) return requested;

            // Search outward from the requested drop point without scanning every image pixel.
            const step = Math.max(4, Math.round(Math.min(imageWidth, imageHeight) / 100));
            const maxRadius = Math.hypot(imageWidth, imageHeight);
            for (let radius = step; radius <= maxRadius; radius += step) {
                for (let angle = 0; angle < 360; angle += 15) {
                    const radians = angle * Math.PI / 180;
                    const candidate = this.clampOverlay({
                        x: requested.x + Math.cos(radians) * radius,
                        y: requested.y + Math.sin(radians) * radius,
                        width: requested.width,
                        height: requested.height
                    });
                    if (!this.hasCollision(key, candidate)) return candidate;
                }
            }
            return null;
        }
    }

    function initCompositionPreview() {
        /** Initialize the production-rendered composition preview and its editor controls. */
        const canvas = document.getElementById('IMAGE_LABEL_TEMPLATE-canvas');
        const image = document.getElementById('IMAGE_LABEL_TEMPLATE-rendered');
        const status = document.getElementById('IMAGE_LABEL_TEMPLATE-render-status');
        if (!canvas || !image || !status) return function() {};

        const pageUrl = canvas.dataset.processingPageUrl;
        const endpointUrl = canvas.dataset.processingEndpointUrl;
        let renderTimer = null;
        let flagWaitTimer = null;
        let pendingFlagCode = null;
        let flagWaitAttempts = 0;
        let lastRenderedPayloadKey = null;
        const MAX_FLAG_PREVIEW_RETRIES = 20;
        const FLAG_PREVIEW_RETRY_DELAY_MS = 3000;
        let requestSequence = 0;
        // Increment as soon as a control changes, not only when its render starts.
        // This lets an in-flight response detect that its settings are obsolete.
        let configurationRevision = 0;
        let renderInProgress = false;
        let renderPending = false;
        let activeRenderController = null;
        let basePayloadCache = null;
        let latestOverlayBounds = {};
        const placementEngine = new OverlayPlacementEngine(image);
        const overlayHandles = {};

        image.findNearestCompositionPosition = function(key, rect) {
            return placementEngine.findNearestAvailablePosition(key, rect);
        };

        function overlayKeyLabel(key) {
            if (key === 'moon') return 'Moon';
            if (key === 'country_flag') return 'Flag';
            if (key === 'image_overlay') return 'Image overlay';
            if (key === 'logo') return 'Logo';
            if (key === 'lightgraph') return 'Lightgraph';
            const match = /^text_(\d+)$/.exec(key);
            return match ? 'Text group ' + match[1] : key;
        }

        function writeTextGroupCoordinates(key, rect, originRect) {
            const templateField = document.getElementById('IMAGE_LABEL_TEMPLATE');
            const groupIndex = window.IndiAllSkyTextGroups.getTemplateIndex(key);
            if (!templateField || !originRect || groupIndex < 0) return;

            const xyPattern = /^([ \t]*#[ \t]*xy[ \t]*:[ \t]*)(-?\d+)([ \t]*,[ \t]*)(-?\d+)([^\r\n]*)$/gim;
            let currentIndex = 0;
            let changed = false;
            templateField.value = templateField.value.replace(xyPattern, function(match, prefix, x, separator, y, suffix) {
                if (currentIndex++ !== groupIndex) return match;
                changed = true;
                const dx = Math.round(rect.x - originRect.x);
                const dy = Math.round(rect.y - originRect.y);
                return prefix + (Number(x) + dx) + separator + (Number(y) + dy) + suffix;
            });
            if (changed) templateField.dispatchEvent(new Event('input', { bubbles: true }));
        }

        function writeLightgraphCoordinates(rect) {
            const offsetField = document.getElementById('LIGHTGRAPH_OVERLAY__OFFSET_X');
            const yField = document.getElementById('LIGHTGRAPH_OVERLAY__Y');
            if (offsetField && image.naturalWidth) {
                // OFFSET_X is relative to the image centre, not the left edge.
                const centredX = Math.trunc(image.naturalWidth / 2) - rect.width / 2;
                offsetField.value = String(Math.round(rect.x - centredX));
                offsetField.dispatchEvent(new Event('input', { bubbles: true }));
            }
            if (yField && image.naturalHeight) {
                // Preserve the configured top-relative or bottom-relative convention.
                const configuredY = Number(yField.value) || 0;
                yField.value = String(Math.round(
                    configuredY < 0 ? rect.y - image.naturalHeight : rect.y
                ));
                yField.dispatchEvent(new Event('input', { bubbles: true }));
            }
        }

        function writeImageOverlayCoordinates(rect) {
            ['IMAGE_OVERLAY__A_X', 'IMAGE_OVERLAY__A_Y'].forEach(function(id, index) {
                const field = document.getElementById(id);
                if (!field) return;
                let coordinate = index === 0 ? rect.x : rect.y;
                // Preserve negative offsets from the right and bottom edges.
                const configured = Number(field.value) || 0;
                if (configured < 0) {
                    coordinate -= index === 0 ? image.naturalWidth : image.naturalHeight;
                }
                field.value = String(Math.round(coordinate));
                field.dispatchEvent(new Event('input', { bubbles: true }));
            });
        }

        function writeLogoCoordinates(rect, originRect) {
            const dx = Math.round(rect.x - originRect.x);
            const dy = Math.round(rect.y - originRect.y);
            ['LOGO_OVERLAY_X', 'LOGO_OVERLAY_Y'].forEach(function(id, index) {
                const field = document.getElementById(id);
                if (!field) return;
                field.value = String((Number(field.value) || 0) + (index === 0 ? dx : dy));
                field.dispatchEvent(new Event('input', { bubbles: true }));
            });
        }

        function writeCountryFlagCoordinates(rect) {
            writeEdgePositionCoordinates(['COUNTRY_FLAG_X', 'COUNTRY_FLAG_Y'], rect, false);
        }

        function writeMoonCoordinates(rect) {
            writeEdgePositionCoordinates(['MOON_OVERLAY__X', 'MOON_OVERLAY__Y'], rect, true);
        }

        function writeEdgePositionCoordinates(fields, rect, preserveEdgeOffset) {
            fields.forEach(function(id, index) {
                const field = document.getElementById(id);
                if (!field) return;
                let coordinate = index === 0 ? rect.x : rect.y;
                if (preserveEdgeOffset && image.naturalWidth && image.naturalHeight) {
                    // Keep negative offsets resolved against the image's far edge.
                    const configured = Number(field.value) || 0;
                    if (configured < 0) {
                        coordinate -= index === 0 ? image.naturalWidth : image.naturalHeight;
                    }
                }
                field.value = String(coordinate);
                field.dispatchEvent(new Event('input', { bubbles: true }));
            });
        }

        function writeOverlayCoordinates(key, rect, originRect) {
            if (/^text_\d+$/.test(key)) return writeTextGroupCoordinates(key, rect, originRect);
            if (key === 'lightgraph') return writeLightgraphCoordinates(rect);
            if (key === 'image_overlay') return writeImageOverlayCoordinates(rect);
            if (key === 'logo') return writeLogoCoordinates(rect, originRect);
            if (key === 'country_flag') return writeCountryFlagCoordinates(rect);
            if (key === 'moon') return writeMoonCoordinates(rect);
        }

        function snapFlick(rect, velocityX, velocityY) {
            const speed = Math.hypot(velocityX, velocityY);
            if (speed < 850) return rect;
            const horizontal = Math.abs(velocityX) >= speed * 0.48;
            const vertical = Math.abs(velocityY) >= speed * 0.48;
            const snapped = Object.assign({}, rect);
            if (horizontal) snapped.x = velocityX < 0 ? 0 : image.naturalWidth - rect.width;
            if (vertical) snapped.y = velocityY < 0 ? 0 : image.naturalHeight - rect.height;
            return placementEngine.clampOverlay(snapped);
        }

        function showCollisionFeedback(handle) {
            if (!handle) return;
            handle.classList.add('is-colliding');
            window.setTimeout(function() {
                if (handle.isConnected === false) return;
                handle.classList.remove('is-colliding');
            }, 350);
        }

        function positionOverlayHandle(key, rect) {
            const handle = overlayHandles[key];
            if (!handle || !image.naturalWidth || !image.naturalHeight) return;
            const imageRect = image.getBoundingClientRect();
            const canvasRect = canvas.getBoundingClientRect();
            const scaleX = imageRect.width / image.naturalWidth;
            const scaleY = imageRect.height / image.naturalHeight;
            handle.style.left = (imageRect.left - canvasRect.left + rect.x * scaleX) + 'px';
            handle.style.top = (imageRect.top - canvasRect.top + rect.y * scaleY) + 'px';
            handle.style.width = Math.max(18, rect.width * scaleX) + 'px';
            handle.style.height = Math.max(18, rect.height * scaleY) + 'px';
            handle.hidden = false;
        }

        function createOverlayHandle(key) {
            const handle = document.createElement('button');
            handle.type = 'button';
            handle.className = 'composition-overlay-handle';
            handle.textContent = overlayKeyLabel(key);
            handle.setAttribute(
                'aria-label',
                'Move ' + overlayKeyLabel(key) + ' overlay. Drag or use arrow keys; hold Shift to move 10 pixels. Overlapping elements are prevented.'
            );
            handle.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight ArrowUp ArrowDown');
            Object.assign(handle.style, {
                position: 'absolute',
                zIndex: '12',
                minWidth: '18px',
                minHeight: '18px',
                padding: '2px',
                borderRadius: '4px',
                fontSize: '10px',
                lineHeight: '1',
                cursor: 'move',
                touchAction: 'none',
                overflow: 'hidden'
            });
            canvas.appendChild(handle);
            overlayHandles[key] = handle;
            let drag = null;

            handle.addEventListener('keydown', function(event) {
                const directions = {
                    ArrowLeft: [-1, 0],
                    ArrowRight: [1, 0],
                    ArrowUp: [0, -1],
                    ArrowDown: [0, 1]
                };
                const direction = directions[event.key];
                if (!direction || !image.naturalWidth || !image.naturalHeight) return;

                event.preventDefault();
                const current = latestOverlayBounds[key];
                if (!current) return;

                const step = event.shiftKey ? 10 : 1;
                const candidate = placementEngine.clampOverlay({
                    x: current.x + direction[0] * step,
                    y: current.y + direction[1] * step,
                    width: current.width,
                    height: current.height
                }, image.naturalWidth, image.naturalHeight);
                const collisionAttempt = placementEngine.hasCollision(key, candidate);
                const moved = placementEngine.findNearestAvailablePosition(key, candidate);
                if (collisionAttempt) showCollisionFeedback(handle);
                if (!moved) {
                    showCollisionFeedback(handle);
                    return;
                }
                latestOverlayBounds[key] = moved;
                writeOverlayCoordinates(key, moved, current);
                updateOverlayHandles(latestOverlayBounds);
            });

            handle.addEventListener('pointerdown', function(event) {
                if (!image.naturalWidth || !image.clientWidth) return;
                event.preventDefault();
                const current = latestOverlayBounds[key];
                if (!current) return;
                drag = {
                    pointerId: event.pointerId,
                    startClientX: event.clientX,
                    startClientY: event.clientY,
                    startRect: current,
                    rect: current,
                    lastSampleX: event.clientX,
                    lastSampleY: event.clientY,
                    lastSampleTime: event.timeStamp,
                    velocityX: 0,
                    velocityY: 0,
                };
                handle.setPointerCapture(event.pointerId);
            });

            handle.addEventListener('pointermove', function(event) {
                if (!drag || drag.pointerId !== event.pointerId) return;
                const imageRect = image.getBoundingClientRect();
                const dx = (event.clientX - drag.startClientX)
                    * image.naturalWidth / imageRect.width;
                const dy = (event.clientY - drag.startClientY)
                    * image.naturalHeight / imageRect.height;
                const elapsed = Math.max(1, event.timeStamp - drag.lastSampleTime);
                drag.velocityX = (event.clientX - drag.lastSampleX) * image.naturalWidth / imageRect.width * 1000 / elapsed;
                drag.velocityY = (event.clientY - drag.lastSampleY) * image.naturalHeight / imageRect.height * 1000 / elapsed;
                drag.lastSampleX = event.clientX;
                drag.lastSampleY = event.clientY;
                drag.lastSampleTime = event.timeStamp;
                const candidate = placementEngine.clampOverlay({
                    x: drag.startRect.x + dx,
                    y: drag.startRect.y + dy,
                    width: drag.startRect.width,
                    height: drag.startRect.height
                }, image.naturalWidth, image.naturalHeight);
                drag.rect = candidate;
                latestOverlayBounds[key] = drag.rect;
                // Keep collision checks in sync while another handle is being dragged.
                placementEngine.setBounds(latestOverlayBounds);
                const colliding = placementEngine.hasCollision(key, drag.rect);
                handle.classList.toggle('is-colliding', colliding);
                positionOverlayHandle(key, drag.rect);
            });

            const finishDrag = function(event) {
                if (!drag || drag.pointerId !== event.pointerId) return;
                const origin = drag.startRect;
                const recentVelocity = event.timeStamp - drag.lastSampleTime <= 120;
                const snapped = snapFlick(
                    drag.rect,
                    recentVelocity ? drag.velocityX : 0,
                    recentVelocity ? drag.velocityY : 0
                );
                const collisionAttempt = placementEngine.hasCollision(key, snapped);
                const moved = placementEngine.findNearestAvailablePosition(key, snapped);
                if (collisionAttempt) showCollisionFeedback(handle);
                if (!moved) {
                    latestOverlayBounds[key] = origin;
                    showCollisionFeedback(handle);
                    drag = null;
                    handle.classList.remove('is-colliding');
                    updateOverlayHandles(latestOverlayBounds);
                    return;
                }
                latestOverlayBounds[key] = moved;
                writeOverlayCoordinates(key, moved, origin);
                updateOverlayHandles(latestOverlayBounds);
                drag = null;
            };
            handle.addEventListener('pointerup', finishDrag);
            handle.addEventListener('pointercancel', function(event) {
                if (!drag || drag.pointerId !== event.pointerId) return;
                latestOverlayBounds[key] = drag.startRect;
                drag = null;
                handle.classList.remove('is-colliding');
                updateOverlayHandles(latestOverlayBounds);
            });
        }

        function updateOverlayHandles(bounds) {
            // The renderer returns [x, y, width, height]. Convert that boundary
            // format once; all editor state and collision checks use rectangles.
            latestOverlayBounds = Object.entries(bounds || {}).reduce(function(validBounds, entry) {
                const key = entry[0];
                const value = entry[1];
                if (Array.isArray(value) && value.length !== 4) return validBounds;
                const rect = Array.isArray(value) ? placementEngine.rectFromBounds(value) : value;
                if (!rect || ![rect.x, rect.y, rect.width, rect.height].every(Number.isFinite)
                        || rect.width <= 0 || rect.height <= 0) {
                    return validBounds;
                }

                validBounds[key] = rect;
                return validBounds;
            }, {});
            placementEngine.setBounds(latestOverlayBounds);
            Object.keys(overlayHandles).forEach(function(key) {
                if (!Object.prototype.hasOwnProperty.call(latestOverlayBounds, key) && overlayHandles[key]) {
                    overlayHandles[key].hidden = true;
                }
            });
            Object.keys(latestOverlayBounds).filter(function(key) {
                return key === 'moon' || key === 'country_flag' || key === 'image_overlay' || key === 'logo' || key === 'lightgraph' || /^text_\d+$/.test(key);
            }).forEach(function(key) {
                const rect = latestOverlayBounds[key];
                if (!overlayHandles[key]) {
                    createOverlayHandle(key);
                }
                positionOverlayHandle(key, rect);
            });
        }

        image.addEventListener('load', function() {
            updateOverlayHandles(latestOverlayBounds);
        });

        // The preview can resize without a new render (responsive layout, sidebar,
        // or browser resize). Keep handles aligned to the displayed image only.
        if (typeof ResizeObserver === 'function') {
            const handleResizeObserver = new ResizeObserver(function() {
                updateOverlayHandles(latestOverlayBounds);
            });
            handleResizeObserver.observe(image);
            handleResizeObserver.observe(canvas);
        } else {
            window.addEventListener('resize', function() {
                updateOverlayHandles(latestOverlayBounds);
            });
        }

        const previewOnlyFields = new Set([
            'IMAGE_LABEL_GROUPS_DISABLED',
            'ORB_PROPERTIES__MODE', 'ORB_PROPERTIES__RADIUS', 'ORB_PROPERTIES__AZ_OFFSET',
            'ORB_PROPERTIES__RETROGRADE', 'ORB_PROPERTIES__SUN_COLOR', 'ORB_PROPERTIES__MOON_COLOR',
            'ORB_PROPERTIES__SUN_ENABLE', 'ORB_PROPERTIES__MOON_ENABLE',
            'ORB_PROPERTIES__MERCURY_ENABLE', 'ORB_PROPERTIES__VENUS_ENABLE',
            'ORB_PROPERTIES__MARS_ENABLE', 'ORB_PROPERTIES__JUPITER_ENABLE', 'ORB_PROPERTIES__SATURN_ENABLE',
            'IMAGE_OVERLAY__ENABLE', 'IMAGE_OVERLAY__LOAD_INTERVAL', 'IMAGE_OVERLAY__A_URL',
            'IMAGE_OVERLAY__A_IMAGE_FILE_TYPE', 'IMAGE_OVERLAY__A_USERNAME', 'IMAGE_OVERLAY__A_PASSWORD',
            'IMAGE_OVERLAY__A_WIDTH', 'IMAGE_OVERLAY__A_HEIGHT', 'IMAGE_OVERLAY__A_X', 'IMAGE_OVERLAY__A_Y',
            'LOGO_OVERLAY', 'LOGO_OVERLAY_X', 'LOGO_OVERLAY_Y', 'COUNTRY_FLAG', 'COUNTRY_FLAG_POSITION', 'COUNTRY_FLAG_X', 'COUNTRY_FLAG_Y'
        ]);
        const overlayFieldPattern = new RegExp(
            '^(IMAGE_LABEL_TEMPLATE|IMAGE_LABEL_SYSTEM|IMAGE_EXTRA_TEXT|TEXT_PROPERTIES__|'
            + 'LIGHTGRAPH_OVERLAY__|MOON_OVERLAY__|CARDINAL_DIRS__|IMAGE_BORDER__|IMAGE_CIRCLE_MASK__)'
        );

        function isOverlayPreviewField(key) {
            return overlayFieldPattern.test(key) || previewOnlyFields.has(key);
        }

        async function getBasePayload(signal) {
            if (basePayloadCache) return Object.assign({}, basePayloadCache);

            const response = await fetch(pageUrl, { credentials: 'same-origin', signal: signal });
            if (!response.ok) throw new Error('Unable to load image-processing defaults');
            const markup = await response.text();
            const processingDocument = new DOMParser().parseFromString(markup, 'text/html');
            const form = processingDocument.getElementById('form_image_processing');
            if (!form) throw new Error('Image-processing form was not found');

            const payload = {};
            form.querySelectorAll('input[name], select[name], textarea[name]').forEach(function(field) {
                if (field.type === 'checkbox') {
                    payload[field.name] = field.checked;
                } else if (field.type === 'radio') {
                    if (field.checked) payload[field.name] = field.value;
                } else {
                    payload[field.name] = field.value;
                }
            });

            // Cache only a fully parsed response. Failed requests remain retryable.
            basePayloadCache = payload;
            return Object.assign({}, basePayloadCache);
        }

        // The configuration form saves through AJAX without reloading this page.
        // Refresh defaults only after the server confirms a successful save.
        document.addEventListener('indi-allsky-config-saved', function() {
            basePayloadCache = null;
            lastRenderedPayloadKey = null;
            scheduleRender();
        });

        function applyUnsavedOverlaySettings(payload) {
            document.querySelectorAll('input[id], select[id], textarea[id]').forEach(function(field) {
                const key = field.id;
                if (!isOverlayPreviewField(key)) return;
                if (!Object.prototype.hasOwnProperty.call(payload, key) && !previewOnlyFields.has(key)) return;
                if (field.type === 'checkbox') {
                    payload[key] = field.checked;
                } else if (field.type === 'radio') {
                    if (field.checked) payload[field.name || key] = field.value;
                } else {
                    payload[key] = field.value;
                }
            });

            // A preview always uses the normal image pipeline and never runs detection.
            payload.DISABLE_PROCESSING = false;
            payload.RUN_DETECTION = false;
            payload.OUTPUT_IMAGE_TYPE = 'jpg';
            payload.FITS_ID = payload.FITS_ID || '0';
            payload.OVERLAY_PREVIEW = true;
            return payload;
        }

        function postToPreviewEndpoint(payload, signal) {
            // jQuery adds the CSRF token to its own requests only; fetch() needs it explicitly.
            const csrfField = document.getElementById('csrf_token');
            return fetch(endpointUrl, {
                method: 'POST',
                credentials: 'same-origin',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': csrfField ? csrfField.value : ''
                },
                body: JSON.stringify(payload),
                signal: signal
            });
        }

        async function readPreviewResult(response) {
            try {
                return await response.json();
            } catch (error) {
                if (error.name === 'AbortError') throw error;
                // CSRF, login and server failures are returned as HTML pages.
                throw new Error('unexpected server response (HTTP ' + response.status
                    + '). Reload the page and try again.');
            }
        }

        function describePreviewFailure(result) {
            if (result.message) return result.message;
            // Form validation failures are returned as {FIELD: [messages]}.
            const fieldErrors = Object.entries(result).filter(function(entry) {
                return entry[0] !== 'form_global' && Array.isArray(entry[1]) && entry[1].length;
            });
            if (fieldErrors.length) {
                return fieldErrors.map(function(entry) {
                    return entry[0] + ': ' + entry[1][0];
                }).join('; ');
            }
            return 'No example preview image is available';
        }

        function isPreviewTabActive() {
            const panel = document.getElementById('nav-overlays');
            return Boolean(panel && panel.classList.contains('active') && panel.style.display !== 'none');
        }

        // Preview requests use a revision token so a slower response for older
        // form values can never replace the image for the latest edit.
        async function renderPreview() {
            if (!isPreviewTabActive()) return;

            if (renderInProgress) {
                renderPending = true;
                return;
            }

            renderInProgress = true;
            const controller = new AbortController();
            activeRenderController = controller;
            const sequence = ++requestSequence;
            const revision = configurationRevision;
            status.textContent = 'Rendering composition preview…';
            image.style.transition = 'opacity 150ms ease';
            image.style.opacity = '0.45';
            image.labelPositionReady = false;
            try {
                const basePayload = await getBasePayload(controller.signal);
                // Defaults may take time to load. Do not submit a snapshot if the
                // user changed any preview control while that request was pending.
                if (revision !== configurationRevision) return;

                const payload = applyUnsavedOverlaySettings(Object.assign({}, basePayload));
                const payloadKey = JSON.stringify(payload);
                if (payloadKey === lastRenderedPayloadKey) {
                    image.labelPositionReady = Array.isArray(image.labelPositionDimensions)
                        && image.labelPositionDimensions.length === 2
                        && Array.isArray(image.labelPositionImageDimensions)
                        && image.labelPositionImageDimensions.length === 2;
                    status.textContent = 'Preview is up to date.';
                    return;
                }
                const response = await postToPreviewEndpoint(payload, controller.signal);
                const result = await readPreviewResult(response);
                // A newer configuration always wins, even if its debounced render
                // has not started yet.
                if (revision !== configurationRevision || sequence !== requestSequence) return;
                if (!response.ok || !result.image_b64) {
                    throw new Error(describePreviewFailure(result));
                }
                const overlayBounds = Object.assign(
                    {},
                    result.overlay_bounds || {},
                    (result.overlay_bounds || {}).label_groups || {}
                );
                // Use the dimensions measured by the production Pillow/OpenCV renderer.
                image.labelPositionDimensions = result.label_position_dimensions || null;
                image.labelPositionImageDimensions = result.label_position_image_dimensions || null;
                image.src = 'data:image/jpeg;base64,' + result.image_b64;
                image.style.display = 'block';
                canvas.classList.add('has-preview');
                updateOverlayHandles(overlayBounds);
                image.style.opacity = '1';
                const sourceLabel = 'Example all-sky image';
                status.textContent = sourceLabel + ' · production renderer · ' + result.processing_elapsed_s + 's';
                const selectedFlag = String(payload.COUNTRY_FLAG || '').trim().toUpperCase();
                if (result.country_flag_pending && selectedFlag) {
                    scheduleFlagPreviewRetry(selectedFlag, payload.CAMERA_ID);
                    status.textContent = 'Preparing ' + selectedFlag + ' flag for the preview. '
                        + 'It will refresh automatically when ready.';
                } else {
                    if (pendingFlagCode) {
                        window.clearTimeout(flagWaitTimer);
                        flagWaitTimer = null;
                    }
                    pendingFlagCode = null;
                    flagWaitAttempts = 0;
                    lastRenderedPayloadKey = payloadKey;
                }
            } catch (error) {
                if (revision !== configurationRevision || sequence !== requestSequence) return;
                // Keep the last successful image visible. A failed refresh should
                // report the error without discarding a useful preview.
                image.style.opacity = '1';
                status.textContent = 'Preview could not be rendered: ' + (error.message || 'unknown error');
            } finally {
                // A stale response can return before success/error restores opacity.
                // Only one request is active at a time, so this cannot fade a newer render.
                image.style.opacity = '1';
                renderInProgress = false;
                if (activeRenderController === controller) activeRenderController = null;
                if (renderPending) {
                    renderPending = false;
                    renderPreview();
                }
            }
        }

        // Flag downloads run in the background. Poll cache readiness first and
        // rerender only after the prepared local image becomes available.
        function scheduleFlagPreviewRetry(country, cameraId) {
            if (pendingFlagCode !== country) {
                window.clearTimeout(flagWaitTimer);
                pendingFlagCode = country;
                flagWaitAttempts = 0;
            }
            if (flagWaitAttempts >= MAX_FLAG_PREVIEW_RETRIES) {
                status.textContent = country + ' flag is still unavailable. '
                    + 'Check network access and try changing the selection again.';
                return;
            }
            flagWaitAttempts += 1;
            window.clearTimeout(flagWaitTimer);
            flagWaitTimer = window.setTimeout(function() {
                const field = document.getElementById('COUNTRY_FLAG');
                if (!isPreviewTabActive() || !field || String(field.value || '').trim().toUpperCase() !== country) {
                    return;
                }

                // Poll only cache readiness. Do not repeatedly run the expensive
                // production image pipeline while the background download retries.
                postToPreviewEndpoint({
                    FLAG_CACHE_STATUS_ONLY: true,
                    CAMERA_ID: cameraId,
                    COUNTRY_FLAG: country
                }).then(async function(response) {
                    if (!response.ok) throw new Error('Unable to check country flag cache');
                    return response.json();
                }).then(function(result) {
                    const currentField = document.getElementById('COUNTRY_FLAG');
                    if (!isPreviewTabActive() || !currentField
                            || String(currentField.value || '').trim().toUpperCase() !== country) {
                        return;
                    }
                    if (result.ready) {
                        pendingFlagCode = null;
                        flagWaitAttempts = 0;
                        lastRenderedPayloadKey = null;
                        renderPreview();
                    } else {
                        scheduleFlagPreviewRetry(country, cameraId);
                    }
                }).catch(function() {
                    const currentField = document.getElementById('COUNTRY_FLAG');
                    if (currentField && String(currentField.value || '').trim().toUpperCase() === country) {
                        scheduleFlagPreviewRetry(country, cameraId);
                    }
                });
            }, FLAG_PREVIEW_RETRY_DELAY_MS);
        }

        function scheduleRender() {
            if (!isPreviewTabActive()) return;
            // Invalidate the current render immediately. Waiting until the next
            // render starts would allow an older response to replace the preview.
            configurationRevision += 1;
            // Do not clear renderPending here. If the debounce callback already
            // fired during an active request, that request's finally block owns
            // the rerender. A later edit only replaces the debounce timer.
            window.clearTimeout(renderTimer);
            if (activeRenderController) activeRenderController.abort();
            renderTimer = window.setTimeout(renderPreview, 450);
        }

        document.querySelectorAll('input[id], select[id], textarea[id]').forEach(function(field) {
            const key = field.id;
            if (isOverlayPreviewField(key)) {
                field.addEventListener('input', scheduleRender);
                field.addEventListener('change', scheduleRender);
            }
        });

        if (isPreviewTabActive()) renderPreview();

        return scheduleRender;
    }

    window.IndiAllSkyCompositionPreview = {
        init: initCompositionPreview
    };
})();
