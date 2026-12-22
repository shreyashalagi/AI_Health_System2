(function () {
    'use strict';

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text == null ? '' : String(text);
        return div.innerHTML;
    }

    function getCsrfToken(container) {
        const input = container.querySelector('input[name="csrfmiddlewaretoken"]')
            || document.querySelector('input[name="csrfmiddlewaretoken"]');
        if (input && input.value) {
            return input.value;
        }
        const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
        return match ? decodeURIComponent(match[1]) : '';
    }

    function sourceBadgeClass(source) {
        const map = {
            ml_model: 'bg-primary',
            chatgpt: 'bg-success',
            perplexity: 'bg-info text-dark',
            google_search: 'bg-warning text-dark',
            claude: 'bg-secondary',
        };
        return map[source] || 'bg-dark';
    }

    function renderCard(item) {
        const remediesHtml = (item.remedies || [])
            .map((r) => `<li>${escapeHtml(r)}</li>`)
            .join('');
        const precautionsHtml = (item.precautions || [])
            .map((p) => `<li>${escapeHtml(p)}</li>`)
            .join('');
        const linksHtml = (item.links && item.links.length)
            ? `<div class="mt-3 pt-2 border-top">
                    <div class="fw-semibold small text-muted mb-1">References &amp; Search Links</div>
                    <ul class="list-unstyled mb-0 small">
                        ${item.links.map((lnk) => `
                            <li class="mb-1">
                                <a href="${escapeHtml(lnk.url)}" target="_blank" rel="noopener noreferrer">
                                    ${escapeHtml(lnk.title)}
                                </a>
                                ${lnk.snippet ? `<div class="text-muted">${escapeHtml(lnk.snippet)}</div>` : ''}
                            </li>`).join('')}
                    </ul>
               </div>`
            : '';

        return `
            <div class="col-md-6 col-xl-4">
                <div class="card h-100 shadow-sm border-0">
                    <div class="card-header bg-white d-flex justify-content-between align-items-center">
                        <span class="badge ${sourceBadgeClass(item.source)}">${escapeHtml(item.label)}</span>
                        <span class="badge bg-light text-secondary border">${escapeHtml(item.mode)}</span>
                    </div>
                    <div class="card-body d-flex flex-column">
                        <h6 class="card-title text-primary fw-bold">${escapeHtml(item.condition)}</h6>
                        <p class="card-text small text-secondary">${escapeHtml(item.summary)}</p>
                        ${remediesHtml ? `<div class="small mb-2"><strong>Remedies / Care:</strong><ul class="mb-0 ps-3">${remediesHtml}</ul></div>` : ''}
                        ${precautionsHtml ? `<div class="small text-danger-emphasis"><strong>Precautions:</strong><ul class="mb-0 ps-3">${precautionsHtml}</ul></div>` : ''}
                        ${linksHtml}
                    </div>
                </div>
            </div>
        `;
    }

    function renderComparisonTable(resultsMap) {
        const items = Object.values(resultsMap);
        if (items.length < 2) {
            return '';
        }
        const rows = items.map((item) => `
            <tr>
                <td>
                    <span class="badge ${sourceBadgeClass(item.source)}">${escapeHtml(item.label)}</span>
                    <div class="small text-muted mt-1">${escapeHtml(item.mode)}</div>
                </td>
                <td class="fw-semibold">${escapeHtml(item.condition)}</td>
                <td class="small">${escapeHtml((item.remedies || []).slice(0, 2).join(' • '))}</td>
                <td class="small">${escapeHtml((item.precautions || []).slice(0, 2).join(' • '))}</td>
                <td class="small">${item.links && item.links.length ? `${item.links.length} link(s)` : '—'}</td>
            </tr>
        `).join('');

        return `
            <div class="card shadow-sm border-0 mt-4">
                <div class="card-header bg-dark text-white d-flex justify-content-between align-items-center">
                    <span class="fw-semibold">Side-by-Side Source Comparison (${items.length} sources)</span>
                    <span class="small text-light opacity-75">Click more sources above to add them here</span>
                </div>
                <div class="table-responsive">
                    <table class="table table-hover align-middle mb-0">
                        <thead class="table-light">
                            <tr>
                                <th>Source</th>
                                <th>Identified Condition</th>
                                <th>Key Remedies</th>
                                <th>Precautions</th>
                                <th>Links</th>
                            </tr>
                        </thead>
                        <tbody>${rows}</tbody>
                    </table>
                </div>
            </div>
        `;
    }

    window.initSymptomAnalyzer = function (config) {
        const root = document.getElementById(config.rootId);
        if (!root) return;

        const input = root.querySelector('[data-role="symptom-input"]');
        const cardsBox = root.querySelector('[data-role="cards-container"]');
        const compareBox = root.querySelector('[data-role="compare-container"]');
        const statusBox = root.querySelector('[data-role="status-banner"]');
        const sourceButtons = root.querySelectorAll('[data-source]');
        const chipButtons = root.querySelectorAll('[data-chip]');

        let lastSymptoms = (input && input.value.trim()) || '';
        let currentResults = {};

        if (config.initialResults && typeof config.initialResults === 'object') {
            currentResults = Object.assign({}, config.initialResults);
            renderAll();
        }

        function setStatus(message, type) {
            if (!statusBox) return;
            if (!message) {
                statusBox.innerHTML = '';
                return;
            }
            const cls = type === 'error' ? 'alert-danger' : 'alert-info';
            statusBox.innerHTML = `<div class="alert ${cls} py-2 px-3 small mb-3">${escapeHtml(message)}</div>`;
        }

        function renderAll() {
            const items = Object.values(currentResults);
            if (!items.length) {
                cardsBox.innerHTML = '';
                compareBox.innerHTML = '';
                return;
            }
            cardsBox.innerHTML = items.map(renderCard).join('');
            compareBox.innerHTML = renderComparisonTable(currentResults);
        }

        chipButtons.forEach((chip) => {
            chip.addEventListener('click', function () {
                const token = chip.getAttribute('data-chip');
                const current = input.value.trim();
                const parts = current ? current.split(',').map((s) => s.trim()).filter(Boolean) : [];
                if (!parts.some((p) => p.toLowerCase() === token.toLowerCase())) {
                    parts.push(token);
                }
                input.value = parts.join(', ');
                input.focus();
            });
        });

        sourceButtons.forEach((btn) => {
            btn.addEventListener('click', async function () {
                const symptoms = input.value.trim();
                const source = btn.getAttribute('data-source');
                if (!symptoms) {
                    setStatus('Please enter one or more symptoms first.', 'error');
                    input.focus();
                    return;
                }

                if (symptoms.toLowerCase() !== lastSymptoms.toLowerCase()) {
                    currentResults = {};
                    lastSymptoms = symptoms;
                }

                const originalHtml = btn.innerHTML;
                sourceButtons.forEach((b) => { b.disabled = true; });
                btn.innerHTML = `<span class="spinner-border spinner-border-sm me-1"></span>Checking...`;
                setStatus(`Querying ${btn.textContent.trim()} for "${symptoms}"...`, 'info');

                try {
                    const response = await fetch(config.apiUrl, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                            'X-CSRFToken': getCsrfToken(root),
                        },
                        body: JSON.stringify({ symptoms, source }),
                    });
                    const contentType = response.headers.get('content-type') || '';
                    const data = contentType.includes('application/json')
                        ? await response.json()
                        : null;
                    if (!response.ok || !data) {
                        setStatus(
                            (data && data.error) || `Server error (${response.status}) while analyzing symptoms.`,
                            'error'
                        );
                    } else {
                        Object.assign(currentResults, data.results || {});
                        renderAll();
                        const count = Object.keys(currentResults).length;
                        const savedNote = data.saved_history_id ? ' Saved to your dashboard history.' : '';
                        setStatus(
                            `Showing ${count} source${count === 1 ? '' : 's'} for "${symptoms}". Click another source button to compare.${savedNote}`,
                            'info'
                        );
                        if (typeof config.onAnalyzed === 'function') {
                            config.onAnalyzed(data);
                        }
                    }
                } catch (err) {
                    setStatus('Network error while contacting prediction service.', 'error');
                } finally {
                    sourceButtons.forEach((b) => { b.disabled = false; });
                    btn.innerHTML = originalHtml;
                }
            });
        });
    };
})();
