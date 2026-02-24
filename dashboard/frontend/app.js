/**
 * Gesture Control Dashboard — Client-Side Application
 * Connects to the FastAPI backend via WebSocket for real-time updates.
 */

(() => {
    'use strict';

    // === Configuration ===
    const WS_URL = `ws://${window.location.hostname || '127.0.0.1'}:${window.location.port || 8000}/ws`;
    const RECONNECT_INTERVAL = 3000;
    const FPS_HISTORY_LENGTH = 100;

    // === State ===
    let ws = null;
    let fpsHistory = [];
    let chartCtx = null;
    let isConnected = false;

    // === DOM Elements ===
    const elements = {
        connectionBadge: document.getElementById('connection-badge'),
        fpsValue: document.getElementById('fps-value'),
        fpsBar: document.getElementById('fps-bar'),
        gestureValue: document.getElementById('gesture-value'),
        gestureIcon: document.getElementById('gesture-icon'),
        confidenceValue: document.getElementById('confidence-value'),
        confidenceBar: document.getElementById('confidence-bar'),
        statusValue: document.getElementById('status-value'),
        statusCard: document.getElementById('status-card'),
        historyList: document.getElementById('history-list'),
        fpsChart: document.getElementById('fps-chart'),
        uptimeDisplay: document.getElementById('uptime-display'),
        gestureGrid: document.getElementById('gesture-grid'),
        modeSwitcher: document.getElementById('mode-switcher'),
    };

    // === Gesture Icon Map ===
    const gestureIcons = {
        open_palm: '🖐️', fist: '✊', point: '👆', peace: '✌️',
        thumbs_up: '👍', thumbs_down: '👎', ok_sign: '👌',
        three_fingers: '🤟', swipe_left: '👈', swipe_right: '👉',
        swipe_up: '☝️', swipe_down: '👇', pinch_in: '🤏',
        pinch_out: '🖖', none: '👋', unknown: '❓'
    };

    // === WebSocket Connection ===
    function connect() {
        try {
            ws = new WebSocket(WS_URL);

            ws.onopen = () => {
                isConnected = true;
                elements.connectionBadge.textContent = 'Connected';
                elements.connectionBadge.classList.add('connected');
                console.log('[WS] Connected to dashboard backend');
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    updateDashboard(data);
                } catch (e) {
                    console.error('[WS] Parse error:', e);
                }
            };

            ws.onclose = () => {
                isConnected = false;
                elements.connectionBadge.textContent = 'Disconnected';
                elements.connectionBadge.classList.remove('connected');
                console.log('[WS] Disconnected. Reconnecting...');
                setTimeout(connect, RECONNECT_INTERVAL);
            };

            ws.onerror = (err) => {
                console.error('[WS] Error:', err);
                ws.close();
            };
        } catch (e) {
            console.error('[WS] Connection failed:', e);
            setTimeout(connect, RECONNECT_INTERVAL);
        }
    }

    // === Update Dashboard ===
    function updateDashboard(data) {
        // FPS
        const fps = Math.round(data.fps || 0);
        elements.fpsValue.textContent = fps;
        elements.fpsBar.style.width = `${Math.min(100, (fps / 30) * 100)}%`;

        // Update FPS history for chart
        fpsHistory.push(fps);
        if (fpsHistory.length > FPS_HISTORY_LENGTH) fpsHistory.shift();
        drawFPSChart();

        // Gesture
        const gesture = data.gesture || 'none';
        const displayName = gesture.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
        elements.gestureValue.textContent = displayName;
        elements.gestureIcon.textContent = gestureIcons[gesture] || '👋';

        // Highlight active gesture in grid
        highlightGesture(gesture);

        // Confidence
        const confidence = Math.round((data.confidence || 0) * 100);
        elements.confidenceValue.textContent = `${confidence}%`;
        elements.confidenceBar.style.width = `${confidence}%`;

        // System Status
        const active = data.system_active !== false;
        elements.statusValue.textContent = active ? 'Active' : 'Paused';
        elements.statusCard.querySelector('.stat-icon').textContent = active ? '🟢' : '🔴';

        // Mode
        const mode = data.mode || 'default';
        updateModeDisplay(mode);

        // History
        if (data.action_history && data.action_history.length > 0) {
            updateHistory(data.action_history);
        }

        // Uptime
        if (data.uptime) {
            elements.uptimeDisplay.textContent = `Uptime: ${formatDuration(data.uptime)}`;
        }
    }

    // === Highlight Active Gesture ===
    function highlightGesture(gestureName) {
        const items = elements.gestureGrid.querySelectorAll('.gesture-item');
        items.forEach(item => {
            if (item.dataset.gesture === gestureName) {
                item.classList.add('active');
            } else {
                item.classList.remove('active');
            }
        });
    }

    // === Update Mode Display ===
    function updateModeDisplay(mode) {
        const buttons = elements.modeSwitcher.querySelectorAll('.mode-btn');
        buttons.forEach(btn => {
            btn.classList.toggle('active', btn.dataset.mode === mode);
        });
    }

    // === Update Action History ===
    let lastHistoryLength = 0;

    function updateHistory(history) {
        if (history.length === lastHistoryLength) return;
        lastHistoryLength = history.length;

        // Show only the latest 20 items, in reverse (newest first)
        const recent = history.slice(-20).reverse();

        elements.historyList.innerHTML = recent.map(item => `
            <div class="history-item">
                <span class="history-icon">${item.icon || '⚡'}</span>
                <div class="history-info">
                    <div class="history-label">${item.label || item.gesture}</div>
                    <div class="history-action">${item.action || ''}</div>
                </div>
                <span class="history-time">${formatTime(item.time)}</span>
            </div>
        `).join('');
    }

    // === Draw FPS Chart ===
    function drawFPSChart() {
        if (!chartCtx) return;

        const canvas = elements.fpsChart;
        const w = canvas.width;
        const h = canvas.height;

        chartCtx.clearRect(0, 0, w, h);

        // Background grid
        chartCtx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
        chartCtx.lineWidth = 1;
        for (let y = 0; y <= h; y += h / 4) {
            chartCtx.beginPath();
            chartCtx.moveTo(0, y);
            chartCtx.lineTo(w, y);
            chartCtx.stroke();
        }

        if (fpsHistory.length < 2) return;

        const maxFPS = 35;
        const stepX = w / (FPS_HISTORY_LENGTH - 1);

        // Gradient fill
        const gradient = chartCtx.createLinearGradient(0, 0, 0, h);
        gradient.addColorStop(0, 'rgba(6, 214, 160, 0.3)');
        gradient.addColorStop(1, 'rgba(6, 214, 160, 0.01)');

        // Draw filled area
        chartCtx.beginPath();
        chartCtx.moveTo(0, h);
        fpsHistory.forEach((fps, i) => {
            const x = i * stepX;
            const y = h - (fps / maxFPS) * h;
            if (i === 0) chartCtx.lineTo(x, y);
            else chartCtx.lineTo(x, y);
        });
        chartCtx.lineTo((fpsHistory.length - 1) * stepX, h);
        chartCtx.closePath();
        chartCtx.fillStyle = gradient;
        chartCtx.fill();

        // Draw line
        chartCtx.beginPath();
        fpsHistory.forEach((fps, i) => {
            const x = i * stepX;
            const y = h - (fps / maxFPS) * h;
            if (i === 0) chartCtx.moveTo(x, y);
            else chartCtx.lineTo(x, y);
        });
        chartCtx.strokeStyle = '#06d6a0';
        chartCtx.lineWidth = 2;
        chartCtx.stroke();

        // Current FPS dot
        const lastIdx = fpsHistory.length - 1;
        const lastX = lastIdx * stepX;
        const lastY = h - (fpsHistory[lastIdx] / maxFPS) * h;

        chartCtx.beginPath();
        chartCtx.arc(lastX, lastY, 4, 0, Math.PI * 2);
        chartCtx.fillStyle = '#06d6a0';
        chartCtx.fill();
        chartCtx.strokeStyle = 'rgba(6, 214, 160, 0.5)';
        chartCtx.lineWidth = 6;
        chartCtx.stroke();

        // FPS labels
        chartCtx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        chartCtx.font = '11px Inter, sans-serif';
        chartCtx.fillText('30', 5, h * (1 - 30 / maxFPS) + 4);
        chartCtx.fillText('15', 5, h * (1 - 15 / maxFPS) + 4);
        chartCtx.fillText('0', 5, h - 4);
    }

    // === Utility Functions ===
    function formatTime(timestamp) {
        if (!timestamp) return '';
        const date = new Date(timestamp * 1000);
        return date.toLocaleTimeString('en-US', {
            hour12: false,
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit'
        });
    }

    function formatDuration(seconds) {
        const h = Math.floor(seconds / 3600);
        const m = Math.floor((seconds % 3600) / 60);
        const s = Math.floor(seconds % 60);
        return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }

    // === Initialize ===
    function init() {
        // Setup canvas
        const canvas = elements.fpsChart;
        if (canvas) {
            // Set actual pixel size
            const rect = canvas.getBoundingClientRect();
            canvas.width = rect.width * window.devicePixelRatio;
            canvas.height = 200 * window.devicePixelRatio;
            chartCtx = canvas.getContext('2d');
            chartCtx.scale(window.devicePixelRatio, window.devicePixelRatio);
        }

        // Connect WebSocket
        connect();

        // Demo mode — show sample data if no connection
        setTimeout(() => {
            if (!isConnected) {
                showDemoData();
            }
        }, 5000);
    }

    function showDemoData() {
        // Show demo data so the dashboard isn't empty
        const demoData = {
            fps: 28,
            gesture: 'open_palm',
            confidence: 0.92,
            mode: 'default',
            system_active: true,
            action_history: [
                { gesture: 'open_palm', action: 'toggle_control', label: 'Open Palm', icon: '🖐️', time: Date.now() / 1000 },
                { gesture: 'point', action: 'move_cursor', label: 'Point', icon: '👆', time: (Date.now() - 2000) / 1000 },
                { gesture: 'fist', action: 'left_click', label: 'Fist', icon: '✊', time: (Date.now() - 5000) / 1000 },
            ],
            uptime: 42
        };
        updateDashboard(demoData);

        // Simulate FPS data
        for (let i = 0; i < 50; i++) {
            fpsHistory.push(25 + Math.random() * 8);
        }
        drawFPSChart();
    }

    // Start
    document.addEventListener('DOMContentLoaded', init);
})();
