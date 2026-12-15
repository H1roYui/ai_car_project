let lastCarTime = 0;
function sendCarCommand(cmd) {
    const now = Date.now();
    if (cmd !== 'stop' && now - lastCarTime < 50) return;
    lastCarTime = now;

    fetch('/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: cmd, speed: 24 })
    }).catch(err => console.error('Car cmd err:', err));
}

let lastCamTime = 0;
function sendCameraCommand(dir) {
    const now = Date.now();
    if (now - lastCamTime < 80) return;
    lastCamTime = now;

    fetch('/camera_control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ direction: dir })
    }).catch(err => console.error('Cam cmd err:', err));
}

function bindHoldButton(buttonId, command) {
    const btn = document.getElementById(buttonId);
    if (!btn) return;

    const startMove = (e) => { e.preventDefault(); sendCarCommand(command); };
    const stopMove = (e) => { e.preventDefault(); sendCarCommand('stop'); };

    btn.addEventListener('mousedown', startMove);
    btn.addEventListener('mouseup', stopMove);
    btn.addEventListener('mouseleave', stopMove);
    btn.addEventListener('touchstart', startMove, { passive: false });
    btn.addEventListener('touchend', stopMove, { passive: false });
    btn.addEventListener('touchcancel', stopMove, { passive: false });
}

bindHoldButton('btn-up', 'forward');
bindHoldButton('btn-down', 'backward');
bindHoldButton('btn-left', 'left');
bindHoldButton('btn-right', 'right');

const activeKeys = new Set();
window.addEventListener('keydown', (e) => {
    if (e.repeat) return;
    const key = e.key.toLowerCase();
    let cmd = null;

    if (key === 'w') cmd = 'forward';
    else if (key === 's') cmd = 'backward';
    else if (key === 'a') cmd = 'left';
    else if (key === 'd') cmd = 'right';

    if (cmd) {
        activeKeys.add(key);
        sendCarCommand(cmd);
    }

    if (e.key === 'ArrowUp') sendCameraCommand('cam_up');
    else if (e.key === 'ArrowDown') sendCameraCommand('cam_down');
    else if (e.key === 'ArrowLeft') sendCameraCommand('cam_left');
    else if (e.key === 'ArrowRight') sendCameraCommand('cam_right');
});

window.addEventListener('keyup', (e) => {
    const key = e.key.toLowerCase();
    if (activeKeys.has(key)) {
        activeKeys.delete(key);
        if (activeKeys.size === 0) sendCarCommand('stop');
    }
});

document.getElementById('cam-up')?.addEventListener('click', () => sendCameraCommand('cam_up'));
document.getElementById('cam-down')?.addEventListener('click', () => sendCameraCommand('cam_down'));
document.getElementById('cam-left')?.addEventListener('click', () => sendCameraCommand('cam_left'));
document.getElementById('cam-right')?.addEventListener('click', () => sendCameraCommand('cam_right'));
document.getElementById('cam-center')?.addEventListener('click', () => sendCameraCommand('cam_center'));

let autoActive = false;
const autoBtn = document.getElementById('btn-toggle-auto');
const autoStatusText = document.getElementById('auto-status-text');

function renderAutoUI(isAuto) {
    autoActive = isAuto;
    if (!autoBtn || !autoStatusText) return;
    if (isAuto) {
        autoBtn.textContent = '🛑 關閉自駕 (切換回手動)';
        autoBtn.style.background = '#e53e3e';
        autoStatusText.textContent = '自駕巡線中 (Autonomous)';
        autoStatusText.className = 'status-on';
    } else {
        autoBtn.textContent = '🚀 啟動自駕巡線';
        autoBtn.style.background = '#38a169';
        autoStatusText.textContent = '手動模式 (Manual)';
        autoStatusText.className = 'status-off';
    }
}

autoBtn?.addEventListener('click', () => {
    fetch('/toggle_auto', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enable: !autoActive })
    })
    .then(res => res.json())
    .then(data => renderAutoUI(Boolean(data.autonomous)))
    .catch(err => console.error('Toggle auto err:', err));
});

const RANGE_PARAM_KEYS = [
    'white_l_min',
    'white_s_max',
    'contrast_thresh',
    'morph_open_size',
    'roi_top_ratio',
    'default_lane_width',
    'base_speed',
    'kp',
    'ki',
    'kd',
    'turn_threshold',
];

const CHECK_PARAM_KEYS = [
    'glare_suppress',
    'show_mask',
    'invert_steering',
    'stop_on_lost',
];

function showToast(msg) {
    const toast = document.getElementById('param-toast');
    if (!toast) return;
    toast.textContent = msg;
    setTimeout(() => {
        if (toast.textContent === msg) toast.textContent = '';
    }, 2200);
}

function populateParamsUI(params) {
    RANGE_PARAM_KEYS.forEach((key) => {
        const input = document.getElementById(`param-${key}`);
        const label = document.getElementById(`val-${key}`);
        if (input && params[key] !== undefined) {
            input.value = params[key];
            if (label) label.textContent = params[key];
        }
    });
    CHECK_PARAM_KEYS.forEach((key) => {
        const input = document.getElementById(`param-${key}`);
        if (input && params[key] !== undefined) {
            input.checked = Boolean(params[key]);
        }
    });
}

let paramTimer = null;
function pushParamUpdate(patch) {
    clearTimeout(paramTimer);
    paramTimer = setTimeout(() => {
        fetch('/update_params', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(patch)
        }).catch(err => console.error('Update params err:', err));
    }, 60);
}

RANGE_PARAM_KEYS.forEach((key) => {
    const input = document.getElementById(`param-${key}`);
    const label = document.getElementById(`val-${key}`);
    if (!input) return;
    input.addEventListener('input', () => {
        const val = input.step && input.step.includes('.') ? parseFloat(input.value) : parseInt(input.value, 10);
        if (label) label.textContent = input.value;
        pushParamUpdate({ [key]: val });
    });
});

CHECK_PARAM_KEYS.forEach((key) => {
    const input = document.getElementById(`param-${key}`);
    if (!input) return;
    input.addEventListener('change', () => {
        pushParamUpdate({ [key]: input.checked });
    });
});

document.getElementById('btn-save-params')?.addEventListener('click', () => {
    fetch('/save_params', { method: 'POST' })
        .then(res => res.json())
        .then(() => showToast('已儲存至 config.json'))
        .catch(() => showToast('儲存失敗'));
});

document.getElementById('btn-reset-params')?.addEventListener('click', () => {
    fetch('/reset_params', { method: 'POST' })
        .then(res => res.json())
        .then(data => {
            if (data.params) populateParamsUI(data.params);
            showToast('已恢復預設值');
        })
        .catch(() => showToast('重設失敗'));
});

fetch('/get_params')
    .then(res => res.json())
    .then(params => populateParamsUI(params))
    .catch(() => {});

const LANE_MODE_TEXT = {
    both: '雙線鎖定 (Both)',
    left_only: '僅見左線 (推估中線)',
    right_only: '僅見右線 (推估中線)',
    lost: '遺失車道 (Lost)',
};

let statusInFlight = false;
setInterval(() => {
    if (statusInFlight) return;
    statusInFlight = true;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1500);
    fetch('/get_status', { signal: ctrl.signal })
    .then(res => res.json())
    .then(data => {
        if (typeof data.autonomous === 'boolean' && data.autonomous !== autoActive) {
            renderAutoUI(data.autonomous);
        }

        const offsetVal = document.getElementById('offset-val');
        const indicator = document.getElementById('offset-bar-indicator');
        const laneModeVal = document.getElementById('lane-mode-val');
        const steeringVal = document.getElementById('steering-val');
        const laneWidthVal = document.getElementById('lane-width-val');
        const fpsCmdVal = document.getElementById('fps-cmd-val');

        if (offsetVal) offsetVal.textContent = data.offset;
        if (laneModeVal) laneModeVal.textContent = LANE_MODE_TEXT[data.lane_mode] || data.lane_mode;
        if (steeringVal) steeringVal.textContent = data.steering;
        if (laneWidthVal) laneWidthVal.textContent = `${data.lane_width} px`;
        if (fpsCmdVal) fpsCmdVal.textContent = `${data.fps} fps / ${data.command}`;

        if (indicator) {
            let percentage = 50 + (data.offset / 3);
            percentage = Math.max(5, Math.min(95, percentage));
            indicator.style.left = percentage + '%';
        }
    })
    .catch(() => {})
    .finally(() => {
        clearTimeout(timer);
        statusInFlight = false;
    });
}, 250);
