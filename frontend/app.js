// Tab handling
document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', () => {
        const tab = item.getAttribute('data-tab');
        document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
        item.classList.add('active');
        document.querySelectorAll('.tab-content').forEach(c => c.style.display = 'none');
        document.getElementById(`tab-${tab}`).style.display = 'block';
    });
});

async function browseFolder() {
    const response = await fetch('/api/browse-folder');
    const data = await response.json();
    if (data.path) {
        document.getElementById('dataset-path').value = data.path;
    }
}

async function browseFile(inputId) {
    const response = await fetch('/api/browse-file');
    const data = await response.json();
    if (data.path) {
        const input = document.getElementById(inputId);
        input.value = data.path;
        localStorage.setItem(`krea2_factory_${inputId}`, data.path);
    }
}

async function browseOutput() {
    const response = await fetch('/api/browse-folder');
    const data = await response.json();
    if (data.path) {
        const input = document.getElementById('output-dir');
        input.value = data.path;
        localStorage.setItem('krea2_factory_output-dir', data.path);
    }
}

async function browseCaptionerModel() {
    const response = await fetch('/api/browse-folder');
    const data = await response.json();
    if (data.path) {
        const input = document.getElementById('captioner-model-path');
        input.value = data.path;
        localStorage.setItem('krea2_factory_captioner-model-path', data.path);
    }
}

async function browseComfyDir() {
    const response = await fetch('/api/browse-folder');
    const data = await response.json();
    if (data.path) {
        const input = document.getElementById('comfy-loras-dir');
        input.value = data.path;
        localStorage.setItem('krea2_factory_comfy-loras-dir', data.path);
    }
}

function toggleAdvancedSettings() {
    const isChecked = document.getElementById('enable-advanced').checked;
    document.getElementById('advanced-settings-container').style.display = isChecked ? 'flex' : 'none';
}

function toggleOptimizerSettings() {
    const optimizerType = document.getElementById('optimizer-type').value;
    const isCustom = optimizerType !== 'adamw8bit';

    document.getElementById('lr-adamw-section').style.display = isCustom ? 'none' : 'block';
    document.getElementById('lr-prodigy-section').style.display = isCustom ? 'block' : 'none';
    document.getElementById('optimizer-low-vram-section').style.display = isCustom ? 'block' : 'none';
}

async function loadGPUInfo() {
    try {
        const response = await fetch('/api/gpu-info');
        const data = await response.json();
        const display = document.getElementById('gpu-info-display');
        if (display) {
            display.innerText = `${data.name} (VRAM: ${data.memory})`;
        }
    } catch (e) {
        console.error("Failed to load GPU info", e);
    }
}

async function checkScriptsStatus() {
    const response = await fetch('/api/check-scripts');
    const data = await response.json();
    if (data.exists) {
        const btn = document.getElementById('setup-scripts-btn');
        btn.innerText = '✅ musubi-tuner 取得済み（再インストール可能） / Ready (click to reinstall deps)';
        btn.disabled = false;
        btn.style.opacity = '1';
        btn.style.background = 'rgba(45, 212, 191, 0.2)';
        btn.style.borderColor = '#2dd4bf';
    }
}

async function setupScripts() {
    const btn = document.getElementById('setup-scripts-btn');
    const progressText = document.getElementById('setup-progress-text');
    btn.disabled = true;
    btn.innerText = 'セットアップ中... (Setting up...)';
    if (progressText) progressText.style.display = 'block';

    try {
        const response = await fetch('/api/setup-scripts', { method: 'POST' });
        const data = await response.json();
        if (data.status === 'started' || data.status === 'exists') {
            let attempts = 0;
            const maxAttempts = 200; // musubi-tuner clone + torch install can take a while
            const interval = setInterval(async () => {
                attempts++;
                const checkRes = await fetch('/api/check-scripts');
                const checkData = await checkRes.json();

                if (checkData.exists) {
                    clearInterval(interval);
                    btn.innerText = '✅ 取得完了！ (Success)';
                    if (progressText) progressText.innerText = '✅ セットアップが完了しました。 / Setup completed successfully.';
                    checkScriptsStatus();
                    alert('musubi-tunerのセットアップが完了しました！ / Setup completed!');
                } else if (attempts >= maxAttempts) {
                    clearInterval(interval);
                    btn.disabled = false;
                    btn.innerText = '❌ タイムアウト (Timeout)';
                    if (progressText) progressText.innerText = '❌ 取得に時間がかかりすぎています。コンソールを確認してください。';
                    alert('セットアップの確認がタイムアウトしました。');
                }
            }, 3000);
        } else {
            alert('Error: ' + data.message);
            btn.disabled = false;
            btn.innerText = '❌ 取得失敗 (Failed)';
            if (progressText) progressText.innerText = '❌ エラーが発生しました。Gitがインストールされているか確認してください。 / Error occurred. Please check if Git is installed.';
        }
    } catch (e) {
        alert('Error: ' + e.message);
        btn.disabled = false;
        btn.innerText = '学習環境の再構築 / Repair Environment';
        if (progressText) progressText.style.display = 'none';
    }
}

window.addEventListener('DOMContentLoaded', () => {
    checkScriptsStatus();
    loadGPUInfo();
});

function validatePath() {
    const path = document.getElementById('dataset-path').value;
    if (!path) {
        alert('パスを入力してください / Please enter a path');
        return;
    }
    document.querySelector('.nav-item[data-tab="caption"]').click();
    loadDataset(path);
}

async function loadDataset(path) {
    const container = document.getElementById('caption-editor-content');
    container.innerHTML = '<p>Loading dataset...</p>';

    try {
        const response = await fetch(`/api/dataset/images?path=${encodeURIComponent(path)}`);
        const data = await response.json();

        container.innerHTML = '';
        data.files.forEach(file => {
            const card = createCaptionCard(file);
            container.appendChild(card);
        });
    } catch (e) {
        container.innerHTML = `<p style="color: red;">Error: ${e.message}</p>`;
    }
}

function createCaptionCard(file) {
    const card = document.createElement('div');
    card.className = 'card image-caption-card';

    const imgUrl = `/api/image?path=${encodeURIComponent(file.path)}`;

    card.innerHTML = `
        <img src="${imgUrl}" class="caption-preview-img">
        <textarea class="caption-textarea" data-path="${file.path}" placeholder="このキャラクターは...">${file.caption}</textarea>
    `;

    const textarea = card.querySelector('textarea');
    let saveTimeout = null;
    textarea.addEventListener('input', () => {
        clearTimeout(saveTimeout);
        saveTimeout = setTimeout(() => saveCaption(textarea), 800);
    });
    textarea.addEventListener('blur', () => {
        clearTimeout(saveTimeout);
        saveCaption(textarea);
    });

    return card;
}

async function saveCaption(textarea) {
    const path = textarea.getAttribute('data-path');
    const caption = textarea.value;
    await fetch('/api/dataset/update-caption', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path, caption })
    });
}

async function refreshDataset() {
    const path = document.getElementById('dataset-path').value;
    if (path) loadDataset(path);
}

async function runAutoCaptioning() {
    const btn = document.getElementById('run-captioner-btn');
    const path = document.getElementById('dataset-path').value;

    if (!path) {
        alert('パスを入力してください / Please enter a path');
        return;
    }

    const modelPath = document.getElementById('captioner-model-path').value;
    if (!modelPath) {
        alert('Gemmaモデルのフォルダパスを指定してください / Please specify the local Gemma model folder path');
        return;
    }

    if (btn) {
        btn.disabled = true;
        btn.innerText = 'キャプション生成中... / Captioning...';
    }

    const progressContainer = document.getElementById('caption-progress-container');
    if (progressContainer) {
        progressContainer.style.display = 'block';
        document.getElementById('caption-progress-percent').innerText = '0%';
        document.getElementById('caption-progress-bar').style.width = '0%';
        document.getElementById('caption-progress-text').innerText = '生成進捗 / Progress: 準備中... (Preparing)';
    }

    connectWebSocket();

    try {
        const response = await fetch('/api/run-captioner', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                path: path,
                model_path: modelPath,
                trigger_word: document.getElementById('trigger-word').value
            })
        });

        const data = await response.json();
        if (data.status !== 'started') {
            const errorMsg = data.message || (data.detail ? JSON.stringify(data.detail) : "Unknown error");
            alert("Error: " + errorMsg);
            resetCaptionerButton();
        }
    } catch (e) {
        alert("Error: " + e.message);
        resetCaptionerButton();
    }
}

function resetCaptionerButton() {
    const btn = document.getElementById('run-captioner-btn');
    if (btn) {
        btn.disabled = false;
        btn.innerText = '🚀 自動キャプション生成実行 / Run Auto-Captioning';
    }
}

async function startTraining() {
    const consoleOut = document.getElementById('console-output');
    consoleOut.innerHTML = '学習プロセスを開始しています...<br>';

    document.querySelector('.nav-item[data-tab="train"]').click();

    const optimizerType = document.getElementById('optimizer-type').value;
    const isCustomOptimizer = optimizerType !== 'adamw8bit';
    const lr = isCustomOptimizer
        ? document.getElementById('prodigy-lr').value
        : document.querySelector('input[name="learning-rate"]:checked').value;

    try {
        const response = await fetch('/api/start-training', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                path: document.getElementById('dataset-path').value,
                dit: document.getElementById('dit-path').value,
                vae: document.getElementById('vae-path').value,
                text_encoder: document.getElementById('text-encoder-path').value,
                output_dir: document.getElementById('output-dir').value,
                name: document.getElementById('output-name').value,
                comfy_loras_dir: document.getElementById('comfy-loras-dir').value,
                vram: document.getElementById('vram-mode').value,
                epochs: parseInt(document.getElementById('epochs').value) || 16,
                lr: lr,
                rank: parseInt(document.getElementById('lora-rank').value) || 32,
                alpha: parseInt(document.getElementById('lora-alpha').value) || 32,
                discrete_flow_shift: parseFloat(document.getElementById('discrete-flow-shift').value) || 2.5,
                optimizer_type: optimizerType,
                optimizer_args: document.getElementById('optimizer-args').value,
                optimizer_low_vram: document.getElementById('optimizer-low-vram').checked,
                shutdown: document.getElementById('auto-shutdown').checked
            })
        });

        const data = await response.json();
        if (data.status === 'started') {
            connectWebSocket();
            document.getElementById('start-train-btn').disabled = true;
            document.getElementById('start-train-btn').innerText = '学習準備中... / Preparing...';
            document.getElementById('auto-shutdown').disabled = true;
        } else {
            consoleOut.innerHTML += `<span style="color: #ef4444;">Error: ${data.message}</span>`;
        }
    } catch (e) {
        consoleOut.innerHTML += `<span style="color: #ef4444;">Error: ${e.message}</span>`;
    }
}

let wsConnected = false;
function connectWebSocket() {
    if (wsConnected) return;
    const consoleOut = document.getElementById('console-output');
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/logs`);
    wsConnected = true;

    ws.onmessage = (event) => {
        const data = event.data.trim();
        const line = document.createElement('div');
        line.innerText = data;
        consoleOut.appendChild(line);
        consoleOut.scrollTop = consoleOut.scrollHeight;

        if (data.includes("[TAGGER_PROGRESS]")) {
            const match = data.match(/\[TAGGER_PROGRESS\]\s+(\d+)\/(\d+)/);
            if (match) {
                const current = parseInt(match[1]);
                const total = parseInt(match[2]);
                const percent = Math.round((current / total) * 100);

                const progressText = document.getElementById('caption-progress-text');
                const progressPercent = document.getElementById('caption-progress-percent');
                const progressBar = document.getElementById('caption-progress-bar');

                if (progressText) {
                    progressText.innerText = `生成進捗 / Progress: ${current} / ${total}`;
                    progressPercent.innerText = `${percent}%`;
                    progressBar.style.width = `${percent}%`;
                }

                if (current === total) {
                    setTimeout(() => {
                        refreshDataset();
                        document.getElementById('caption-progress-container').style.display = 'none';
                        resetCaptionerButton();
                    }, 1000);
                }
            }
        }

        if (data.includes("steps:")) {
            const match = data.match(/steps:\s+(\d+)%\|.*\| (\d+)\/(\d+)/);
            if (match) {
                const percent = match[1];
                const current = match[2];
                const total = match[3];
                const btn = document.getElementById('start-train-btn');
                if (btn) {
                    btn.innerText = `学習中 / Training: ${percent}% (${current}/${total})`;
                }
                document.title = `(${percent}%) Krea2 LoRA Factory`;
            }
        }

        if (data.includes("All Processes Finished Successfully") || data.includes("Training failed") || data.includes("caching failed")) {
            const btn = document.getElementById('start-train-btn');
            if (btn) {
                btn.disabled = false;
                btn.innerText = '🚀 LoRA学習開始 / Start Training';
            }
            document.getElementById('auto-shutdown').disabled = false;
            document.title = "Krea2 LoRA Factory";
        }
    };

    ws.onclose = () => {
        wsConnected = false;
        consoleOut.innerHTML += '<br>--- WebSocket Disconnected ---';
    };
}

document.addEventListener('DOMContentLoaded', () => {
    ['dataset-path', 'dit-path', 'vae-path', 'text-encoder-path', 'output-dir', 'comfy-loras-dir',
     'captioner-model-path', 'trigger-word',
     'output-name', 'lora-rank', 'lora-alpha', 'discrete-flow-shift', 'optimizer-type', 'optimizer-args'].forEach(id => {
        const saved = localStorage.getItem('krea2_factory_' + id);
        const el = document.getElementById(id);
        if (saved && el) el.value = saved;
        if (el) {
            el.addEventListener('change', (e) => {
                localStorage.setItem('krea2_factory_' + id, e.target.value);
            });
        }
    });

    ['auto-shutdown', 'enable-advanced', 'optimizer-low-vram'].forEach(id => {
        const saved = localStorage.getItem('krea2_factory_' + id);
        const el = document.getElementById(id);
        if (saved !== null && el) {
            el.checked = saved === 'true';
            if (id === 'enable-advanced') toggleAdvancedSettings();
        }
        if (el) {
            el.addEventListener('change', () => {
                localStorage.setItem('krea2_factory_' + id, el.checked);
            });
        }
    });

    toggleOptimizerSettings();
});
