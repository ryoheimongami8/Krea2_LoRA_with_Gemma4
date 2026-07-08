import sys
import os
import subprocess
import shutil
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import toml
import asyncio
import tkinter as tk
from tkinter import filedialog

app = FastAPI()

# Initialize tkinter for folder dialog
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

MUSUBI_DIR = os.path.join(os.path.dirname(__file__), "musubi-tuner")
MUSUBI_SCRIPTS = os.path.join(MUSUBI_DIR, "src", "musubi_tuner")

# Gemma 4 requires transformers>=5.5 while musubi-tuner pins ==4.57.6, so the
# captioner runs in its own venv provisioned by setup_check.py.
CAPTIONER_PYTHON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "venv_captioner", "Scripts", "python.exe",
)


def musubi_script(name):
    return os.path.join(MUSUBI_SCRIPTS, name)


def generate_dataset_toml(image_dir, cache_dir, output_path, num_repeats=10):
    config = {
        "general": {
            "resolution": [1024, 1024],
            "caption_extension": ".txt",
            "batch_size": 1,
            "enable_bucket": True,
            "num_repeats": num_repeats,
        },
        "datasets": [
            {
                "image_directory": image_dir,
                "cache_directory": cache_dir,
            }
        ],
    }
    with open(output_path, "w") as f:
        toml.dump(config, f)


# Global state
training_logs = ""
tagging_logs = ""
training_process = None
active_connections: list[WebSocket] = []


@app.websocket("/ws/logs")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        await websocket.send_text("--- Connection Established ---")
        while True:
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        active_connections.remove(websocket)


async def broadcast_log(line: str, type="train"):
    global training_logs, tagging_logs
    prefix = "[TRAIN] " if type == "train" else "[TAGGER] "
    full_line = prefix + line

    # Always echo to the terminal running start.bat, regardless of whether a
    # browser tab is connected to the WebSocket.
    print(full_line, end="" if full_line.endswith("\n") else "\n", flush=True)

    if type == "train":
        training_logs += full_line
    else:
        tagging_logs += full_line

    for connection in active_connections:
        try:
            await connection.send_text(full_line)
        except Exception:
            pass


class TrainingConfig(BaseModel):
    path: str
    dit: str
    vae: str
    text_encoder: str
    output_dir: str
    name: str
    vram: str
    epochs: int
    lr: str = "1e-4"
    rank: int = 32
    alpha: int = 32
    discrete_flow_shift: float = 2.5
    optimizer_type: str = "adamw8bit"
    optimizer_args: str = ""
    optimizer_low_vram: bool = False
    comfy_loras_dir: str = ""
    shutdown: bool = False


async def run_and_capture(process, type):
    loop = asyncio.get_event_loop()
    while True:
        line = await loop.run_in_executor(None, process.stdout.readline)
        if not line:
            break
        if "triton not found" in line or "not compatible with the current PyTorch installation" in line:
            continue
        await broadcast_log(line, type)
    process.wait()
    await broadcast_log(f"\n--- {type.upper()} step finished (exit code {process.returncode}) ---\n", type)


def run_subprocess(command):
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@app.post("/api/start-training")
async def start_training(config: TrainingConfig):
    global training_process

    if training_process and training_process.poll() is None:
        return {"status": "error", "message": "Training is already running"}

    if not os.path.exists(musubi_script("krea2_train_network.py")):
        return {"status": "error", "message": "musubi-tuner が見つかりません。学習環境の再構築を実行してください。"}

    if not config.dit:
        return {"status": "error", "message": "Raw DiTモデルのパスが指定されていません。"}
    if not config.vae:
        return {"status": "error", "message": "VAEのパスが指定されていません。Krea2の学習にはQwen-Image VAEが必要です。"}
    if not config.text_encoder:
        return {"status": "error", "message": "テキストエンコーダー(Qwen3-VL-4B)のパスが指定されていません。"}

    try:
        asyncio.create_task(train_pipeline_task(config))
        return {"status": "started"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


async def train_pipeline_task(config: TrainingConfig):
    global training_process
    try:
        cache_dir = os.path.join(config.path, "_krea2_cache")
        os.makedirs(cache_dir, exist_ok=True)
        toml_path = os.path.join(config.output_dir, f"{config.name}_dataset.toml")
        os.makedirs(config.output_dir, exist_ok=True)
        generate_dataset_toml(config.path, cache_dir, toml_path)
        await broadcast_log(f"Generated dataset config at {toml_path}\n", "train")

        # 1. Cache latents
        await broadcast_log("\n--- Step 1/3: Caching latents (VAE) ---\n", "train")
        cache_latents_cmd = [
            sys.executable, musubi_script("krea2_cache_latents.py"),
            f"--dataset_config={toml_path}",
            f"--vae={config.vae}",
        ]
        training_process = run_subprocess(cache_latents_cmd)
        await run_and_capture(training_process, "train")
        if training_process.returncode != 0:
            await broadcast_log("Latent caching failed. Aborting.\n", "train")
            return

        # 2. Cache text encoder outputs
        await broadcast_log("\n--- Step 2/3: Caching text encoder outputs (Qwen3-VL) ---\n", "train")
        cache_te_cmd = [
            sys.executable, musubi_script("krea2_cache_text_encoder_outputs.py"),
            f"--dataset_config={toml_path}",
            f"--text_encoder={config.text_encoder}",
            "--batch_size=1",
        ]
        training_process = run_subprocess(cache_te_cmd)
        await run_and_capture(training_process, "train")
        if training_process.returncode != 0:
            await broadcast_log("Text encoder caching failed. Aborting.\n", "train")
            return

        # 3. Train
        await broadcast_log("\n--- Step 3/3: Training LoRA ---\n", "train")
        command = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--num_cpu_threads_per_process", "1",
            "--mixed_precision", "bf16",
            musubi_script("krea2_train_network.py"),
            f"--dit={config.dit}",
            f"--vae={config.vae}",
            f"--dataset_config={toml_path}",
            "--sdpa",
            "--timestep_sampling=shift",
            "--weighting_scheme=none",
            f"--discrete_flow_shift={config.discrete_flow_shift}",
            "--gradient_checkpointing",
            "--network_module=networks.lora_krea2",
            f"--network_dim={config.rank}",
            f"--network_alpha={config.alpha}",
            f"--max_train_epochs={config.epochs}",
            "--save_every_n_epochs=1",
            f"--output_dir={config.output_dir}",
            f"--output_name={config.name}",
        ]

        # musubi-tuner resolves any optimizer without a "." as torch.optim.<name>,
        # so third-party optimizers must be given as a fully-qualified module path.
        OPTIMIZER_MODULE_PATHS = {
            "prodigy": "prodigyopt.Prodigy",
            "dadaptadam": "dadaptation.DAdaptAdam",
        }
        use_custom_optimizer = config.optimizer_type.lower() not in ("adamw8bit", "adamw")
        if use_custom_optimizer:
            resolved_optimizer_type = OPTIMIZER_MODULE_PATHS.get(
                config.optimizer_type.lower(), config.optimizer_type
            )
            command.append(f"--optimizer_type={resolved_optimizer_type}")
            command.append(f"--learning_rate={config.lr}")
            if config.optimizer_args.strip():
                command.append("--optimizer_args")
                command.extend(config.optimizer_args.strip().split())
        else:
            command.append("--optimizer_type=adamw8bit")
            command.append(f"--learning_rate={config.lr}")

        blocks_to_swap = 0
        use_fp8 = False
        if config.vram == "low":
            blocks_to_swap = 26
            use_fp8 = True
        elif config.vram == "balanced":
            blocks_to_swap = 16
            use_fp8 = True

        if use_custom_optimizer and config.optimizer_low_vram:
            blocks_to_swap = min(26, blocks_to_swap + 4) if blocks_to_swap else 6

        if use_fp8:
            command.append("--fp8_base")
            command.append("--fp8_scaled")
        if blocks_to_swap > 0:
            command.append(f"--blocks_to_swap={blocks_to_swap}")

        await broadcast_log(f"Running command: {' '.join(command)}\n", "train")

        training_process = run_subprocess(command)
        await run_and_capture(training_process, "train")

        if training_process.returncode != 0:
            await broadcast_log("Training failed.\n", "train")
            return

        # 4. Optional: export to ComfyUI loras folder
        if config.comfy_loras_dir:
            await broadcast_log("\n--- Exporting to ComfyUI ---\n", "train")
            src_path = os.path.join(config.output_dir, f"{config.name}.safetensors")
            if os.path.exists(src_path):
                os.makedirs(config.comfy_loras_dir, exist_ok=True)
                dst_path = os.path.join(config.comfy_loras_dir, f"{config.name}.safetensors")
                shutil.copy2(src_path, dst_path)
                await broadcast_log(
                    f"Krea2のLoRAはComfyUIとネイティブ互換のため変換不要です。コピーしました: {dst_path}\n", "train"
                )
            else:
                await broadcast_log(f"警告: 出力ファイルが見つかりません: {src_path}\n", "train")

        await broadcast_log("\n--- All Processes Finished Successfully ---\n", "train")

        if config.shutdown:
            await broadcast_log("\n⚠️ シャットダウン命令を受信しました。60秒後にPCをシャットダウンします。\n", "train")
            await broadcast_log("中止する場合はコマンドプロンプトで 'shutdown /a' と入力してください。\n", "train")
            os.system("shutdown /s /t 60")

    except Exception as e:
        await broadcast_log(f"Critical Error in process chain: {str(e)}\n", "train")


@app.get("/api/browse-folder")
async def browse_folder():
    try:
        folder_path = filedialog.askdirectory(title="Select Folder")
        return {"path": folder_path or ""}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/browse-file")
async def browse_file():
    try:
        file_path = filedialog.askopenfilename(
            title="Select File",
            filetypes=[("Safetensors", "*.safetensors"), ("All Files", "*.*")],
        )
        return {"path": file_path or ""}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/gpu-info")
async def get_gpu_info():
    try:
        process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = process.communicate()
        if process.returncode == 0 and stdout:
            parts = stdout.strip().split(', ')
            if len(parts) >= 2:
                return {"name": parts[0], "memory": parts[1]}
        return {"name": "Unknown GPU (or no NVIDIA GPU found)", "memory": "N/A"}
    except FileNotFoundError:
        return {"name": "nvidia-smi not found (CPU only or non-NVIDIA)", "memory": "N/A"}
    except Exception as e:
        return {"name": "Error getting GPU info", "memory": str(e)}


@app.get("/api/check-scripts")
async def check_scripts():
    exists = os.path.exists(musubi_script("krea2_train_network.py"))
    return {"exists": exists, "path": MUSUBI_DIR if exists else ""}


@app.post("/api/setup-scripts")
async def setup_scripts():
    try:
        asyncio.create_task(setup_scripts_task())
        return {"status": "started", "message": "Setup started..."}
    except Exception as e:
        return {"status": "error", "message": f"Error: {str(e)}"}


async def setup_scripts_task():
    try:
        setup_script = os.path.join(os.path.dirname(__file__), "setup_check.py")
        if not os.path.exists(setup_script):
            await broadcast_log(f"Error: {setup_script} not found.\n", "train")
            return

        process = subprocess.Popen(
            [sys.executable, setup_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=os.path.dirname(setup_script),
        )
        await run_and_capture(process, "train")

        if process.returncode == 0:
            await broadcast_log("\n--- Setup Fully Completed ---\n", "train")
        else:
            await broadcast_log("\n--- Setup Failed. Check logs above. ---\n", "train")

    except Exception as e:
        await broadcast_log(f"Setup Error: {str(e)}\n", "train")


@app.get("/api/dataset/images")
async def list_images(path: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Path not found")

    files = []
    for f in sorted(os.listdir(path)):
        ext = os.path.splitext(f)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            base = os.path.splitext(f)[0]
            txt_path = os.path.join(path, base + ".txt")
            caption = ""
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as tf:
                    caption = tf.read().strip()
            files.append({"name": f, "path": os.path.join(path, f), "caption": caption})
    return {"files": files}


class CaptionUpdate(BaseModel):
    path: str
    caption: str


@app.post("/api/dataset/update-caption")
async def update_caption(update: CaptionUpdate):
    base = os.path.splitext(update.path)[0]
    txt_path = base + ".txt"
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(update.caption)
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/image")
async def get_image(path: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=404)
    return FileResponse(path)


class CaptionerConfig(BaseModel):
    path: str
    model_path: str
    trigger_word: str = ""


@app.post("/api/run-captioner")
async def run_captioner(config: CaptionerConfig):
    if not config.model_path:
        return {"status": "error", "message": "Gemmaモデルのフォルダパスが指定されていません。"}

    if not os.path.exists(CAPTIONER_PYTHON):
        return {
            "status": "error",
            "message": "キャプション用環境(venv_captioner)が未構築です。「学習環境の再構築」を実行してください。",
        }

    captioner_script = os.path.join(os.path.dirname(__file__), "gemma_captioner.py")

    command = [
        CAPTIONER_PYTHON, captioner_script,
        f"--train_data_dir={config.path}",
        f"--model_path={config.model_path}",
    ]
    if config.trigger_word.strip():
        command.append(f"--trigger_word={config.trigger_word.strip()}")

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        asyncio.create_task(run_and_capture(process, "tagger"))
        return {"status": "started"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# Serve frontend
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("APP_PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
